"""Part 2 (extension): loss-shaping constraints for PECO-zone (PJM) hourly load, 1-7 days ahead,
with a TIGHTER cap on the 4-8 pm peak hours.

Setup
- Data: data/peco_hourly.csv (built by prep_pjm.py from EIA-930, PJM sub-region "PE").
- One forecast per day, issued at local midnight (America/New_York) for the next 168 hours.
  Inputs: the previous 336 hours of load + calendar info for the coming week (day of week,
  season, US federal holidays). No weather here: the archived forecasts I use only reach 2 days out.
- Split by forecast date: train 2019-01-15..2023-12-31, validation 2024, test 2025-01-01 onward.
- Forecaster: MLP that predicts the change from "same hour last week" (seasonal-naive residual).
  Every neural method uses the same architecture, optimiser and the same fixed number of epochs,
  so only the training objective differs. No dropout (so the training loss the duals
  see matches the loss the caps were set from) and no best-checkpoint picking for anyone.
- Peak steps: forecast steps whose local start hour is 16, 17, 18 or 19 (4-8 pm): 28 of 168.

Methods (each cached to results/pjm/<tag>.json; seeds 0-4 for neural ones)
  naive          same hour last week
  hgb            scikit-learn HistGradientBoosting, one pooled direct model over all 168 steps
  hgb_w{w}       same, peak rows weighted w x
  erm            MLP, mean MSE over the window
  wERM{w}        MLP, fixed weights: peak steps w x heavier (no duals)  [ablation]
  ls_const{q}    paper-style: same cap on every step = q-th pct of ERM per-step train MSE
  ls_peak{c}[_d{lr}] cap ONLY the peak steps at c x ERM's mean peak-step train MSE (primal-dual,
                 duals start at 0, dual step lr, default 0.01 as in the paper)
  ls_peakwu{c}   same, but duals stay frozen for a 5-epoch ERM warm-up (my modification)
Second setting (PJM_MODE=wx48): 48-hour horizon WITH archived temperature forecasts for
Philadelphia (Open-Meteo "previous runs" API: day-1 targets use the forecast issued one day
earlier, day-2 targets the one issued two days earlier, so nothing from the future leaks in).
Forecast archive starts March 2021, so training is 2021-04..2023-12. Results -> results/pjm_wx48/.

Usage: [PJM_MODE=wx48] python src/pjm_experiment.py <tag> [seed]
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from pandas.tseries.holiday import USFederalHolidayCalendar
sys.path.insert(0, os.path.dirname(__file__))
from loss_shaping import train, evaluate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODE = os.environ.get("PJM_MODE", "week")
WX = MODE == "wx48"
OUT = os.path.join(ROOT, "results", "pjm" if not WX else "pjm_wx48"); os.makedirs(OUT, exist_ok=True)
H, L = (48 if WX else 168), 336
WEATHER = os.environ.get("WEATHER_CSV", os.path.join(ROOT, "data", "weather_philadelphia.csv"))
PEAK_HOURS = (16, 17, 18, 19)
WARMUP = 5  # ls_peakwu*: duals frozen for the first 5 epochs (my modification)
EPOCHS, LR, BS = 15, 1e-3, 32  # with cosine LR decay; ERM val MSE flattens by ~epoch 10-15
torch.set_num_threads(1)


def build():
    cache = os.path.join(ROOT, "data", f"peco_windows_{MODE}.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        return {k: z[k] for k in z.files}
    df = pd.read_csv(os.path.join(ROOT, "data", "peco_hourly.csv"))
    ls = pd.to_datetime(df["local_start"].str.slice(0, 19))
    load = df["load_mw"].values.astype(np.float64)
    hol = set(USFederalHolidayCalendar().holidays("2018-12-01", "2027-12-31").date)
    if WX:  # temperature forecast that was available at issue time, aligned to each target hour
        w = pd.read_csv(WEATHER)
        w["t"] = pd.to_datetime(w["time_local"])  # Open-Meteo local wall-clock, hour-beginning
        w = w.drop_duplicates("t").set_index("t")
        fc1 = w["fc1_temp"].reindex(ls).values; fc2 = w["fc2_temp"].reindex(ls).values
    X, Y, C, D, HR = [], [], [], [], []
    for t in np.where((ls.dt.hour == 0).values)[0]:
        if t < L or t + H > len(load):
            continue
        x, y = load[t - L:t], load[t:t + H]
        if np.isnan(x).any() or np.isnan(y).any():
            continue
        d0 = ls.iloc[t]
        days = [(d0 + pd.Timedelta(days=k)).date() for k in range(7)]
        cal = np.zeros(7 + 2 + 7)
        cal[d0.day_of_week] = 1
        cal[7], cal[8] = np.sin(2 * np.pi * d0.day_of_year / 365.25), np.cos(2 * np.pi * d0.day_of_year / 365.25)
        cal[9:] = [dd in hol for dd in days]
        if WX:
            tf = np.where(np.arange(H) < 24, fc1[t:t + H], fc2[t:t + H])
            if np.isnan(tf).any():
                continue
            cal = np.concatenate([cal, (tf - 15.0) / 10.0])  # rough scaling of deg C
        X.append(x); Y.append(y); C.append(cal); D.append(str(d0.date()))
        HR.append(ls.iloc[t:t + H].dt.hour.values)
    out = dict(X=np.array(X), Y=np.array(Y), C=np.array(C), D=np.array(D), HR=np.array(HR))
    np.savez(cache, **out)
    return out


def splits(d):
    dates = pd.to_datetime(d["D"])
    tr = (dates >= "2019-01-15") & (dates <= "2023-12-31")
    va = (dates >= "2024-01-01") & (dates <= "2024-12-31")
    te = dates >= "2025-01-01"
    return np.asarray(tr), np.asarray(va), np.asarray(te)


PEAK_STEP = np.isin(np.arange(H) % 24, PEAK_HOURS)  # nominal local hour of each step


class MLP(nn.Module):
    """Predicts y = last-week-same-hour + MLP(history, calendar), all in standardised units."""
    def __init__(self, din, h=256, drop=0.0):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, h), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, H))
    def forward(self, x, c):
        return x[:, L - 168:L - 168 + H] + self.net(torch.cat([x, c], 1))


def metrics(pred, y, hr):
    err = pred - y
    peak = np.isin(hr, PEAK_HOURS)  # true local hour (handles DST days)
    step_rmse = np.sqrt((err ** 2).mean(0))
    ape = np.abs(err) / y * 100
    return dict(
        mape=float(ape.mean()), rmse=float(np.sqrt((err ** 2).mean())), mae=float(np.abs(err).mean()),
        peak_mape=float(ape[peak].mean()), peak_rmse=float(np.sqrt((err[peak] ** 2).mean())),
        offpeak_mape=float(ape[~peak].mean()),
        worst_step_rmse=float(step_rmse.max()), worst_step=int(step_rmse.argmax()),
        worst_peak_step_rmse=float(step_rmse[PEAK_STEP].max()),
        day1_mape=float(ape[:, :24].mean()), day1_peak_mape=float(ape[:, :24][peak[:, :24]].mean()),
        step_rmse=step_rmse.tolist(), step_mape=ape.mean(0).tolist(),
        # error on the highest-demand days (top 10% of test days by their own daily peak), day 1 only
    )


def hot_day_metric(pred, y, hr, top=0.1):
    """Day-1 peak-hour MAPE on the top-10% hottest/highest-demand test days (by actual day-1 max)."""
    dmax = y[:, :24].max(1)
    sel = dmax >= np.quantile(dmax, 1 - top)
    peak = np.isin(hr[sel, :24], PEAK_HOURS)
    ape = np.abs(pred[sel, :24] - y[sel, :24]) / y[sel, :24] * 100
    return float(ape[peak].mean())


def hgb_rows(X, Y, C, HR):
    n = len(X)
    step = np.tile(np.arange(H), n)
    idx = np.repeat(np.arange(n), H)
    hh = HR.reshape(-1)
    last24 = X[:, -24:]
    # same target hour on each of the last 7 days before the origin
    same = np.stack([X[idx, L - 24 * k + (step % 24)] for k in range(1, 8)], 1)
    lastweek = X[idx, L - 168 + step]  # exactly one week before the target hour
    extra = [C[idx, 16 + step] * 10 + 15] if WX else []  # forecast temperature at the target hour
    feats = np.column_stack(extra + [step, step // 24, hh, (C[idx, :7].argmax(1) + step // 24) % 7, C[idx, 7], C[idx, 8],
                             C[idx, 9 + step // 24], C[idx, 9:16].sum(1), last24[idx], same, lastweek,
                             X[idx].mean(1), X[idx, -168:].max(1)])
    return feats, Y.reshape(-1)


def run(tag, seed=0):
    path = os.path.join(OUT, f"{tag}{'' if tag in ('naive',) or tag.startswith('hgb') else f'_s{seed}'}.json")
    if os.path.exists(path):
        return json.load(open(path))
    d = build(); tr, va, te = splits(d)
    X, Y, C, HR = d["X"], d["Y"], d["C"], d["HR"]
    t0 = time.time(); extra = {}
    if tag == "naive":
        pred_va, pred_te = X[va][:, L - 168:L - 168 + H], X[te][:, L - 168:L - 168 + H]
    elif tag.startswith("hgb"):
        from sklearn.ensemble import HistGradientBoostingRegressor
        w = float(tag[5:]) if tag.startswith("hgb_w") else 1.0
        Ftr, ytr = hgb_rows(X[tr], Y[tr], C[tr], HR[tr])
        sw = np.where(np.isin(HR[tr].reshape(-1), PEAK_HOURS), w, 1.0)
        m = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, max_leaf_nodes=63,
                                          min_samples_leaf=40, l2_regularization=1.0, random_state=0)
        m.fit(Ftr, ytr, sample_weight=sw)
        pred_va = m.predict(hgb_rows(X[va], Y[va], C[va], HR[va])[0]).reshape(-1, H)
        pred_te = m.predict(hgb_rows(X[te], Y[te], C[te], HR[te])[0]).reshape(-1, H)
    else:
        mu, sd = X[tr].mean(), X[tr].std()
        T = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
        Tc = lambda a: torch.tensor(a, dtype=torch.float32)
        g = torch.Generator().manual_seed(seed)
        tl = DataLoader(TensorDataset(T(X[tr]), T(Y[tr]), Tc(C[tr])), batch_size=BS, shuffle=True, generator=g)
        trl = DataLoader(TensorDataset(T(X[tr]), T(Y[tr]), Tc(C[tr])), batch_size=1024)
        vl = DataLoader(TensorDataset(T(X[va]), T(Y[va]), Tc(C[va])), batch_size=1024)
        tel = DataLoader(TensorDataset(T(X[te]), T(Y[te]), Tc(C[te])), batch_size=1024)
        torch.manual_seed(seed)
        model = MLP(L + C.shape[1])
        eps = weights = None
        dual_init = 1.0
        warm = 0
        dual_lr = float(tag.split("_d")[1]) if "_d" in tag else 0.01  # paper default 0.01
        if tag != "erm":
            erm = run("erm", seed)
            tr_step = np.array(erm["train_step_mse_std"])
            if tag.startswith("wERM"):
                w = float(tag[4:]); ww = np.where(PEAK_STEP, w, 1.0); weights = torch.tensor(ww / ww.sum(), dtype=torch.float32)
            elif tag.startswith("ls_const"):
                q = float(tag[8:]); eps = torch.full((H,), float(np.percentile(tr_step, q)))
            elif tag.startswith("ls_peak"):
                wu = tag.startswith("ls_peakwu")
                c = float(tag[9 if wu else 7:].split("_d")[0]); cap = c * tr_step[PEAK_STEP].mean()
                eps = torch.tensor(np.where(PEAK_STEP, cap, 1e6), dtype=torch.float32)
                dual_init = 0.0  # Algorithm 1 init; with only 28 capped steps, init 1.0 would swamp the mean
                if wu:
                    warm = WARMUP
                extra["peak_cap_std_units"] = float(cap)
        # same epochs for every method; patience > epochs disables early stopping
        model, h = train(model, tl, vl, eps=eps, weights=weights, epochs=EPOCHS, lr=LR, patience=10 ** 6, seed=seed,
                         dual_init=dual_init, dual_lr=dual_lr, restore_best=False, cosine=True,
                         dual_warmup=warm)
        tr_s, _ = evaluate(model, trl)
        _, pv = evaluate(model, vl); _, pt = evaluate(model, tel)
        pred_va, pred_te = pv * sd + mu, pt * sd + mu
        extra["train_step_mse_std"] = tr_s.tolist()
        extra["lam"] = None if h["lam"] is None else h["lam"].tolist()
        extra["val_curve"] = h["val_mse"]
    r = dict(tag=tag, seed=seed, secs=time.time() - t0,
             val=metrics(pred_va, Y[va], HR[va]), test=metrics(pred_te, Y[te], HR[te]),
             test_hotday_peak_mape=hot_day_metric(pred_te, Y[te], HR[te]),
             n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()),
             test_dates=[str(d["D"][te][0]), str(d["D"][te][-1])], **extra)
    json.dump(r, open(path, "w"))
    np.save(path.replace(".json", "_testpred.npy"), pred_te.astype(np.float32))
    return r


if __name__ == "__main__":
    tag = sys.argv[1]; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    r = run(tag, seed)
    t = r["test"]
    print(f"{tag} s{seed}: MAPE {t['mape']:.2f}  peak {t['peak_mape']:.2f}  worst-step RMSE {t['worst_step_rmse']:.0f}"
          f"  day1 {t['day1_mape']:.2f}  hot-day peak {r['test_hotday_peak_mape']:.2f}  ({r['secs']:.0f}s)")
