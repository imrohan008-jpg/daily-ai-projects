"""Day 6: GridPulse county power-outage forecaster (6 hours ahead).
REAL data: DOE EAGLE-I county outage records (15-min) + NWS VTEC watches/warnings
(Iowa Environmental Mesonet archive) for Pennsylvania and its 6 neighbours
(NJ, NY, DE, MD, OH, WV), 2018-2024. These are the same two sources the UConn
dataset (Saki et al., Sci Data 2026) harmonizes; Zenodo blocked our downloads, so
we rebuild the county-hour join ourselves (see README).

Question: at the end of hour t, using only what is known then (active warnings,
watches/warnings already issued for a later start, hour, month, recent outages,
county baseline), will this county have a SIGNIFICANT outage in hours t+1..t+6?
  significant = customers out >= max(1% of county customers, 100)

Missing data is NOT zero:
  * EAGLE-I drops rows where 0 customers are out, so an absent county record while
    the scraper was running is read as 0.
  * But when the scraper itself was down (no record for ANY county in the 7-state
    region for >= 3 of the 4 slots in an hour) the hour is MISSING for every county.
  * A county that normally reports almost every day (>= 90% of days) but goes
    silent for >= 3 straight days is treated as a feed gap: those days are MISSING.
  * Rows whose hour t is missing are dropped. A label is kept only if the 6-hour
    window shows a significant outage, or all 6 hours were observed.

Split by TIME: train 2018-2021, validate 2022 (all tuning), test 2023-2024 (touched once).
Usage:  python forecaster.py build   # parse raw files -> data/panel.npz  (~2 min)
        python forecaster.py model   # features, models, results.txt     (~5-10 min)
"""
import sys, time, json, gc, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.inspection import permutation_importance

D = Path(__file__).parent / "data"
YEARS = range(2018, 2025)
H0 = pd.Timestamp("2018-01-01")                     # UTC
HOURS = pd.date_range("2018-01-01", "2024-12-31 23:00", freq="h")
NH = len(HOURS)
STATES = {"PA": 42, "NJ": 34, "NY": 36, "DE": 10, "MD": 24, "OH": 39, "WV": 54}
# warning types kept as their own features (phenomenon.significance)
WTYPES = ["SV.W", "SV.A", "TO.W", "TO.A", "SQ.W", "HW.W", "HW.A", "EW.W", "WI.Y",
          "WS.W", "WS.A", "WW.Y", "BZ.W", "IS.W", "ZR.Y", "LE.W", "HU.W", "HU.A",
          "TR.W", "TR.A", "EH.W", "EH.A", "HT.Y", "XH.W", "FF.W", "FA.W", "FA.A",
          "FL.W", "FA.Y", "FW.W", "FG.Y", "CF.W", "FZ.W", "FR.Y", "WC.Y"]
SEVERE = ["SV.W", "TO.W", "SQ.W", "HW.W", "EW.W", "WS.W", "BZ.W", "IS.W", "HU.W", "TR.W"]
HORIZON = 6
TRAIN, VAL, TEST = (2018, 2021), (2022, 2022), (2023, 2024)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------- build
def build():
    mcc = pd.read_csv(D / "mcc.csv", encoding="utf-8-sig")
    mcc = mcc[pd.to_numeric(mcc.County_FIPS, errors="coerce").notna()]     # drop 'Grand Total' row
    mcc = dict(zip(mcc.County_FIPS.astype(int), mcc.Customers.astype(float)))
    frames = []
    for y in YEARS:
        d = pd.read_csv(D / f"eaglei_{y}_raw.csv", header=None, usecols=[0, 1, 2, 3, 4],
                        names=["fips", "county", "state", "out", "time"],
                        dtype={"fips": "int32", "out": "float32"})
        d["slot"] = ((pd.to_datetime(d.time) - H0) // pd.Timedelta("15min")).astype("int32")
        frames.append(d[["fips", "county", "state", "out", "slot"]])
        log("read", y, len(d))
    d = pd.concat(frames, ignore_index=True)
    # the grep pre-filter also caught e.g. "Ohio County, Indiana": keep only the 7 states
    d = d[d.state.isin(["Pennsylvania", "New Jersey", "New York", "Delaware", "Maryland", "Ohio", "West Virginia"])]
    log("15-min records: %d, of which BLANK customers_out (source says 'unknown'): %d" % (len(d), d.out.isna().sum()))
    names = d.groupby("fips")[["county", "state"]].first()
    fips = np.array(sorted(f for f in names.index if f in mcc))
    log("counties with customer counts:", len(fips), "of", names.shape[0])
    ci = {f: i for i, f in enumerate(fips)}
    d = d[d.fips.isin(ci)]
    NS = NH * 4
    # (1) scraper-down slots: no record anywhere in the region
    slot_any = np.zeros(NS, bool); slot_any[d.slot.values] = True
    sys_ok = slot_any.reshape(NH, 4).sum(1) >= 2          # hour observed if >=2 of 4 runs worked
    # (2) county-hour max customers out over 15-min records (absent record = 0 while running).
    #     A BLANK customers_out is an explicit unknown: np.maximum.at propagates the NaN,
    #     so that county-hour becomes MISSING rather than being read as 0.
    hr = d.slot.values // 4
    c = d.fips.map(ci).values
    out = np.zeros((len(fips), NH), np.float32)
    np.maximum.at(out, (c, hr), d.out.values)
    # (3) county feed gaps: county usually reports daily but silent >= 3 straight days
    nd = NH // 24
    rec_day = np.zeros((len(fips), nd), bool); rec_day[c, hr // 24] = True
    gap_day = np.zeros_like(rec_day)
    for i in range(len(fips)):
        if rec_day[i].mean() < 0.90:
            continue
        run = 0
        for j in range(nd + 1):
            if j < nd and not rec_day[i, j]:
                run += 1
            else:
                if run >= 3:
                    gap_day[i, j - run:j] = True
                run = 0
    missing = np.repeat(gap_day, 24, axis=1) | ~sys_ok[None, :]
    blank_hours = int((np.isnan(out) & ~missing).sum())
    out[missing] = np.nan
    cust = np.array([mcc[f] for f in fips], np.float32)
    log("missing county-hours: %.2f%% total (system-down hours %d, county-gap days %d, blank-record hours %d)" %
        (100 * np.isnan(out).mean(), (~sys_ok).sum(), gap_day.sum(), blank_hours))
    # (4) warnings -> county-hour flags (active now, and already issued for next 6h)
    zones = pd.read_csv(D / "bp.dbx", sep="|", header=None, dtype=str,
                        names=["st", "zone", "cwa", "name", "stzone", "county", "fips", "tz", "fe", "lat", "lon"])
    zmap = zones.groupby("stzone").fips.apply(lambda s: sorted({int(x) for x in s}))
    w = pd.concat([pd.read_csv(D / f"nws_{y}.csv", low_memory=False) for y in YEARS])
    w = w[(w.gtype == "C") & w.significance.isin(["W", "A", "Y"])].copy()
    w["typ"] = w.phenomena + "." + w.significance
    w = w[w.typ.isin(WTYPES)]
    def ugc2fips(u):
        st, kind, num = u[:2], u[2], u[3:]
        if kind == "C":
            return [STATES[st] * 1000 + int(num)] if st in STATES else []
        return zmap.get(u[:2] + u[3:], [])
    w["fl"] = w.ugc.map(ugc2fips)
    w = w.explode("fl").dropna(subset=["fl"])
    w = w[w.fl.astype(int).isin(ci)]
    toh = lambda s: ((pd.to_datetime(s) - H0) / pd.Timedelta("1h")).values
    beg, end, prod = toh(w.utc_issue), toh(w.utc_expire), toh(w.utc_prodissue)
    ci_w = w.fl.astype(int).map(ci).values
    active = np.zeros((len(WTYPES), len(fips), NH), np.uint8)
    upcoming = np.zeros_like(active)
    ti = w.typ.map({t: i for i, t in enumerate(WTYPES)}).values
    for k in range(len(w)):
        b, e, p = beg[k], end[k], prod[k]
        if not (np.isfinite(b) and np.isfinite(e)):
            continue
        # ACTIVE in hour t: validity [b, e) overlaps [t, t+1). (e is the final end, already
        # cut short by CAN/UPG; an early cancel at time c only removes hours >= c, so no leak)
        h1, h2 = max(int(np.floor(b)), 0), min(int(np.ceil(e)), NH)
        if h1 < h2:
            active[ti[k], ci_w[k], h1:h2] = 1
        # PENDING at hour t: product already issued (p < t+1), not yet ended/cancelled/upgraded
        # (t < e), but its valid time starts later (b >= t+1). Typical for watches and
        # winter-storm / high-wind warnings issued a day ahead.
        if np.isfinite(p):
            t1 = max(int(np.ceil(p)) - 1, 0)
            t2 = min(int(np.floor(b)), int(np.ceil(e)), NH)
            if t1 < t2:
                upcoming[ti[k], ci_w[k], t1:t2] = 1
    log("warning county-records used:", len(w))
    np.savez_compressed(D / "panel.npz", out=out, cust=cust, fips=fips, active=active,
                        upcoming=upcoming, state=names.loc[fips, "state"].values.astype(str))
    log("saved", D / "panel.npz")


# ----------------------------------------------------------------------------- features
def rolling_max(a, k):
    """max over hours t-k+1..t along axis 1, NaN-aware (NaN if all missing)."""
    out = np.full_like(a, np.nan)
    for j in range(k):
        s = np.full_like(a, np.nan); s[:, j:] = a[:, :a.shape[1] - j]
        out = np.fmax(out, s)
    return out


def make_features(P, train_mask_hours):
    out, cust = P["out"], P["cust"]
    C = out.shape[0]
    thr = np.maximum(0.01 * cust, 100.0)[:, None]
    sig = out >= thr                                          # NaN -> False
    obs = ~np.isnan(out)
    # label: any significant hour in t+1..t+6; unknown if no positive and any hour missing
    fut_sig = np.zeros_like(sig); fut_obs = np.ones_like(sig)
    for j in range(1, HORIZON + 1):
        fut_sig[:, :-j] |= sig[:, j:]
        fut_obs[:, :-j] &= obs[:, j:]
    fut_obs[:, -HORIZON:] = False
    y = fut_sig.astype(np.int8)
    keep = obs & (fut_sig | fut_obs)
    frac = out / cust[:, None]
    F = {}
    F["frac_out_now"] = frac
    F["frac_max_3h"] = rolling_max(frac, 3)
    F["frac_max_6h"] = rolling_max(frac, 6)
    F["frac_max_24h"] = rolling_max(frac, 24)
    prev1 = np.full_like(frac, np.nan); prev1[:, 1:] = frac[:, :-1]
    prev3 = np.full_like(frac, np.nan); prev3[:, 3:] = frac[:, :-3]
    F["frac_change_1h"] = frac - prev1
    F["frac_change_3h"] = frac - prev3
    F["sig_now"] = sig.astype(np.float32)
    miss = (~obs).astype(np.float32)
    cs = np.cumsum(miss, 1); m24 = cs.copy(); m24[:, 24:] = cs[:, 24:] - cs[:, :-24]
    F["missing_hours_24h"] = m24
    # county baseline from TRAINING years only
    tr = train_mask_hours
    with np.errstate(invalid="ignore"):
        base_rate = np.nanmean(np.where(obs[:, tr], sig[:, tr], np.nan), 1)
        base_p99 = np.nanpercentile(frac[:, tr], 99, axis=1)
    bc = lambda v: np.broadcast_to(np.asarray(v, np.float32), (C, NH))   # memory-free views
    F["county_sig_rate"] = bc(base_rate[:, None])
    F["county_p99_frac"] = bc(base_p99[:, None])
    F["county_log_customers"] = bc(np.log10(cust)[:, None])
    # warnings
    A, U = P["active"], P["upcoming"]
    for i, t in enumerate(WTYPES):
        if A[i].any():
            F["warn_" + t] = A[i]
        if U[i].any():
            F["pending_" + t] = U[i]
    sigs = np.array([t[-1] for t in WTYPES])
    def count(arr, mask):
        tot = np.zeros((C, NH), np.uint8)
        for i in np.flatnonzero(mask):
            tot += arr[i]
        return tot
    F["n_warnings_W"] = count(A, sigs == "W")
    F["n_watches_A"] = count(A, sigs == "A")
    F["n_advisories_Y"] = count(A, sigs == "Y")
    F["n_pending"] = count(U, np.ones(len(WTYPES), bool))
    sev = A[[WTYPES.index(t) for t in SEVERE]].max(0)
    F["region_share_severe"] = bc(sev.mean(0, keepdims=True))
    F["region_share_sig_now"] = bc(sig.mean(0, keepdims=True))
    # calendar (local Eastern time; all 7 states are Eastern)
    loc = HOURS.tz_localize("UTC").tz_convert("America/New_York")
    hr, mo = loc.hour.values, loc.month.values
    for name, v in [("hour_sin", np.sin(2 * np.pi * hr / 24)), ("hour_cos", np.cos(2 * np.pi * hr / 24)),
                    ("month_sin", np.sin(2 * np.pi * mo / 12)), ("month_cos", np.cos(2 * np.pi * mo / 12)),
                    ("hour_local", hr), ("month", mo)]:
        F[name] = bc(v[None, :])
    return F, y, keep, sev, sig


def rows(F, names, idx):
    r, c = np.divmod(idx, NH)
    X = np.empty((len(idx), len(names)), np.float32)
    for j, n in enumerate(names):
        X[:, j] = F[n][r, c]
    return X


def predict(m, X, chunk=500_000):
    """predict_proba in chunks (sklearn copies to float64; chunks keep memory low)."""
    return np.concatenate([m.predict_proba(X[k:k + chunk])[:, 1] for k in range(0, len(X), chunk)])


def predict_rows(m, F, names, idx, prep=None, chunk=500_000):
    """build feature rows chunk by chunk and score them, never holding the full matrix."""
    out = []
    for k in range(0, len(idx), chunk):
        X = rows(F, names, idx[k:k + chunk])
        out.append(predict(m, prep(X) if prep else X))
    return np.concatenate(out)


def recall_at_budget(y, s, budget=0.01, seed=0):
    """flag the top `budget` share of county-hours by score (random tie-break)."""
    n = max(1, int(round(budget * len(s))))
    r = np.random.default_rng(seed).random(len(s))
    top = np.lexsort((r, -s))[:n]
    return y[top].sum() / max(1, y.sum()), y[top].mean()


def evaluate(name, y, s, binary=None):
    rec, prec = recall_at_budget(y, s)
    row = dict(model=name, pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s),
               recall_top1=rec, precision_top1=prec)
    if binary is not None:
        row["flag_rate"] = binary.mean()
        row["recall_own"] = (binary & (y == 1)).sum() / y.sum()
        row["precision_own"] = y[binary].mean() if binary.any() else np.nan
    return row


def model():
    t0 = time.time()
    Z = np.load(D / "panel.npz", allow_pickle=True)
    P = {k: Z[k] for k in Z.files}
    yr = HOURS.year.values
    in_years = lambda a, b: (yr >= a) & (yr <= b)
    F, y, keep, sev, sig = make_features(P, in_years(*TRAIN))
    names = [n for n in F if n not in ("hour_sin", "hour_cos", "month_sin", "month_cos")]
    lr_names = [n for n in F if n not in ("hour_local", "month")]
    C = P["out"].shape[0]
    yflat, kflat = y.ravel(), keep.ravel()
    yr_flat = np.tile(yr, C)
    log("features built: %d (%.0fs)" % (len(F), time.time() - t0))

    def split(a, b):
        return np.flatnonzero(kflat & (yr_flat >= a) & (yr_flat <= b))
    itr, iva, ite = split(*TRAIN), split(*VAL), split(*TEST)
    rng = np.random.default_rng(42)
    def subsample(idx, neg_frac=0.10):        # keep all positives, 10% of negatives
        pos = idx[yflat[idx] == 1]; neg = idx[yflat[idx] == 0]
        return np.sort(np.concatenate([pos, rng.choice(neg, int(neg_frac * len(neg)), replace=False)]))
    itr_s = subsample(itr)
    log("rows kept train/val/test:", len(itr), len(iva), len(ite), "train subsample", len(itr_s))
    report = []
    report.append("DATA: EAGLE-I (figshare 10.6084/m9.figshare.24237376) + IEM NWS VTEC archive")
    report.append("Region: PA, NJ, NY, DE, MD, OH, WV | counties: %d | hours 2018-01-01..2024-12-31 UTC" % C)
    report.append("County-hours total: %d | missing (masked): %.2f%% | rows usable (hour t observed & label known): %d"
                  % (P["out"].size, 100 * np.isnan(P["out"]).mean(), kflat.sum()))
    report.append("Target: any hour in t+1..t+6 with customers out >= max(1% of county customers, 100)")
    for nm, idx in [("train 2018-21", itr), ("val 2022", iva), ("test 2023-24", ite)]:
        report.append("  %-14s rows %9d  positive rate %.4f" % (nm, len(idx), yflat[idx].mean()))

    # ---------------- tuning on 2022 only
    Xtr, ytr = rows(F, names, itr_s), yflat[itr_s]
    yva = yflat[iva]
    Xtr_lr = rows(F, lr_names, itr_s)
    def lr_model(Cr):
        return make_pipeline(StandardScaler(), LogisticRegression(C=Cr, max_iter=300))
    def prep_lr(X):                                   # log-transform heavy-tailed outage fractions (in place)
        for j, n in enumerate(lr_names):
            if n.startswith("frac_") or n.startswith("county_p99"):
                X[:, j] = np.sign(X[:, j]) * np.log10(1 + 1e4 * np.abs(X[:, j]))
        return np.nan_to_num(X, nan=0.0, copy=False)
    Xtr_lr = prep_lr(Xtr_lr)
    tune = []
    best_lr = None
    for Cr in [0.01, 0.1, 1.0]:
        m = lr_model(Cr).fit(Xtr_lr, ytr)
        ap = average_precision_score(yva, predict_rows(m, F, lr_names, iva, prep_lr))
        tune.append(("logreg C=%g" % Cr, ap)); log(tune[-1])
        if best_lr is None or ap > best_lr[1]:
            best_lr = (Cr, ap)
    del Xtr_lr; gc.collect()
    best_gb = None
    for lr_, leaves in [(0.05, 31), (0.1, 31), (0.1, 63)]:
        m = HistGradientBoostingClassifier(learning_rate=lr_, max_leaf_nodes=leaves, max_iter=500,
                                           early_stopping=True, validation_fraction=0.1,
                                           l2_regularization=1.0, random_state=0).fit(Xtr, ytr)
        ap = average_precision_score(yva, predict_rows(m, F, names, iva))
        tune.append(("gboost lr=%g leaves=%d iters=%d" % (lr_, leaves, m.n_iter_), ap)); log(tune[-1])
        if best_gb is None or ap > best_gb[1]:
            best_gb = ((lr_, leaves, m.n_iter_), ap, m)
    report.append("\nVALIDATION (2022) PR-AUC used for tuning:")
    report += ["  %-38s %.4f" % t for t in tune]

    # permutation importance on validation (not test) for the chosen GB model
    sub = rng.choice(len(iva), min(100000, len(iva)), replace=False)
    pi = permutation_importance(best_gb[2], rows(F, names, iva[sub]), yva[sub], scoring="average_precision",
                                n_repeats=2, random_state=0, n_jobs=2)
    imp = sorted(zip(names, pi.importances_mean), key=lambda t: -t[1])
    log("permutation importance done")

    # ---------------- refit chosen configs on train+val (2018-2022), score test ONCE
    del Xtr; gc.collect()
    itv_s = subsample(np.concatenate([itr, iva]))
    Xtv, ytv = rows(F, names, itv_s), yflat[itv_s]
    (glr, gleaves, giters), _, _ = best_gb
    gb = HistGradientBoostingClassifier(learning_rate=glr, max_leaf_nodes=gleaves, max_iter=giters,
                                        early_stopping=False, l2_regularization=1.0, random_state=0).fit(Xtv, ytv)
    lr = lr_model(best_lr[0]).fit(prep_lr(rows(F, lr_names, itv_s)), ytv)
    coefs = dict(zip(lr_names, lr[-1].coef_[0]))
    del Xtv; gc.collect()
    yte = yflat[ite]
    s_gb, s_lr = [], []
    for k in range(0, len(ite), 1_000_000):          # score in chunks to save memory
        ch = ite[k:k + 1_000_000]
        s_gb.append(predict(gb, rows(F, names, ch)))
        s_lr.append(predict(lr, prep_lr(rows(F, lr_names, ch))))
    s_gb, s_lr = np.concatenate(s_gb), np.concatenate(s_lr)
    sev_te = sev.ravel()[ite].astype(bool)
    sig_te = sig.ravel()[ite]
    frac_te = np.nan_to_num(F["frac_out_now"].ravel()[ite])
    res = [evaluate("(a) severe warning active", yte, sev_te.astype(float), binary=sev_te),
           evaluate("(b) persistence: significant now", yte, sig_te.astype(float), binary=sig_te),
           evaluate("(b') persistence: rank by % out now", yte, frac_te),
           evaluate("logistic regression", yte, s_lr),
           evaluate("gradient boosting", yte, s_gb)]
    # onset subset: county NOT significant at t (persistence can't help here)
    on = ~sig_te
    res_on = [evaluate("(a) severe warning active", yte[on], sev_te[on].astype(float), binary=sev_te[on]),
              evaluate("(b') rank by % out now", yte[on], frac_te[on]),
              evaluate("logistic regression", yte[on], s_lr[on]),
              evaluate("gradient boosting", yte[on], s_gb[on])]

    def table(rs, title):
        L = ["\n" + title, "%-38s %7s %7s %10s %9s | %8s %8s %8s" % ("model", "PR-AUC", "ROC-AUC", "recall@1%", "prec@1%",
                                                                      "flag%", "recall", "precision")]
        for r in rs:
            own = ("%7.2f%% %8.3f %8.3f" % (100 * r["flag_rate"], r["recall_own"], r["precision_own"])) if "flag_rate" in r else ""
            L.append("%-38s %7.4f %7.4f %10.3f %9.3f | %s" % (r["model"], r["pr_auc"], r["roc_auc"], r["recall_top1"], r["precision_top1"], own))
        return L
    report += table(res, "TEST 2023-2024, all usable county-hours (n=%d, positives %.3f%%). recall@1%% = share of "
                         "next-6h significant outages caught when flagging the top 1%% of county-hours" % (len(yte), 100 * yte.mean()))
    report += ["  (right-hand columns: the binary baseline at its own natural alert rate)",
               "  ceiling: with %.2f%% positives, flagging 1%% of rows can catch at most %.3f of them" % (100 * yte.mean(), min(1, 0.01 / yte.mean()))]
    report += table(res_on, "TEST 2023-2024, ONSET subset: county not significant at hour t (n=%d, positives %.3f%%)"
                    % (on.sum(), 100 * yte[on].mean()))
    report += ["  ceiling: flagging 1%% of these rows can catch at most %.3f of positives" % min(1, 0.01 / yte[on].mean())]
    report.append("\nTOP FEATURES (gradient boosting, permutation importance = drop in validation PR-AUC):")
    report += ["  %-28s %.4f" % t for t in imp[:15]]
    wc = sorted([(n, c) for n, c in coefs.items() if n.startswith(("warn_", "pending_"))], key=lambda t: -t[1])
    report.append("\nWARNING TYPES, logistic-regression coefficients (standardized; + raises risk):")
    report += ["  %-14s %+.3f" % t for t in wc[:12]]
    report.append("  ...lowest: " + ", ".join("%s %+.2f" % t for t in wc[-4:]))
    report.append("\nChosen configs: logreg C=%g ; gboost lr=%g leaves=%d iters=%d (picked on 2022 PR-AUC, refit on 2018-2022)"
                  % (best_lr[0], glr, gleaves, giters))
    report.append("Note: models trained on all positives + 10%% of negatives, so probabilities are not calibrated; "
                  "all metrics above are ranking metrics. Runtime %.0fs." % (time.time() - t0))
    txt = "\n".join(report)
    print(txt)
    (Path(__file__).parent / "results.txt").write_text(txt + "\n")
    json.dump({"test": res, "onset": res_on, "importance": imp[:20]},
              open(Path(__file__).parent / "results.json", "w"), default=float, indent=1)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("build", "all"):
        build()
    if stage in ("model", "all"):
        model()
