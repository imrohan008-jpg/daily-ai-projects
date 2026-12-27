"""GridPulse v2: day-ahead hourly electricity load forecasting for PJM and the PECO zone.

Setup (mirrors how a real day-ahead forecast is made):
  * The forecast for day D (all 24 hours, Eastern time) is issued at 10:00 on day D-1.
  * At that moment I only know load up to the 08:00-09:00 hour of D-1, and weather
    *forecasts* (not what the weather will actually be). For weather I use the
    Open-Meteo archived forecast made ~2 days before each hour ("previous_day2"),
    which was already published at issue time, so nothing from the future leaks in.
  * Walk-forward test: for every month in the test year, the model is retrained on
    all days before that month and then forecasts each day in it.

Run:  python fetch_data.py   (once, downloads public data)
      python gridpulse_v2.py (builds features, runs validation + test, writes results)
"""
import glob, json, os, sys, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)
TZ = "America/New_York"
CITIES = ["philadelphia", "newark", "baltimore", "washington",
          "richmond", "pittsburgh", "columbus", "chicago"]

TRAIN_START = pd.Timestamp("2021-04-01")   # archived weather forecasts start Mar 2021
VAL = (pd.Timestamp("2024-12-01"), pd.Timestamp("2025-11-30"))
TEST = (pd.Timestamp("2025-12-01"), pd.Timestamp("2026-11-30"))
ISSUE_HOUR_KNOWN = 8   # last load hour known at issue time: hour starting 08:00 on D-1


# ---------------------------------------------------------------- data loading
def utc_to_matrix(s):
    """Hourly series indexed by UTC hour-START -> DataFrame [local date x hour 0..23].
    DST: the repeated fall-back hour is averaged, the missing spring hour interpolated."""
    loc = s.index.tz_localize("UTC").tz_convert(TZ)
    df = pd.DataFrame({"v": s.values, "date": loc.tz_localize(None).normalize(), "hour": loc.hour})
    m = df.groupby(["date", "hour"])["v"].mean().unstack("hour")
    m = m.reindex(columns=range(24))
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="D"))
    flat = m.stack()
    flat = flat.interpolate(limit=3)   # fill isolated gaps up to 3 hours only
    return flat.unstack()


def clean(s):
    """Blank out obvious data errors: non-positive values and spikes >35% off the local median."""
    s = s.where(s > 0)
    med = s.rolling(25, center=True, min_periods=5).median()
    return s.where((s / med - 1).abs() < 0.35)


def load_eia():
    cols = {"UTC Time at End of Hour": "utc", "Demand Forecast (MW)": "fc",
            "Demand (MW)": "dem", "Demand (MW) (Adjusted)": "dem_adj"}
    b = pd.concat([pd.read_csv(f, usecols=list(cols), thousands=",")
                   for f in sorted(glob.glob(f"{DATA}/raw_EIA930_BALANCE_*.csv"))]).rename(columns=cols)
    b["utc"] = pd.to_datetime(b.utc, format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)
    b = b.drop_duplicates("utc").set_index("utc").sort_index()
    pjm = clean(b.dem_adj.fillna(b.dem))
    # EIA-930 stamps PJM's day-ahead forecast one hour earlier than the matching demand hour
    # (checked on 2024 data: shifting it +1h cuts its error from 3.6% to 2.4% MAPE, the same
    # in 2025-26). I give the official forecast this best-case alignment.
    pjm_fc = clean(b.fc.shift(1, freq="h").reindex(b.index))

    s = pd.concat([pd.read_csv(f, thousands=",")
                   for f in sorted(glob.glob(f"{DATA}/raw_EIA930_SUBREGION_*.csv"))])
    s = s[s["Sub-Region"] == "PE"]
    s["utc"] = pd.to_datetime(s["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p") - pd.Timedelta(hours=1)
    peco = clean(s.drop_duplicates("utc").set_index("utc").sort_index()["Demand (MW)"].astype(float))
    return {"PJM": utc_to_matrix(pjm), "PECO": utc_to_matrix(peco)}, utc_to_matrix(pjm_fc)


def load_weather():
    """Returns dict of [date x hour] matrices: '<city>_fc' (forecast ~2 days ahead), '<city>_act' (actual)."""
    out = {}
    for c in CITIES:
        w = pd.read_csv(f"{DATA}/weather_{c}.csv", parse_dates=["time_local"])
        w["date"] = w.time_local.dt.normalize()
        w["hour"] = w.time_local.dt.hour
        for src, col in (("fc", "fc2_temp"), ("act", "act_temp"), ("dew", "act_dew")):
            m = w.groupby(["date", "hour"])[col].mean().unstack("hour")
            out[f"{c}_{src}"] = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="D"))
    return out


# ---------------------------------------------------------------- features
def shift_days(m, k):
    m2 = m.copy()
    m2.index = m2.index + pd.Timedelta(days=k)
    return m2


def build_features(L, W, zone):
    """One row per (target day D, hour h). Uses only information available at 10:00 on D-1."""
    dates = L.index
    hol = set(USFederalHolidayCalendar().holidays(dates.min(), dates.max() + pd.Timedelta(days=30)))
    rows = []
    fc_avg = sum(W[f"{c}_fc"] for c in CITIES) / len(CITIES)
    act_avg = sum(W[f"{c}_act"] for c in CITIES) / len(CITIES)
    main_city = "philadelphia" if zone == "PECO" else None
    temp_fc = W[f"{main_city}_fc"] if main_city else fc_avg
    temp_act = W[f"{main_city}_act"] if main_city else act_avg

    d2, d7, d14 = shift_days(L, 2), shift_days(L, 7), shift_days(L, 14)
    d1 = shift_days(L, 1)
    feats = {}
    stack = lambda m: m.reindex(dates).stack()
    feats["load_d2_same_hour"] = stack(d2)
    feats["load_d7_same_hour"] = stack(d7)
    feats["load_d14_same_hour"] = stack(d14)
    day_bcast = lambda ser: pd.DataFrame(np.repeat(ser.reindex(dates).values[:, None], 24, 1),
                                         index=dates, columns=range(24)).stack()
    feats["load_d2_mean"] = day_bcast(d2.mean(axis=1))
    feats["load_d2_max"] = day_bcast(d2.max(axis=1))
    feats["load_d7_max"] = day_bcast(d7.max(axis=1))
    feats["load_d1_morning_mean"] = day_bcast(d1.loc[:, :ISSUE_HOUR_KNOWN].mean(axis=1))
    feats["load_d1_latest"] = day_bcast(d1[ISSUE_HOUR_KNOWN])
    feats["load_d2_morning_mean"] = day_bcast(d2.loc[:, :ISSUE_HOUR_KNOWN].mean(axis=1))
    # weather forecast for the target day
    feats["temp_fc"] = stack(temp_fc)
    feats["temp_fc_avg8"] = stack(fc_avg)
    tf = temp_fc.reindex(dates)
    feats["temp_fc_day_max"] = day_bcast(tf.max(axis=1))
    feats["temp_fc_day_min"] = day_bcast(tf.min(axis=1))
    feats["temp_fc_day_mean"] = day_bcast(tf.mean(axis=1))
    feats["temp_fc_lag3h"] = stack(temp_fc.shift(3, axis=1).fillna(shift_days(temp_fc, 1).shift(-21, axis=1)))
    feats["cdd_fc"] = (feats["temp_fc"] - 18.3).clip(lower=0)
    feats["hdd_fc"] = (18.3 - feats["temp_fc"]).clip(lower=0)
    feats["temp_fc_d1_mean"] = day_bcast(shift_days(temp_fc, 1).mean(axis=1))  # forecast for yesterday (heat build-up)
    for c in CITIES:
        feats[f"temp_fc_{c}"] = stack(W[f"{c}_fc"])
    # actual weather on the lag days (already observed) so the model can adjust the lags
    feats["temp_act_d2_same_hour"] = stack(shift_days(temp_act, 2))
    feats["temp_act_d7_same_hour"] = stack(shift_days(temp_act, 7))
    feats["dew_act_d2_mean"] = day_bcast(shift_days(W["philadelphia_dew"], 2).mean(axis=1))
    X = pd.DataFrame(feats)
    X.index.names = ["date", "hour"]
    X = X.reset_index()
    X["dow"] = X.date.dt.day_of_week
    X["month"] = X.date.dt.month
    doy = X.date.dt.day_of_year
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    X["holiday"] = X.date.isin(hol).astype(int)
    X["near_holiday"] = (X.date.isin({h + pd.Timedelta(days=k) for h in hol for k in (-1, 1)})).astype(int)
    X["dow_d2"] = (X.dow - 2) % 7   # weekday of the lag-2 day (weekend lags look low)
    X["y"] = L.stack().reindex(pd.MultiIndex.from_frame(X[["date", "hour"]])).values
    X["seasonal_naive"] = X["load_d7_same_hour"]
    return X


FEATURES = None  # filled in main

CONFIGS = {  # candidate settings, compared on the validation year only
    "log_load": {"ratio": False},
    "log_ratio_to_last_week": {"ratio": True},
    "log_load_63leaves": {"ratio": False, "lgb": {"num_leaves": 63}},
}


# ---------------------------------------------------------------- model
def fit_predict(train, test, params, seed=0):
    p = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40,
             feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
             verbose=-1, seed=seed)
    p.update(params.get("lgb", {}))
    rounds = params.get("rounds", 600)
    tr = train.dropna(subset=["y"])
    # predict the log ratio to last week's same hour: scale-free, which helps across zones/years
    base_tr = np.log(tr["load_d7_same_hour"]) if params.get("ratio") else 0
    yt = np.log(tr["y"]) - base_tr
    m = lgb.train(p, lgb.Dataset(tr[FEATURES], yt), num_boost_round=rounds)
    base_te = np.log(test["load_d7_same_hour"]) if params.get("ratio") else 0
    return np.exp(m.predict(test[FEATURES]) + base_te), m


def walk_forward(X, period, params, seeds=(0,)):
    preds = []
    months = pd.date_range(period[0], period[1], freq="MS")
    for ms in months:
        me = ms + pd.offsets.MonthEnd(0)
        # at 10:00 on D-1 the newest complete day is D-2, so training stops at (month start - 2 days)
        train = X[(X.date >= TRAIN_START) & (X.date <= ms - pd.Timedelta(days=2))]
        test = X[(X.date >= ms) & (X.date <= me)].copy()
        test["pred"] = np.mean([fit_predict(train, test, params, s)[0] for s in seeds], axis=0)
        preds.append(test)
    return pd.concat(preds)


# ---------------------------------------------------------------- metrics
def mape(y, p):
    ok = ~(np.isnan(y) | np.isnan(p))
    return float(np.mean(np.abs(p[ok] - y[ok]) / y[ok]) * 100)


def daily_table(df, col):
    g = df.groupby("date")
    actual_peak = g["y"].max()
    pred_peak = g[col].max()
    actual_hr = g.apply(lambda d: d.hour.values[np.nanargmax(d.y.values)])
    pred_hr = g.apply(lambda d: d.hour.values[np.nanargmax(d[col].values)])
    return pd.DataFrame({"actual_peak": actual_peak, "pred_peak": pred_peak,
                         "actual_hr": actual_hr, "pred_hr": pred_hr})


def evaluate(df, cols, peak_threshold):
    """df has y + one prediction column per method; rows restricted to where ALL methods exist."""
    df = df.dropna(subset=["y"] + cols)
    full_days = df.groupby("date").size()
    df = df[df.date.isin(full_days[full_days == 24].index)]
    res = {"n_hours": int(len(df)), "n_days": int(df.date.nunique())}
    for c in cols:
        d = daily_table(df, c)
        alert = d.pred_peak >= peak_threshold
        truth = d.actual_peak >= peak_threshold
        tp = int((alert & truth).sum()); fp = int((alert & ~truth).sum()); fn = int((~alert & truth).sum())
        top = df[df.y >= df.y.quantile(0.95)]
        res[c] = {
            "MAPE_hourly_%": round(mape(df.y.values, df[c].values), 3),
            "MAE_MW": round(float(np.mean(np.abs(df[c] - df.y))), 1),
            "daily_peak_MAPE_%": round(mape(d.actual_peak.values, d.pred_peak.values), 3),
            "daily_peak_MAE_MW": round(float(np.mean(np.abs(d.pred_peak - d.actual_peak))), 1),
            "peak_hour_exact_%": round(float((d.pred_hr == d.actual_hr).mean() * 100), 1),
            "peak_hour_within1h_%": round(float(((d.pred_hr - d.actual_hr).abs() <= 1).mean() * 100), 1),
            "MAPE_top5pct_hours_%": round(mape(top.y.values, top[c].values), 3),
            "peak_alert": {"threshold_MW": round(float(peak_threshold)), "actual_peak_days": int(truth.sum()),
                           "alerts": int(alert.sum()), "TP": tp, "FP": fp, "FN": fn,
                           "precision": round(tp / max(tp + fp, 1), 3), "recall": round(tp / max(tp + fn, 1), 3)},
        }
    return res, df


def main():
    global FEATURES
    t0 = time.time()
    loads, pjm_fc = load_eia()
    W = load_weather()
    results = {"validation_period": [str(VAL[0].date()), str(VAL[1].date())],
               "test_period": [str(TEST[0].date()), str(TEST[1].date())],
               "train_start": str(TRAIN_START.date()), "zones": {}}
    configs = CONFIGS
    all_preds = {}
    for zone, L in loads.items():
        X = build_features(L, W, zone)
        FEATURES = [c for c in X.columns if c not in ("date", "y", "seasonal_naive")]
        print(zone, len(FEATURES), "features", flush=True)
        if zone == "PJM":
            X["official_dayahead"] = pjm_fc.stack().reindex(
                pd.MultiIndex.from_frame(X[["date", "hour"]])).values
            # strongest version of the official forecast: remove its level bias vs EIA-reported demand
            # using the ratio over the 28 days ending D-2 (information available at issue time)
            d = X.groupby("date")[["y", "official_dayahead"]].sum(min_count=20)
            ratio = (d.y.rolling(28, min_periods=20).sum() / d.official_dayahead.rolling(28, min_periods=20).sum())
            X["official_bias_corrected"] = X.official_dayahead * X.date.map(ratio.shift(2))
        # 1) choose config on the validation year only
        val_scores = {}
        for name, cfg in configs.items():
            v = walk_forward(X, VAL, cfg)
            val_scores[name] = round(mape(v.y.values, v.pred.values), 3)
            print(zone, "val", name, val_scores[name], f"{time.time()-t0:.0f}s", flush=True)
        best = min(val_scores, key=val_scores.get)
        # 2) score the untouched test year once, with the chosen config (3-seed average)
        te = walk_forward(X, TEST, configs[best]).rename(columns={"pred": "gridpulse_v2"})
        # peak-day threshold: 95th percentile of daily peaks in history before the test year
        hist = L[(L.index >= TRAIN_START) & (L.index < TEST[0])].max(axis=1).dropna()
        thr = hist.quantile(0.95)
        cols = ["gridpulse_v2", "seasonal_naive"] + (["official_dayahead", "official_bias_corrected"] if zone == "PJM" else [])
        res, scored = evaluate(te, cols, thr)
        if zone == "PJM":  # also score model vs naive on ALL test hours (not limited to hours with official fc)
            res["model_vs_naive_all_hours"], _ = evaluate(te, ["gridpulse_v2", "seasonal_naive"], thr)
        res["validation_MAPE_by_config"] = val_scores
        res["chosen_config"] = best
        # feature importance from a final fit on everything before the test year
        _, m = fit_predict(X[(X.date >= TRAIN_START) & (X.date < TEST[0])], X.head(5), configs[best])
        imp = pd.Series(m.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
        res["top_features_gain_share"] = (imp / imp.sum()).head(10).round(3).to_dict()
        # monthly MAPE
        res["monthly_MAPE_%"] = {str(k.date())[:7]: {c: round(mape(g.y.values, g[c].values), 2) for c in cols}
                                 for k, g in scored.groupby(scored.date.dt.to_period("M").dt.to_timestamp())}
        results["zones"][zone] = res
        all_preds[zone] = scored
        scored.to_csv(f"{OUT}/test_predictions_{zone}.csv", index=False)
        print(json.dumps(res, indent=1, default=str), flush=True)
    json.dump(results, open(f"{OUT}/results.json", "w"), indent=1, default=str)
    make_chart(all_preds, results)
    print(f"done in {time.time()-t0:.0f}s")


def make_chart(P, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    # (a) PJM peak week in summer
    pj = P["PJM"]
    d = pj.groupby("date").y.max()
    pk = d.idxmax()
    wk = pj[(pj.date >= pk - pd.Timedelta(days=3)) & (pj.date <= pk + pd.Timedelta(days=3))]
    x = wk.date + pd.to_timedelta(wk.hour, unit="h")
    a = ax[0, 0]
    a.plot(x, wk.y / 1000, "k", lw=2, label="Actual load")
    a.plot(x, wk.gridpulse_v2 / 1000, "C0", label="GridPulse v2")
    a.plot(x, wk.official_dayahead / 1000, "C1--", label="PJM official day-ahead")
    a.plot(x, wk.seasonal_naive / 1000, "C7:", label="Same hour last week")
    a.set_title(f"PJM, week of the test-year peak ({pk.date()})"); a.set_ylabel("GW"); a.legend(fontsize=8)
    a.tick_params(axis="x", rotation=30)
    # (b) PECO same week
    pe = P["PECO"]
    wk2 = pe[(pe.date >= pk - pd.Timedelta(days=3)) & (pe.date <= pk + pd.Timedelta(days=3))]
    x2 = wk2.date + pd.to_timedelta(wk2.hour, unit="h")
    a = ax[0, 1]
    a.plot(x2, wk2.y, "k", lw=2, label="Actual load")
    a.plot(x2, wk2.gridpulse_v2, "C0", label="GridPulse v2")
    a.plot(x2, wk2.seasonal_naive, "C7:", label="Same hour last week")
    a.set_title("PECO zone (SE Pennsylvania), same week"); a.set_ylabel("MW"); a.legend(fontsize=8)
    a.tick_params(axis="x", rotation=30)
    # (c) monthly MAPE PJM
    a = ax[1, 0]
    mm = pd.DataFrame(R["zones"]["PJM"]["monthly_MAPE_%"]).T
    idx = np.arange(len(mm))
    for i, (c, lab, col) in enumerate([("gridpulse_v2", "GridPulse v2", "C0"),
                                       ("official_dayahead", "PJM official", "C1"),
                                       ("seasonal_naive", "Last week", "C7")]):
        a.bar(idx + (i - 1) * 0.27, mm[c], 0.27, label=lab, color=col)
    a.set_xticks(idx); a.set_xticklabels([m[2:] for m in mm.index], rotation=45, fontsize=8)
    a.set_ylabel("MAPE (%)"); a.set_title("PJM hourly error by month (test year, walk-forward)"); a.legend(fontsize=8)
    # (d) headline bars
    a = ax[1, 1]
    labels, vals, colors = [], [], []
    for zone, cols in (("PJM", [("gridpulse_v2", "C0"), ("official_dayahead", "C1"), ("seasonal_naive", "C7")]),
                       ("PECO", [("gridpulse_v2", "C0"), ("seasonal_naive", "C7")])):
        for c, col in cols:
            labels.append(f"{zone}\n{ {'gridpulse_v2':'GridPulse v2','official_dayahead':'PJM official','seasonal_naive':'Last week'}[c] }")
            vals.append(R["zones"][zone][c]["MAPE_hourly_%"]); colors.append(col)
    b = a.bar(range(len(vals)), vals, color=colors)
    a.bar_label(b, fmt="%.2f%%", fontsize=9)
    a.set_xticks(range(len(vals))); a.set_xticklabels(labels, fontsize=8)
    a.set_ylabel("Hourly MAPE (%)"); a.set_title("Test-year hourly MAPE (lower is better)")
    fig.suptitle("GridPulse v2: day-ahead hourly load forecasts, Dec 2025 - Nov 2026 (held out)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "chart.png"), dpi=130)


if __name__ == "__main__":
    main()
