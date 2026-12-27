"""Make the PJM official forecast benchmark as strong as possible, then re-score everything.

Finding: compared with EIA-reported PJM demand, PJM's day-ahead forecast runs low by a
different amount at each hour of the day (about -3.6% at 3 AM but about -0.1% at 8 PM, test year).
A gap shaped like that is most likely a definition difference: EIA computes demand as
generation minus net imports, which includes things like overnight pumped-storage charging,
while PJM forecasts its metered load. It is not forecasting skill, so I remove it from the
official forecast before comparing:

  official_hourly_corrected(D, h) = official(D, h) * [sum of actual load at hour h over days D-29..D-2]
                                                   / [sum of official forecast at hour h over the same days]

Only data available at issue time (10:00 on D-1) is used. Writes output/results_benchmarks.json.
"""
import json
import numpy as np
import pandas as pd
import gridpulse_v2 as g


def hourly_corrected(L, F, window=28):
    num = L.where(F.notna()).rolling(window, min_periods=20).sum()
    den = F.where(L.notna()).rolling(window, min_periods=20).sum()
    ratio = (num / den).shift(2)   # row D uses days up to D-2
    return F * ratio


def main():
    loads, pjm_fc = g.load_eia()
    L = loads["PJM"]
    F = pjm_fc.reindex(L.index)
    corr = hourly_corrected(L, F).stack()
    out = {}
    for name, f in (("predictions", f"{g.OUT}/test_predictions_PJM.csv"),
                    ("hybrid", f"{g.OUT}/test_predictions_hybrid_PJM.csv")):
        try:
            d = pd.read_csv(f, parse_dates=["date"])
        except FileNotFoundError:
            continue
        d["official_hourly_corrected"] = corr.reindex(pd.MultiIndex.from_frame(d[["date", "hour"]])).values
        cols = [c for c in ("hybrid", "gridpulse_v2", "official_dayahead", "official_hourly_corrected",
                            "seasonal_naive") if c in d]
        hist = L[(L.index >= g.TRAIN_START) & (L.index < g.TEST[0])].max(axis=1).dropna()
        res, scored = g.evaluate(d, cols, hist.quantile(0.95))
        res["monthly_MAPE_%"] = {str(k)[:7]: {c: round(g.mape(x.y.values, x[c].values), 2) for c in cols}
                                 for k, x in scored.groupby(scored.date.dt.to_period("M"))}
        res["mean_signed_error_by_hour_%"] = {c: scored.assign(e=(scored[c] - scored.y) / scored.y * 100)
                                              .groupby("hour").e.mean().round(2).tolist() for c in cols}
        # day-block bootstrap: 95% interval for the MAPE gap between each model and the strongest benchmark
        rng = np.random.default_rng(0)
        days = scored.date.unique()
        ape = {c: scored.assign(a=(scored[c] - scored.y).abs() / scored.y).groupby("date").a.mean().reindex(days).values
               for c in cols}
        res["bootstrap_MAPE_gap_vs_official_hourly_corrected"] = {}
        for c in cols:
            if c == "official_hourly_corrected":
                continue
            diffs = ape[c] - ape["official_hourly_corrected"]
            boots = [diffs[rng.integers(0, len(days), len(days))].mean() * 100 for _ in range(2000)]
            res["bootstrap_MAPE_gap_vs_official_hourly_corrected"][c] = {
                "gap_pct_points": round(float(diffs.mean() * 100), 3),
                "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]}
        out[name] = res
        print(name, {c: res[c]["MAPE_hourly_%"] for c in cols}, flush=True)
        print(" bootstrap gap vs official_hourly_corrected:", res["bootstrap_MAPE_gap_vs_official_hourly_corrected"])
    json.dump(out, open(f"{g.OUT}/results_benchmarks.json", "w"), indent=1)


if __name__ == "__main__":
    main()
