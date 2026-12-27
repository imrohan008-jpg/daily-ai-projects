"""Experiment B: give the model PJM's own published day-ahead forecast as one more input.

Question: can a learned correction layer on top of PJM's official forecast reduce its error,
and does PJM's system-wide forecast help forecast the PECO zone?

Caveat: EIA-930 does not say the exact minute each day-ahead forecast value was
published, so this assumes PJM's forecast for day D is available at 10:00 on D-1
(PJM's day-ahead market process needs it by then). Results are reported separately
from the main, fully-clean experiment for that reason.

Same walk-forward design, same test year, same model settings as the main run
(the config chosen on the validation year in output/results.json); nothing is tuned on the test year.
"""
import json
import numpy as np
import pandas as pd
import gridpulse_v2 as g


def main():
    loads, pjm_fc = g.load_eia()
    W = g.load_weather()
    main_res = json.load(open(f"{g.OUT}/results.json"))
    out = {}
    fc_long = pjm_fc.stack()
    for zone, L in loads.items():
        X = g.build_features(L, W, zone)
        X["pjm_official_fc"] = fc_long.reindex(pd.MultiIndex.from_frame(X[["date", "hour"]])).values
        d = X.groupby("date")["pjm_official_fc"]
        X["pjm_official_fc_day_max"] = d.transform("max")
        X["pjm_official_fc_day_mean"] = d.transform("mean")
        g.FEATURES = [c for c in X.columns if c not in ("date", "y", "seasonal_naive")]
        cfg = g.CONFIGS[main_res["zones"][zone]["chosen_config"]]
        te = g.walk_forward(X, g.TEST, cfg).rename(columns={"pred": "hybrid"})
        main_pred = pd.read_csv(f"{g.OUT}/test_predictions_{zone}.csv", parse_dates=["date"])
        keep = ["date", "hour", "gridpulse_v2", "seasonal_naive"] + (
            ["official_dayahead", "official_bias_corrected"] if zone == "PJM" else [])
        te = te[["date", "hour", "y", "hybrid"]].merge(main_pred[keep], on=["date", "hour"], how="inner")
        hist = L[(L.index >= g.TRAIN_START) & (L.index < g.TEST[0])].max(axis=1).dropna()
        cols = ["hybrid"] + keep[2:]
        res, scored = g.evaluate(te, cols, hist.quantile(0.95))
        out[zone] = res
        scored.to_csv(f"{g.OUT}/test_predictions_hybrid_{zone}.csv", index=False)
        print(zone, json.dumps(res, indent=1), flush=True)
    json.dump(out, open(f"{g.OUT}/results_hybrid.json", "w"), indent=1)


if __name__ == "__main__":
    main()
