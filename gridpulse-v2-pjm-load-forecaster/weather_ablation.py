"""Experiment C: how much of my error comes from the weather forecast?

Re-runs the exact test-year walk-forward with only the target-day temperature input swapped:
  fc48h  : forecast made 48 h before each hour (the main, leak-free setup)
  fc24h  : forecast made 24 h before each hour (fresher, closer to what PJM's forecasters use;
           for the late-evening hours this would NOT yet exist at a 10:00 issue time,
           so it is a diagnostic, not a valid forecast)
  actual : the temperature that actually happened (ERA5) - an upper bound no real
           forecaster can reach; it shows how much perfect weather would be worth.
"""
import json
import pandas as pd
import gridpulse_v2 as g


def load_variant(W, kind):
    W2 = dict(W)
    for c in g.CITIES:
        if kind == "actual":
            W2[f"{c}_fc"] = W[f"{c}_act"]
        elif kind == "fc24h":
            w = pd.read_csv(f"{g.DATA}/weather_{c}.csv", parse_dates=["time_local"])
            w["date"], w["hour"] = w.time_local.dt.normalize(), w.time_local.dt.hour
            m = w.groupby(["date", "hour"])["fc1_temp"].mean().unstack("hour")
            W2[f"{c}_fc"] = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="D"))
    return W2


def main():
    loads, _ = g.load_eia()
    W = g.load_weather()
    main_res = json.load(open(f"{g.OUT}/results.json"))
    out = {}
    for zone, L in loads.items():
        cfg = g.CONFIGS[main_res["zones"][zone]["chosen_config"]]
        out[zone] = {"fc48h (main)": main_res["zones"][zone]["gridpulse_v2"]["MAPE_hourly_%"]}
        for kind in ("fc24h", "actual"):
            X = g.build_features(L, load_variant(W, kind), zone)
            g.FEATURES = [c for c in X.columns if c not in ("date", "y", "seasonal_naive")]
            te = g.walk_forward(X, g.TEST, cfg)
            main_pred = pd.read_csv(f"{g.OUT}/test_predictions_{zone}.csv", parse_dates=["date"])
            te = te[["date", "hour", "y", "pred"]].merge(main_pred[["date", "hour"]], on=["date", "hour"])  # same hours as the main table
            hist = L[(L.index >= g.TRAIN_START) & (L.index < g.TEST[0])].max(axis=1).dropna()
            res, _ = g.evaluate(te, ["pred"], hist.quantile(0.95))
            out[zone][kind] = res["pred"]["MAPE_hourly_%"]
            out[zone][kind + "_detail"] = res["pred"]
            print(zone, kind, out[zone][kind], flush=True)
    json.dump(out, open(f"{g.OUT}/results_weather_ablation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
