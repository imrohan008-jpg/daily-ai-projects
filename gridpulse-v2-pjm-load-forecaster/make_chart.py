"""Final summary chart (chart.png) from the saved test-year predictions and results files."""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
NAMES = {"seasonal_naive": "Same hour\nlast week", "gridpulse_v2": "GridPulse v2\n(standalone)",
         "official_dayahead": "PJM official\n(as reported)", "official_hourly_corrected": "PJM official\n(bias-fixed)",
         "hybrid": "GridPulse v2 +\nPJM forecast"}
COLORS = {"seasonal_naive": "0.6", "gridpulse_v2": "C0", "official_dayahead": "C1",
          "official_hourly_corrected": "#c45a00", "hybrid": "C2"}


def main():
    bench = json.load(open(f"{OUT}/results_benchmarks.json"))["hybrid"]
    hyb = json.load(open(f"{OUT}/results_hybrid.json"))
    pj = pd.read_csv(f"{OUT}/test_predictions_hybrid_PJM.csv", parse_dates=["date"])
    pe = pd.read_csv(f"{OUT}/test_predictions_hybrid_PECO.csv", parse_dates=["date"])
    fig, ax = plt.subplots(2, 2, figsize=(15, 9.5))

    pk = pj.groupby("date").y.max().idxmax()
    for a, d, unit, cols, title in (
            (ax[0, 0], pj, 1000, ["gridpulse_v2", "hybrid", "official_dayahead", "seasonal_naive"], "PJM (13 states + DC)"),
            (ax[0, 1], pe, 1, ["gridpulse_v2", "hybrid", "seasonal_naive"], "PECO zone (Philadelphia + suburbs)")):
        wk = d[(d.date >= pk - pd.Timedelta(days=3)) & (d.date <= pk + pd.Timedelta(days=3))].sort_values(["date", "hour"])
        x = wk.date + pd.to_timedelta(wk.hour, unit="h")
        a.plot(x, wk.y / unit, "k", lw=2.2, label="Actual load")
        for c in cols:
            a.plot(x, wk[c] / unit, color=COLORS[c], lw=1.3, ls=":" if c == "seasonal_naive" else "-",
                   label=NAMES[c].replace("\n", " "))
        a.set_title(f"{title}: week of the test-year peak ({pk:%b %d, %Y})")
        a.set_ylabel("GW" if unit == 1000 else "MW")
        a.legend(fontsize=8, loc="lower left")
        a.tick_params(axis="x", rotation=25)

    a = ax[1, 0]
    mm = pd.DataFrame(bench["monthly_MAPE_%"]).T
    cols = ["gridpulse_v2", "official_hourly_corrected", "hybrid"]
    idx = np.arange(len(mm))
    for i, c in enumerate(cols):
        a.bar(idx + (i - 1) * 0.27, mm[c], 0.27, color=COLORS[c], label=NAMES[c].replace("\n", " "))
    a.set_xticks(idx)
    a.set_xticklabels([pd.Timestamp(m).strftime("%b %y") for m in mm.index], rotation=45, fontsize=8)
    a.set_ylabel("Hourly MAPE (%)")
    a.set_title("PJM error by month, walk-forward test year (lower is better)")
    a.set_ylim(0, mm[cols].values.max() * 1.25)
    a.legend(fontsize=8, ncol=3, loc="upper center")

    a = ax[1, 1]
    bars = [("PJM", c, bench[c]["MAPE_hourly_%"]) for c in
            ("seasonal_naive", "gridpulse_v2", "official_dayahead", "official_hourly_corrected", "hybrid")]
    bars += [("PECO", c, hyb["PECO"][c]["MAPE_hourly_%"]) for c in ("seasonal_naive", "gridpulse_v2", "hybrid")]
    pos = list(range(5)) + [6, 7, 8]
    b = a.bar(pos, [v for _, _, v in bars], color=[COLORS[c] for _, c, _ in bars])
    a.bar_label(b, fmt="%.2f%%", fontsize=8)
    a.set_xticks(pos)
    a.set_xticklabels([NAMES[c] for _, c, _ in bars], fontsize=7, rotation=35, ha="right")
    top = max(v for _, _, v in bars)
    a.text(2, top * 1.12, "PJM", ha="center", fontsize=11, weight="bold")
    a.text(7, top * 1.12, "PECO zone", ha="center", fontsize=11, weight="bold")
    a.set_ylim(0, top * 1.22)
    a.set_ylabel("Hourly MAPE (%)")
    a.set_title("Held-out test year, Dec 2025 - Nov 2026 (PECO has no public official forecast)")
    fig.suptitle("GridPulse v2: day-ahead hourly electricity load forecasts on real PJM data", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "chart.png"), dpi=130)
    print("wrote chart.png")


if __name__ == "__main__":
    main()
