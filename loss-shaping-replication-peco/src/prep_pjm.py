"""Build a clean hourly PECO-zone load series from EIA-930 bulk files.

Source: U.S. EIA Hourly Electric Grid Monitor (Form EIA-930), six-month
"SUBREGION" bulk CSVs, https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/
Balancing authority PJM, sub-region "PE" = PECO Energy (Philadelphia area).
No API key needed. If the raw files are missing, they are downloaded.
"""
import glob, os, subprocess
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW = os.environ.get("EIA_RAW_DIR", os.path.join(ROOT, "data", "eia930"))
OUT = os.path.join(ROOT, "data", "peco_hourly.csv")
URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_SUBREGION_{}_{}.csv"


def download():
    os.makedirs(RAW, exist_ok=True)
    for y in range(2019, 2027):
        for half in ("Jan_Jun", "Jul_Dec"):
            out = os.path.join(RAW, f"raw_EIA930_SUBREGION_{y}_{half}.csv")
            if not os.path.exists(out):
                subprocess.run(["curl", "-sSfL", "-o", out, URL.format(y, half)], check=True)


def main():
    files = sorted(glob.glob(os.path.join(RAW, "raw_EIA930_SUBREGION_*.csv")))
    if not files:
        download(); files = sorted(glob.glob(os.path.join(RAW, "raw_EIA930_SUBREGION_*.csv")))
    parts = []
    for f in files:
        d = pd.read_csv(f, usecols=["Balancing Authority", "Sub-Region", "Demand (MW)", "UTC Time at End of Hour"],
                        thousands=",")
        d = d[(d["Balancing Authority"] == "PJM") & (d["Sub-Region"] == "PE")]
        parts.append(d)
    d = pd.concat(parts)
    d["utc"] = pd.to_datetime(d["UTC Time at End of Hour"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    s = d.set_index("utc")["Demand (MW)"].astype(float).sort_index()
    s = s[~s.index.duplicated()]
    full = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    s = s.reindex(full)
    # drop trailing hours that EIA has not filled yet
    s = s.loc[: s.last_valid_index()]
    raw_missing = int(s.isna().sum())
    # flag only clearly broken readings (zero, or wildly off a 1-week rolling median).
    # The band is wide on purpose: real heat-wave peaks reach ~1.75x the weekly
    # median and are exactly the hours this project cares about, so they must stay.
    med = s.rolling(169, center=True, min_periods=24).median()
    bad = (s <= 0) | (s > 2.5 * med) | (s < 0.4 * med)
    n_bad = int(bad.sum())
    s[bad] = np.nan
    s = s.interpolate(limit=6)  # fill short gaps only
    df = pd.DataFrame({"load_mw": s})
    df["local_end"] = df.index.tz_convert("America/New_York")
    # hour-beginning local time (EIA stamps the END of the hour)
    df["local_start"] = df["local_end"] - pd.Timedelta(hours=1)
    df.index.name = "utc_end"
    df.to_csv(OUT)
    print(f"PECO rows {len(df)}  {df.index.min()} -> {df.index.max()}")
    print(f"missing in raw {raw_missing}, flagged bad {n_bad}, still missing {int(df.load_mw.isna().sum())}")
    print(df.load_mw.describe())


if __name__ == "__main__":
    main()
