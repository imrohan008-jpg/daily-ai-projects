"""Download hourly temperature for Philadelphia (PECO's service area) from Open-Meteo, no API key:
- ERA5 reanalysis (what actually happened), for reference only
- archived forecasts issued 1 and 2 days earlier ("previous runs" API); these are the only
  weather inputs the 48-hour model sees, so it never uses information from the future.
Writes data/weather_philadelphia.csv with columns time_local, act_temp, fc2_temp, fc1_temp."""
import json, os, time, urllib.request
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LAT, LON, START, END = 39.95, -75.17, "2019-01-01", "2026-12-26"


def get(url):
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:
            print("retry", i, e); time.sleep(20 * (i + 1))
    raise RuntimeError(url)


a = get(f"https://archive-api.open-meteo.com/v1/archive?latitude={LAT}&longitude={LON}&start_date={START}"
        f"&end_date={END}&hourly=temperature_2m&timezone=America/New_York")
f = get(f"https://previous-runs-api.open-meteo.com/v1/forecast?latitude={LAT}&longitude={LON}&start_date={START}"
        f"&end_date={END}&hourly=temperature_2m_previous_day2,temperature_2m_previous_day1&timezone=America/New_York")
da = pd.DataFrame(a["hourly"]).set_index("time").rename(columns={"temperature_2m": "act_temp"})
df = pd.DataFrame(f["hourly"]).set_index("time")
df.columns = ["fc2_temp", "fc1_temp"]
d = da.join(df, how="outer"); d.index.name = "time_local"
d.to_csv(os.path.join(ROOT, "data", "weather_philadelphia.csv"))
print("saved", len(d), "rows")
