"""Download the raw data for GridPulse v2 (all public, no API keys).

1. EIA-930 hourly electric grid monitor, six-month bulk CSVs (2019-2026):
   - BALANCE files: PJM hourly demand + PJM's own day-ahead demand forecast
   - SUBREGION files: hourly demand for each PJM transmission zone, incl. PECO ("PE")
   Only PJM rows are kept to save disk space.
2. Open-Meteo weather for 8 cities across the PJM footprint:
   - ERA5 reanalysis (what the weather actually was)
   - archived numerical forecasts issued ~2 days earlier ("previous_day2"),
     which is what a forecaster really has when the day-ahead forecast is due.
"""
import json, os, subprocess, time, urllib.request
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(DATA, exist_ok=True)
YEARS = range(2019, 2027)
EIA_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/{}.csv"

CITIES = {  # name: (lat, lon)
    "philadelphia": (39.95, -75.17), "newark": (40.74, -74.17),
    "baltimore": (39.29, -76.61), "washington": (38.90, -77.04),
    "richmond": (37.54, -77.44), "pittsburgh": (40.44, -80.00),
    "columbus": (39.96, -83.00), "chicago": (41.88, -87.63),
}
START, END = "2019-01-01", "2026-12-26"


def fetch_eia():
    for y in YEARS:
        for half in ("Jan_Jun", "Jul_Dec"):
            for kind in ("BALANCE", "SUBREGION"):
                name = f"EIA930_{kind}_{y}_{half}"
                out = os.path.join(DATA, f"raw_{name}.csv")
                if os.path.exists(out):
                    continue
                tmp = f"/tmp/{name}.csv"
                subprocess.run(["curl", "-sSf", "-o", tmp, EIA_URL.format(name)], check=True)
                with open(tmp) as f, open(out, "w") as g:
                    g.write(f.readline())
                    for line in f:
                        if line.startswith("PJM,"):
                            g.write(line)
                os.remove(tmp)
                print("saved", out)


def get_json(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as e:  # rate limits happen; back off and retry
            print("retry", attempt, e)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError(url)


def fetch_city(city):
    """One city's actual + forecast weather, cached to data/weather_<city>.csv."""
    out = os.path.join(DATA, f"weather_{city}.csv")
    if os.path.exists(out):
        return out
    lat, lon = CITIES[city]
    a = get_json(
        "https://archive-api.open-meteo.com/v1/archive?"
        f"latitude={lat}&longitude={lon}&start_date={START}&end_date={END}"
        "&hourly=temperature_2m,dew_point_2m,cloud_cover,wind_speed_10m"
        "&timezone=America/New_York")
    f = get_json(
        "https://previous-runs-api.open-meteo.com/v1/forecast?"
        f"latitude={lat}&longitude={lon}&start_date={START}&end_date={END}"
        "&hourly=temperature_2m_previous_day2,temperature_2m_previous_day1"
        "&timezone=America/New_York")
    da = pd.DataFrame(a["hourly"]).set_index("time")
    da.columns = ["act_temp", "act_dew", "act_cloud", "act_wind"]
    df = pd.DataFrame(f["hourly"]).set_index("time")
    df.columns = ["fc2_temp", "fc1_temp"]
    d = da.join(df, how="outer")
    d.index.name = "time_local"
    d.to_csv(out)
    print("weather", city, len(d))
    return out


def fetch_weather():
    for city in CITIES:
        fetch_city(city)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:          # e.g. python fetch_data.py chicago
        fetch_city(sys.argv[1])
    else:
        fetch_eia()
        fetch_weather()
