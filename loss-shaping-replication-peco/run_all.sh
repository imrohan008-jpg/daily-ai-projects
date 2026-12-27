#!/usr/bin/env bash
# Reproduce everything on a laptop CPU. Each sweep caches finished runs in results/ and can be
# re-run to resume. Total: roughly 1.5-2 hours on 2 cores (most of it is the PatchTST runs).
set -e
cd "$(dirname "$0")"
mkdir -p data
# 1) ETTh1 (public benchmark from the ETDataset repo)
[ -f data/ETTh1.csv ] || curl -sSfL -o data/ETTh1.csv https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv
# 2) PECO hourly load from EIA-930 (downloads the six-month bulk files if EIA_RAW_DIR has none)
python src/prep_pjm.py
# 3) Philadelphia temperature forecasts (Open-Meteo previous-runs API, no key)
[ -f data/weather_philadelphia.csv ] || python src/fetch_weather.py
# 4) experiments
until python src/sweep_ett.py | tee /dev/stderr | grep -q "ALL DONE"; do :; done
until python src/sweep_pjm.py week | tee /dev/stderr | grep -q "ALL DONE"; do :; done
until python src/sweep_pjm.py wx48 | tee /dev/stderr | grep -q "ALL DONE"; do :; done
# 5) tables + charts
python src/analyze.py
