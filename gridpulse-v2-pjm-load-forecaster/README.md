# GridPulse v2: forecasting tomorrow's electricity demand for PJM and the PECO zone

![Results](chart.png)

I live in West Chester, PA, inside PECO's service area, and PECO is one of the zones of **PJM**, the grid operator that runs the power system for 13 states and DC. The first version of GridPulse looked at power *outages*. For v2 I wanted to answer the question grid operators answer every single day: **how much electricity will people use tomorrow, hour by hour?** If the forecast is too low, the grid scrambles for expensive peaker plants on the hottest afternoons. If it is too high, money is wasted keeping plants on standby.

I wanted to test it the way the industry does, so I set three rules for myself:

1. **Only real, public data.** Hourly demand reported to the U.S. Energy Information Administration (EIA-930) for PJM and the PECO zone, plus archived weather forecasts for eight cities across PJM.
2. **No peeking at the future.** Every forecast for day D is made as if it were 10:00 AM the day before. That means I only use load data up to that morning, and only weather *forecasts* that existed by then (made about 48 hours ahead), never the weather that actually happened.
3. **Compare against the professionals.** PJM publishes its own day-ahead forecast, and EIA collects it. Beating "same hour last week" is easy. Beating PJM is the real test.

## What I found (held-out test year: Dec 2025 – Nov 2026, walk-forward)

| | Hourly error (MAPE) |
|---|---|
| Same hour last week (seasonal naive) | 8.66% |
| **My model, standalone** | **2.97%** |
| PJM's official forecast (as reported) | 2.60% |
| PJM's official forecast, after I removed a systematic hourly bias | 2.01% |
| **My model + PJM's forecast as an input** | **1.76%** |

PECO zone: **3.25%** for my model vs 10.92% for the naive baseline. There is no free public PECO-level official forecast to compare against.

**The honest version:**

- **On its own, my model does not beat PJM.** It cuts error by about two-thirds compared with the naive baseline, but PJM's forecasters are still better, especially on extreme heat-wave peaks. I was surprised that giving my model *perfect* weather only improved it from 2.97% to 2.85%, so the gap is not just about my weather data. For the PECO zone, weather mattered much more: perfect weather would take it from 3.25% to 2.72%.
- **Where I did beat the strongest benchmark** was by using PJM's forecast as one of my inputs and letting the model learn where PJM tends to miss. That brought error to **1.76%**. That is **12% lower than the best version of PJM's forecast I could build** (2.01%), and better in 11 of 12 months. A bootstrap over test days puts the improvement between 0.16 and 0.35 percentage points (95% interval).
- **Peak-day alerts.** I flagged a top-5% demand day whenever a forecast's daily peak crossed the 95th-percentile line from past years. On PJM, my standalone model never raised a false alarm (precision 1.00) but caught only 16 of 25 peak days (recall 0.64). PJM's forecast caught 21 (precision 0.91, recall 0.84). For PECO, my model caught 8 of 11 peak days (precision 0.80, recall 0.73), and the naive baseline caught none.

## Two things that surprised me

**1. The official forecast and the "actual" load don't measure exactly the same thing.** When I first compared them, PJM's forecast was off by more than I expected. Part of it was a timestamp issue: in the EIA files the forecast is stamped one hour earlier than the matching demand. Even after fixing that, PJM's forecast ran low by about **3.6% at 3 AM but only 0.1% at 8 PM**. Errors with that shape come from definitions, not from bad forecasting. My best guess is that EIA's demand number (generation minus imports) includes things like pumped-storage plants charging overnight, which PJM's load forecast leaves out. So before comparing, I gave PJM's forecast a fair correction using only past data. Without that step, my combined model would look 32% better than PJM, which would be misleading. The honest number is 12%.

**2. Trees can't predict records.** On the hottest day of the test year (July 2, 2026, about 162.6 GW across PJM), my model forecast a peak of 150.6 GW, about 12 GW too low. Tree-based models struggle at the extremes: they can never predict above the highest values they were trained on, and they tend to pull rare days back toward typical ones. That is exactly when a grid operator needs the forecast most, and it is the main thing I want to fix next.

## How it works

- **Data.** EIA-930 hourly demand for PJM and its PECO sub-region (2019–2026), PJM's day-ahead forecast from the same files, and Open-Meteo weather: ERA5 reanalysis for past weather, plus archived GFS forecasts issued 48 hours ahead. The weather covers Philadelphia, Newark, Baltimore, Washington, Richmond, Pittsburgh, Columbus and Chicago.
- **Features (37).**
  - Load at the same hour 2, 7 and 14 days earlier, and the previous morning's load up to 9 AM.
  - The day-before-yesterday's average and peak.
  - Forecast temperature for each city, heating and cooling degree-hours, and the forecast daily high, low and mean.
  - Hour, day of week, season, and federal holidays.
- **Model.** LightGBM gradient boosting on log(load).
- **Testing.**
  - I picked between three settings using only a validation year (Dec 2024 – Nov 2025).
  - Then I ran the test year once, walk-forward: retrain at the start of each month on everything before it, then forecast each day.
  - Training always stops two days before the forecast date, because that is the newest complete day you would have at 10 AM the day before.

## Run it yourself

```
pip install -r requirements.txt
python fetch_data.py          # downloads ~130 MB of public data (no API keys)
python gridpulse_v2.py        # main experiment
python hybrid_experiment.py   # model + PJM forecast
python official_benchmarks.py # fair (bias-corrected) PJM benchmark + bootstrap
python weather_ablation.py    # how much better weather would help
python make_chart.py
```

All exact numbers, data sources and caveats are in [results.md](results.md).

## Limitations

- EIA doesn't say what time on the previous day PJM's reported forecast was made. So the combined model counts as a prior-day forecast issued once PJM's forecast is out, which may be later than 10 AM.
- The test year has only 25 PJM and 11 PECO peak days, so the alert precision and recall are rough.
- EIA demand data is preliminary and can be revised slightly later.
- Adding PJM's system-wide forecast made my **PECO** forecast worse (3.25% → 3.94%). What drives the whole RTO is not what drives one zone.

## What's next

- A peak-focused model: quantile regression, or a model that can extrapolate above record loads (for example, a linear temperature term under the trees).
- Zone-level official forecasts from PJM's Data Miner to get a true PECO benchmark.
- Probabilistic forecasts (P10/P90 bands) for peak-day alerts.
