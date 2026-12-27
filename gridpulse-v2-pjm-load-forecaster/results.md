# GridPulse v2: results

All numbers are on a **held-out test year, 1 Dec 2025 – 30 Nov 2026**, scored with **walk-forward** retraining (the model is retrained at the start of each month on every day before it, then forecasts that month one day at a time). Settings were chosen on a separate validation year (1 Dec 2024 – 30 Nov 2025) before the test year was scored.

**Forecast setup.** The forecast for day D (24 hourly values, Eastern time) is issued at 10:00 on day D-1. Inputs are load up to the 08:00–09:00 hour of D-1, calendar/holiday flags, and temperature **forecasts made 48 hours before each hour** for 8 cities across PJM. No observed weather from the target day is used.

**Scoring.** Hourly MAPE = mean |forecast − actual| / actual over every hour. "Daily peak" = each day's highest hourly load. Each table uses only the hours where every listed forecast exists: **8,664 hours / 361 days**. PJM model and seasonal naive on all 8,760 test hours: 2.974% vs 8.663% (the same).

## 1. PJM (whole RTO), standalone model vs baselines

| Forecast | Hourly MAPE | MAE (MW) | Daily-peak MAPE | Peak hour within ±1 h | MAPE, top-5% load hours |
|---|---|---|---|---|---|
| Seasonal naive (same hour last week) | 8.66% | 8,912 | 9.37% | 60.7% | 13.63% |
| **GridPulse v2 (standalone)** | **2.97%** | **3,028** | **3.53%** | **85.3%** | **3.68%** |
| PJM official day-ahead (as reported to EIA, aligned) | 2.60% | 2,554 | 1.94% | 90.0% | 2.40% |
| PJM official, hourly bias removed (strongest benchmark) | 2.01% | 2,022 | 1.99% | 88.9% | 2.31% |

- vs seasonal naive: **66% lower hourly error** (8.66% → 2.97%).
- vs PJM's own forecast: **it loses.** The standalone model has 0.37 points more error than PJM's forecast as reported, and 0.96 points more than the bias-corrected version (day-block bootstrap 95% CI for that gap: +0.79 to +1.13 points). It beat PJM's as-reported forecast in 3 of 12 months (Apr, Jun, Aug 2026).
- Perfect weather would not close the gap. With the temperature that actually happened (impossible in real life) the model scores 2.85%. With 24-hour-old forecasts it scores 3.08%. So my 48-hour weather input is not the main reason it trails PJM.

## 2. PJM: model + PJM's published forecast as an input (correction layer)

Same walk-forward test and same settings. The only change is that PJM's day-ahead forecast is added as an input.

| Forecast | Hourly MAPE | MAE (MW) | Daily-peak MAPE | Peak hour within ±1 h | MAPE, top-5% hours |
|---|---|---|---|---|---|
| PJM official (as reported) | 2.60% | 2,554 | 1.94% | 90.0% | 2.40% |
| PJM official, hourly bias removed | 2.01% | 2,022 | 1.99% | 88.9% | 2.31% |
| **GridPulse v2 + PJM forecast** | **1.76%** | **1,806** | **1.89%** | **90.3%** | **2.32%** |

- **12.4% lower hourly error than the strongest benchmark** (2.01% → 1.76%; gap −0.25 points, day-block bootstrap 95% CI −0.35 to −0.16). It is also 32% lower than PJM's forecast as reported, but most of that is the definition gap explained below, so cite the 12% number.
- Better than the bias-corrected PJM forecast in **11 of 12 months**. It lost July 2026: 2.05% vs 2.00%.
- On daily peaks it is roughly tied: 1.89% vs 1.94% (as reported) and 1.99% (corrected).
- **Timing caveat.** PJM prepares this forecast on D-1, and it reaches EIA by 07:00 on day D. EIA does not say what time on D-1 that version was made. So this result is a prior-day forecast issued once PJM's forecast is out, which may be later than 10:00. It uses no information PJM did not already have.

**Why "bias removed"?** Compared with EIA's reported demand, PJM's forecast runs low by an amount that depends on the hour: about −3.6% at 3 AM, −1.7% midday, and −0.1% around 8 PM (test-year averages). EIA computes demand as generation minus net imports. That likely counts things PJM's forecast of metered load leaves out, such as overnight pumped-storage charging. This is my inference, not something EIA or PJM states. A gap like that is not forecasting skill, so I gave the official forecast a fix that uses only past data: each hour is scaled by actual ÷ forecast for that hour over days D-29…D-2. That cut its error from 2.60% to 2.01%. A simpler whole-day scaling did not help (2.65%).

**Alignment.** In the EIA files, PJM's forecast is stamped one hour earlier than the matching demand hour. Shifting it +1 h cuts its error from 3.57% to 2.43% on 2024 data, with the same result in 2025–26. I used that best-case alignment for every official number above.

## 3. PECO zone (SE Pennsylvania, incl. Chester County)

No official PECO-zone day-ahead forecast is in the free public files, so the only baseline is seasonal naive.

| Forecast | Hourly MAPE | MAE (MW) | Daily-peak MAPE | Peak hour within ±1 h | MAPE, top-5% hours |
|---|---|---|---|---|---|
| Seasonal naive | 10.92% | 512 | 11.96% | 57.9% | 19.05% |
| **GridPulse v2 (standalone)** | **3.25%** | **155** | **3.37%** | **75.3%** | **5.08%** |
| GridPulse v2 + PJM-wide forecast as input | 3.94% | 177 | 3.42% | 79.8% | 4.36% |

- **70% lower hourly error than seasonal naive** (10.92% → 3.25%).
- Adding PJM's system-wide forecast made the PECO forecast **worse** (3.94%). That is a negative result: what drives the whole RTO is not what drives one zone.
- Summer was hardest: 4.2–4.8% MAPE in Jun–Aug 2026 vs 1.9–2.1% in Oct–Nov.

## 4. Peak-day alert (top-5% load days)

A "peak day" is one whose highest hourly load is above the 95th percentile of daily peaks from Apr 2021 to Nov 2025: **138,750 MW for PJM** and **7,425 MW for PECO**. The alert fires when a forecast's daily peak is at or above that line. The test year had 25 PJM peak days and 11 PECO peak days.

| Zone | Forecast | Alerts | Hits | False alarms | Missed | Precision | Recall |
|---|---|---|---|---|---|---|---|
| PJM | Seasonal naive | 25 | 3 | 22 | 22 | 0.12 | 0.12 |
| PJM | GridPulse v2 standalone | 16 | 16 | 0 | 9 | **1.00** | 0.64 |
| PJM | PJM official (as reported) | 23 | 21 | 2 | 4 | 0.91 | 0.84 |
| PJM | PJM official, bias removed | 26 | 22 | 4 | 3 | 0.85 | 0.88 |
| PJM | GridPulse v2 + PJM forecast | 28 | 21 | 7 | 4 | 0.75 | 0.84 |
| PECO | Seasonal naive | 11 | 0 | 11 | 11 | 0.00 | 0.00 |
| PECO | **GridPulse v2 standalone** | 10 | 8 | 2 | 3 | **0.80** | **0.73** |
| PECO | GridPulse v2 + PJM forecast | 11 | 7 | 4 | 4 | 0.64 | 0.64 |

- The standalone model never raised a false alarm on PJM, but it missed 9 of 25 peak days. It **under-forecasts extreme heat-wave peaks**. Tree models pull rare extremes back toward typical days and can never predict above their training range. On the test-year peak day (2 Jul 2026), actual load was 162,648 MW, the forecast was 150,607 MW, and PJM's forecast was 165,557 MW.
- PJM's own forecast is the better peak-day alarm for the whole RTO. For PECO, the standalone model catches 8 of 11 peak days, while seasonal naive catches none.
- With only 11–25 positive days, these precision/recall numbers are rough. One day more or less moves them by 4–9 points.

## 5. How much does the weather forecast matter? (ablation)

Same walk-forward test year. Only the target-day temperature input changes.

| Temperature input | PJM MAPE | PECO MAPE |
|---|---|---|
| Forecast made 48 h ahead (main, leak-free) | 2.97% | 3.25% |
| Forecast made 24 h ahead (diagnostic only; late-evening hours would not exist yet at 10:00 on D-1) | 3.08% | 3.09% |
| Actual observed temperature (impossible upper bound) | 2.85% | 2.72% |

- Weather quality matters more for one zone than for the whole RTO. Perfect weather would cut PECO error by 16% but PJM error by only 4%.
- For PJM, fresher forecasts did not help at all. Its gap to the official forecast comes mostly from somewhere other than my weather input.

## Model and validation

- LightGBM gradient boosting, trained on log(load) with 37 features, 600 rounds, learning rate 0.05, 63 leaves. Training data runs from 1 Apr 2021 (when archived weather forecasts start) to 2 days before each test month.
- Validation-year MAPE for the 3 settings tried:
  - PJM: log load, 31 leaves 2.647%; log ratio to last week 2.723%; **log load, 63 leaves 2.589%** (chosen)
  - PECO: 3.405% / 3.723% / **3.391%** (chosen)
- Top features for PJM (share of gain): load at the same hour 2 days earlier 0.34, forecast temperature 3 hours earlier 0.18, load at the same hour 1 week earlier 0.15, cooling degree-hours 0.04, forecast daily mean temperature 0.04.

## Data sources (all free, no API key, downloaded 27 Dec 2026)

1. **EIA-930 Hourly Electric Grid Monitor, six-month bulk files**, 2019–2026:
   - `https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_<year>_<Jan_Jun|Jul_Dec>.csv` gives PJM hourly demand ("Demand (MW) (Adjusted)", falling back to "Demand (MW)") and **PJM's day-ahead demand forecast** ("Demand Forecast (MW)").
   - `.../EIA930_SUBREGION_<year>_<half>.csv` gives hourly demand for PJM sub-region **PE (PECO)**.
   - Data ran through 26 Dec 2026; I used it through 30 Nov 2026.
2. **Open-Meteo Historical Weather API (ERA5 reanalysis)**: `https://archive-api.open-meteo.com/v1/archive`. Hourly actual temperature, dew point, cloud and wind for Philadelphia, Newark, Baltimore, Washington DC, Richmond, Pittsburgh, Columbus and Chicago.
3. **Open-Meteo Previous Model Runs API**: `https://previous-runs-api.open-meteo.com/v1/forecast`, variable `temperature_2m_previous_day2`. This is the temperature forecast made 48 h before each valid hour, for the same 8 cities. GFS 2 m temperature is archived from March 2021, which is why training starts in April 2021.
4. US federal holidays from the `pandas` holiday calendar.

**Not used:**
- PJM Data Miner 2 zone-level forecasts, which need a registered API key. That is why there is no official PECO-zone benchmark.
- EIA's demand data is preliminary and can be revised. Re-downloading later may shift the numbers slightly.

## Reproduce

```
pip install -r requirements.txt
python fetch_data.py          # ~130 MB, PJM rows only
python gridpulse_v2.py        # validation + walk-forward test -> output/results.json, test_predictions_*.csv
python hybrid_experiment.py   # model + PJM forecast input  -> output/results_hybrid.json
python official_benchmarks.py # bias-corrected official benchmark + bootstrap -> output/results_benchmarks.json
python weather_ablation.py    # 48 h vs 24 h vs actual weather -> output/results_weather_ablation.json
python make_chart.py          # chart.png
```
