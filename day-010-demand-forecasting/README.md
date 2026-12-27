# Day 010 — Retail Demand Forecasting (lag features + stockout cost)

> **All data in this project is SYNTHETIC.** Three years of daily sales for one product are generated in `main.py` (weekly pattern, yearly season, price, promotions, noise). Not real sales.

## What it does
I forecast tomorrow's units sold so a store can order the right amount, then turn the forecast into an order and measure the cost of running out vs over-ordering.

## Data
3 × 365 days of synthetic sales. Split by time (train on the first ~2.3 years, test on the last 180 days) — never shuffled, because shuffling time leaks the future.

## Approach
- Baseline: seasonal naive ("sell the same as 7 days ago")
- Features: lagged sales, rolling averages, day of week, price, promo flag
- Models: Ridge regression and Gradient Boosting
- Business layer: running out costs $4 per unit (lost sale), leftover costs $1 per unit. Since a shortage costs 4× more, I add a safety buffer set at the 80th percentile of training errors.

## Results (last 180 days, held out)
| Model | Test MAE (units) |
|---|---|
| Seasonal naive (baseline) | 7.41 |
| **Ridge + lags** | **4.89** |
| Gradient Boosting + lags | 5.00 |
| Noise floor (can't beat this) | ~3.99 |

| Ordering policy | Avg daily cost |
|---|---|
| Naive forecast | $18.60 |
| Gradient Boosting forecast | $17.86 |
| **Gradient Boosting + safety buffer** | **$11.22** |

The forecast cut error 34%, but the bigger win (−40% cost) came from ordering with the cost asymmetry in mind.

![chart](chart.png)

## What I learned
- Time series need a time-ordered split, or the score is fake.
- A simple linear model with good lag features tied the fancier model here.
- Knowing the noise floor tells me when there's nothing left to squeeze out.
- The decision (how much to order) matters more than shaving a bit off the error.

## Where this is used in industry
Retailers, grocery chains, and e-commerce warehouses forecast demand per product per store to set orders and staffing; restaurants and utilities do the same.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints metrics, writes chart.png
```
