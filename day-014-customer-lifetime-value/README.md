# Day 014 — Customer Lifetime Value Prediction (RFM + gradient boosting)

> **All data in this project is SYNTHETIC.** 6,000 customers' purchase histories are simulated in `main.py`. Not real company data.

## What it does
From a customer's first 12 months of purchases, I predict how much they'll spend in the next 6 months, then pick the top 10% of customers to target.

## Data
6,000 synthetic customers. Features are the classic RFM set: recency, frequency, monetary value, plus recent activity and total past spend. Train/test split by customer.

## Approach
- Dumb baseline: predict the average for everyone
- Spreadsheet baseline: future spend = half of past spend
- Model: gradient boosting regression
- Business metric: share of total future revenue captured by the top 10% the model picks

## Results (held-out customers)
| Approach | MAE ($) | Top-10% revenue captured |
|---|---|---|
| Random pick | — | 10% |
| Mean of train | 65.0 | — |
| Spreadsheet baseline (half of past spend) | 77.6 | 48% |
| **Gradient boosting** | **33.4** | **59%** |
| Perfect foresight | — | 77% |

Error cut 57% vs the spreadsheet rule; the model's top 10% hold 59% of future revenue.

![chart](chart.png)

## What I learned
- The "obvious" spreadsheet rule was worse than predicting the plain average.
- Recency matters: a big spender who stopped buying isn't a top customer anymore.
- The ranking metric (revenue captured) is what a marketing team actually uses.

## Where this is used in industry
E-commerce, subscription businesses, banks, and telecoms use CLV to decide who gets retention offers, how much to spend acquiring customers, and which accounts get extra service.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints metrics, writes chart.png
```
