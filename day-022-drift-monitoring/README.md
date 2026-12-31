# Day 22: Drift Monitoring and Automatic Retraining

**Data: SYNTHETIC.** I generated 12 months of fraud-style data where the inputs and the true rule both drift over time. These are not real-world results.

## What it does
A logistic regression is trained on month 0. Each month I compute PSI (Population Stability Index) per feature to detect drift, and compare three policies on fresh held-out data each month: never retrain, retrain on a fixed calendar (every 4 months), and retrain only when max PSI > 0.25.

## Results (mean AUC over 12 months)
| Policy | Mean AUC | Last 6 months | Retrains |
|---|---|---|---|
| Never retrain (baseline) | 0.683 | 0.593 | 0 |
| Calendar (every 4 mo) | 0.845 | 0.877 | 2 |
| Drift-triggered (PSI > 0.25) | 0.856 | 0.891 | 4 |

The big win is over never retraining (AUC fell to about 0.54 by month 11). Drift-triggered beat the calendar by only about 0.011 AUC and retrained more often, so the real value is knowing *when* the model is going stale.

## What I learned
Models decay silently when the world changes. PSI is a cheap early-warning signal, and monitoring is as important as training.

## Industry use
Banks, payments, ad-tech and insurers run drift monitoring on every production model (MLOps).
