# Rohan Singhal — Daily AI Projects

Small machine-learning projects, one per day, each built from scratch in NumPy and kept only if it ran cleanly and beat its baseline.

> **All data in these projects is SYNTHETIC** (generated in code). The results show method, not real-world performance.

| Day | Project | ML concept | Result vs baseline | Where it makes money |
|---|---|---|---|---|
| 001 | [Grid Load Predictor](day-001-gridload-gradient-descent/) | Linear regression, gradient descent, feature scaling | Test RMSE 46.6 MW vs 324.2 MW (guess the mean); R² 0.979 | Utilities and grid operators: day-ahead generation scheduling, less costly spot power |
| 002 | [Card Fraud Detector](day-002-fraud-logistic-regression/) | Logistic regression, class imbalance, cost-based thresholds, honest validation, ablation, neural net and decision tree from scratch | $1,140 fraud cost vs $11,200 never-flag (honest test); on two-face fraud, neural net $1,850 vs logistic regression $2,908, winning 30 of 30 seeds | Card issuers, processors, merchants: fewer chargebacks and false declines |
