# Rohan Singhal — Daily AI Projects

Small machine-learning projects, one per day. Each one is kept only if it ran cleanly and beat its baseline on held-out data. Early days are built from scratch in NumPy; later days also use scikit-learn.

> **Data labels:** projects marked **SYNTHETIC** use data generated in code, so their results show the method, not real-world performance. Projects marked **REAL** use public datasets.

| Day | Project | Data | Headline result (held-out) | Link |
|---|---|---|---|---|
| 001 | Grid Load Predictor — linear regression, gradient descent | SYNTHETIC | RMSE 46.6 MW vs 324.2 MW guess-the-mean; R² 0.979 | [day-001](day-001-gridload-gradient-descent/) |
| 002 | Card Fraud Detector — logistic regression, cost thresholds, neural net, tree | SYNTHETIC | Fraud cost $1,140 vs $11,200 never-flag; neural net $1,850 vs LR $2,908 on nonlinear fraud (30/30 seeds) | [day-002](day-002-fraud-logistic-regression/) |
| 004 | Recommender — matrix factorization | SYNTHETIC | RMSE 0.565 vs 1.223 item average (−54%); top-10 truly liked 0.98 vs 0.53 | [day-004](day-004-recommender-matrix-factorization/) |
| 005 | Semantic Search — TF-IDF and LSA embeddings | REAL (20 Newsgroups) | Precision@10 0.687 vs 0.206 random (3.3×) | [day-005](day-005-semantic-search/) |
| 007 | Anomaly Detection — z-score, Mahalanobis, Isolation Forest | REAL (breast cancer) | AUC 0.948 vs 0.592 random; no clear winner among methods over 20 seeds | [day-007](day-007-anomaly-detection/) |
| 008 | Ad CTR Prediction — one-hot + feature crosses | SYNTHETIC | Log loss 0.2024 vs 0.2210 baseline (oracle 0.2012); AUC 0.702 | [day-008](day-008-ad-ctr-prediction/) |
| 010 | Demand Forecasting — lag features, stockout cost | SYNTHETIC | MAE 4.89 vs 7.41 seasonal naive; daily cost $11.22 vs $18.60 | [day-010](day-010-demand-forecasting/) |
| 011 | Pricing with Price Elasticity | SYNTHETIC | Profit $24,169 vs $22,036 fixed markup (+9.7%; oracle +10.2%) | [day-011](day-011-pricing-elasticity/) |
| 012 | Vision + Human-Review Routing | REAL (digits) | 93.6% automated at 99.5% accuracy; cost $34.50 vs $140 all-auto | [day-012](day-012-vision-review-routing/) |
| 013 | Tool-Using Agent — learned router | SYNTHETIC | Router accuracy 1.000 vs 0.306 always-one-tool (template data) | [day-013](day-013-tool-routing-agent/) |
| 014 | Customer Lifetime Value — RFM + gradient boosting | SYNTHETIC | MAE $33.4 vs $77.6 baseline; top 10% capture 59% of revenue vs 48% | [day-014](day-014-customer-lifetime-value/) |
| 016 | N-gram Language Model + Autocomplete | REAL (20 Newsgroups) | Perplexity 299.0 vs 502.6 unigram; top-3 next word 0.281 vs 0.166 | [day-016](day-016-ngram-language-model/) |
| 018 | Learning to Rank — pairwise RankNet, NDCG | SYNTHETIC | NDCG@5 0.856 vs 0.658 text-match-only (random 0.284); plain pairwise 0.808 did not beat pointwise 0.820 | [day-018](day-018-learning-to-rank/) |
| 019 | LoRA Fine-Tuning from scratch — low-rank adaptation | REAL digits + SYNTHETIC shift | Accuracy 0.950 vs 0.685 frozen using 384 params (8%); full fine-tune 0.953 | [day-019](day-019-lora-finetuning/) |
| 020 | Uplift Modeling — T-learner, coupon targeting | SYNTHETIC | +23.6 incremental purchases/1000 (top 30%) vs -4.3 random, -6.7 buy-probability model | [day-020](day-020-uplift-modeling/) |
| 022 | Drift Monitoring — PSI, drift-triggered retraining | SYNTHETIC | Mean AUC 0.856 drift-triggered vs 0.845 calendar vs 0.683 never retrain | [day-022](day-022-drift-monitoring/) |
| 023 | Vector Search — LSH approximate nearest neighbors | REAL (20 Newsgroups) | Recall@10 0.780 checking 3.9% of vectors vs 0.038 for a random subset | [day-023](day-023-ann-lsh-vector-search/) |

Missing day numbers are projects that didn't clearly beat their baseline, so I left them out.

## Run any project
```bash
pip install numpy matplotlib scikit-learn
cd day-XXX-...
python main.py
```
Every script uses a fixed random seed, so the numbers above reproduce.
