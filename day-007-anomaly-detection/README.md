# Day 007 — Unsupervised Anomaly Detection (z-score, Mahalanobis, Isolation Forest)

> **REAL data:** scikit-learn's built-in breast cancer dataset (Wisconsin). Not synthetic. Labels are used only to score the methods, never to train them.

## What it does
I train on mostly normal examples **without labels** and rank new examples by how "weird" they look, the way fraud and fault teams work when they have few labeled bad cases.

## Data
Benign tumors are "normal"; malignant tumors are "anomalies", subsampled to about 5% of the test set so they are rare. Train: 214 normal. Test: 143 normal + 8 anomalies.

## Approach
- Baseline: random scores
- Z-score: how many standard deviations each feature is from normal, summed
- Mahalanobis distance, written from scratch (accounts for correlated features)
- Isolation Forest (scikit-learn)
- Metrics: ROC-AUC and precision in the top 10% flagged
- `seeds.py`: repeats everything over 20 random splits, at 5% and 1% anomaly rates

## Results
Single split (`main.py`):
| Method | ROC-AUC | Precision in top 10% |
|---|---|---|
| Random (baseline) | 0.592 | 0.07 |
| Z-score | 0.924 | 0.33 |
| Mahalanobis | 0.926 | 0.33 |
| **Isolation Forest** | **0.948** | 0.33 |

20 seeds (`seeds.py`): at 5% anomalies, Isolation Forest beat Mahalanobis by only +0.008 AUC on average (wins 12 of 20); at 1%, Isolation Forest 0.955 vs Mahalanobis 0.953 (wins 10 of 20).

**Honest takeaway:** all three methods crush the random baseline, but there is no real winner among them. One split's "best model" was within the noise.

![chart](chart.png)

## What I learned
- You can find rare bad cases without labeled examples by modeling what "normal" looks like.
- With only 8 anomalies in a test set, one split can be misleading; repeating over many seeds showed the gap was noise.
- A simple distance method can be as good as a fancier model.

## Where this is used in industry
Card fraud and account-abuse screening, equipment fault monitoring, network intrusion detection, and manufacturing quality checks.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # single split, writes chart.png
python seeds.py     # 20-seed robustness check
```
