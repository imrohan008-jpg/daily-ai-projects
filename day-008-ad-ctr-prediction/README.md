# Day 008 — Ad Click-Through-Rate Prediction (one-hot + feature crosses)

> **All data in this project is SYNTHETIC.** 60,000 ad impressions are generated in `main.py`. Results show the method, not real ad performance.

## What it does
I predict the probability that an ad impression gets clicked from categorical features: device, hour, ad category, and placement slot.

## Data
60,000 synthetic impressions with a 5.67% overall click rate. The true click probability includes interactions (for example, some ad categories do better on certain devices), so a model has to learn those.

## Approach
- Baseline: predict the average click rate for everyone
- Logistic regression on one-hot encoded categories
- Logistic regression with all pairwise feature crosses (device × ad category, etc.)
- "Oracle": the true probabilities used to generate the data — the best any model could do
- Metrics: log loss (are the probabilities right?) and AUC (is the ranking right?)

## Results (held-out test)
| Model | Log loss | AUC |
|---|---|---|
| Baseline: average CTR | 0.2210 | 0.500 |
| One-hot only | 0.2059 | 0.691 |
| **+ pairwise crosses** | **0.2024** | **0.702** |
| Oracle (true probabilities) | 0.2012 | 0.708 |

Feature crosses close most of the remaining gap to the oracle: the model gets 94% of the possible log-loss improvement.

![chart](chart.png)

## What I learned
- Ad data is mostly categories, so one-hot encoding is the starting point.
- A linear model can't see interactions unless I hand them to it as crossed features.
- Comparing to an oracle tells me how much room is left, so I know when to stop tuning.
- Log loss matters in ads because bids are priced from the predicted probability, not just the ranking.

## Where this is used in industry
Ad platforms and marketplaces predict click and conversion rates for every impression to decide which ad to show and how much to bid.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints metrics, writes chart.png
```
