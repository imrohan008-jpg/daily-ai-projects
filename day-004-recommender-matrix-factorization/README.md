# Day 004 — Movie-Style Recommender (matrix factorization from scratch)

> **All data in this project is SYNTHETIC.** Ratings are generated in `main.py` from hidden user tastes plus noise. No real users or products.

## What it does
I predict how a user would rate items they haven't rated yet, then recommend each user their top 10. The model is written by hand in NumPy.

## Data
300 users × 120 items. Each rating comes from hidden 4-dimensional "taste" vectors plus item popularity and noise. Only about 25% of ratings are visible (9,039 ratings), split 80/20 into train (7,231) and held-out test (1,808).

## Approach
- Predicted rating = global mean + user bias + item bias + (user vector · item vector)
- Trained with stochastic gradient descent and L2 regularization, on known ratings only
- Baseline: predict each item's average rating (a "most popular" recommender)
- Ranking check: of each user's top-10 recommendations, what share would they truly rate 4 or higher?

## Results (held-out test)
| Model | Test RMSE | Top-10 "truly liked" share |
|---|---|---|
| Baseline: item average / popularity | 1.223 | 0.53 |
| **Matrix factorization** | **0.565** | **0.98** |

53.8% lower error than the baseline.

![chart](chart.png)

## What I learned
- A tiny vector per user and per item can capture taste well enough to predict ratings they never gave.
- Biases matter: some items are just better, and some users rate everything high.
- Regularization is what stops the model memorizing the few ratings it sees.
- Lower RMSE is nice, but the ranking metric (are the top 10 actually good?) is what a user feels.

## Where this is used in industry
Streaming services, online stores, and music apps rank what to show each person; matrix factorization was the core idea behind the Netflix Prize and still underpins many recommender systems.

## How to run
```bash
pip install numpy matplotlib
python main.py      # prints metrics, writes chart.png
```
Fixed seed, so results reproduce.
