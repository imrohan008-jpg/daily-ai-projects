# Day 018 — Learning to Rank (Pairwise RankNet)

> **SYNTHETIC data:** 600 made-up search queries with 20 candidate results each and 5 generated features. Relevance comes from a hidden formula plus noise. These numbers show the method, not real-world performance.

## What it does
I built a ranker that orders search results so the most relevant ones land at the top. Search engines, feeds and stores all rank items this way.

## Approach
- Split by query (400 train, 200 test) so no query appears in both.
- Metric: NDCG@5, which rewards putting the best items in the top 5.
- Baselines: random order, sort by text match alone, and pointwise Ridge regression on the relevance grade.
- Pairwise RankNet written from scratch in NumPy: for each pair in a query where A is more relevant than B, a logistic loss pushes score(A) above score(B). I trained it by gradient descent on 50,800 pairs.
- Added an interaction feature the linear model could not see.

## Results (200 held-out queries, NDCG@5)
| Model | NDCG@5 |
|---|---|
| Random | 0.284 |
| Text match only (baseline) | 0.658 |
| Pointwise Ridge | 0.820 |
| Pairwise RankNet | 0.808 |
| RankNet + interaction feature | 0.856 |
| Perfect ceiling | 1.000 |

## What I learned
Learned ranking clearly beats keyword-only ranking. Plain pairwise RankNet did not beat pointwise Ridge here, so pairwise is not automatically better. Adding the right feature helped more than changing the loss.

## Where it's used
Search engines, e-commerce, ads and feed ranking, and the reranking step in RAG systems.

Run: `python main.py`
