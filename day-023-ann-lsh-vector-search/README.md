# Day 23: Approximate Vector Search with LSH

**Data: REAL.** 12,000 posts from the 20 Newsgroups dataset, embedded into 64 dimensions with TF-IDF + SVD (LSA).

## What it does
Exact search compares a query to every vector. I built a Locality-Sensitive Hashing index from scratch (random hyperplanes, several hash tables) that only checks vectors in matching buckets, then re-ranks those candidates. I measured recall@10 against exact brute-force search on 200 queries.

## Results (recall@10 vs exact search)
| Setting | Vectors checked | LSH recall | Random subset, same budget (baseline) |
|---|---|---|---|
| 12 bits, 16 tables | 2.1% | 0.572 | 0.020 |
| 12 bits, 32 tables | 3.9% | 0.780 | 0.038 |
| 8 bits, 16 tables | 13.4% | 0.870 | 0.136 |
| 8 bits, 32 tables | 26.0% | 0.976 | 0.282 |

Honest caveat: at this small size, NumPy brute force (0.20 ms/query) was faster than my Python LSH (0.4 to 2 ms/query). LSH only pays off when the dataset is millions of vectors. What this shows is the recall vs work trade-off.

## What I learned
Approximate search trades a little accuracy for checking far fewer vectors. More bits means smaller buckets (faster, lower recall); more tables recovers recall.

## Industry use
Vector databases (FAISS, Pinecone, pgvector) behind RAG, product search, and recommendations.
