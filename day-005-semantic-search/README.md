# Day 005 — Semantic Search (word counts vs TF-IDF vs LSA embeddings)

> **REAL data:** the public 20 Newsgroups dataset (downloaded automatically by scikit-learn). Not synthetic.

## What it does
Given a query post, I search an index of posts and return the 10 most similar. A result counts as relevant if it comes from the same newsgroup topic as the query.

## Data
5 newsgroup topics. Index: 2,911 training posts. Queries: 500 held-out posts from the test split (headers, footers, and quotes removed so the model can't cheat on metadata).

## Approach
Four retrievers, compared by precision@10:
1. Random (baseline)
2. Cosine similarity on raw word counts
3. TF-IDF (down-weights common words, up-weights rare informative ones)
4. LSA: TF-IDF compressed with SVD into 100 dense dimensions, a simple "embedding"

## Results (500 held-out queries)
| Retriever | Precision@10 |
|---|---|
| Random (baseline) | 0.206 |
| Word counts | 0.343 |
| TF-IDF | 0.656 |
| **LSA (100-d)** | **0.687** |

LSA is 3.3× better than random. Most of the gain comes from TF-IDF; LSA adds a smaller step on top.

![chart](chart.png)

## What I learned
- Raw counts are dominated by words like "the", so weighting by rarity (TF-IDF) roughly doubles quality.
- Compressing to a dense vector (LSA) lets posts match on meaning even when they use different words — the same idea modern embedding search uses.
- Holding out the queries keeps the evaluation honest.

## Where this is used in industry
Search bars, document search in companies, support-ticket deduplication, and the retrieval step of question-answering systems all rank documents by vector similarity like this.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # downloads 20 Newsgroups on first run, writes chart.png
```
