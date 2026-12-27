"""Day 18: Learning to rank (search/feed ranking) with a pairwise RankNet loss.

DATA IS SYNTHETIC: 600 fake search queries, 20 candidate results each, with
5 made-up features (text match, popularity, freshness, price fit, quality).
Relevance (0-3) comes from a hidden formula plus noise. Not real results.

Idea: ranking only cares about ORDER inside each query. Instead of predicting
a score for each item (pointwise), we train on PAIRS: for two items in the same
query where A is more relevant than B, push score(A) above score(B).
Metric: NDCG@5 (rewards putting the best items at the top).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

rng = np.random.default_rng(0)  # fixed seed -> same numbers every run
N_Q, N_D, N_F = 600, 20, 5

# ---------- 1. make synthetic data ----------
X = rng.normal(size=(N_Q, N_D, N_F))            # features per (query, doc)
# Hidden truth: relevance depends on features with a small non-linear twist.
hidden = (1.0 * X[..., 0] + 0.6 * X[..., 1] + 0.4 * X[..., 2]
          + 0.5 * X[..., 0] * X[..., 3] + 0.3 * X[..., 4])
hidden += rng.normal(scale=0.7, size=hidden.shape)   # noise
# Turn the hidden score into grades 0..3 using per-query rank (top docs = more relevant)
ranks = hidden.argsort(1).argsort(1)             # 0 = worst ... 19 = best
rel = np.digitize(ranks, [10, 16, 19])           # ~50% grade0, 30% g1, 15% g2, 5% g3

# Split by QUERY (never split inside a query): 400 train, 200 test
tr, te = slice(0, 400), slice(400, 600)

# ---------- 2. metric: NDCG@k ----------
def ndcg_at_k(scores, rels, k=5):
    out = []
    for s, r in zip(scores, rels):
        order = np.argsort(-s)[:k]                       # our top-k by score
        disc = 1 / np.log2(np.arange(2, k + 2))          # position discount
        dcg = ((2 ** r[order] - 1) * disc).sum()
        ideal = np.sort(r)[::-1][:k]
        idcg = ((2 ** ideal - 1) * disc).sum()
        out.append(dcg / idcg if idcg > 0 else 0)
    return float(np.mean(out))

# ---------- 3. baselines ----------
rand_scores = rng.normal(size=(200, N_D))
print("random          NDCG@5:", round(ndcg_at_k(rand_scores, rel[te]), 3))
res = {"Random": ndcg_at_k(rand_scores, rel[te])}

# Baseline 2: sort by "text match" alone (feature 0) - like plain keyword search
res["Text match only"] = ndcg_at_k(X[te][..., 0], rel[te])

# Pointwise: regress the grade from features (ignores that order within a query matters)
pw = Ridge(alpha=1.0).fit(X[tr].reshape(-1, N_F), rel[tr].ravel())
res["Pointwise Ridge"] = ndcg_at_k(pw.predict(X[te].reshape(-1, N_F)).reshape(200, N_D), rel[te])

# ---------- 4. pairwise RankNet (linear scorer, from scratch) ----------
# Build all pairs (i, j) in the same query where rel_i > rel_j.
def make_pairs(Xq, Rq):
    d = []
    for x, r in zip(Xq, Rq):
        i, j = np.where(r[:, None] > r[None, :])
        d.append(x[i] - x[j])     # feature DIFFERENCE of better minus worse
    return np.vstack(d)

D = make_pairs(X[tr], rel[tr])
print("training pairs:", len(D))

w = np.zeros(N_F)
lr, curve = 0.5, []
for epoch in range(200):
    margin = D @ w                          # score(better) - score(worse)
    p = 1 / (1 + np.exp(-margin))           # P(better ranked above worse)
    loss = -np.log(p + 1e-12).mean()        # RankNet loss
    grad = -((1 - p)[:, None] * D).mean(0)  # gradient of loss wrt w
    w -= lr * grad
    curve.append(loss)
print("RankNet weights:", np.round(w, 2), "final loss:", round(curve[-1], 4))
res["Pairwise RankNet"] = ndcg_at_k(X[te] @ w, rel[te])

# Bonus: add the interaction feature (x0*x3) that the linear model can't see
def aug(A): return np.concatenate([A, (A[..., 0] * A[..., 3])[..., None]], -1)
D2 = make_pairs(aug(X[tr]), rel[tr]); w2 = np.zeros(N_F + 1)
for _ in range(200):
    p = 1 / (1 + np.exp(-(D2 @ w2)))
    w2 -= lr * -((1 - p)[:, None] * D2).mean(0)
res["RankNet + interaction"] = ndcg_at_k(aug(X[te]) @ w2, rel[te])
res["Perfect (ceiling)"] = 1.0

print("\nHELD-OUT test NDCG@5 (200 unseen queries, SYNTHETIC):")
for k, v in res.items():
    print(f"  {k:24s} {v:.3f}")

# ---------- 5. chart ----------
plt.figure(figsize=(8, 4.5))
names, vals = list(res), list(res.values())
plt.barh(names[::-1], vals[::-1], color="#3b6fb6")
for i, v in enumerate(vals[::-1]):
    plt.text(v + 0.01, i, f"{v:.3f}", va="center")
plt.xlim(0, 1.12); plt.xlabel("NDCG@5 on held-out queries")
plt.title("Learning to rank (SYNTHETIC data)")
plt.tight_layout(); plt.savefig("chart.png", dpi=120)
