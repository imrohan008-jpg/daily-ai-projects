"""Day 4: Recommender system via matrix factorization (SYNTHETIC ratings).

Idea: every user and item gets a short vector ("taste" / "traits"). A predicted
rating is  mean + user_bias + item_bias + dot(user_vec, item_vec).
We learn the vectors with stochastic gradient descent on the known ratings only.
Data is SYNTHETIC (generated from hidden tastes + noise), not real user data.
Baseline: predict each item's average rating (a "most popular" recommender).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)           # fixed seed -> reproducible
n_users, n_items, true_k = 300, 120, 4

# ---- 1. Make SYNTHETIC data: hidden tastes decide ratings -------------------
U_true = rng.normal(size=(n_users, true_k))
V_true = rng.normal(size=(n_items, true_k))
item_pop = rng.normal(0, 0.5, n_items)               # some items are just better
full = 3.3 + item_pop + 0.8 * U_true @ V_true.T + rng.normal(0, 0.3, (n_users, n_items))
full = np.clip(full, 1, 5)

# Real systems only see a few ratings: keep ~25% of the cells.
mask = rng.random((n_users, n_items)) < 0.25
users, items = np.where(mask)
ratings = full[users, items]
order = rng.permutation(len(ratings))                 # shuffle, then split
users, items, ratings = users[order], items[order], ratings[order]
cut = int(0.8 * len(ratings))
tr = slice(0, cut); te = slice(cut, None)             # train / held-out test
print(f"{len(ratings)} ratings; train {cut}, test {len(ratings)-cut}")

def rmse(pred, y): return float(np.sqrt(np.mean((pred - y) ** 2)))

# ---- 2. Baseline: item average (fallback to global mean) --------------------
gmean = ratings[tr].mean()
item_avg = np.full(n_items, gmean)
for j in range(n_items):
    r = ratings[tr][items[tr] == j]
    if len(r): item_avg[j] = r.mean()
base_rmse = rmse(item_avg[items[te]], ratings[te])

# ---- 3. Matrix factorization trained with SGD -------------------------------
k, lr, reg, epochs = 4, 0.01, 0.1, 40
P = rng.normal(0, 0.1, (n_users, k))     # user vectors
Q = rng.normal(0, 0.1, (n_items, k))     # item vectors
bu = np.zeros(n_users); bi = np.zeros(n_items)

def predict(u, i):
    return gmean + bu[u] + bi[i] + np.sum(P[u] * Q[i], axis=1)

train_curve, test_curve = [], []
for ep in range(epochs):
    for idx in rng.permutation(cut):                 # one pass over train ratings
        u, i, r = users[idx], items[idx], ratings[idx]
        err = r - (gmean + bu[u] + bi[i] + P[u] @ Q[i])
        bu[u] += lr * (err - reg * bu[u])            # gradient step on each param;
        bi[i] += lr * (err - reg * bi[i])            # reg (L2) keeps them small
        pu = P[u].copy()
        P[u] += lr * (err * Q[i] - reg * P[u])
        Q[i] += lr * (err * pu - reg * Q[i])
    train_curve.append(rmse(predict(users[tr], items[tr]), ratings[tr]))
    test_curve.append(rmse(predict(users[te], items[te]), ratings[te]))
mf_rmse = test_curve[-1]
print(f"Baseline (item average) test RMSE: {base_rmse:.3f}")
print(f"Matrix factorization   test RMSE: {mf_rmse:.3f}")
print(f"Improvement: {100*(1-mf_rmse/base_rmse):.1f}%")

# ---- 4. Ranking check: does top-10 contain things the user truly likes? -----
# For 100 users, hide-nothing ranking over unseen items, compare to TRUE ratings.
def hit_rate(score_fn):
    hits = []
    for u in range(100):
        seen = set(items[tr][users[tr] == u])
        cand = np.array([j for j in range(n_items) if j not in seen])
        top = cand[np.argsort(-score_fn(u, cand))[:10]]
        hits.append(np.mean(full[u, top] >= 4.0))    # share of picks truly liked
    return float(np.mean(hits))
mf_hit = hit_rate(lambda u, c: gmean + bu[u] + bi[c] + Q[c] @ P[u])
pop_hit = hit_rate(lambda u, c: item_avg[c])
print(f"Top-10 'truly liked (>=4)' share: MF {mf_hit:.2f} vs popularity {pop_hit:.2f}")

# ---- 5. Chart ----------------------------------------------------------------
plt.plot(train_curve, label="MF train RMSE")
plt.plot(test_curve, label="MF test RMSE")
plt.axhline(base_rmse, color="gray", ls="--", label="item-average baseline (test)")
plt.xlabel("epoch"); plt.ylabel("RMSE")
plt.title("Matrix factorization recommender (SYNTHETIC ratings)")
plt.legend(); plt.tight_layout(); plt.savefig("chart.png", dpi=110)
