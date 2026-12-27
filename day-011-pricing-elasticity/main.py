"""Day 11: Dynamic pricing with price elasticity (SYNTHETIC data).

Goal: pick the price that maximizes PROFIT for each product.
Idea: demand falls as price rises. In log-log form it is a straight line:
    log(units) = a + b*log(price) + ...    (b = price elasticity, e.g. -2)
Fit b from history, then profit-optimal price for constant elasticity e < -1 is
    price* = cost * e / (1 + e)
All data is SYNTHETIC; the true demand curve is known, so we can score
our pricing decisions honestly on held-out products.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

rng = np.random.default_rng(0)

# ---- 1. Simulate a store: 400 products, each with a hidden elasticity ----
n = 400
cost = rng.uniform(5, 50, n)                       # unit cost
true_elast = -rng.uniform(1.5, 3.5, n)             # hidden: how price-sensitive
base = rng.uniform(100, 400, n)                    # demand at price 10
def demand(price, i):                              # true demand curve
    return base[i] * (price / 10.0) ** true_elast[i]

# ---- 2. History: each product was sold at 12 prices (random promos), noisy ----
rows = []                                          # (product, log price, log units)
for i in range(n):
    prices = cost[i] * rng.uniform(1.2, 3.0, 12)
    units = demand(prices, i) * rng.lognormal(0, 0.15, 12)  # 15% noise
    for p, u in zip(prices, units):
        rows.append((i, np.log(p), np.log(u)))
rows = np.array(rows)
pid = rows[:, 0].astype(int)

# Split by PRODUCT: train on 300 products, hold out 100 completely unseen ones.
train_p = np.arange(0, 300); test_p = np.arange(300, 400)
tr = np.isin(pid, train_p)

# ---- 3. Model A: one pooled elasticity for the whole store ----
# (log price -> log units, with a separate intercept per product via de-meaning)
def demean(x, ids):
    out = x.copy()
    for i in np.unique(ids):
        out[ids == i] -= x[ids == i].mean()
    return out
x = demean(rows[tr, 1], pid[tr]); y = demean(rows[tr, 2], pid[tr])
pooled_b = (x @ y) / (x @ x)                       # least-squares slope
print(f"Pooled elasticity estimate: {pooled_b:.2f}  (true avg {true_elast[train_p].mean():.2f})")

# ---- 4. Model B: product-level elasticity from product's own history ----
# Learn to predict a product's elasticity from its OWN 12 observations.
def own_slope(i):
    m = pid == i
    return LinearRegression().fit(rows[m, 1:2], rows[m, 2]).coef_[0]
slopes = np.array([own_slope(i) for i in range(n)])
print(f"Own-history slope error (test): {np.abs(slopes[test_p]-true_elast[test_p]).mean():.2f} "
      f"vs pooled {np.abs(pooled_b-true_elast[test_p]).mean():.2f}")

# ---- 5. Pricing policies, scored with the TRUE demand curve ----
def profit(price, i):
    return (price - cost[i]) * demand(price, i)

def optimal_price(c, e):
    e = np.minimum(e, -1.15)                       # guard: need e < -1 for a finite optimum
    return c * e / (1 + e)

policies = {
    "Baseline: fixed 50% markup": 1.5 * cost[test_p],
    "Pooled elasticity":          optimal_price(cost[test_p], pooled_b),
    "Per-product elasticity":     optimal_price(cost[test_p], slopes[test_p]),
    "Oracle (knows truth)":       optimal_price(cost[test_p], true_elast[test_p]),
}
totals = {}
for name, prices in policies.items():
    totals[name] = sum(profit(p, i) for p, i in zip(prices, test_p))
    print(f"{name:30s} profit per period: ${totals[name]:,.0f}")
base_p = totals["Baseline: fixed 50% markup"]
for k, v in totals.items():
    print(f"  {k:30s} {100*(v/base_p-1):+7.1f}% vs baseline")

# ---- 6. Chart ----
plt.figure(figsize=(8, 4.5))
plt.bar(range(4), [v / 1000 for v in totals.values()], color=["gray", "tab:blue", "tab:green", "gold"])
plt.xticks(range(4), ["Fixed\nmarkup", "Pooled\nelasticity", "Per-product\nelasticity", "Oracle"])
plt.ylabel("Profit, 100 held-out products ($ thousands)")
plt.title("SYNTHETIC data: profit from pricing policies")
plt.tight_layout(); plt.savefig("chart.png", dpi=120)
