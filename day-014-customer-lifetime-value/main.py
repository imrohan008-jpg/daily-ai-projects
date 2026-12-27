"""Day 14: Customer Lifetime Value (CLV) prediction from RFM features.
DATA IS SYNTHETIC (simulated purchases), not real company results.

Goal: using a customer's first 12 months of purchases, predict how much they
will spend in the NEXT 6 months, then find the top 10% of customers to target.
Baseline: "future spend = past spend scaled" (what many teams do in a spreadsheet).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # draw charts without a screen
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)             # fixed seed = repeatable results
N = 6000

# ---- 1. Simulate customers -------------------------------------------------
# Each customer has a hidden purchase rate (orders/month), avg order value,
# and a hidden monthly chance of "churning" (leaving for good).
rate = rng.gamma(2.0, 0.4, N)              # orders per month
aov = rng.lognormal(3.5, 0.5, N)           # average order value ($)
churn = rng.beta(2, 12, N)                 # monthly chance of leaving

def simulate(months, start_alive):
    """Simulate orders per month; returns (orders[N,months], alive_at_end)."""
    alive = start_alive.copy()
    orders = np.zeros((N, months))
    for m in range(months):
        orders[:, m] = rng.poisson(rate * alive)
        alive &= rng.random(N) > churn      # some customers leave each month
    return orders, alive

orders_past, alive = simulate(12, np.ones(N, bool))
orders_future, _ = simulate(6, alive)
# Spend = sum of order values (each order varies around the customer's AOV)
def spend(orders):
    return np.array([rng.lognormal(np.log(a), 0.3, int(k)).sum() if k else 0.0
                     for a, k in zip(aov, orders.sum(1))])
past_spend = spend(orders_past)
future_spend = spend(orders_future)         # <- the target we try to predict

# ---- 2. RFM features (Recency, Frequency, Monetary) -------------------------
freq = orders_past.sum(1)                              # Frequency
monetary = past_spend / np.maximum(freq, 1)            # avg order value
last_order = np.array([np.max(np.nonzero(r)[0]) + 1 if r.sum() else 0
                       for r in orders_past])
recency = 12 - last_order                              # months since last order
recent3 = orders_past[:, -3:].sum(1)                   # orders in last 3 months
spend_last3 = past_spend * (recent3 / np.maximum(freq, 1))
X = np.column_stack([recency, freq, monetary, recent3, spend_last3, past_spend])

# ---- 3. Split: train on some customers, test on unseen ones ---------------
Xtr, Xte, ytr, yte, ptr, pte = train_test_split(
    X, future_spend, past_spend, test_size=0.3, random_state=0)

# ---- 4. Baseline vs model ---------------------------------------------------
# Baseline: assume next 6 months = half of last 12 months of spend.
base_pred = pte * 0.5
model = GradientBoostingRegressor(random_state=0).fit(Xtr, ytr)
pred = model.predict(Xte)

mae = lambda p: np.mean(np.abs(yte - p))
print(f"MAE  mean-of-train (dumb): {mae(np.full_like(yte, ytr.mean())):.1f}")
print(f"MAE  baseline (half of past spend): {mae(base_pred):.1f}")
print(f"MAE  gradient boosting:             {mae(pred):.1f}")

# ---- 5. Business metric: who are the top 10% future spenders? -------------
# Marketing can only afford to target 10% of customers. How much of the
# real future revenue sits inside the group each method picks?
k = int(0.10 * len(yte))
def capture(score):
    top = np.argsort(-score)[:k]
    return yte[top].sum() / yte.sum()
cap_rand = k / len(yte)
cap_base = capture(base_pred)
cap_model = capture(pred)
cap_best = capture(yte)                    # perfect (unknowable) ceiling
print(f"Top-10% revenue captured: random {cap_rand:.2f}, baseline {cap_base:.2f},"
      f" model {cap_model:.2f}, perfect {cap_best:.2f}")

# ---- 6. Chart ---------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(yte, base_pred, s=4, alpha=.4, label="baseline")
ax[0].scatter(yte, pred, s=4, alpha=.4, label="model")
ax[0].plot([0, yte.max()], [0, yte.max()], "k--", lw=1)
ax[0].set(xlabel="actual next-6-month spend ($)", ylabel="predicted ($)",
          title="Predictions (SYNTHETIC data)")
ax[0].legend()
ax[1].bar(["random", "baseline", "model", "perfect"],
          [cap_rand, cap_base, cap_model, cap_best],
          color=["gray", "tab:blue", "tab:orange", "black"])
ax[1].set(ylabel="share of future revenue", title="Top-10% targeting (SYNTHETIC)")
plt.tight_layout()
plt.savefig("chart.png", dpi=110)
