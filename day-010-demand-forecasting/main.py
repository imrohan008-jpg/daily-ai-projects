"""Day 10: Retail demand forecasting with lag features (SYNTHETIC data).

Goal: predict tomorrow's units sold for one product so a store can order the
right stock. Data is SYNTHETIC (generated below): weekly pattern + yearly
season + price effect + promos + noise. Not real sales results.

Concepts: lag features, rolling means, time-ordered split (never shuffle time!),
baselines (seasonal naive = "same as 7 days ago"), MAE.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge

rng = np.random.default_rng(42)  # fixed seed -> same result every run

# ---------- 1. Make 3 years of SYNTHETIC daily sales ----------
n = 365 * 3
t = np.arange(n)
dow = t % 7                                   # day of week 0..6
weekly = np.array([0, -5, -3, 0, 6, 18, 14])[dow]   # weekends sell more
yearly = 12 * np.sin(2 * np.pi * t / 365)           # seasonal swing
promo = (rng.random(n) < 0.08).astype(float)        # 8% of days have a promo
price = 10 - 2.0 * promo + rng.normal(0, 0.2, n)    # promo = $2 off
# Demand: base + patterns + price elasticity + promo bump + noise
sales = 100 + 0.02 * t + weekly + yearly - 6 * (price - 10) + 15 * promo \
        + rng.normal(0, 5, n)

# ---------- 2. Build features ----------
# For day i we may ONLY use info known before day i (sales up to i-1).
# Price/promo for day i are known in advance (the store sets them).
rows, y, idx = [], [], []
for i in range(28, n):
    rows.append([
        sales[i - 1], sales[i - 7], sales[i - 14],     # lags
        sales[i - 7:i].mean(), sales[i - 28:i].mean(),  # rolling means
        dow[i], np.sin(2 * np.pi * i / 365), np.cos(2 * np.pi * i / 365),
        price[i], promo[i],
    ])
    y.append(sales[i]); idx.append(i)
X, y, idx = np.array(rows), np.array(y), np.array(idx)

# ---------- 3. Time split: train on first ~2.3 years, test on the last 180 days ----------
split = len(y) - 180
Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]

def mae(a, b): return np.mean(np.abs(a - b))   # avg units we are off by

# ---------- 4. Baselines and models ----------
pred_naive = Xte[:, 1]                       # "same as 7 days ago"
mu, sd = Xtr.mean(0), Xtr.std(0)             # scale for Ridge
ridge = Ridge(alpha=1.0).fit((Xtr - mu) / sd, ytr)
pred_ridge = ridge.predict((Xte - mu) / sd)
gb = GradientBoostingRegressor(n_estimators=300, max_depth=3,
                               learning_rate=0.05, random_state=0).fit(Xtr, ytr)
pred_gb = gb.predict(Xte)

res = {"seasonal naive (7d ago)": mae(yte, pred_naive),
       "Ridge + lags": mae(yte, pred_ridge),
       "GradBoost + lags": mae(yte, pred_gb)}
for k, v in res.items():
    print(f"{k:26s} test MAE = {v:.2f} units")
print(f"Noise floor (our noise sd 5 -> MAE ~ {5*0.798:.2f}): can't beat this.")

# ---------- 5. Why it matters: stockouts vs waste ----------
# Order = forecast + safety buffer. Short by 1 unit costs $4 (lost sale),
# extra unit costs $1 (waste). Use buffer from TRAIN residuals (75th pct).
resid = ytr - gb.predict(Xtr)
buf = np.quantile(resid, 0.8)               # cost ratio 4:1 -> 80th percentile
def cost(order, actual):
    return np.mean(4 * np.maximum(actual - order, 0) + 1 * np.maximum(order - actual, 0))
print(f"Avg daily cost: naive ${cost(pred_naive, yte):.2f} | GB ${cost(pred_gb, yte):.2f}"
      f" | GB+buffer ${cost(pred_gb + buf, yte):.2f}")

# ---------- 6. Chart ----------
plt.figure(figsize=(10, 4))
d = idx[split:] - idx[split]
plt.plot(d, yte, "k", lw=1, label="actual")
plt.plot(d, pred_naive, "r", lw=0.8, alpha=0.6, label=f"7d-ago (MAE {res['seasonal naive (7d ago)']:.1f})")
plt.plot(d, pred_gb, "g", lw=1.2, label=f"GradBoost (MAE {res['GradBoost + lags']:.1f})")
plt.title("SYNTHETIC demand forecast, last 180 days (held out)")
plt.xlabel("day"); plt.ylabel("units sold"); plt.legend(); plt.tight_layout()
plt.savefig("chart.png", dpi=110)
