"""
Day 001 - Grid Load Predictor: linear regression from scratch with gradient descent
-----------------------------------------------------------------------------------
Goal: predict a day's peak electricity load (MW) from the outdoor temperature (F),
using ONLY NumPy - no scikit-learn model. You write the learning loop yourself.

DATA NOTE: the data is SYNTHETIC (made up by a formula + random noise below).
It mimics the real pattern grid operators see (load rises on cold days for heating
and on hot days for AC), but the numbers are NOT real measurements.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")              # draw charts to a file, no screen needed
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)    # fixed seed -> same "random" data every run

# ---- 1. Make a synthetic year of data ---------------------------------------
n_days = 365
temp = rng.uniform(5, 100, n_days)                 # daily high temperature, F
# "True" hidden rule: a U-shape with its minimum near 62 F, plus noise
load = 900 + 0.35 * (temp - 62) ** 2 + rng.normal(0, 40, n_days)   # MW

# ---- 2. Build features ------------------------------------------------------
# Linear regression fits y = w1*x1 + w2*x2 + b. It's "linear" in the WEIGHTS,
# so we can still bend the line by giving it temp AND temp^2 as inputs.
X_raw = np.column_stack([temp, temp ** 2])          # shape (365, 2)

# Feature scaling: temp^2 is ~10,000 while temp is ~100. Without scaling,
# gradient descent zig-zags and needs a tiny learning rate. Standardize each
# column to mean 0, std 1 so both features are on the same footing.
mu, sigma = X_raw.mean(axis=0), X_raw.std(axis=0)
X = (X_raw - mu) / sigma
y = load

# Train/test split: learn on 80% of days, grade on the 20% it never saw
idx = rng.permutation(n_days)
train, test = idx[:292], idx[292:]
X_tr, y_tr, X_te, y_te = X[train], y[train], X[test], y[test]

# ---- 3. Gradient descent ----------------------------------------------------
# Loss = Mean Squared Error: MSE = mean((y_hat - y)^2)
# Gradients (from calculus - you know this from Calc BC!):
#   dMSE/dw = (2/n) * X^T (y_hat - y)      dMSE/db = (2/n) * sum(y_hat - y)
w = np.zeros(2)       # start knowing nothing
b = 0.0
lr = 0.3              # learning rate: how big a step downhill each time
history = []

for step in range(3000):
    y_hat = X_tr @ w + b                 # predictions for every training day
    error = y_hat - y_tr
    mse = np.mean(error ** 2)
    history.append(mse)
    grad_w = (2 / len(y_tr)) * X_tr.T @ error
    grad_b = (2 / len(y_tr)) * error.sum()
    w -= lr * grad_w                     # step opposite the gradient = downhill
    b -= lr * grad_b
    if step % 500 == 0:
        print(f"step {step:3d}  train MSE = {mse:10.1f}")

# ---- 4. Evaluate on unseen days ---------------------------------------------
def rmse(a, c):
    return np.sqrt(np.mean((a - c) ** 2))

pred_te = X_te @ w + b
baseline = np.full_like(y_te, y_tr.mean())   # dumb model: always guess the average
ss_res = np.sum((y_te - pred_te) ** 2)
ss_tot = np.sum((y_te - y_te.mean()) ** 2)
r2 = 1 - ss_res / ss_tot                     # R^2: share of variation explained

print(f"\nTest RMSE (our model):      {rmse(y_te, pred_te):6.1f} MW")
print(f"Test RMSE (guess the mean): {rmse(y_te, baseline):6.1f} MW")
print(f"Test R^2: {r2:.3f}")

# Sanity check: NumPy's exact least-squares answer should match ours
A = np.column_stack([X_tr, np.ones(len(X_tr))])
exact = np.linalg.lstsq(A, y_tr, rcond=None)[0]
print(f"Gradient descent w,b: {np.round(np.r_[w, b], 2)}")
print(f"Exact least squares:  {np.round(exact, 2)}")

# Use it: what load should the operator expect on a 15 F day and a 95 F day?
for t in (15, 62, 95):
    x = (np.array([t, t ** 2]) - mu) / sigma
    print(f"Predicted peak load at {t:3d} F: {x @ w + b:7.1f} MW")

# ---- 5. Chart ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
ax1.plot(history)
ax1.set_yscale("log"); ax1.set_title("Training loss falls as it learns")
ax1.set_xlabel("gradient descent step"); ax1.set_ylabel("MSE (log scale)")
ax2.scatter(temp, load, s=8, alpha=0.5, label="synthetic days")
grid_t = np.linspace(5, 100, 200)
grid_X = (np.column_stack([grid_t, grid_t ** 2]) - mu) / sigma
ax2.plot(grid_t, grid_X @ w + b, color="red", lw=2, label="learned curve")
ax2.set_title(f"Peak load vs temperature (test R² = {r2:.2f})")
ax2.set_xlabel("daily high temp (F)"); ax2.set_ylabel("peak load (MW)")
ax2.legend()
fig.suptitle("Day 001: Grid load regression from scratch (synthetic data)")
fig.tight_layout()
fig.savefig("chart.png", dpi=120)
print("Saved chart.png")
