"""Day 2: Fraud detection with logistic regression FROM SCRATCH (NumPy only).
DATA IS SYNTHETIC (generated here, not real transactions). Fraud is rare (~5%),
so we also learn why accuracy is a misleading metric and use precision/recall.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)  # fixed seed = reproducible results

# ---- 1. Make SYNTHETIC transactions -------------------------------------
n = 6000
is_fraud = rng.random(n) < 0.05                      # ~5% fraud
# Features: amount ($, log scale), hour of day, distance from home (km)
amount = np.where(is_fraud, rng.normal(5.2, 1.0, n), rng.normal(3.8, 0.9, n))  # log-dollars
night = np.where(is_fraud, rng.random(n) < 0.6, rng.random(n) < 0.15).astype(float)  # 1 = late night
dist = np.where(is_fraud, rng.exponential(120, n), rng.exponential(25, n))
X = np.column_stack([amount, night, np.log1p(dist)])
y = is_fraud.astype(float)

# ---- 2. Train/test split + standardize features -------------------------
idx = rng.permutation(n)
tr, te = idx[:4500], idx[4500:]
mu, sd = X[tr].mean(0), X[tr].std(0)                 # use TRAIN stats only
Xs = (X - mu) / sd
Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]

# ---- 3. Logistic regression ---------------------------------------------
def sigmoid(z):
    return 1 / (1 + np.exp(-z))                      # squashes any number into 0..1 (a probability)

w = np.zeros(Xtr.shape[1]); b = 0.0
# Fraud is rare, so weight fraud examples more (class weights) or the model ignores them.
pos_weight = (1 - ytr.mean()) / ytr.mean()
sample_w = np.where(ytr == 1, pos_weight, 1.0)
lr, losses = 0.1, []
for step in range(1500):
    p = sigmoid(Xtr @ w + b)                         # predicted fraud probability
    # cross-entropy loss: punishes confident wrong answers heavily
    loss = -np.mean(sample_w * (ytr * np.log(p + 1e-12) + (1 - ytr) * np.log(1 - p + 1e-12)))
    losses.append(loss)
    err = (p - ytr) * sample_w                       # gradient of loss wrt z (neat: p - y)
    w -= lr * (Xtr.T @ err) / len(ytr)               # gradient descent update
    b -= lr * err.mean()

# ---- 4. Evaluate ---------------------------------------------------------
def metrics(pred, true):
    tp = np.sum((pred == 1) & (true == 1)); fp = np.sum((pred == 1) & (true == 0))
    fn = np.sum((pred == 0) & (true == 1))
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-12)

p_te = sigmoid(Xte @ w + b)
pred = (p_te > 0.5).astype(float)
prec, rec, f1 = metrics(pred, yte)
acc = np.mean(pred == yte)
base_acc = np.mean(yte == 0)                         # "always say not fraud"
print(f"Weights (amount, night, distance): {np.round(w, 2)}")
print(f"Accuracy {acc:.3f} vs do-nothing baseline {base_acc:.3f}")
print(f"Fraud precision {prec:.2f}, recall {rec:.2f}, F1 {f1:.2f}")

# ---- 5. Threshold trade-off: the business decision ----------------------
ths = np.linspace(0.05, 0.95, 19)
P, R = [], []
for t in ths:
    pr, rc, _ = metrics((p_te > t).astype(float), yte)
    P.append(pr); R.append(rc)

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(losses); ax[0].set_title("Training loss (SYNTHETIC data)")
ax[0].set_xlabel("step"); ax[0].set_ylabel("cross-entropy")
ax[1].plot(ths, P, label="precision"); ax[1].plot(ths, R, label="recall")
ax[1].set_title("Threshold trade-off (SYNTHETIC)"); ax[1].set_xlabel("fraud threshold"); ax[1].legend()
plt.tight_layout(); plt.savefig("chart.png", dpi=110)
