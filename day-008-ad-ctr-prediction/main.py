"""Day 8: Ad click-through-rate (CTR) prediction with categorical features.
DATA IS SYNTHETIC (generated below), so results are a teaching demo, not real-world numbers.

Idea: ads data is mostly CATEGORIES (device, hour, ad category, placement), not numbers.
We one-hot encode them, then show that adding FEATURE CROSSES (pairs like
device x ad_category) lets a simple linear model capture interactions.
Metrics: log loss (are the probabilities calibrated?) and AUC (is the ranking good?).
Baseline: predict the average click rate for everyone.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

rng = np.random.default_rng(0)   # fixed seed = reproducible
N = 60000

# ---- 1. Make synthetic impressions ----------------------------------------
device = rng.integers(0, 3, N)      # 0 phone, 1 desktop, 2 tablet
hour = rng.integers(0, 24, N) // 6  # 4 time-of-day buckets
adcat = rng.integers(0, 6, N)       # 6 ad categories
slot = rng.integers(0, 4, N)        # 4 page placements

# True click probability: base effects PLUS a hidden interaction
# (e.g. game ads work great on phones but poorly on desktop).
logit = (-3.2
         + np.array([0.2, -0.1, 0.0])[device]
         + np.array([-0.2, 0.0, 0.3, 0.1])[hour]
         + np.array([0.0, 0.3, -0.2, 0.1, 0.4, -0.3])[adcat]
         + np.array([0.5, 0.0, -0.3, -0.5])[slot])
logit += 1.2 * ((device == 0) & (adcat == 4)) - 1.0 * ((device == 1) & (adcat == 4))
logit += 0.9 * ((hour == 2) & (slot == 0))
p_true = 1 / (1 + np.exp(-logit))
click = (rng.random(N) < p_true).astype(int)
print(f"overall CTR: {click.mean():.4f}")

X_cat = np.column_stack([device, hour, adcat, slot])

# ---- 2. Time-ordered style split: train / test ----------------------------
split = int(0.7 * N)
tr, te = slice(0, split), slice(split, N)

def one_hot(X_cat, crosses):
    """Build features: one-hot of each column, plus one-hot of each crossed pair."""
    cols = [X_cat[:, i].astype(str) for i in range(X_cat.shape[1])]
    for a, b in crosses:  # a cross is just the two values glued together
        cols.append(np.char.add(np.char.add(X_cat[:, a].astype(str), "_"), X_cat[:, b].astype(str)))
    return np.column_stack(cols)

def run(crosses):
    raw = one_hot(X_cat, crosses)
    enc = OneHotEncoder(handle_unknown="ignore")
    Xtr = enc.fit_transform(raw[tr])      # learn categories on TRAIN only
    Xte = enc.transform(raw[te])
    model = LogisticRegression(max_iter=2000).fit(Xtr, click[tr])
    p = model.predict_proba(Xte)[:, 1]
    return p, log_loss(click[te], p), roc_auc_score(click[te], p)

# ---- 3. Compare models -----------------------------------------------------
base_p = np.full(te.stop - te.start, click[tr].mean())  # baseline: average CTR
base_ll = log_loss(click[te], base_p)
print(f"baseline (avg CTR)     logloss {base_ll:.4f}  AUC 0.500")

results = {"baseline": (base_ll, 0.5)}
for name, crosses in [("one-hot only", []),
                      ("+ all pair crosses", [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)])]:
    p, ll, auc = run(crosses)
    results[name] = (ll, auc)
    print(f"{name:22s} logloss {ll:.4f}  AUC {auc:.3f}")
    last_p = p

# Oracle: the true probabilities (best any model could do on this data)
print(f"oracle (true probs)    logloss {log_loss(click[te], p_true[te]):.4f}  "
      f"AUC {roc_auc_score(click[te], p_true[te]):.3f}")

# ---- 4. Calibration check: predicted vs actual CTR in 8 buckets -----------
order = np.argsort(last_p)
buckets = np.array_split(order, 8)
pred = [last_p[b].mean() for b in buckets]
act = [click[te][b].mean() for b in buckets]

fig, ax = plt.subplots(1, 2, figsize=(10, 4))
names = list(results)
ax[0].bar(names, [results[n][0] for n in names], color=["gray", "tab:blue", "tab:green"])
ax[0].set_title("Test log loss (lower is better)\nSYNTHETIC ad data")
ax[0].tick_params(axis="x", labelsize=8)
ax[1].plot(pred, act, "o-", label="model")
ax[1].plot([0, max(pred)], [0, max(pred)], "k--", label="perfect")
ax[1].set_xlabel("predicted CTR"); ax[1].set_ylabel("actual CTR")
ax[1].set_title("Calibration (+crosses), SYNTHETIC"); ax[1].legend()
plt.tight_layout(); plt.savefig("chart.png", dpi=110)
