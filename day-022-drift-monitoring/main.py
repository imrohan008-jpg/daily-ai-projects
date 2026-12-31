"""Day 22: Model monitoring - detect data drift (PSI) and retrain automatically.

DATA: SYNTHETIC (generated below). A fraud-style classifier is trained on
"month 0" data, then customer behavior slowly shifts each month (drift).
We compare three policies on the held-out data of each month:
  1. never retrain  2. retrain on a fixed calendar  3. retrain only when drift is detected
PSI (Population Stability Index) is the standard industry drift score:
PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 significant shift.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(0)
N = 4000  # rows per month

def make_month(m):
    """Generate one month of SYNTHETIC data. Inputs drift and so does the
    true rule (concept drift): feature 2 gradually becomes more important
    and feature 0's average shifts upward."""
    X = rng.normal(0, 1, (N, 3))
    X[:, 0] += 0.25 * m                      # covariate drift (inputs move)
    w = np.array([1.5 - 0.15 * m, 0.8, 0.0 + 0.3 * m])  # concept drift (rule changes)
    p = 1 / (1 + np.exp(-(X @ w - 1.0)))
    y = (rng.random(N) < p).astype(int)
    return X, y

def psi(ref, cur, bins=10):
    """PSI for one feature: compare the share of rows in each reference-quantile bin."""
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, edges)[0] / len(ref)
    b = np.histogram(cur, edges)[0] / len(cur)
    a, b = np.clip(a, 1e-4, None), np.clip(b, 1e-4, None)  # avoid log(0)
    return float(np.sum((b - a) * np.log(b / a)))

months = 12
data = [make_month(m) for m in range(months)]
# Fresh test sets from the same month's distribution, never used for training.
tests = [make_month(m) for m in range(months)]

def fit(X, y):
    return LogisticRegression(max_iter=500).fit(X, y)

never = fit(*data[0])
calendar = never
drift_model = never
ref_X = data[0][0]        # reference window = data the drift model was trained on
res = {"never": [], "calendar": [], "drift": []}
psis, retrain_months = [], []

for m in range(months):
    Xt, yt = tests[m]
    # Monitoring step: max PSI over features on this month's incoming data.
    score = max(psi(ref_X[:, j], data[m][0][:, j]) for j in range(3))
    psis.append(score)
    if m > 0:
        # Calendar policy: retrain every 4 months using last month's labeled data.
        if m % 4 == 0:
            calendar = fit(*data[m - 1])
        # Drift policy: retrain only if PSI > 0.25 (labels from last month).
        if score > 0.25:
            drift_model = fit(*data[m - 1])
            ref_X = data[m][0]
            retrain_months.append(m)
    for name, mod in [("never", never), ("calendar", calendar), ("drift", drift_model)]:
        res[name].append(roc_auc_score(yt, mod.predict_proba(Xt)[:, 1]))

print("PSI by month:", np.round(psis, 2))
print("Drift-triggered retrains at months:", retrain_months)
for k, v in res.items():
    print(f"{k:9s} mean AUC {np.mean(v):.3f}  last-6-months AUC {np.mean(v[-6:]):.3f}")
print("Retrain counts -> calendar:", (months - 1) // 4, " drift:", len(retrain_months))

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for k, v in res.items():
    ax[0].plot(v, marker="o", label=k)
ax[0].set(title="SYNTHETIC data: AUC on each month's held-out test", xlabel="month", ylabel="AUC")
ax[0].legend()
ax[1].bar(range(months), psis)
ax[1].axhline(0.25, color="r", ls="--", label="retrain threshold")
ax[1].set(title="Drift score (max PSI vs reference)", xlabel="month")
ax[1].legend()
plt.tight_layout()
plt.savefig("chart.png", dpi=110)
