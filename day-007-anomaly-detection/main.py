"""Day 7: Anomaly detection (unsupervised) - REAL data: sklearn breast-cancer dataset.

Story: fraud / fault / abuse teams rarely have many labeled bad examples.
So we train WITHOUT labels on mostly-normal data and rank new items by "weirdness".
Setup: benign tumors = "normal"; malignant = "anomalies", subsampled to ~5% of the
test set so they are rare, like fraud. Labels are used ONLY to score, never to train.
Baseline: random scores (AUC 0.5). Metric: ROC-AUC and precision in the top 10% flagged.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve

rng = np.random.default_rng(0)
X, y = load_breast_cancer(return_X_y=True)
y = 1 - y                      # in sklearn 0 = malignant; make 1 = anomaly (malignant)
Xn, Xa = X[y == 0], X[y == 1]  # normal (357), anomalies (212)

# Split normal data: 60% train (no labels used), 40% test.
idx = rng.permutation(len(Xn)); cut = int(0.6 * len(Xn))
X_train, X_test_n = Xn[idx[:cut]], Xn[idx[cut:]]
# Keep only ~5% anomalies in the test set so they are rare.
n_anom = int(round(len(X_test_n) * 0.05 / 0.95))
X_test_a = Xa[rng.permutation(len(Xa))[:n_anom]]
X_test = np.vstack([X_test_n, X_test_a])
y_test = np.r_[np.zeros(len(X_test_n)), np.ones(len(X_test_a))]
print(f"train {len(X_train)} normal | test {len(X_test_n)} normal + {n_anom} anomalies")

# Scale using TRAIN statistics only (never peek at test).
sc = StandardScaler().fit(X_train)
Ztr, Zte = sc.transform(X_train), sc.transform(X_test)

# --- Method 1: z-score distance from scratch ---
# Score = how many standard deviations a row is from normal, summed over features.
# Simple, but treats every feature as independent.
score_z = np.abs(Zte).mean(axis=1)

# --- Method 2: Mahalanobis distance from scratch ---
# Accounts for correlations between features (a big tumor has big radius AND area;
# being big in both is normal, but big radius with small area is weird).
mu = Ztr.mean(axis=0)
cov = np.cov(Ztr, rowvar=False) + 1e-3 * np.eye(Ztr.shape[1])  # tiny ridge keeps it invertible
inv = np.linalg.inv(cov)
d = Zte - mu
score_m = np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d))

# --- Method 3: Isolation Forest ---
# Random trees split features randomly; weird points get isolated in few splits.
iso = IsolationForest(n_estimators=300, random_state=0).fit(Ztr)
score_i = -iso.score_samples(Zte)  # higher = weirder

score_r = rng.random(len(y_test))  # baseline: random

def top10_precision(s):
    k = int(0.10 * len(s))            # flag the 10% most suspicious
    top = np.argsort(-s)[:k]
    return y_test[top].mean()

results = {}
for name, s in [("Random", score_r), ("Z-score", score_z),
                ("Mahalanobis", score_m), ("IsolationForest", score_i)]:
    results[name] = (roc_auc_score(y_test, s), top10_precision(s))
    print(f"{name:16s} AUC {results[name][0]:.3f} | precision in top 10% {results[name][1]:.2f}")
print(f"(anomaly base rate {y_test.mean():.3f})")

# Chart: ROC curves
plt.figure(figsize=(6, 5))
for name, s in [("Random", score_r), ("Z-score", score_z),
                ("Mahalanobis", score_m), ("IsolationForest", score_i)]:
    fpr, tpr, _ = roc_curve(y_test, s)
    plt.plot(fpr, tpr, label=f"{name} (AUC {results[name][0]:.2f})")
plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("Unsupervised anomaly detection (REAL breast-cancer data)")
plt.legend(); plt.tight_layout(); plt.savefig("chart.png", dpi=120)
