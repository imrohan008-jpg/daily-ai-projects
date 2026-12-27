"""Day 7 follow-up: is Isolation Forest really better than Mahalanobis?
Repeat the whole experiment over seeds 0-19 (new train/test split, new anomaly sample,
new forest each time) at two anomaly rates: 5% and 1%."""
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

X, y = load_breast_cancer(return_X_y=True); y = 1 - y
Xn, Xa = X[y == 0], X[y == 1]

def run(seed, rate):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(Xn)); cut = int(0.6 * len(Xn))
    Xtr, Xte_n = Xn[idx[:cut]], Xn[idx[cut:]]
    n_a = max(1, int(round(len(Xte_n) * rate / (1 - rate))))
    Xte = np.vstack([Xte_n, Xa[rng.permutation(len(Xa))[:n_a]]])
    yte = np.r_[np.zeros(len(Xte_n)), np.ones(n_a)]
    sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    inv = np.linalg.inv(np.cov(Ztr, rowvar=False) + 1e-3 * np.eye(Ztr.shape[1]))
    d = Zte - Ztr.mean(0)
    s = {"Z-score": np.abs(Zte).mean(1),
         "Mahalanobis": np.sqrt(np.einsum("ij,jk,ik->i", d, inv, d)),
         "IsolationForest": -IsolationForest(n_estimators=300, random_state=seed).fit(Ztr).score_samples(Zte),
         "Random": rng.random(len(yte))}
    return {k: roc_auc_score(yte, v) for k, v in s.items()}, n_a

for rate in (0.05, 0.01):
    res = [run(s, rate) for s in range(20)]
    n_a = res[0][1]; R = {k: np.array([r[0][k] for r in res]) for k in res[0][0]}
    print(f"\n=== {rate:.0%} anomalies ({n_a} per test set), 20 seeds ===")
    for k, v in R.items():
        print(f"{k:16s} mean AUC {v.mean():.3f}  sd {v.std():.3f}  range {v.min():.3f}-{v.max():.3f}")
    diff = R["IsolationForest"] - R["Mahalanobis"]
    print(f"IF minus Mahalanobis: mean {diff.mean():+.3f}, IF wins {int((diff>0).sum())}/20 seeds")
