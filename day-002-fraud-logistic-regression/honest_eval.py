"""Day 2, step 3: honest evaluation. DATA IS SYNTHETIC.
Last step picked the threshold ON the test set, which quietly cheats (leakage).
Fix: train / validation / test. Pick threshold on validation, report cost on test once.
Then: which feature earns its keep? (drop-one ablation)
"""
import numpy as np
from cost_threshold import make_data, COST_FN, COST_FP

sig = lambda z: 1 / (1 + np.exp(-z))

def fit(Xtr, ytr):
    w, b = np.zeros(Xtr.shape[1]), 0.0
    sw = np.where(ytr == 1, (1 - ytr.mean()) / ytr.mean(), 1.0)
    for _ in range(1500):
        err = (sig(Xtr @ w + b) - ytr) * sw
        w -= 0.1 * Xtr.T @ err / len(ytr); b -= 0.1 * err.mean()
    return w, b

def cost(p, y, t):
    pred = p > t
    return int(np.sum(~pred & (y == 1)) * COST_FN + np.sum(pred & (y == 0)) * COST_FP)

def run(X, y, idx, label):
    tr, va, te = idx[:3600], idx[3600:4800], idx[4800:]      # 60 / 20 / 20
    mu, sd = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mu) / sd
    w, b = fit(Xs[tr], y[tr])
    pv, pt = sig(Xs[va] @ w + b), sig(Xs[te] @ w + b)
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    t_best = min(ths, key=lambda t: cost(pv, y[va], t))     # chosen WITHOUT seeing test
    t_peek = min(ths, key=lambda t: cost(pt, y[te], t))     # the cheating version
    print(f"{label:28s} val-picked t={t_best:.2f} -> test ${cost(pt, y[te], t_best):,} | "
          f"peeked t={t_peek:.2f} -> ${cost(pt, y[te], t_peek):,}")
    return cost(pt, y[te], t_best)

if __name__ == "__main__":
    X3, X4, y, idx = make_data()
    print(f"Test fraud cases: {int(y[idx[4800:]].sum())}, never-flag cost ${int(y[idx[4800:]].sum())*COST_FN:,}\n")
    full = run(X4, y, idx, "all 4 features")
    print("\nDrop-one ablation (how much worse without each feature):")
    for i, name in enumerate(["amount", "late night", "distance", "new merchant"]):
        c = run(np.delete(X4, i, axis=1), y, idx, f"without {name}")
        print(f"{'':28s} -> {name} is worth ${c - full:,} on this test set")
