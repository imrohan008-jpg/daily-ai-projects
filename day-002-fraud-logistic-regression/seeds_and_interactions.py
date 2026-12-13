"""Day 2, step 4: is the result real or luck? DATA IS SYNTHETIC.
One split = one roll of the dice. Repeat over 30 different random datasets/splits,
and test an INTERACTION feature (big amount AND late night together).
"""
import numpy as np
from cost_threshold import make_data
from honest_eval import fit, cost, sig

def test_cost(X, y, idx):
    tr, va, te = idx[:3600], idx[3600:4800], idx[4800:]
    mu, sd = X[tr].mean(0), X[tr].std(0); Xs = (X - mu) / sd
    w, b = fit(Xs[tr], y[tr])
    pv, pt = sig(Xs[va] @ w + b), sig(Xs[te] @ w + b)
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    t = min(ths, key=lambda t: cost(pv, y[va], t))       # threshold from validation only
    return cost(pt, y[te], t)

res = {"3 features": [], "4 features": [], "4 + amount x night": []}
for seed in range(30):
    X3, X4, y, idx = make_data(seed=seed)
    X5 = np.column_stack([X4, X4[:, 0] * X4[:, 1]])     # interaction: log-amount * night
    for name, X in zip(res, [X3, X4, X5]):
        res[name].append(test_cost(X, y, idx))

base = np.array(res["3 features"])
for name, c in res.items():
    c = np.array(c)
    wins = np.mean(c < base) if name != "3 features" else float("nan")
    print(f"{name:20s} mean ${c.mean():,.0f}  (std ${c.std():,.0f}, range ${c.min():,}-${c.max():,})"
          + ("" if np.isnan(wins) else f"  beats 3-feature in {wins:.0%} of runs"))
