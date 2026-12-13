"""Day 2, step 7: a decision tree FROM SCRATCH on the two-face fraud data. DATA IS SYNTHETIC.
A tree asks yes/no questions ("amount < 2.1?") and splits until groups are mostly
fraud or mostly not. It can carve out "tiny amount" AND "huge amount" as separate
branches, so it handles the card-testing pattern that logistic regression misses.
"""
import numpy as np
from honest_eval import fit, sig
from tiny_nn import fit_nn, test_cost
from card_testing_nn import make_two_face_data

def gini(y, w):                                   # weighted impurity: 0 = pure group
    tot = w.sum()
    if tot == 0: return 0.0
    p = (w * y).sum() / tot
    return 2 * p * (1 - p)

def build(X, y, w, depth, min_leaf=20):
    leaf = (w * y).sum() / w.sum()                # weighted fraud rate = "probability"
    if depth == 0 or len(y) < 2 * min_leaf or leaf in (0, 1):
        return leaf
    best = None
    for j in range(X.shape[1]):                   # try every feature...
        for t in np.unique(np.quantile(X[:, j], np.linspace(0.05, 0.95, 19))):  # ...and cut point
            L = X[:, j] <= t
            if L.sum() < min_leaf or (~L).sum() < min_leaf: continue
            score = w[L].sum() * gini(y[L], w[L]) + w[~L].sum() * gini(y[~L], w[~L])
            if best is None or score < best[0]: best = (score, j, t, L)
    if best is None: return leaf
    _, j, t, L = best
    return (j, t, build(X[L], y[L], w[L], depth - 1), build(X[~L], y[~L], w[~L], depth - 1))

def predict(node, X):
    if not isinstance(node, tuple): return np.full(len(X), node)
    j, t, left, right = node
    out = np.empty(len(X)); L = X[:, j] <= t
    out[L] = predict(left, X[L]); out[~L] = predict(right, X[~L])
    return out

if __name__ == "__main__":
    res = {"Logistic regression": [], "Tiny neural net": [], "Decision tree (depth 4)": []}
    for seed in range(30):
        X, y, idx = make_two_face_data(seed)
        tr, va, te = idx[:3600], idx[3600:4800], idx[4800:]
        mu, sd = X[tr].mean(0), X[tr].std(0); Xs = (X - mu) / sd
        w, b = fit(Xs[tr], y[tr])
        res["Logistic regression"].append(test_cost(sig(Xs[va] @ w + b), sig(Xs[te] @ w + b), y, va, te))
        net = fit_nn(Xs[tr], y[tr], hidden=8, steps=3000, seed=seed)
        res["Tiny neural net"].append(test_cost(net(Xs[va]), net(Xs[te]), y, va, te))
        sw = np.where(y[tr] == 1, (1 - y[tr].mean()) / y[tr].mean(), 1.0)   # same class weighting
        tree = build(X[tr], y[tr], sw, depth=4)
        res["Decision tree (depth 4)"].append(test_cost(predict(tree, X[va]), predict(tree, X[te]), y, va, te))
    nn = np.array(res["Tiny neural net"])
    for k, v in res.items():
        v = np.array(v)
        extra = "" if k == "Tiny neural net" else f"  beats NN in {np.mean(v < nn):.0%}"
        print(f"{k:25s} mean ${v.mean():,.0f}  (std ${v.std():,.0f}){extra}")
    X, y, idx = make_two_face_data(0); tr = idx[:3600]
    sw = np.where(y[tr] == 1, (1 - y[tr].mean()) / y[tr].mean(), 1.0)
    print("Seed-0 tree root:", build(X[tr], y[tr], sw, depth=1))
