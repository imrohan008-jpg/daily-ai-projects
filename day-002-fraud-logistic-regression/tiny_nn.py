"""Day 2, step 5: a tiny neural net FROM SCRATCH vs logistic regression. DATA IS SYNTHETIC.
Network: 4 inputs -> 8 hidden (ReLU) -> 1 output (sigmoid). Trained with backprop.
Same honest setup: threshold picked on validation, cost reported on test, 30 seeds.
"""
import numpy as np
from cost_threshold import make_data
from honest_eval import fit, cost, sig

def fit_nn(X, y, hidden=8, steps=1500, lr=0.05, seed=0):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, np.sqrt(2 / X.shape[1]), (X.shape[1], hidden)); b1 = np.zeros(hidden)
    W2 = rng.normal(0, np.sqrt(1 / hidden), hidden); b2 = 0.0
    sw = np.where(y == 1, (1 - y.mean()) / y.mean(), 1.0)   # same class weighting
    for _ in range(steps):
        h_pre = X @ W1 + b1; h = np.maximum(h_pre, 0)          # forward: hidden layer (ReLU)
        p = sig(h @ W2 + b2)                                    # forward: output probability
        d_out = (p - y) * sw / len(y)                           # backprop: output error
        d_h = np.outer(d_out, W2) * (h_pre > 0)                 # backprop through ReLU
        W2 -= lr * h.T @ d_out * 10; b2 -= lr * d_out.sum() * 10
        W1 -= lr * X.T @ d_h * 10;   b1 -= lr * d_h.sum(0) * 10
    return lambda Z: sig(np.maximum(Z @ W1 + b1, 0) @ W2 + b2)

def test_cost(predict_va, predict_te, y, va, te):
    ths = np.round(np.arange(0.05, 0.96, 0.05), 2)
    t = min(ths, key=lambda t: cost(predict_va, y[va], t))
    return cost(predict_te, y[te], t)

if __name__ == "__main__":
    lr_c, nn_c = [], []
    for seed in range(30):
        _, X4, y, idx = make_data(seed=seed)
        tr, va, te = idx[:3600], idx[3600:4800], idx[4800:]
        mu, sd = X4[tr].mean(0), X4[tr].std(0); Xs = (X4 - mu) / sd
        w, b = fit(Xs[tr], y[tr])
        lr_c.append(test_cost(sig(Xs[va] @ w + b), sig(Xs[te] @ w + b), y, va, te))
        net = fit_nn(Xs[tr], y[tr], seed=seed)
        nn_c.append(test_cost(net(Xs[va]), net(Xs[te]), y, va, te))

    lr_c, nn_c = np.array(lr_c), np.array(nn_c)
    print(f"Logistic regression  mean ${lr_c.mean():,.0f}")
    print(f"Tiny neural net      mean ${nn_c.mean():,.0f}  beats LR in {np.mean(nn_c < lr_c):.0%} of runs")
