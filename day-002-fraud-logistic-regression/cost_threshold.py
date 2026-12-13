"""Day 2 extension: cost-based threshold + a 4th feature. DATA IS SYNTHETIC.
Missed fraud (false negative) costs $200; a false alarm (false positive) costs $5.
"""
import numpy as np

COST_FN, COST_FP = 200, 5

def make_data(seed=42, n=6000):
    rng = np.random.default_rng(seed)
    f = rng.random(n) < 0.05
    amount = np.where(f, rng.normal(5.2, 1.0, n), rng.normal(3.8, 0.9, n))
    night = np.where(f, rng.random(n) < 0.6, rng.random(n) < 0.15).astype(float)
    dist = np.where(f, rng.exponential(120, n), rng.exponential(25, n))
    # NEW 4th feature: is this a merchant the card has never used before?
    new_merchant = np.where(f, rng.random(n) < 0.7, rng.random(n) < 0.2).astype(float)
    X3 = np.column_stack([amount, night, np.log1p(dist)])
    X4 = np.column_stack([X3, new_merchant])
    return X3, X4, f.astype(float), rng.permutation(n)

def train_eval(X, y, idx):
    tr, te = idx[:4500], idx[4500:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    Xs = (X - mu) / sd
    Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]
    sig = lambda z: 1 / (1 + np.exp(-z))
    w, b = np.zeros(X.shape[1]), 0.0
    sw = np.where(ytr == 1, (1 - ytr.mean()) / ytr.mean(), 1.0)
    for _ in range(1500):
        err = (sig(Xtr @ w + b) - ytr) * sw
        w -= 0.1 * Xtr.T @ err / len(ytr); b -= 0.1 * err.mean()
    return sig(Xte @ w + b), yte

def cost_sweep(p, y):
    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.05), 2):
        pred = p > t
        fn = np.sum(~pred & (y == 1)); fp = np.sum(pred & (y == 0)); tp = np.sum(pred & (y == 1))
        rows.append((t, fn * COST_FN + fp * COST_FP, fn, fp, tp))
    return rows

if __name__ == "__main__":
    X3, X4, y, idx = make_data()
    do_nothing = int(y[idx[4500:]].sum() * COST_FN)
    print(f"Do-nothing cost (never flag): ${do_nothing:,}")
    for name, X in [("3 features", X3), ("4 features (+new merchant)", X4)]:
        p, yte = train_eval(X, y, idx)
        rows = cost_sweep(p, yte)
        best = min(rows, key=lambda r: r[1])
        at50 = [r for r in rows if r[0] == 0.5][0]
        print(f"\n{name}")
        print(f"  threshold 0.50: cost ${at50[1]:,}  (missed {at50[2]}, false alarms {at50[3]})")
        print(f"  BEST threshold {best[0]:.2f}: cost ${best[1]:,}  (caught {best[4]}, missed {best[2]}, false alarms {best[3]})")
