"""Day 2, step 6: when does a neural net BEAT logistic regression? DATA IS SYNTHETIC.
Real fraud has two faces. 60% is "big spend" (large amount, far away).
40% is "card testing": crooks make TINY late-night purchases at new merchants to
check a stolen card works. Amount now points BOTH ways (huge OR tiny = risky),
which a straight-line model (logistic regression) cannot express. A hidden layer can.
"""
import numpy as np
from honest_eval import fit, cost, sig
from tiny_nn import fit_nn, test_cost

def make_two_face_data(seed, n=6000):
    rng = np.random.default_rng(seed)
    f = rng.random(n) < 0.05
    test = f & (rng.random(n) < 0.4)              # card-testing slice of fraud
    big = f & ~test
    amount = np.where(big, rng.normal(5.2, 1.0, n),
             np.where(test, rng.normal(1.2, 0.5, n), rng.normal(3.8, 0.9, n)))  # log-dollars
    night = np.where(test, rng.random(n) < 0.8, np.where(big, rng.random(n) < 0.5, rng.random(n) < 0.15)).astype(float)
    dist = np.where(big, rng.exponential(120, n), rng.exponential(25, n))
    new_m = np.where(f, rng.random(n) < 0.75, rng.random(n) < 0.2).astype(float)
    X = np.column_stack([amount, night, np.log1p(dist), new_m])
    return X, f.astype(float), rng.permutation(n)

if __name__ == "__main__":
    lr_c, nn_c, base = [], [], []
    for seed in range(30):
        X, y, idx = make_two_face_data(seed)
        tr, va, te = idx[:3600], idx[3600:4800], idx[4800:]
        mu, sd = X[tr].mean(0), X[tr].std(0); Xs = (X - mu) / sd
        w, b = fit(Xs[tr], y[tr])
        lr_c.append(test_cost(sig(Xs[va] @ w + b), sig(Xs[te] @ w + b), y, va, te))
        net = fit_nn(Xs[tr], y[tr], hidden=8, steps=3000, seed=seed)
        nn_c.append(test_cost(net(Xs[va]), net(Xs[te]), y, va, te))
        base.append(int(y[te].sum()) * 200)            # do nothing: pay for every fraud

    lr_c, nn_c = np.array(lr_c), np.array(nn_c)
    print(f"Do nothing           mean ${np.mean(base):,.0f}")
    print(f"Logistic regression  mean ${lr_c.mean():,.0f}")
    print(f"Tiny neural net      mean ${nn_c.mean():,.0f}  beats LR in {np.mean(nn_c < lr_c):.0%} of runs")
