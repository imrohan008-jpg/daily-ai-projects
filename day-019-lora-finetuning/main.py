"""Day 19: LoRA-style fine-tuning from scratch (NumPy).
Concept: take a PRETRAINED model, freeze its weights, and learn only a small
low-rank update  W' = W + B @ A  (rank r). This is how LLMs are adapted cheaply (LoRA).
Data: REAL sklearn digits. The "new domain" is SIMULATED: a fixed low-rank pixel
distortion is applied to the images (synthetic shift), and only 150 labeled
distorted images are available for fine-tuning.
Compare on held-out distorted images: frozen model, full fine-tune, LoRA.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
X = X / 16.0                       # scale pixels to 0..1
X = X - X.mean(0)                  # center
idx = rng.permutation(len(X)); X, y = X[idx], y[idx]
# Split: source (pretraining) / target pool / target test
Xs, ys = X[:900], y[:900]
Xt_pool, yt_pool = X[900:1200], y[900:1200]
Xt_test, yt_test = X[1200:], y[1200:]

# --- Simulated domain shift: inputs get mixed by M = I + strong rank-3 matrix ---
U = rng.normal(size=(64, 3)); V = rng.normal(size=(64, 3))
M = np.eye(64) + 0.6 * (U @ V.T) / np.sqrt(64) * 2
def shift(Z): return Z @ M
Xt_pool, Xt_test = shift(Xt_pool), shift(Xt_test)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def onehot(v): return np.eye(10)[v]
def acc(p, t): return float((p.argmax(1) == t).mean())

# --- Model: one hidden layer, h = relu(x W1 + b1), out = softmax(h W2 + b2) ---
def forward(X, P, A=None, B=None):
    W1 = P["W1"] + (A @ B if A is not None else 0)   # LoRA: add low-rank update
    h = np.maximum(0, X @ W1 + P["b1"])
    return h, softmax(h @ P["W2"] + P["b2"])

def train(Xtr, ytr, P, steps, lr, mode="all", r=3):
    """mode: 'all' trains every weight; 'lora' trains only A (64xr) and B (rxH)."""
    P = {k: v.copy() for k, v in P.items()}
    A = B = None
    if mode == "lora":
        A = rng.normal(0, 0.1, (64, r)); B = np.zeros((r, 64))  # B=0 so start == pretrained
    n = len(Xtr); Y = onehot(ytr)
    for _ in range(steps):
        h, p = forward(Xtr, P, A, B)
        d = (p - Y) / n                          # gradient of cross-entropy wrt logits
        dh = (d @ P["W2"].T) * (h > 0)           # backprop through ReLU
        gW1 = Xtr.T @ dh
        if mode == "all":
            P["W2"] -= lr * h.T @ d; P["b2"] -= lr * d.sum(0)
            P["W1"] -= lr * gW1;     P["b1"] -= lr * dh.sum(0)
        else:                                     # only A and B move; pretrained W frozen
            gA = gW1 @ B.T; gB = A.T @ gW1
            A -= lr * gA; B -= lr * gB
    return P, A, B

# --- 1. Pretrain on clean source images ---
P = {"W1": rng.normal(0, 0.2, (64, 64)), "b1": np.zeros(64),
     "W2": rng.normal(0, 0.2, (64, 10)), "b2": np.zeros(10)}
P, _, _ = train(Xs, ys, P, 1500, 0.5)
print("source-domain accuracy (train):", acc(forward(Xs, P)[1], ys))
frozen = acc(forward(Xt_test, P)[1], yt_test)
print("frozen pretrained on shifted test:", round(frozen, 3))

# --- 2. Fine-tune with different amounts of labeled target data ---
sizes = [30, 60, 100, 150]
res = {"full": [], "lora": []}
for n in sizes:
    Xa, ya = Xt_pool[:n], yt_pool[:n]
    Pf, _, _ = train(Xa, ya, P, 400, 0.3, "all")
    res["full"].append(acc(forward(Xt_test, Pf)[1], yt_test))
    Pl, A, B = train(Xa, ya, P, 400, 0.3, "lora", r=3)
    res["lora"].append(acc(forward(Xt_test, Pl, A, B)[1], yt_test))
    print(f"n={n}: full FT {res['full'][-1]:.3f} ({64*64+64+640+10} params) | "
          f"LoRA r=3 {res['lora'][-1]:.3f} ({64*3+3*64} params)")

plt.figure(figsize=(6, 4))
plt.axhline(frozen, color="gray", ls="--", label="frozen pretrained")
plt.plot(sizes, res["full"], "o-", label="full fine-tune (4,810 params)")
plt.plot(sizes, res["lora"], "s-", label="LoRA rank 3 (384 params)")
plt.xlabel("labeled target examples"); plt.ylabel("held-out accuracy")
plt.title("LoRA fine-tuning on shifted REAL digits (shift simulated)")
plt.legend(); plt.tight_layout(); plt.savefig("chart.png", dpi=120)
