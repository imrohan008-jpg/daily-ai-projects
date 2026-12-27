"""Part 1: reproduce ERM vs. loss-shaping constraints on ETTh1 (multivariate, 7 channels).

Protocol (follows the paper and the official repo, scaled down for a CPU):
- ETTh1 from https://github.com/zhouhaoyi/ETDataset, standard 12/4/4-month train/val/test borders
  and train-set StandardScaler (identical to data_provider/data_loader.py in the official code).
- Input window 96, horizons 96 and 336, rolling windows.
- ERM: mean MSE over the window, early stopping (patience 3) on val MSE, max 10 epochs.
- Constrained: constant cap eps on every step, primal-dual, dual_lr 0.01, dual_init 1.0,
  10 full epochs. eps grid = 25/50/75th percentiles of the ERM model's per-step train and val MSE
  (6 values, as in the paper's Appendix C); the cap with the best val MSE is reported.
Each run is cached to results/ett/<tag>.json so the sweep can be resumed.
Usage: python src/repro_ett.py <model> <pred_len> <seed>
"""
import json, os, sys, time
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, TensorDataset
sys.path.insert(0, os.path.dirname(__file__))
from loss_shaping import train, evaluate
from models import DLinear, PatchTSTLite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "ett"); os.makedirs(OUT, exist_ok=True)
SEQ = 96
BUDGET = float(os.environ.get("TIME_BUDGET", "1e9"))  # seconds per call; resume via checkpoint
torch.set_num_threads(int(os.environ.get("THREADS", "1")))


class Paused(Exception):
    """Raised when the time budget ran out; the checkpoint lets the next call continue."""


_DATA = {}


def windows(a, lo, hi, pl):
    xs = np.lib.stride_tricks.sliding_window_view(a[lo:hi], SEQ + pl, axis=0)  # N,C,SEQ+pl
    xs = np.ascontiguousarray(xs.transpose(0, 2, 1)).astype(np.float32)
    return torch.from_numpy(xs[:, :SEQ]), torch.from_numpy(xs[:, SEQ:])


def data(pl):
    df = pd.read_csv(os.path.join(ROOT, "data", "ETTh1.csv"))
    a = df.drop(columns="date").values.astype(np.float64)
    b1 = [0, 12 * 30 * 24 - SEQ, 12 * 30 * 24 + 4 * 30 * 24 - SEQ]
    b2 = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
    mu, sd = a[: b2[0]].mean(0), a[: b2[0]].std(0)
    a = (a - mu) / sd
    return [windows(a, b1[k], b2[k], pl) for k in range(3)]


def make(model, pl):
    return DLinear(SEQ, pl) if model == "dlinear" else PatchTSTLite(SEQ, pl)


HP = {"dlinear": dict(lr=5e-3, bs=32), "patchtst": dict(lr=1e-3, bs=128)}


def run(model, pl, seed, eps_val=None, tag=None):
    path = os.path.join(OUT, f"{tag}.json")
    if os.path.exists(path):
        return json.load(open(path))
    if pl not in _DATA:
        _DATA[pl] = data(pl)
    (xtr, ytr), (xva, yva), (xte, yte) = _DATA[pl]
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(TensorDataset(xtr, ytr), batch_size=HP[model]["bs"], shuffle=True, generator=g)
    vl = DataLoader(TensorDataset(xva, yva), batch_size=512)
    te = DataLoader(TensorDataset(xte, yte), batch_size=512)
    trl = DataLoader(TensorDataset(xtr, ytr), batch_size=512)
    torch.manual_seed(seed)
    m = make(model, pl)
    eps = None if eps_val is None else torch.full((pl,), float(eps_val))
    t0 = time.time()
    full = tag.endswith("erm10")  # ablation: ERM for the same 10 full epochs, no early stopping
    m, h = train(m, tl, vl, eps=eps, epochs=10, lr=HP[model]["lr"], seed=seed,
                 patience=10 ** 6 if full else 3, restore_best=not full,
                 ckpt=os.path.join(OUT, f"{tag}.ckpt"), time_budget=BUDGET)
    if not h["done"]:
        raise Paused(tag)
    tr_s, _ = evaluate(m, trl); va_s, _ = evaluate(m, vl); te_s, _ = evaluate(m, te)
    r = dict(model=model, pred_len=pl, seed=seed, eps=eps_val, epochs=h["epochs_run"], secs=time.time() - t0,
             train_step=tr_s.tolist(), val_step=va_s.tolist(), test_step=te_s.tolist(),
             lam=None if h["lam"] is None else h["lam"].tolist())
    json.dump(r, open(path, "w"))
    return r


if __name__ == "__main__":
    model, pl, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    only = sys.argv[4] if len(sys.argv) > 4 else "all"  # 'erm', 'erm10', or index 0-5 of the eps grid
    erm = run(model, pl, seed, tag=f"{model}_{pl}_s{seed}_erm")
    print(f"ERM test {np.mean(erm['test_step']):.4f} ({erm['secs']:.0f}s)")
    if only == "erm":
        sys.exit()
    if only == "erm10":
        r = run(model, pl, seed, tag=f"{model}_{pl}_s{seed}_erm10")
        print(f"ERM-10ep test {np.mean(r['test_step']):.4f} ({r['secs']:.0f}s)"); sys.exit()
    grid = [float(np.percentile(erm[k], q)) for k in ("train_step", "val_step") for q in (25, 50, 75)]
    idx = range(6) if only == "all" else [int(only)]
    for i in idx:
        r = run(model, pl, seed, grid[i], tag=f"{model}_{pl}_s{seed}_c{i}")
        print(f"eps {grid[i]:.4f} val {np.mean(r['val_step']):.4f} test {np.mean(r['test_step']):.4f} ({r['secs']:.0f}s)")
