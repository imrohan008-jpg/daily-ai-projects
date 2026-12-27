"""Primal-dual loss shaping (Hounie, Porras-Valenzuela & Ribeiro, ICML 2024), re-implemented
from scratch in plain PyTorch.

Problem (P-LS):  min_theta  mean_i E[l_i]   s.t.  E[l_i] <= eps_i  for every forecast step i.
Lagrangian:      L = sum_i (1/T + lambda_i) * l_i  - sum_i lambda_i * eps_i
Each minibatch:  one gradient step on theta for L, then projected dual ascent
                 lambda_i <- clip(lambda_i + dual_lr * (l_i - eps_i), 0, dual_clip).
Defaults follow the paper/official code: dual_lr=0.01, dual_init=1.0, dual_clip=10,
no early stopping for constrained runs.
"""
import copy, time
import numpy as np, torch


def per_step_mse(pred, y):
    """Squared error averaged over batch and channels -> one value per forecast step."""
    if pred.dim() == 3:
        return ((pred - y) ** 2).mean(dim=(0, 2))
    return ((pred - y) ** 2).mean(dim=0)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    se, n = None, 0
    preds = []
    for xb, yb, *extra in loader:
        p = model(xb, *extra)
        preds.append(p)
        e = ((p - yb) ** 2)
        e = e.sum(dim=0) if e.dim() == 2 else e.sum(dim=0).mean(dim=-1)
        se = e if se is None else se + e
        n += xb.shape[0]
    return (se / n).numpy(), torch.cat(preds).numpy()


def train(model, train_loader, val_loader, eps=None, epochs=10, lr=1e-3, dual_lr=0.01,
          dual_init=1.0, dual_clip=10.0, patience=3, weights=None, seed=0, verbose=False,
          ckpt=None, time_budget=None, restore_best=True, cosine=False, dual_warmup=0):
    """eps=None -> plain ERM (mean over steps) with early stopping on validation MSE.
    weights (tensor, sums to 1) -> fixed-weight ERM (no duals), early stopping too.
    eps tensor -> primal-dual loss shaping, full `epochs`, no early stopping (as in the paper).
    dual_warmup=k keeps the multipliers frozen for the first k epochs (my addition, not in the paper).
    cosine=True anneals the primal learning rate to ~0 over `epochs` (per epoch).
    restore_best=False keeps the final-epoch weights for ERM-style runs too (same rule for every method).
    ckpt/time_budget: optional resume file and wall-clock budget (seconds); if the budget runs out
    the state is saved and hist['done'] is False, so the caller can simply call again.
    Returns model, history dict (incl. final multipliers)."""
    torch.manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cosine else None
    T = None
    lam = None
    best, best_state, bad = np.inf, None, 0
    hist = {"val_mse": [], "lam": None}
    t0 = time.time()
    start = 0
    rng_state = None
    if ckpt is not None and __import__("os").path.exists(ckpt):
        c = torch.load(ckpt, weights_only=False)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        lam, T, best, best_state, bad, hist, start = c["lam"], c["T"], c["best"], c["best_state"], c["bad"], c["hist"], c["ep"]
        rng_state = c["rng"]
    if rng_state is not None:
        torch.set_rng_state(rng_state)
    stopped = False
    ep = start - 1
    for ep in range(start, epochs):
        if time_budget is not None and ep > start and time.time() - t0 > time_budget:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), lam=lam, T=T, best=best,
                            best_state=best_state, bad=bad, hist=hist, ep=ep, rng=torch.get_rng_state()), ckpt)
            hist["done"] = False
            return model, hist
        model.train()
        for xb, yb, *extra in train_loader:
            opt.zero_grad()
            raw = per_step_mse(model(xb, *extra), yb)
            if T is None:
                T = raw.shape[0]
                if eps is not None:
                    lam = torch.full((T,), float(dual_init))
            if eps is not None:
                loss = ((lam + 1.0 / T) * raw).sum()
                if ep >= dual_warmup:  # optional: plain ERM epochs before the duals start moving
                    lam = torch.clamp(lam + dual_lr * (raw.detach() - eps), 0.0, dual_clip)
            elif weights is not None:
                loss = (weights * raw).sum()
            else:
                loss = raw.mean()
            loss.backward()
            opt.step()
        if sched is not None:
            sched.step()
        v, _ = evaluate(model, val_loader)
        hist["val_mse"].append(float(v.mean()))
        if verbose:
            print(f"  ep{ep+1} val {v.mean():.4f}  {time.time()-t0:.0f}s")
        if eps is None:  # early stopping for ERM-style runs
            if v.mean() < best - 1e-6:
                best, best_state, bad = v.mean(), copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= patience:
                    stopped = True
                    break
    if restore_best and eps is None and best_state is not None:
        model.load_state_dict(best_state)
    hist["lam"] = None if lam is None else lam.numpy().copy()
    hist["epochs_run"] = ep + 1
    hist["done"] = True
    if ckpt is not None and __import__("os").path.exists(ckpt):
        __import__("os").remove(ckpt)
    return model, hist
