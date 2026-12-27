"""Resumable driver for the ETTh1 sweep (in-process). Runs whatever is not cached yet, pauses
before the wall-clock budget (checkpointing a half-finished run), and can be called again until
it prints ALL DONE.  Usage: python src/sweep_ett.py [budget_seconds]"""
import os, sys, time
import numpy as np
budget = float(sys.argv[1]) if len(sys.argv) > 1 else 1e9
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import repro_ett as R

JOBS = [("dlinear", pl, s) for s in (0, 1, 2) for pl in (96, 336)] + [("patchtst", 96, s) for s in (0, 1)]  # 2 seeds: ~2 min per run on a laptop CPU
t0 = time.time()
try:
    for model, pl, seed in JOBS:
        pre = f"{model}_{pl}_s{seed}_"
        R.BUDGET = budget - (time.time() - t0) - 10
        erm = R.run(model, pl, seed, tag=pre + "erm")
        grid = [float(np.percentile(erm[k], q)) for k in ("train_step", "val_step") for q in (25, 50, 75)]
        for i, e in enumerate(grid):
            if os.path.exists(os.path.join(R.OUT, f"{pre}c{i}.json")):
                continue
            R.BUDGET = budget - (time.time() - t0) - 10
            if R.BUDGET < 5:
                raise R.Paused("budget")
            r = R.run(model, pl, seed, e, tag=f"{pre}c{i}")
            print(pre + f"c{i}", f"test {np.mean(r['test_step']):.4f} ({r['secs']:.0f}s)", flush=True)
        R.BUDGET = budget - (time.time() - t0) - 10
        if R.BUDGET < 5:
            raise R.Paused("budget")
        R.run(model, pl, seed, tag=pre + "erm10")
except R.Paused as p:
    print("PAUSED at", p); sys.exit(0)
print("ALL DONE")
