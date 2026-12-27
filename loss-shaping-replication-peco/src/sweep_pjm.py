"""Resumable driver for the PJM/PECO extension. Runs in-process, stops before the time budget,
and can be called again until it prints ALL DONE.
Usage: python src/sweep_pjm.py <week|wx48> [budget_seconds]"""
import os, sys, time
mode = sys.argv[1]
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
os.environ["PJM_MODE"] = mode
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pjm_experiment as P

NEURAL = (["erm", "wERM2", "wERM4", "wERM8", "ls_const50"]
          + [f"ls_peak{c}" for c in ("1.2", "1.1", "1.0", "0.8", "0.6", "0.4")]
          + [f"ls_peak0.8_d{d}" for d in ("0.001", "0.003", "0.03")]
          + [f"ls_peakwu{c}" for c in ("1.2", "1.0", "0.8", "0.6", "0.4", "0.2")])
JOBS = [("naive", 0)] + [(t, s) for s in range(5) for t in NEURAL] + [(t, 0) for t in ("hgb", "hgb_w2", "hgb_w4")]
t0 = time.time()
for tag, seed in JOBS:
    f = f"{tag}.json" if (tag == "naive" or tag.startswith("hgb")) else f"{tag}_s{seed}.json"
    if os.path.exists(os.path.join(P.OUT, f)):
        continue
    if budget - (time.time() - t0) < (110 if tag.startswith("hgb") else 10):
        print("PAUSED"); sys.exit(0)
    r = P.run(tag, seed); t = r["test"]
    print(f"{mode} {tag} s{seed}: MAPE {t['mape']:.2f} peak {t['peak_mape']:.2f} ({r['secs']:.0f}s)", flush=True)
print("ALL DONE")
