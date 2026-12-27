"""Aggregate every cached run into results/summary.json + markdown tables, and draw the charts.
Usage: python src/analyze.py"""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, CH = os.path.join(ROOT, "results"), os.path.join(ROOT, "charts")
os.makedirs(CH, exist_ok=True)
PEAK_HOURS = (16, 17, 18, 19)
summary = {}
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def ms(a):
    a = np.asarray(a, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


# ---------------------------------------------------------------- Part 1: ETTh1 reproduction
def ett():
    out = {}
    lines = ["| Model | Horizon | Method | Avg test MSE | Window STD of per-step MSE | Max per-step MSE | Seeds |",
             "|---|---|---|---|---|---|---|"]
    curves = {}
    for model, pl in (("dlinear", 96), ("dlinear", 336), ("patchtst", 96)):
        rows = {"ERM (early stop)": [], "ERM (10 epochs)": [], "Loss shaping": []}
        chosen = []
        for s in range(3):
            pre = os.path.join(RES, "ett", f"{model}_{pl}_s{s}_")
            if not os.path.exists(pre + "erm.json"):
                continue
            cons = [json.load(open(f)) for f in sorted(glob.glob(pre + "c*.json"))]
            if len(cons) < 6:
                continue
            erm = json.load(open(pre + "erm.json"))
            best = min(cons, key=lambda r: np.mean(r["val_step"]))  # pick eps by validation MSE
            chosen.append(best["eps"])
            rows["ERM (early stop)"].append(np.array(erm["test_step"]))
            rows["Loss shaping"].append(np.array(best["test_step"]))
            if os.path.exists(pre + "erm10.json"):
                rows["ERM (10 epochs)"].append(np.array(json.load(open(pre + "erm10.json"))["test_step"]))
        key = f"{model}_{pl}"
        out[key] = {}
        for name, arrs in rows.items():
            if not arrs:
                continue
            A = np.array(arrs)
            m, sd = ms(A.mean(1)); w, wsd = ms(A.std(1)); mx, mxsd = ms(A.max(1))
            out[key][name] = dict(avg_mse=m, avg_mse_sd=sd, window_std=w, window_std_sd=wsd, max_step=mx,
                                  max_step_sd=mxsd, n=len(arrs), curve=A.mean(0).tolist())
            lines.append(f"| {'DLinear' if model == 'dlinear' else 'PatchTST-lite'} | {pl} | {name} | {m:.4f} ± {sd:.4f} | "
                         f"{w:.4f} ± {wsd:.4f} | {mx:.4f} ± {mxsd:.4f} | {len(arrs)} |")
        out[key]["chosen_eps"] = chosen
        curves[key] = out[key]
    # chart: per-step test MSE curves
    keys = [k for k in curves if "Loss shaping" in curves[k]]
    fig, axs = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.2), squeeze=False)
    for ax, k in zip(axs[0], keys):
        for name, c in (("ERM (early stop)", "#555"), ("ERM (10 epochs)", "#aaa"), ("Loss shaping", "#c0392b")):
            if name in curves[k]:
                ax.plot(curves[k][name]["curve"], label=name, color=c, lw=1.3)
        m, pl = k.split("_")
        ax.set_title(f"ETTh1, {'DLinear' if m == 'dlinear' else 'PatchTST-lite'}, horizon {pl}")
        ax.set_xlabel("forecast step (hours ahead)"); ax.set_ylabel("test MSE (standardised)")
        ax.grid(alpha=.3)
    axs[0][0].legend()
    fig.suptitle("Reproduction: per-step test error, ERM vs. loss-shaping constraints (mean of seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(CH, "ett_per_step_mse.png")); plt.close(fig)
    return out, "\n".join(lines)


# ---------------------------------------------------------------- Part 2: PJM / PECO
NAMES = {"naive": "Seasonal naive (same hour last week)", "hgb": "Gradient boosting (HistGB)",
         "hgb_w2": "Gradient boosting, peak rows x2", "hgb_w4": "Gradient boosting, peak rows x4",
         "erm": "MLP, plain ERM", "wERM2": "MLP, fixed peak weight x2", "wERM4": "MLP, fixed peak weight x4",
         "wERM8": "MLP, fixed peak weight x8", "ls_const50": "MLP, loss shaping: same cap on all steps",
         "ls_peak1.2": "MLP, peak cap 1.2x", "ls_peak1.1": "MLP, peak cap 1.1x", "ls_peak1.0": "MLP, peak cap 1.0x",
         "ls_peak0.8": "MLP, peak cap 0.8x", "ls_peak0.6": "MLP, peak cap 0.6x", "ls_peak0.4": "MLP, peak cap 0.4x",
         "ls_peak0.8_d0.001": "MLP, peak cap 0.8x, dual lr 0.001", "ls_peak0.8_d0.003": "MLP, peak cap 0.8x, dual lr 0.003",
         "ls_peak0.8_d0.03": "MLP, peak cap 0.8x, dual lr 0.03",
         **{f"ls_peakwu{c}": f"MLP, peak cap {c}x, 5-epoch dual warm-up" for c in ("1.2", "1.0", "0.8", "0.6", "0.4", "0.2")}}
MET = [("mape", "Avg MAPE %"), ("peak_mape", "4-8 pm MAPE %"), ("offpeak_mape", "Off-peak MAPE %"),
       ("rmse", "Avg RMSE MW"), ("peak_rmse", "4-8 pm RMSE MW"), ("worst_step_rmse", "Worst-step RMSE MW"),
       ("day1_mape", "Day-1 MAPE %"), ("hot", "Top-10% demand days, day-1 4-8 pm MAPE %")]


def load_tag(d, tag):
    fs = [os.path.join(d, f"{tag}.json")] if (tag == "naive" or tag.startswith("hgb")) else sorted(glob.glob(os.path.join(d, f"{tag}_s[0-9].json")))
    rs = [json.load(open(f)) for f in fs if os.path.exists(f)]
    return rs


def pjm(mode):
    d = os.path.join(RES, "pjm" if mode == "week" else "pjm_wx48")
    out = {}
    for tag in NAMES:
        rs = load_tag(d, tag)
        if not rs:
            continue
        o = {"n": len(rs)}
        for k, _ in MET:
            vals = [r["test_hotday_peak_mape"] if k == "hot" else r["test"][k] for r in rs]
            o[k], o[k + "_sd"] = ms(vals)
        o["val_mape"], _ = ms([r["val"]["mape"] for r in rs]); o["val_peak_mape"], _ = ms([r["val"]["peak_mape"] for r in rs])
        o["step_rmse"] = np.mean([r["test"]["step_rmse"] for r in rs], 0).tolist()
        o["step_mape"] = np.mean([r["test"]["step_mape"] for r in rs], 0).tolist()
        if rs[0].get("lam") is not None:
            o["lam"] = np.mean([r["lam"] for r in rs], 0).tolist()
        o["n_train"], o["n_val"], o["n_test"], o["test_dates"] = rs[0]["n_train"], rs[0]["n_val"], rs[0]["n_test"], rs[0]["test_dates"]
        out[tag] = o
    # paired seed-level differences vs ERM for the main peak-cap setting
    def paired(tag, key):
        a = {r["seed"]: r["test"][key] for r in load_tag(d, "erm")}
        b = {r["seed"]: r["test"][key] for r in load_tag(d, tag)}
        diff = [b[s] - a[s] for s in a if s in b]
        return ms(diff) + (sum(x < 0 for x in diff), len(diff))
    out["_paired_vs_erm"] = {t: {k: paired(t, k) for k in ("mape", "peak_mape", "worst_step_rmse", "day1_mape")}
                            for t in out if t.startswith(("ls_", "wERM"))}
    # table
    lines = ["| Method | " + " | ".join(n for _, n in MET) + " | Seeds |", "|---|" + "---|" * (len(MET) + 1)]
    for tag, o in out.items():
        if tag.startswith("_"):
            continue
        cells = [f"{o[k]:.2f} ± {o[k+'_sd']:.2f}" if o["n"] > 1 else f"{o[k]:.2f}" for k, _ in MET]
        cells = [c.replace(".00 ±", " ±") for c in cells]
        lines.append(f"| {NAMES[tag]} | " + " | ".join(cells) + f" | {o['n']} |")
    return out, "\n".join(lines)


def pjm_charts(mode, o):
    H = len(o["erm"]["step_rmse"])
    steps = np.arange(H)
    peak = np.isin(steps % 24, PEAK_HOURS)
    tag_main = "ls_peak0.8"  # paper-style primal-dual, cap 0.8x
    fig, ax = plt.subplots(figsize=(9 if H > 48 else 6, 3.4))
    for k in range(H // 24):
        ax.axvspan(24 * k + 16 - .5, 24 * k + 19 + .5, color="#f6d55c", alpha=.25, lw=0)
    for tag, c, lab in (("erm", "#555", "MLP, plain ERM"), ("hgb", "#2e86c1", "Gradient boosting"),
                        (tag_main, "#c0392b", "MLP, loss shaping (peak cap 0.8x)"), ("wERM4", "#27ae60", "MLP, fixed peak weight x4")):
        if tag in o:
            ax.plot(steps + 1, o[tag]["step_mape"], color=c, lw=1.2, label=lab)
    ax.set_xlabel("hours ahead (forecast issued at local midnight; shaded = 4-8 pm)")
    ax.set_ylabel("test MAPE % at that step")
    ttl = "PECO load, 1-7 days ahead, no weather inputs" if mode == "week" else "PECO load, 48 h ahead, with temperature forecasts"
    ax.set_title(ttl + "\nper-step error on the 2025-26 test set (mean of 5 seeds)", fontsize=9)
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(CH, f"pjm_{mode}_per_step.png")); plt.close(fig)

    # trade-off: avg vs peak MAPE as the cap tightens; fixed weights and dual step size for comparison
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    def series(tags, color, style, label, ann):
        tags = [t for t in tags if t in o]
        if not tags:
            return
        x = [o[t]["mape"] for t in tags]; y = [o[t]["peak_mape"] for t in tags]
        ax.plot(x, y, style, color=color, lw=1.2, ms=5, label=label)
        for t, xi, yi in zip(tags, x, y):
            if ann(t):
                ax.annotate(ann(t), (xi, yi), fontsize=7, color=color, xytext=(4, 3), textcoords="offset points")
    series(["erm"] + [f"ls_peakwu{c}" for c in ("1.2", "1.0", "0.8", "0.6", "0.4", "0.2")], "#c0392b", "-o",
           "peak cap, duals after 5-epoch warm-up (cap tightening)",
           lambda t: t[9:] + "x" if t in ("ls_peakwu1.2", "ls_peakwu0.2") else "")
    series(["erm", "ls_peak0.8_d0.001", "ls_peak0.8_d0.003", "ls_peak0.8", "ls_peak0.8_d0.03"], "#8e44ad", ":s",
           "peak cap 0.8x, paper-style duals (dual step 0.001 to 0.03)",
           lambda t: "" if t == "erm" else ("dual 0.01" if t == "ls_peak0.8" else "dual " + t.split("_d")[1]))
    series(["erm", "wERM2", "wERM4", "wERM8"], "#27ae60", "--^", "fixed peak weight (x2, x4, x8)",
           lambda t: "" if t == "erm" else "x" + t[4:])
    for t, c, lab in (("erm", "#000", "plain ERM"), ("ls_const50", "#e67e22", "same cap on all steps (paper)"),
                      ("hgb", "#2e86c1", "gradient boosting")):
        if t in o:
            ax.plot(o[t]["mape"], o[t]["peak_mape"], "D", color=c, ms=6, label=lab, zorder=5)
    ax.set_xlabel("average test MAPE %  (lower is better)"); ax.set_ylabel("4-8 pm test MAPE %  (lower is better)")
    ax.set_title(("PECO, 1-7 days ahead, no weather" if mode == "week" else "PECO, 48 h ahead, with temperature forecasts")
                 + "  (mean of 5 seeds)", fontsize=9)
    ax.grid(alpha=.3); ax.legend(fontsize=7, loc="best")
    fig.tight_layout(); fig.savefig(os.path.join(CH, f"pjm_{mode}_tradeoff.png")); plt.close(fig)

    # dual variables: which steps the constraint had to push on
    if "lam" in o.get(tag_main, {}):
        fig, ax = plt.subplots(figsize=(9 if H > 48 else 6, 2.6))
        ax.bar(steps + 1, o[tag_main]["lam"], color=np.where(peak, "#c0392b", "#bbb"))
        ax.set_xlabel("hours ahead"); ax.set_ylabel("final dual variable λ")
        ax.set_title("Lagrange multipliers at the end of training (peak cap 0.8x, mean of seeds)")
        ax.grid(alpha=.3, axis="y"); fig.tight_layout(); fig.savefig(os.path.join(CH, f"pjm_{mode}_duals.png")); plt.close(fig)


if __name__ == "__main__":
    e, et = ett()
    summary["ett"] = e
    tables = {"ett": et}
    for mode in ("week", "wx48"):
        o, t = pjm(mode)
        summary["pjm_" + mode] = o; tables[mode] = t
        if "erm" in o:
            pjm_charts(mode, o)
    json.dump(summary, open(os.path.join(RES, "summary.json"), "w"), indent=1)
    with open(os.path.join(RES, "tables.md"), "w") as f:
        for k, v in tables.items():
            f.write(f"## {k}\n\n{v}\n\n")
    print(open(os.path.join(RES, "tables.md")).read())
    for mode in ("week", "wx48"):
        print(mode, "paired vs ERM (mean diff, sd, #seeds improved, n):")
        for t, d in summary["pjm_" + mode]["_paired_vs_erm"].items():
            print("  ", t, {k: tuple(round(x, 3) if isinstance(x, float) else x for x in v) for k, v in d.items()})
