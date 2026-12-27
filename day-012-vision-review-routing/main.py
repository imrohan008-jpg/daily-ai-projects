"""Day 12: Computer vision with human-review routing (REAL data: sklearn 8x8 handwritten digits).

Business idea: companies that read forms, receipts or insurance claim images with AI
don't trust every prediction. Confident predictions are automated; unsure ones go to a
human. We measure how much work is automated at a target accuracy.
Baselines: logistic regression on raw pixels (and always-guess-most-common-class).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")                      # draw charts without a screen
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

SEED = 0
np.random.seed(SEED)

# 1) Load 1797 real images, each 8x8 pixels = 64 numbers (0..16 brightness).
X, y = load_digits(return_X_y=True)

# 2) Three-way split: train (learn), val (choose the confidence cutoff),
#    test (final honest score). Never choose settings on the test set.
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.25, random_state=SEED, stratify=y)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, random_state=SEED, stratify=y_tmp)

# 3) Baseline: always predict the most common training class.
majority = np.bincount(y_tr).argmax()
base_acc = np.mean(y_te == majority)

# 4) Models. Scaling pixels helps both. The MLP is a small neural net (64 -> 64 -> 10).
logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
mlp = make_pipeline(StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(64,), alpha=1e-2, max_iter=500, random_state=SEED))
logreg.fit(X_tr, y_tr)
mlp.fit(X_tr, y_tr)
print(f"Always-majority baseline accuracy: {base_acc:.3f}")
for name, m in [("LogReg", logreg), ("MLP", mlp)]:
    print(f"{name} test accuracy: {m.score(X_te, y_te):.3f}")

# 5) Confidence = the probability the model gives its top guess.
def conf_and_pred(model, X_):
    p = model.predict_proba(X_)
    return p.max(axis=1), p.argmax(axis=1)

cv, pv = conf_and_pred(mlp, X_va)
ct, pt = conf_and_pred(mlp, X_te)

# 6) Pick the LOWEST cutoff on validation whose automated accuracy >= 99%.
#    Lower cutoff = more automation, so we want the lowest that is still safe.
TARGET = 0.99
chosen = 1.0
for t in np.linspace(0.0, 1.0, 201):
    auto = cv >= t
    if auto.sum() >= 20 and np.mean(pv[auto] == y_va[auto]) >= TARGET:
        chosen = t
        break

# 7) Apply to the untouched test set.
auto = ct >= chosen
auto_share = auto.mean()                          # fraction handled with no human
auto_acc = np.mean(pt[auto] == y_te[auto])        # accuracy on those
print(f"\nCutoff chosen on validation: {chosen:.3f}")
print(f"TEST: automated {auto_share:.1%} of images at {auto_acc:.1%} accuracy; "
      f"{(~auto).mean():.1%} sent to humans")
print(f"Plain MLP (automate everything): {np.mean(pt == y_te):.1%} accuracy")

# 8) Money view: a human review costs $0.50, an error costs $10 (made-up example costs).
REVIEW, ERROR = 0.50, 10.0
def cost(auto_mask, preds, truth):
    return (~auto_mask).sum() * REVIEW + (preds[auto_mask] != truth[auto_mask]).sum() * ERROR
c_all_auto = cost(np.ones_like(auto), pt, y_te)
c_route = cost(auto, pt, y_te)
c_all_human = len(y_te) * REVIEW
print(f"Cost on {len(y_te)} test images: all-auto ${c_all_auto:.2f}, "
      f"all-human ${c_all_human:.2f}, routed ${c_route:.2f}")

# 9) Chart: accuracy vs share automated as the cutoff sweeps on the test set.
ts = np.linspace(0, 0.9999, 300)
shares = [(ct >= t).mean() for t in ts]
accs = [np.mean(pt[ct >= t] == y_te[ct >= t]) if (ct >= t).any() else np.nan for t in ts]
plt.figure(figsize=(6, 4))
plt.plot(shares, accs, label="MLP, confidence routing")
plt.scatter([auto_share], [auto_acc], color="red", zorder=3, label="chosen cutoff (from val)")
plt.axhline(base_acc, color="gray", ls="--", label="majority baseline")
plt.xlabel("Share of images automated"); plt.ylabel("Accuracy on automated")
plt.title("Real digits: automate the confident, route the rest")
plt.legend(); plt.tight_layout(); plt.savefig("chart.png", dpi=120)
