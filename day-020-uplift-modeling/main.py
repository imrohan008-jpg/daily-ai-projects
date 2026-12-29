"""Day 20: Uplift modeling - who should we send the coupon to?

DATA: SYNTHETIC (generated below). Results show the method, not real-world numbers.

Idea: a marketing team can only send a coupon to some customers. Predicting who
will BUY is not the same as predicting who will buy BECAUSE of the coupon.
  - "Sure things" buy anyway (coupon wasted money).
  - "Persuadables" buy only if they get the coupon (the ones we want).
  - "Sleeping dogs" are annoyed by the coupon and buy less.
Uplift = P(buy | coupon) - P(buy | no coupon). We learn it with a T-learner:
one model on treated customers, one on control, and subtract.
We then compare policies on a held-out RANDOMIZED experiment.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
N = 40000

# ---- 1. SYNTHETIC customers --------------------------------------------
# x0: past purchase frequency, x1: price sensitivity, x2: tenure, x3-x4: noise
X = rng.normal(size=(N, 5))
treat = rng.integers(0, 2, N)                 # coupon assigned by coin flip (an A/B test)
sigmoid = lambda z: 1 / (1 + np.exp(-z))
# Base buy probability: loyal frequent buyers buy anyway.
p_base = sigmoid(-1.5 + 1.2 * X[:, 0] + 0.3 * X[:, 2])
# True effect of the coupon: helps price-sensitive, low-frequency customers,
# HURTS very frequent loyal ones (sleeping dogs).
effect = 0.12 * np.tanh(1.5 * X[:, 1]) - 0.10 * (X[:, 0] > 1.0)
p = np.clip(p_base + treat * effect, 0.001, 0.999)
y = (rng.random(N) < p).astype(int)

Xtr, Xte, ttr, tte, ytr, yte = train_test_split(X, treat, y, test_size=0.4, random_state=0)

# ---- 2. Model A: plain "who will buy" response model --------------------
resp = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
resp.fit(np.c_[Xtr, ttr], ytr)
score_resp = resp.predict_proba(np.c_[Xte, np.ones(len(Xte))])[:, 1]  # P(buy | coupon)

# ---- 3. Model B: T-learner uplift ---------------------------------------
m1 = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
m0 = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=0)
m1.fit(Xtr[ttr == 1], ytr[ttr == 1])          # learns buying behavior WITH coupon
m0.fit(Xtr[ttr == 0], ytr[ttr == 0])          # learns buying behavior WITHOUT
score_uplift = m1.predict_proba(Xte)[:, 1] - m0.predict_proba(Xte)[:, 1]

score_random = rng.random(len(Xte))

# ---- 4. Evaluate on the held-out randomized experiment ------------------
def incremental(score, frac):
    """Extra purchases per 1000 customers if we coupon the top `frac` by score.
    Within the chosen group, treated vs control were randomized, so
    (treated buy rate - control buy rate) * group size is an unbiased estimate."""
    k = int(frac * len(score))
    idx = np.argsort(-score)[:k]
    t, yy = tte[idx], yte[idx]
    lift = yy[t == 1].mean() - yy[t == 0].mean()
    return lift * k / len(score) * 1000        # scaled per 1000 customers overall

fracs = np.linspace(0.05, 1.0, 20)
curves = {n: [incremental(s, f) for f in fracs] for n, s in
          [("random", score_random), ("buy-probability model", score_resp), ("uplift model", score_uplift)]}

print("Incremental purchases per 1000 customers, coupon top 30%:")
for n, c in curves.items():
    print(f"  {n:22s} {incremental({'random':score_random,'buy-probability model':score_resp,'uplift model':score_uplift}[n], 0.3):7.1f}")
print("Coupon everyone:", round(curves['random'][-1], 1))

# Peek at truth (only possible because the data is synthetic):
# Spearman-like check: does predicted uplift track the true effect?
true_eff_test = (0.12 * np.tanh(1.5 * Xte[:, 1]) - 0.10 * (Xte[:, 0] > 1.0))
print("Correlation predicted vs TRUE uplift:", round(np.corrcoef(score_uplift, true_eff_test)[0, 1], 3))

# ---- 5. Chart -----------------------------------------------------------
plt.figure(figsize=(7, 4.5))
for n, c in curves.items():
    plt.plot(fracs * 100, c, marker="o", ms=3, label=n)
plt.xlabel("% of customers sent the coupon (highest score first)")
plt.ylabel("Incremental purchases per 1000 customers")
plt.title("Day 20 (SYNTHETIC data): uplift vs buy-probability targeting")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("chart.png", dpi=120)
