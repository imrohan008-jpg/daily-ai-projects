# Day 002 — Card Fraud Detector (logistic regression from scratch)

> **All data in this project is SYNTHETIC.** Transactions are generated in code (about 5% fraud). None of it is real card data.

## What it does
Flags likely fraudulent card transactions from amount, late-night timing, distance from home, and (later) whether the merchant is new to the card. Built with NumPy only, then evaluated the way a business would: by dollars lost, not accuracy.

## ML concepts
- **Logistic regression** with gradient descent on cross-entropy loss, written by hand
- **Class imbalance**: class weights so the model doesn't ignore rare fraud; why accuracy misleads
- **Precision / recall** and the threshold trade-off
- **Cost-based thresholds**: a missed fraud costs $200, a false alarm $5
- **Honest evaluation**: train / validation / test split so the threshold isn't tuned on the test set (avoids leakage)
- **Ablation**: drop each feature to see what it's worth
- **Robustness**: 30 random seeds instead of one lucky split
- **Tiny neural net** (4→8→1, ReLU, backprop by hand) vs logistic regression
- **Decision tree** from scratch (Gini splits)
- **When nonlinearity matters**: a "two-face" fraud pattern a straight-line model can't express

## Results
| Step | Finding |
|---|---|
| `main.py` | Recall 0.82, precision 0.23. Accuracy is 0.882, *below* the 0.960 "never say fraud" baseline, which is exactly why accuracy is the wrong metric here. |
| `cost_threshold.py` | Never flagging costs $14,600 on the test set. 3 features: $2,040 at the best threshold (0.35). Adding new-merchant: $1,215. (Thresholds here were picked on the test set; fixed in the next step.) |
| `honest_eval.py` | Threshold picked on validation: **$1,140** on test vs $965 if you peek, vs **$11,200** never-flag. Distance is the most valuable feature ($1,005), then amount ($840), late night ($815), new merchant ($605). |
| `seeds_and_interactions.py` | Over 30 seeds: 3 features avg $2,439, **4 features avg $1,947** (beats 3 features in 87% of runs). An amount × night interaction adds nothing ($1,990 avg). |
| `tiny_nn.py` | Neural net avg $1,977 vs logistic regression $1,947; wins only 43% of runs. On near-linear data the simpler model is as good or better. |
| `card_testing_nn.py` | Two-face fraud: 40% is tiny late-night "card testing" at new merchants, so amount is risky at both extremes. Over 30 seeds: do nothing $12,040, logistic regression $2,908, **neural net $1,850, beating LR in all 30 runs**. |
| `decision_tree.py` | Decision tree from scratch (depth 4, weighted Gini). Two-face fraud: **$2,582**, beating logistic regression ($2,908) but not the neural net ($1,850, tree wins 10% of runs). Its first question is "new merchant?" |

Headlines: about **90% lower fraud cost** than doing nothing ($1,140 vs $11,200, honest evaluation). And the neural net earns its place only when the data needs it: **$1,850 vs $2,908** for logistic regression on two-face fraud (wins 30 of 30 seeds), but no gain on near-linear data.

## What I learned
- Accuracy is misleading on rare events; dollars lost is the metric a business cares about.
- Tuning the threshold on the test set inflates results; a separate validation set keeps it honest.
- One random split can be lucky, so I check results over 30 seeds.
- A neural net only beats logistic regression when the pattern is truly nonlinear.

## Where it makes money
Card issuers, payment processors, and online merchants lose money on every missed fraud (chargebacks, fees) and on every false decline (lost sales, angry customers). Setting the alert threshold by cost rather than by accuracy is how fraud teams decide how aggressive to be.

## How to run
```bash
pip install numpy matplotlib
python main.py                    # model, precision/recall, writes chart.png
python cost_threshold.py          # dollar-cost threshold sweep, 3 vs 4 features
python honest_eval.py             # train/val/test + drop-one ablation
python seeds_and_interactions.py  # 30-seed robustness + interaction feature
python tiny_nn.py                 # neural net vs logistic regression
python card_testing_nn.py         # two-face fraud: where the neural net wins
python decision_tree.py           # tree from scratch vs LR vs neural net (~1 min)
```
Run from this folder (later scripts import from `cost_threshold.py`, `honest_eval.py`, `tiny_nn.py`, and `card_testing_nn.py`). Fixed seeds, so results reproduce.
