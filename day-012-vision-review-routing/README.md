# Day 012 — Computer Vision with Human-Review Routing

> **REAL data:** scikit-learn's built-in handwritten digits dataset (1,797 8×8 images). Not synthetic. The dollar costs ($0.50 per review, $10 per error) are made-up example numbers.

## What it does
I classify handwritten digits, then automate only the predictions the model is confident about and send the unsure ones to a human — the way companies process forms, receipts, and claims.

## Data
Train / validation / test split. Test set: 450 images the model never saw.

## Approach
- Baselines: always guess the most common digit; logistic regression on raw pixels
- Model: a small neural network (MLP)
- Pick a confidence cutoff **on the validation set** that keeps automated accuracy at or above 99%, then apply it to the untouched test set
- Cost view: human review $0.50, uncaught error $10

## Results (450 held-out test images)
| Approach | Accuracy |
|---|---|
| Always guess the majority digit (baseline) | 10.2% |
| Logistic regression | 96.4% |
| Neural net, automate everything | 96.9% |
| **Neural net + routing (cutoff 0.85)** | **99.5% on the 93.6% automated**; 6.4% to humans |

| Policy | Cost on 450 images |
|---|---|
| All automated | $140.00 |
| All human | $225.00 |
| **Confidence routing** | **$34.50** |

Routing cut cost 75% vs full automation while handling 93.6% of images with no human.

![chart](chart.png)

## What I learned
- A model's confidence is useful on its own: the confident predictions are far more accurate than average.
- The cutoff must be chosen on validation data, not the test set, or the result is inflated.
- Framing the problem in dollars shows that "human in the loop" beats both extremes.

## Where this is used in industry
Insurance claims, invoice and receipt processing, check reading, medical imaging triage, and content moderation all automate confident cases and route the rest to people.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints metrics, writes chart.png
```
