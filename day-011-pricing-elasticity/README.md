# Day 011 — Profit-Optimal Pricing with Price Elasticity

> **All data in this project is SYNTHETIC.** A store of 400 products with hidden demand curves is simulated in `main.py`. Because I know the true curves, I can score pricing decisions honestly.

## What it does
I estimate how sensitive each product's demand is to price (its elasticity), then pick the price that maximizes profit instead of using a fixed markup.

## Data
400 products, each sold at 12 different historical prices with 15% noise. I train on 300 products and hold out 100 completely unseen products for scoring.

## Approach
- Log-log regression: log(units) = a + b·log(price), where b is the elasticity
- Profit-optimal price for constant elasticity e: price = cost × e / (1 + e)
- Compare: fixed 50% markup (baseline), one pooled elasticity for all products, each product's own elasticity, and an oracle that knows the true curves

## Results (100 held-out products, profit per period)
| Pricing policy | Profit | vs baseline |
|---|---|---|
| Fixed 50% markup (baseline) | $22,036 | — |
| Pooled elasticity | $23,009 | +4.4% |
| **Per-product elasticity** | **$24,169** | **+9.7%** |
| Oracle (knows the truth) | $24,289 | +10.2% |

Per-product pricing captures 95% of the oracle's gain. The pooled estimate (−2.48) was close to the true average (−2.50), but per-product slopes were far more accurate (error 0.12 vs 0.52).

![chart](chart.png)

## What I learned
- A log-log model turns a curved demand relationship into a straight line I can fit.
- Optimizing for profit, not revenue or volume, changes the answer.
- One average elasticity leaves money on the table because products differ.
- Testing on unseen products keeps the result honest.

## Where this is used in industry
Retail and e-commerce pricing teams, airlines, hotels, and ride-sharing use elasticity models to set and adjust prices.

## How to run
```bash
pip install numpy matplotlib scikit-learn
python main.py      # prints profits, writes chart.png
```
