# Day 20: Uplift Modeling (Who Should Get the Coupon?)

## What it does
I decide which customers to send a coupon to. A normal model predicts who will buy; an uplift model predicts who will buy *because of* the coupon.

## Data
**SYNTHETIC**: 40,000 customers generated in code with a coupon randomly assigned (like an A/B test). I built in "persuadables" (price-sensitive) and "sleeping dogs" (very loyal buyers the coupon slightly hurts). Results show the method, not real-world performance.

## Approach
1. Train a plain buy-probability gradient boosting model.
2. Train a T-learner: one model on coupon customers, one on no-coupon customers, subtract to get uplift.
3. Evaluate on a held-out randomized group: extra purchases = (treated buy rate - control buy rate) among the customers each model picks.

## Results (per 1000 customers, coupon sent to top 30%)
| Policy | Incremental purchases |
|---|---|
| Random 30% | -4.3 |
| Buy-probability model | -6.7 |
| **Uplift model** | **+23.6** |
| Coupon everyone | -15.4 |

Predicted uplift correlates 0.82 with the true (known) effect. Random-policy numbers are noisy.

## What I learned
Targeting likely buyers wastes coupons on people who would buy anyway, and can even lose sales. Randomized data is what makes the evaluation honest.

## Industry use
Marketing, retention and pricing teams at retailers, telecoms, subscription and fintech companies use uplift models to spend discount budgets only where they change behavior.
