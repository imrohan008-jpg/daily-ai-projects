# Results: loss-shaping constraints, reproduced on ETTh1 and extended to PECO peak-hour load

All numbers are on held-out **test** data. Hyperparameters (cap level, dual step) were picked on validation data only.
"±" is the standard deviation across random seeds. The full tables (every variant) are at the bottom and in `results/tables.md`, and the raw per-run numbers are in `results/summary.json` and `results/ett/`, `results/pjm/`, `results/pjm_wx48/`.

Paper: I. Hounie, J. Porras-Valenzuela, A. Ribeiro, *Loss Shaping Constraints for Long-Term Time Series Forecasting*, ICML 2024. arXiv:2402.09373. Official code: https://github.com/jotaporras/loss-shaping

---

## Part 1: Reproduction on ETTh1

**Setup.** ETTh1 (7 channels, hourly; https://github.com/zhouhaoyi/ETDataset), standard 12/4/4-month train/val/test split and train-set standardisation (same borders as the official `data_loader.py`). Input 96 h. I re-implemented the method in PyTorch (`src/loss_shaping.py`) to match the official training loop: per-step MSE averaged over batch and channels; Lagrangian `sum_i (1/T + λ_i)·ℓ_i`; projected dual ascent per minibatch with dual step 0.01, dual init 1.0, clip 10. Following Appendix C, ERM uses early stopping (patience 3, max 10 epochs) and constrained runs train for 10 full epochs. The constant cap ε is chosen from 6 candidates (25/50/75th percentiles of the ERM model's per-step train and validation MSE) by validation MSE. I also trained ERM for 10 full epochs with no early stopping, to check that the gain is not just from training longer.

Models: DLinear (as in the official repo) and a small patch Transformer ("PatchTST-lite": 2 layers, d=64, patches of 16, instance normalisation), sized so a CPU can train it. The paper's main runs use bigger Transformers (Autoformer, Informer, etc.) on a GPU. I did not rerun those.

| Model, horizon | Method | Avg test MSE | Window STD (spread of per-step MSE) | Max per-step MSE |
|---|---|---|---|---|
| DLinear, 96 | ERM | 0.4084 ± 0.0045 | 0.0637 ± 0.0070 | 0.5144 ± 0.0375 |
| DLinear, 96 | Loss shaping | **0.3952 ± 0.0111** (−3.2%) | 0.0703 ± 0.0118 (+10%, worse) | 0.5228 ± 0.0671 (+1.6%, worse) |
| DLinear, 336 | ERM | 0.5093 ± 0.0094 | 0.0812 ± 0.0058 | 0.6540 ± 0.0324 |
| DLinear, 336 | ERM, 10 full epochs | 0.4920 ± 0.0013 | 0.0731 ± 0.0030 | 0.6093 ± 0.0148 |
| DLinear, 336 | Loss shaping | **0.4766 ± 0.0014** (−6.4%) | **0.0727 ± 0.0004** (−10.5%) | **0.5475 ± 0.0029** (−16.3%) |
| PatchTST-lite, 96 | ERM | 0.3850 ± 0.0036 | 0.0551 ± 0.0023 | 0.4595 ± 0.0072 |
| PatchTST-lite, 96 | Loss shaping | **0.3766 ± 0.0001** (−2.2%) | **0.0527 ± 0.0010** (−4.4%) | **0.4380 ± 0.0038** (−4.7%) |

Seeds: 3 for DLinear, 2 for PatchTST-lite (each PatchTST run takes about 2 minutes on a laptop CPU).

**What reproduced.** The paper's headline finding holds: constrained training keeps average error competitive and usually improves it (here −2% to −6%), and it lowers the worst step and the spread across the window in 2 of the 3 settings. For reference, the paper reports on average −4.47% MSE and −3.47% window STD across 288 settings. The effect is largest for the long 336-step horizon, where ERM's error climbs and gets jagged toward the end of the window (chart: `charts/ett_per_step_mse.png`). Even against ERM trained for the same 10 epochs, loss shaping still wins at 336 (0.4766 vs 0.4920 MSE; max step 0.5475 vs 0.6093).

**What did not.** On DLinear at 96 steps, average MSE improved but the error curve did not get flatter: the window STD and max step both got slightly worse. The paper also reports that the effect varies a lot by model and dataset.

---

## Part 2: Extension to PECO (Philadelphia) hourly load with a tighter 4-8 pm cap

**Data.**
- Load: U.S. EIA Hourly Electric Grid Monitor (Form EIA-930), six-month "SUBREGION" bulk files (https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/), balancing authority PJM, sub-region `PE` (PECO Energy). Hourly MW from 2019-01-01 to 2026-12-25 (69,960 hours). 293 hours were missing in the raw data. I filled gaps of up to 6 hours by linear interpolation and dropped any forecast window that still had a gap. I did not remove any extreme values: heat-wave peaks up to 8,653 MW are real and are exactly the hours this project is about. Built by `src/prep_pjm.py`.
- Weather (48-hour setting only): Open-Meteo archived forecasts for Philadelphia (https://open-meteo.com, "previous runs" API, no key). Day-1 targets use the temperature forecast issued one day earlier, and day-2 targets the one issued two days earlier, so the model only sees forecasts that would have existed at issue time. The archive starts in March 2021.

**Task.** One forecast per day, issued at local midnight, covering:
- **Setting A, 1-7 days (168 h) ahead, no weather.** Inputs are the last 336 h of load plus calendar (day of week, season, US federal holidays). Train on 1,665 forecast days (2019-01-15 to 2023), validate on 324 (2024), test on 654 (2025-01-01 to 2026-12-18).
- **Setting B, 48 h ahead, with temperature forecasts.** Train on 945 days (2021-04 to 2023), validate on 315 (2024), test on 674 (2025-01-01 to 2026-12-23).

**Model.** An MLP (2 hidden layers of 256) predicts the change from "same hour last week". Every neural variant uses the same architecture, the same 15 epochs with cosine learning-rate decay, and the final-epoch weights, so the only difference between them is the training objective. Each variant was run with 5 seeds.

**Peak cap.** Only the 4-8 pm forecast steps (local hours 16-19, 8 of 48 or 28 of 168 steps) get a constraint: their training MSE must be ≤ c × the plain-ERM model's peak-hour training MSE. Primal-dual training follows the paper, with duals starting at 0. Smaller c means a tighter cap.

**Baselines.** Seasonal naive; scikit-learn HistGradientBoosting (one pooled direct model over all steps, with lags, same-hour-previous-days, calendar and, in setting B, the temperature forecast for the target hour); peak-weighted versions of both; and an MLP with **fixed** peak weights (×2, ×4, ×8). The fixed-weight MLP is the key control: it shows whether the primal-dual machinery adds anything beyond simply weighting the peak hours more.

### Headline numbers (test set 2025-2026, mean of 5 seeds)

**Setting B: 48 h ahead with temperature forecasts**

| Method | Avg MAPE | 4-8 pm MAPE | 4-8 pm RMSE (MW) | Worst-step RMSE (MW) |
|---|---|---|---|---|
| Seasonal naive | 11.05% | 11.92% | 903 | 938 |
| Gradient boosting | **3.90%** | 4.51% | 331 | 382 |
| MLP, plain ERM | 4.07% | 4.43% | 319 | 345 |
| MLP, same cap on every step (paper's setting) | 4.07% | 4.41% | 317 | 342 |
| MLP, peak cap 0.8× (paper-style duals) | 4.36% | **4.28%** | **308** | 342 |
| MLP, peak cap 0.4× with 5-epoch dual warm-up | 4.12% | 4.35% | 313 | 341 |
| MLP, fixed peak weight ×4 | 4.16% | 4.32% | 310 | 340 |
| MLP, fixed peak weight ×8 | 4.30% | **4.28%** | 308 | **340** |

- The peak cap works in the direction intended. Compared with plain ERM, 4-8 pm MAPE fell from 4.43% to 4.28% (−3.4%) and 4-8 pm RMSE fell from 319 to 308 MW (−3.5%), with **every one of the 5 seeds** improving (paired difference −0.15 ± 0.05 MAPE points). The cost is average error: 4.07% → 4.36%, because off-peak hours got worse (4.00% → 4.38%).
- Against gradient boosting, the peak-capped MLP has lower 4-8 pm error (4.28% vs 4.51%) and a lower worst step (342 vs 382 MW, −11%). Gradient boosting remains clearly better on average (3.90%).
- **The honest catch: simple fixed weighting does just as well.** Weighting the peak hours ×8 lands on the same point (4.30% avg / 4.28% peak), and ×4 sits on the same trade-off curve (`charts/pjm_wx48_tradeoff.png`). On this problem the primal-dual method did not find a better trade-off than hand-picked weights. What it gives instead is a knob stated in error units ("peak error ≤ X") instead of a weight that has to be guessed.
- The paper's own setting (one cap on every step) was a small, consistent free gain: peak MAPE −0.02 points in 5/5 seeds and worst-step RMSE −3 MW, with no change in average error.

**Setting A: 1-7 days ahead, no weather**

| Method | Avg MAPE | 4-8 pm MAPE | Worst-step RMSE (MW) |
|---|---|---|---|
| Seasonal naive | 11.16% | 12.10% | 951 |
| Gradient boosting | **8.17%** | **9.19%** | **741** |
| MLP, plain ERM | 8.90% | 9.91% | 812 |
| MLP, peak cap 0.8× | 9.13% | 9.90% | 805 |
| MLP, fixed peak weight ×8 | 9.02% | 9.86% | 810 |

- **Here the peak cap does not help.** No cap level, dual step or fixed weight improved 4-8 pm error by more than 0.05 points (about the seed-to-seed noise), while day-1 error got worse (5.60% → 6.42%). My reading is that without weather information, a week-ahead peak miss mostly comes from weather the model cannot see, and reweighting the loss cannot recover information the inputs do not contain. Gradient boosting was the best model in this setting on every metric.

### What I learned about the method itself

1. **In this small-data regime the cap level barely matters. The dual step size does.** With the paper's dual step (0.01), caps from 1.2× (looser than what ERM already achieves) down to 0.4× all gave nearly the same model (4.34-4.39% avg, 4.25-4.28% peak). The reason is that the multipliers λ climb during the first epochs, when every step's error is far above any cap, and then come down too slowly to "let go". Even at a cap of 1.2×, which the trained model satisfies with room to spare (train peak MSE 0.041 vs cap 0.064), the final λ was about 0.21, roughly 10× the weight of the average-error term. Strictly, that violates complementary slackness, so the primal-dual iteration had not converged. Changing the dual step from 0.001 to 0.03 swept out the whole trade-off curve instead (`charts/pjm_wx48_tradeoff.png`, purple).
2. **A simple fix: hold the duals at zero for a 5-epoch warm-up.** With this change (my modification, not in the paper), the cap actually controls the trade-off: λ grows smoothly as the cap tightens (about 0.02 at 1.2× up to 0.11 at 0.6× in seed 0), and peak MAPE moves from 4.38% to 4.35% while average MAPE moves from 4.09% to 4.13%. All 5 seeds improved on peak error at every cap, but the effect is small.
3. **The dual variables show where the problem is hard.** In the week-ahead model, the multipliers on the 4-8 pm steps grow with the forecast day, from about 0.2 on day 1 to about 1.7 on day 7 (`charts/pjm_week_duals.png`). The constraint was hardest to meet furthest out, which is where weather uncertainty is largest.

### Limitations
- One utility zone, one held-out period (2025-2026), and a small MLP. The paper's larger Transformer models were not tested on PECO.
- The ETTh1 reproduction uses smaller models than the paper and 2-3 seeds.
- EIA-930 sub-region data is operator-reported and has occasional gaps. Hourly timestamps are converted from EIA's UTC "end of hour" to local hour-beginning. Around daylight-saving changes, a forecast step's nominal hour can be off by one; peak-hour metrics use the true local hour.
- The 48-hour setting uses a single city's temperature forecast (Philadelphia) and no humidity, which matters for summer peaks.

---

## Full tables

### ETTh1 (all runs)

| Model | Horizon | Method | Avg test MSE | Window STD of per-step MSE | Max per-step MSE | Seeds |
|---|---|---|---|---|---|---|
| DLinear | 96 | ERM (early stop) | 0.4084 ± 0.0045 | 0.0637 ± 0.0070 | 0.5144 ± 0.0375 | 3 |
| DLinear | 96 | ERM (10 epochs) | 0.4090 ± 0.0075 | 0.0635 ± 0.0046 | 0.5224 ± 0.0276 | 3 |
| DLinear | 96 | Loss shaping | 0.3952 ± 0.0111 | 0.0703 ± 0.0118 | 0.5228 ± 0.0671 | 3 |
| DLinear | 336 | ERM (early stop) | 0.5093 ± 0.0094 | 0.0812 ± 0.0058 | 0.6540 ± 0.0324 | 3 |
| DLinear | 336 | ERM (10 epochs) | 0.4920 ± 0.0013 | 0.0731 ± 0.0030 | 0.6093 ± 0.0148 | 3 |
| DLinear | 336 | Loss shaping | 0.4766 ± 0.0014 | 0.0727 ± 0.0004 | 0.5475 ± 0.0029 | 3 |
| PatchTST-lite | 96 | ERM (early stop) | 0.3850 ± 0.0036 | 0.0551 ± 0.0023 | 0.4595 ± 0.0072 | 2 |
| PatchTST-lite | 96 | ERM (10 epochs) | 0.3895 ± 0.0056 | 0.0593 ± 0.0024 | 0.4585 ± 0.0018 | 2 |
| PatchTST-lite | 96 | Loss shaping | 0.3766 ± 0.0001 | 0.0527 ± 0.0010 | 0.4380 ± 0.0038 | 2 |

### PECO, 1-7 days ahead, no weather (all variants)

| Method | Avg MAPE % | 4-8 pm MAPE % | Off-peak MAPE % | Avg RMSE MW | 4-8 pm RMSE MW | Worst-step RMSE MW | Day-1 MAPE % | Top-10% demand days, day-1 4-8 pm MAPE % | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (same hour last week) | 11.16 | 12.10 | 10.97 | 739.86 | 914.49 | 950.92 | 11.24 | 17.96 | 1 |
| Gradient boosting (HistGB) | 8.17 | 9.19 | 7.96 | 544.40 | 680.23 | 740.83 | 5.64 | 10.72 | 1 |
| Gradient boosting, peak rows x2 | 8.18 | 9.21 | 7.98 | 543.56 | 676.67 | 749.73 | 5.67 | 10.80 | 1 |
| Gradient boosting, peak rows x4 | 8.16 | 9.25 | 7.95 | 542.86 | 680.96 | 753.47 | 5.76 | 11.45 | 1 |
| MLP, plain ERM | 8.90 ± 0.03 | 9.91 ± 0.06 | 8.69 ± 0.03 | 576.79 ± 3.56 | 715.08 ± 5.78 | 812.32 ± 5.78 | 5.60 ± 0.04 | 9.68 ± 0.28 | 5 |
| MLP, fixed peak weight x2 | 8.93 ± 0.07 | 9.89 ± 0.10 | 8.73 ± 0.07 | 577.08 ± 5.06 | 712.50 ± 7.45 | 812.56 ± 11.45 | 5.68 ± 0.04 | 9.71 ± 0.19 | 5 |
| MLP, fixed peak weight x4 | 8.97 ± 0.05 | 9.87 ± 0.04 | 8.79 ± 0.05 | 576.43 ± 3.75 | 708.38 ± 4.55 | 804.85 ± 6.37 | 5.78 ± 0.05 | 9.67 ± 0.23 | 5 |
| MLP, fixed peak weight x8 | 9.02 ± 0.04 | 9.86 ± 0.04 | 8.85 ± 0.04 | 577.73 ± 2.16 | 707.32 ± 2.60 | 809.63 ± 9.59 | 5.95 ± 0.06 | 9.60 ± 0.24 | 5 |
| MLP, loss shaping: same cap on all steps | 8.95 ± 0.02 | 9.91 ± 0.05 | 8.76 ± 0.02 | 577.27 ± 2.76 | 713.35 ± 4.79 | 807.86 ± 6.45 | 5.87 ± 0.03 | 9.88 ± 0.27 | 5 |
| MLP, peak cap 1.2x | 9.17 ± 0.04 | 9.98 ± 0.05 | 9.01 ± 0.04 | 584.22 ± 1.42 | 713.61 ± 2.19 | 805.12 ± 7.49 | 6.54 ± 0.08 | 10.65 ± 0.31 | 5 |
| MLP, peak cap 1.1x | 9.16 ± 0.04 | 9.97 ± 0.05 | 9 ± 0.04 | 584.10 ± 2.12 | 714.08 ± 3.43 | 809.21 ± 4.64 | 6.56 ± 0.06 | 10.33 ± 0.46 | 5 |
| MLP, peak cap 1.0x | 9.13 ± 0.04 | 9.91 ± 0.06 | 8.98 ± 0.04 | 581.59 ± 1.85 | 710.14 ± 2.84 | 805.67 ± 4.69 | 6.53 ± 0.08 | 10.25 ± 0.39 | 5 |
| MLP, peak cap 0.8x | 9.13 ± 0.06 | 9.90 ± 0.07 | 8.98 ± 0.06 | 581.22 ± 5.00 | 709.44 ± 6.24 | 804.96 ± 9.88 | 6.42 ± 0.09 | 9.71 ± 0.36 | 5 |
| MLP, peak cap 0.6x | 9.16 ± 0.05 | 9.90 ± 0.06 | 9.01 ± 0.05 | 582.94 ± 2.32 | 710.64 ± 2.58 | 805.93 ± 5.51 | 6.42 ± 0.06 | 9.66 ± 0.35 | 5 |
| MLP, peak cap 0.4x | 9.17 ± 0.06 | 9.91 ± 0.06 | 9.03 ± 0.06 | 583.23 ± 3.90 | 710.76 ± 4.05 | 806.15 ± 8.98 | 6.51 ± 0.10 | 9.64 ± 0.18 | 5 |
| MLP, peak cap 0.8x, dual lr 0.001 | 9.07 ± 0.08 | 9.91 ± 0.11 | 8.90 ± 0.08 | 580.56 ± 5.33 | 711.25 ± 6.44 | 811.29 ± 8.47 | 6.08 ± 0.05 | 9.83 ± 0.33 | 5 |
| MLP, peak cap 0.8x, dual lr 0.003 | 9.14 ± 0.04 | 9.95 ± 0.06 | 8.98 ± 0.04 | 582.62 ± 3.01 | 711.80 ± 4.15 | 808.85 ± 6.62 | 6.34 ± 0.07 | 10.03 ± 0.28 | 5 |
| MLP, peak cap 0.8x, dual lr 0.03 | 9.17 ± 0.05 | 9.92 ± 0.06 | 9.02 ± 0.04 | 582.87 ± 2.62 | 710.38 ± 3.13 | 805.90 ± 8.26 | 6.51 ± 0.08 | 9.84 ± 0.18 | 5 |
| MLP, peak cap 1.2x, 5-epoch dual warm-up | 9.01 ± 0.07 | 9.90 ± 0.09 | 8.83 ± 0.06 | 579.45 ± 4.42 | 713.19 ± 7.08 | 810.51 ± 7.35 | 6.04 ± 0.12 | 10.07 ± 0.24 | 5 |
| MLP, peak cap 1.0x, 5-epoch dual warm-up | 9.06 ± 0.06 | 9.94 ± 0.07 | 8.88 ± 0.06 | 581.61 ± 3.79 | 715.19 ± 5.89 | 813.12 ± 9.38 | 6.18 ± 0.10 | 10.02 ± 0.12 | 5 |
| MLP, peak cap 0.8x, 5-epoch dual warm-up | 9.07 ± 0.04 | 9.94 ± 0.05 | 8.90 ± 0.04 | 581.07 ± 2.69 | 714.23 ± 5.59 | 814.64 ± 11.73 | 6.17 ± 0.10 | 9.93 ± 0.26 | 5 |
| MLP, peak cap 0.6x, 5-epoch dual warm-up | 9.09 ± 0.03 | 9.94 ± 0.04 | 8.92 ± 0.03 | 582.13 ± 2.24 | 715.09 ± 3.53 | 813.05 ± 5.16 | 6.25 ± 0.12 | 9.90 ± 0.32 | 5 |
| MLP, peak cap 0.4x, 5-epoch dual warm-up | 9.09 ± 0.05 | 9.93 ± 0.08 | 8.93 ± 0.05 | 581.80 ± 3.26 | 714.78 ± 4.90 | 814.20 ± 9.62 | 6.25 ± 0.07 | 9.76 ± 0.18 | 5 |
| MLP, peak cap 0.2x, 5-epoch dual warm-up | 9.11 ± 0.06 | 9.93 ± 0.08 | 8.94 ± 0.06 | 582.35 ± 4.07 | 714.75 ± 5.91 | 814.30 ± 8.32 | 6.26 ± 0.09 | 9.74 ± 0.12 | 5 |

### PECO, 48 h ahead, with temperature forecasts (all variants)

| Method | Avg MAPE % | 4-8 pm MAPE % | Off-peak MAPE % | Avg RMSE MW | 4-8 pm RMSE MW | Worst-step RMSE MW | Day-1 MAPE % | Top-10% demand days, day-1 4-8 pm MAPE % | Seeds |
|---|---|---|---|---|---|---|---|---|---|
| Seasonal naive (same hour last week) | 11.05 | 11.92 | 10.88 | 732.30 | 903.25 | 937.61 | 11.06 | 17.84 | 1 |
| Gradient boosting (HistGB) | 3.90 | 4.51 | 3.78 | 260.97 | 330.80 | 382.33 | 3.44 | 5.32 | 1 |
| Gradient boosting, peak rows x2 | 3.92 | 4.49 | 3.81 | 262.09 | 332.52 | 382.98 | 3.45 | 5.30 | 1 |
| Gradient boosting, peak rows x4 | 3.90 | 4.43 | 3.80 | 260.44 | 328.88 | 380.01 | 3.44 | 5.35 | 1 |
| MLP, plain ERM | 4.07 ± 0.05 | 4.43 ± 0.05 | 4 ± 0.05 | 259.28 ± 3.37 | 318.99 ± 4.62 | 344.54 ± 5.46 | 3.74 ± 0.02 | 5.71 ± 0.21 | 5 |
| MLP, fixed peak weight x2 | 4.08 ± 0.04 | 4.36 ± 0.06 | 4.03 ± 0.03 | 258.40 ± 3.12 | 312.70 ± 4.46 | 340.61 ± 3.27 | 3.75 ± 0.03 | 5.62 ± 0.19 | 5 |
| MLP, fixed peak weight x4 | 4.16 ± 0.02 | 4.32 ± 0.04 | 4.13 ± 0.02 | 261.74 ± 1.65 | 310.10 ± 2.48 | 340.16 ± 3.22 | 3.82 ± 0.02 | 5.61 ± 0.06 | 5 |
| MLP, fixed peak weight x8 | 4.30 ± 0.04 | 4.28 ± 0.04 | 4.30 ± 0.04 | 267.73 ± 2.39 | 307.89 ± 3.03 | 339.92 ± 5.31 | 3.99 ± 0.03 | 5.58 ± 0.16 | 5 |
| MLP, loss shaping: same cap on all steps | 4.07 ± 0.04 | 4.41 ± 0.06 | 4 ± 0.04 | 258.50 ± 3.27 | 317.10 ± 5.51 | 341.55 ± 6.56 | 3.74 ± 0.03 | 5.70 ± 0.14 | 5 |
| MLP, peak cap 1.2x | 4.34 ± 0.04 | 4.28 ± 0.05 | 4.35 ± 0.04 | 270.16 ± 2.78 | 308.40 ± 2.55 | 339.78 ± 5.84 | 4.04 ± 0.04 | 5.60 ± 0.06 | 5 |
| MLP, peak cap 1.1x | 4.35 ± 0.04 | 4.28 ± 0.06 | 4.36 ± 0.04 | 270.52 ± 2.10 | 308.09 ± 2.66 | 340.50 ± 4.81 | 4.05 ± 0.05 | 5.61 ± 0.10 | 5 |
| MLP, peak cap 1.0x | 4.36 ± 0.03 | 4.28 ± 0.04 | 4.37 ± 0.04 | 271.02 ± 1.94 | 308.42 ± 1.88 | 340.92 ± 3.41 | 4.06 ± 0.05 | 5.61 ± 0.11 | 5 |
| MLP, peak cap 0.8x | 4.36 ± 0.04 | 4.28 ± 0.04 | 4.38 ± 0.04 | 271.12 ± 2.26 | 307.72 ± 1.54 | 341.85 ± 5.79 | 4.06 ± 0.05 | 5.60 ± 0.16 | 5 |
| MLP, peak cap 0.6x | 4.39 ± 0.03 | 4.27 ± 0.04 | 4.41 ± 0.04 | 272.40 ± 1.81 | 308.08 ± 2.44 | 340.60 ± 3.18 | 4.10 ± 0.05 | 5.67 ± 0.13 | 5 |
| MLP, peak cap 0.4x | 4.39 ± 0.03 | 4.25 ± 0.03 | 4.42 ± 0.03 | 272.46 ± 1.90 | 307.01 ± 1.16 | 340.06 ± 4.44 | 4.09 ± 0.03 | 5.64 ± 0.08 | 5 |
| MLP, peak cap 0.8x, dual lr 0.001 | 4.10 ± 0.05 | 4.36 ± 0.06 | 4.04 ± 0.05 | 259.53 ± 3.35 | 313.34 ± 3.95 | 340.30 ± 4.84 | 3.76 ± 0.03 | 5.71 ± 0.13 | 5 |
| MLP, peak cap 0.8x, dual lr 0.003 | 4.18 ± 0.04 | 4.30 ± 0.06 | 4.15 ± 0.04 | 262.99 ± 2.52 | 310.21 ± 2.92 | 339.67 ± 6.20 | 3.85 ± 0.04 | 5.69 ± 0.08 | 5 |
| MLP, peak cap 0.8x, dual lr 0.03 | 4.62 ± 0.02 | 4.24 ± 0.02 | 4.70 ± 0.02 | 283.05 ± 1.56 | 305.97 ± 1.73 | 342.42 ± 3.47 | 4.39 ± 0.03 | 5.65 ± 0.06 | 5 |
| MLP, peak cap 1.2x, 5-epoch dual warm-up | 4.09 ± 0.05 | 4.38 ± 0.04 | 4.03 ± 0.05 | 259.14 ± 3.40 | 315.35 ± 4.00 | 341.58 ± 4.25 | 3.75 ± 0.03 | 5.70 ± 0.22 | 5 |
| MLP, peak cap 1.0x, 5-epoch dual warm-up | 4.10 ± 0.05 | 4.37 ± 0.04 | 4.04 ± 0.06 | 259.62 ± 3.44 | 314.70 ± 3.77 | 341.24 ± 4.21 | 3.76 ± 0.03 | 5.70 ± 0.22 | 5 |
| MLP, peak cap 0.8x, 5-epoch dual warm-up | 4.11 ± 0.05 | 4.36 ± 0.04 | 4.06 ± 0.05 | 259.82 ± 3.53 | 313.93 ± 4.09 | 340.91 ± 4.41 | 3.77 ± 0.03 | 5.71 ± 0.22 | 5 |
| MLP, peak cap 0.6x, 5-epoch dual warm-up | 4.11 ± 0.05 | 4.35 ± 0.04 | 4.07 ± 0.05 | 259.91 ± 3.28 | 312.76 ± 3.81 | 340.74 ± 3.71 | 3.78 ± 0.03 | 5.69 ± 0.22 | 5 |
| MLP, peak cap 0.4x, 5-epoch dual warm-up | 4.12 ± 0.05 | 4.35 ± 0.03 | 4.07 ± 0.05 | 260.07 ± 3.09 | 312.52 ± 3.38 | 341.16 ± 4.12 | 3.78 ± 0.03 | 5.70 ± 0.18 | 5 |
| MLP, peak cap 0.2x, 5-epoch dual warm-up | 4.13 ± 0.05 | 4.35 ± 0.03 | 4.09 ± 0.05 | 260.67 ± 3.14 | 312.47 ± 3.22 | 341.40 ± 4.02 | 3.80 ± 0.03 | 5.70 ± 0.18 | 5 |

