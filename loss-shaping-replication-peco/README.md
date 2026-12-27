# Loss-shaping constraints for peak-hour load forecasting
### A reproduction and extension of Hounie, Porras-Valenzuela & Ribeiro (ICML 2024)

This project reproduces and extends one paper:

> **Ignacio Hounie, Javier Porras-Valenzuela, and Alejandro Ribeiro. "Loss Shaping Constraints for Long-Term Time Series Forecasting." *Proceedings of the 41st International Conference on Machine Learning (ICML)*, 2024.**
> University of Pennsylvania, Department of Electrical and Systems Engineering.
> Paper: https://arxiv.org/abs/2402.09373 · Official code: https://github.com/jotaporras/loss-shaping

The method, the theory, and the primal-dual algorithm are all theirs. My parts are a from-scratch re-implementation, a small-scale reproduction of their main result, and a test of the idea on a problem I care about: forecasting electricity demand in my own utility zone (PECO, Philadelphia), with a stricter error limit during the 4-8 pm evening peak.

## Why I picked this paper
I've been building load-forecasting tools for the PJM grid, and the thing that always bothered me is that a model can look good "on average" while being off at the exact hours that matter. Grid operators care most about the evening peak, when demand is highest and a forecast miss is most expensive. This paper asks the same kind of question for general forecasting. Instead of only minimizing the *average* error over the forecast window, it puts an upper limit (a constraint) on the error at *each* step, and it solves the constrained problem with a primal-dual method that learns one Lagrange multiplier per step. I wanted to see (1) whether I could reproduce their result, and (2) whether the same idea could cap peak-hour error on real grid data.

## What I did
1. **Read the paper and the official code**, then re-implemented the method in about 50 lines of PyTorch (`src/loss_shaping.py`): per-step loss, the Lagrangian `Σ (1/T + λᵢ)·ℓᵢ`, and dual ascent on the multipliers after every minibatch. I matched the paper's settings (dual step 0.01, dual init 1.0, 10 epochs, the 6-value cap grid from their Appendix C).
2. **Reproduced** ERM vs. loss shaping on the ETTh1 benchmark with two CPU-sized models (DLinear and a small patch Transformer) at 96- and 336-hour horizons.
3. **Extended** it to real PECO hourly load (EIA-930, 2019-2026): a day-ahead/week-ahead forecaster where only the 4-8 pm hours get a cap, compared against plain training, gradient boosting, and a simpler "just weight the peak hours more" baseline. I tested two settings: 1-7 days ahead with no weather, and 48 hours ahead with archived temperature forecasts.

## Results (test data, details and exact numbers in [results.md](results.md))
**Reproduction (ETTh1).** Loss shaping lowered average test MSE in all three settings (−2.2% to −6.4%). On the long 336-step horizon it also cut the worst forecast step by 16% and the spread of errors across the window by 10.5%. This matches the paper's main claim: competitive or better average error, with errors spread more evenly. One case (DLinear, 96 steps) improved on average but did not get flatter.

![ETTh1 per-step error](charts/ett_per_step_mse.png)

**Extension (PECO, 48 h ahead with temperature forecasts).** Capping only the 4-8 pm hours cut peak-hour MAPE from 4.43% to 4.28% and peak-hour RMSE from 319 to 308 MW (about −3.5%), and every one of 5 random seeds improved. The cost was average error, which rose from 4.07% to 4.36% because the off-peak hours got worse. Compared with gradient boosting, the peak-capped model had lower peak error (4.28% vs 4.51%) and an 11% smaller worst-hour error, but gradient boosting was better on average (3.90%).

![trade-off](charts/pjm_wx48_tradeoff.png)

**The honest parts:**
- A plain fixed weight on the peak hours (×8) reached the same point as the primal-dual method. On this problem the constraint approach did not beat hand-tuned weights. Its advantage is that you set the target in error units ("peak error ≤ X") instead of guessing a weight.
- For 1-7 days ahead without weather data, nothing I tried improved peak-hour error. My explanation is that the model can't fix errors caused by weather it never sees.
- With the paper's default dual step and my small dataset, the multipliers grow early in training and don't come back down, so the cap level hardly changed anything; the dual step size controlled the result instead. Holding the multipliers at zero for 5 warm-up epochs (my own change) made the cap behave like a real dial. The effect was small (peak MAPE −0.05 to −0.08 points) but consistent across all 5 seeds.
- In the week-ahead model, the learned multipliers on the peak hours grow from about 0.2 on day 1 to about 1.7 on day 7. They show exactly where the forecasting problem is hardest.

![dual variables](charts/pjm_week_duals.png)

## How to run it
CPU only, Python 3.10+.
```bash
pip install -r requirements.txt     # torch CPU build is fine
./run_all.sh                        # downloads data, runs every experiment, makes charts
```
Or step by step:
```bash
python src/prep_pjm.py              # EIA-930 -> data/peco_hourly.csv (set EIA_RAW_DIR if you already have the bulk files)
python src/fetch_weather.py         # Open-Meteo archived temperature forecasts for Philadelphia
python src/sweep_ett.py             # ETTh1 reproduction (resumable; re-run until "ALL DONE")
python src/sweep_pjm.py week        # PECO, 1-7 days ahead
python src/sweep_pjm.py wx48        # PECO, 48 h ahead with temperature forecasts
python src/analyze.py               # tables (results/tables.md, results/summary.json) + charts/
```

## Files
| Path | What it is |
|---|---|
| `src/loss_shaping.py` | My PyTorch implementation of primal-dual loss shaping (plus the optional dual warm-up) |
| `src/models.py` | DLinear and a small patch Transformer |
| `src/repro_ett.py`, `src/sweep_ett.py` | ETTh1 reproduction |
| `src/prep_pjm.py`, `src/fetch_weather.py` | Data pipeline for PECO load and temperature forecasts |
| `src/pjm_experiment.py`, `src/sweep_pjm.py` | PECO experiments: all methods and baselines |
| `src/analyze.py` | Aggregates results and draws the charts |
| `results.md` | Full write-up with every number |
| `results/` | Per-run JSON results, `summary.json`, `tables.md` |
| `charts/` | Per-step error curves, trade-off curves, dual variables |

## Data sources
- **ETTh1**: Zhou et al., Informer (AAAI 2021), https://github.com/zhouhaoyi/ETDataset
- **PECO hourly load**: U.S. Energy Information Administration, Hourly Electric Grid Monitor (Form EIA-930), sub-region `PE` of PJM, https://www.eia.gov/electricity/gridmonitor/
- **Temperature forecasts**: Open-Meteo Historical Forecast / Previous Runs API (https://open-meteo.com), CC BY 4.0

## Credit
All credit for the loss-shaping formulation, its duality analysis, and the primal-dual algorithm goes to Ignacio Hounie, Javier Porras-Valenzuela, and Alejandro Ribeiro (University of Pennsylvania). Their official implementation (forked from Autoformer) is at https://github.com/jotaporras/loss-shaping. I read it to match their training details, and the code here is my own re-implementation. DLinear follows Zeng et al. (AAAI 2023), and the patch Transformer follows the idea of PatchTST (Nie et al., ICLR 2023). Any mistakes in this reproduction or extension are mine.

— Rohan Singhal
