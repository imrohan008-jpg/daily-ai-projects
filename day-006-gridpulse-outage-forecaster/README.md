# Day 6 — GridPulse county outage forecaster (6 hours ahead)

**What it does:** At the end of each hour, for every county in Pennsylvania and its six neighbours, it predicts whether that county will have a **significant power outage in the next 6 hours**. It uses only what is known at that moment: which NWS warnings, watches and advisories are active (or already issued for later), the hour and month, the county's outages over the last few hours, and the county's own history.

**Significant outage (the target):** in at least one of hours t+1…t+6, customers out ≥ max(1% of the county's customers, 100). The 100-customer floor keeps a single feeder in a tiny county from counting.

## Data

**What was planned:** the UConn dataset (Saki, Sofia, Kar & Anagnostou, *"A spatiotemporally harmonized dataset of utility-reported power outages and NWS VTEC weather warnings for the contiguous United States (2015–2024)"*, Scientific Data 13:1387, 2026, doi:10.1038/s41597-026-08356-z; data at Zenodo doi:10.5281/zenodo.22651795).

**What was actually used, and why:** Zenodo returned `403 Forbidden – unusual traffic from your network` for every download from my machine (files, API, and repeated tries). So I rebuilt the county-hour join from the **same two sources UConn used**:
- **Outages:** DOE/ORNL EAGLE-I county outage records, 15-minute data (Brelsford et al., figshare doi:10.6084/m9.figshare.24237376), plus its modelled county customer counts (MCC.csv).
- **Weather alerts:** NWS VTEC watches/warnings/advisories from the Iowa Environmental Mesonet archive (the archive UConn cites). County-based alerts map to counties directly. Zone-based alerts map through the NWS zone–county correlation file (bp05mr24.dbx).

UConn's primary file would not have fit this task anyway. It keeps only county-hours that already have an outage *and* a matched warning, so it has no calm hours to learn "no outage" from.

**Subset:** PA, NJ, NY, DE, MD, OH, WV. That is 320 counties, 2018–2024 (hourly, UTC), 19.6M county-hours, of which 18.96M are usable.

**Missing ≠ zero** (the same caution UConn's paper stresses):
- EAGLE-I drops rows when 0 customers are out, so a missing county row *while the scraper was running* counts as 0.
- **Scraper down:** an hour where no county in the whole 7-state region has a record for ≥3 of its 4 slots is MISSING for every county (170 hours).
- **Blank `customers_out`** in the source means "unknown." That county-hour is MISSING, not 0 (184k county-hours).
- **County feed gaps:** a county that reports on ≥90% of days but goes silent for ≥3 days in a row has those days marked MISSING (1,327 county-days).
- Rows whose current hour is missing are dropped. A label is kept only if the next 6 hours show a significant outage, or all 6 hours were observed. Overall, 1.37% of county-hours are masked.

## Method
- **Time split (no shuffling):** train 2018–2021, validate 2022 (all tuning happens here), test 2023–2024 (scored once, at the end). The final models are refit on 2018–2022 with the settings chosen on 2022.
- **Features (84):** current % of customers out, max over the last 3/6/24 h, 1 h and 3 h change, "significant now," missing hours in the last 24 h. Also: 35 warning types active now, plus "pending" (issued but not started yet), and counts of active warnings/watches/advisories. County baseline: significant-outage rate and 99th-percentile % out, both from **training years only**, plus log of customers. Region-wide share of counties under a severe warning or already significant. Local hour and month.
- **Models:** logistic regression (standardized, log-scaled outage features) and scikit-learn HistGradientBoosting. Both are trained on all positives plus 10% of negatives, so the scores rank risk but are not calibrated probabilities.
- **Baselines:** (a) alert whenever a severe warning is active (SV/TO/SQ/HW/EW/WS/BZ/IS/HU/TR warnings). (b) persistence: alert if the county is significant right now. (b′) a stronger persistence that ranks counties by % out right now.

## Results — held-out test, 2023–2024

All usable county-hours (5.58M rows, 3.77% positive). "Recall @ top 1%" means: flag the riskiest 1% of county-hours and count the share of real next-6-hour outages caught. At this positive rate, a perfect model could catch at most **0.265**.

| Model | PR-AUC | ROC-AUC | Recall @ top 1% | Precision @ top 1% |
|---|---|---|---|---|
| (a) Severe warning active | 0.054 | 0.527 | 0.062 | 0.23 |
| (b) Persistence: significant now | 0.372 | 0.711 | 0.218 | 0.82 |
| (b′) Persistence: rank by % out now | 0.471 | 0.772 | 0.235 | 0.89 |
| Logistic regression | 0.522 | 0.849 | 0.237 | 0.89 |
| **Gradient boosting** | **0.551** | **0.860** | **0.250** | **0.94** |

**The harder question: new outages only** (the county is *not* significant at hour t; 5.47M rows, 2.21% positive; the most a 1% budget could catch is 0.453):

| Model | PR-AUC | ROC-AUC | Recall @ top 1% | Precision @ top 1% |
|---|---|---|---|---|
| (a) Severe warning active | 0.030 | 0.523 | 0.054 | 0.12 |
| (b′) Rank by % out now | 0.048 | 0.605 | 0.059 | 0.13 |
| Logistic regression | 0.107 | 0.740 | 0.109 | 0.24 |
| **Gradient boosting** | **0.122** | **0.759** | **0.122** | **0.27** |

**What this means:**
- Persistence carries most of the score: an outage happening now usually continues. Gradient boosting still beats the strongest persistence baseline on every metric, and it catches 94% of what a perfect model could at the 1% budget.
- On **new** outages, the model is **2.5–4×** better than the baselines in PR-AUC and roughly doubles recall at the same alert budget. It is still far from solved: 27% of its top alerts are real.
- A severe warning alone is a weak alarm. When one is active, the outage rate is about 8× the base rate (32% vs 3.8%), but most significant outages happen with no severe warning active.

**What matters most** (permutation importance on the 2022 validation year): current % of customers out, significant now, the county's historical outage rate, the share of the region already in outage, local hour, and the share of the region under a severe warning. **Warning types** that raise risk most (logistic-regression coefficients): Wind Advisory (WI.Y), High Wind Warning (HW.W), a Wind Advisory already issued for later, Severe Thunderstorm Watch and Warning, Tornado Watch, a pending High Wind Warning, then Ice Storm and Winter Storm Warnings. **Wind is the story in this region.** Flood and frost/freeze alerts carry essentially no signal.

Full output: `results.txt` (and `results.json`).

## Limits
- **Not the UConn file itself:** it is the same raw sources joined my way. Polygon-only storm warnings are matched through their county codes, not polygon intersection, and I did not apply UConn's 4-hour smoothing or reset screening.
- Zero-outage rows are absent in EAGLE-I, so an outage at a single utility whose feed failed while others kept reporting can still look like 0. Only region-wide outages, blank records, and long county silences are caught.
- The zone-to-county map is the 2024 version, applied to all years. The "pending" feature uses the alert's final start time, so later changes to that time could leak slightly.
- There is no actual weather data (wind speed, ice, rain), only alerts. Adding forecast gusts would very likely help the onset case most.
- Scores are rankings, not calibrated probabilities. Results cover one region and 2023–24 only.

## Run it
```
python forecaster.py build   # raw files in data/ -> data/panel.npz (~1 min)
python forecaster.py model   # features, tuning on 2022, test 2023-24 -> results.txt (~11 min, ~6 GB RAM)
```
The raw inputs in `data/` (~1.4 GB) are EAGLE-I yearly CSVs filtered to the 7 states, IEM warning CSVs per year, MCC.csv, and bp05mr24.dbx.

## Where this skill earns money
Utilities pay to stage line crews and mutual aid hours before a storm hits. Insurers and reinsurers price outage and business-interruption risk. Grid-resilience startups (outage prediction, backup-power and microgrid sellers) build products on exactly this kind of county-hour risk score.
