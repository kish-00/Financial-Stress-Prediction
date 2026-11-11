# v3 — structural analysis and feature engineering notes

This documents the work done on top of the v1/v2 baseline, and the analysis that
drove it.

## 1. Metric

The challenge metric (as documented for this competition) is

```
competition_score = 0.6 * LogLoss + 0.4 * (1 - ROC_AUC)      # lower is better
```

Note that minimising this is **exactly equivalent** to maximising
`0.6 * (1 - LogLoss) + 0.4 * ROC_AUC`, so the leaderboard may display either
orientation without changing what an optimiser should do.

All experiments below report the score computed on **out-of-fold (OOF)**
predictions from a stratified 5-fold split (seed 42), so the number is an honest
held-out estimate.

## 2. What the baseline was missing

The v1 feature set (707 features) summarised each `category x metric` series with
`sum6, mean6, std6, max6, m1, m6, wma, ...`. The raw monthly columns were kept,
but the *relative* structure between the most recent and the older months was not
encoded.

Univariate analysis of the target against raw monthly values showed an unusual
pattern:

| series | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| `daily_avg_bal` | .561 | .562 | .561 | .515 | .513 | .517 |
| `deposit_total_value` | .569 | .572 | .572 | .509 | .516 | .513 |
| `received_total_value` | .550 | .556 | .552 | .504 | .504 | .505 |
| `withdraw_total_value` | .518 | .513 | .514 | .547 | .536 | .542 |

(values are `max(AUC, 1 - AUC)`; signal is concentrated in **M1-M3**, while
withdrawals carry their signal in **M4-M6**).  In other words the label depends
on a *recent vs older* contrast, not on the 6-month average.

A window-split search confirmed it — the 3-month / 3-month split is optimal:

| feature (recent-3 vs old-3 means) | AUC |
|---|---|
| `bal_r3 / bal_o3` | **0.726** |
| `inflow_r3 / outflow_r3` | **0.719** |
| `bal_r3 - bal_o3` | 0.696 |
| `net_r3 / bal_r3` | 0.684 |
| `deposit_r3 / withdraw_r3` | 0.666 |

For comparison, the best raw single feature tops out at AUC 0.573, and a linear
model on ~90 log-ratio features reaches AUC 0.867 — the signal is real but
strongly non-linear.

## 3. Feature sets

| level | features | what is added |
|---|---|---|
| 1 | 707 | original baseline FE |
| 2 | 979 | + per-category ratios (avg tx size, burstiness, CV), linear trends, r3/o3 sums, balance/flow coverage ratios, profile interactions, categorical cross-combinations |
| 3 | 1211 | + systematic `r3` vs `o3` window statistics for **every** series (level, difference, ratio, relative change, plus an `r2` vs `o4` variant), flow-coverage and runway ratios |

Implementation: `code/pipeline.py` (`add_features_v1/v2/v3`).

## 4. Results (OOF)

5-fold / seed 42 unless stated otherwise:

| run | features | score ↓ | logloss | AUC |
|---|---|---|---|---|
| LightGBM v1 baseline | 707 | 0.2067 | 0.2706 | 0.8893 |
| LightGBM v2 | 979 | 0.1829 | 0.2452 | 0.9104 |
| CatBoost v2 | 979 | 0.1812 | 0.2428 | 0.9111 |
| LightGBM v3 | 1211 | 0.1750 | 0.2362 | 0.9168 |
| CatBoost v3 | 1211 | 0.1720 | 0.2327 | 0.9190 |
| LightGBM v3, Optuna-tuned, 10-fold | 1211 | 0.1730 | 0.2341 | 0.9187 |
| CatBoost v3, 10-fold | 1211 | 0.1718 | 0.2324 | 0.9192 |
| HistGB v3, 10-fold | 1211 | 0.1752 | 0.2365 | 0.9167 |
| **nested stack of the three (final)** | 1211 | **0.1713** | **0.2318** | **0.9195** |

The v1 row exactly reproduces the original baseline (logloss 0.2700,
AUC 0.8892), which validates the harness.

Calibration of the final OOF predictions is close to perfect: mean prediction
0.1533 vs base rate 0.1500, and predicted vs observed rates track within ~0.01
across all deciles and within every `segment` / `region` / `earning_pattern`
group. Temperature scaling and isotonic recalibration were tested and did **not**
improve the score.

## 5. Other checks

* **Adversarial validation** (v1 features): AUC 0.506 — train/test are drawn from
  the same distribution, so CV rank is a reliable proxy for leaderboard rank.
* **Duplicate leakage**: no exact or near-duplicate rows within train, and no
  test row matches a train row.
* **ID**: hash-like, no signal (target rate ~0.15 for every first-hex digit).
* **Train/test drift on the key feature**: `bal_r3/bal_o3` median 0.999 (train)
  vs 1.003 (test); share below 0.5 is 7.0% in both.

## 6. Reproduce

```bash
./run_all.sh                     # env + 5-fold LGB + CatBoost + stack + submission
```

or individually:

```bash
python code/exp.py --model lgb --level 3 --folds 5 --tag lgb_v3
python code/exp.py --model cat --level 3 --folds 5 --tag cat_v3
python code/blend.py --runs lgb_v3 cat_v3 --method stack --tag blend_v3 --write
```
