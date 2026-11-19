# Metric identification and panel structure

Two things were established empirically after the first leaderboard feedback.
Both matter more than any further feature engineering.

## 1. The leaderboard metric is `1 - RMSE`

Earlier work optimised

```
comp_metric = 0.6 * LogLoss + 0.4 * (1 - ROC_AUC)
```

That was a guess. Once a submission score came back it could be tested. The
shipped model (`submission_final.csv`) had these out-of-fold statistics:

| quantity | OOF value |
|---|---|
| logloss | 0.23178 |
| AUC | 0.91949 |
| Brier | 0.06960 |
| RMSE | 0.26382 |

and scored **0.737296136** on the public board. Candidate formulas evaluated on
the same OOF predictions:

| candidate | value | distance to the observed 0.73730 |
|---|---|---|
| **1 - RMSE** | **0.73618** | **0.00112** |
| 0.5·(1-logloss) + 0.5·(1-RMSE) | 0.75220 | 0.01490 |
| 1 - logloss | 0.76822 | 0.03092 |
| 0.6·(1-logloss) + 0.4·AUC | 0.82873 | 0.09143 |
| AUC | 0.91949 | 0.18219 |

`1 - RMSE` is the only candidate within sampling noise, and the residual
+0.0011 is the expected direction: the submitted test predictions are averaged
over fold models, so their RMSE is slightly better than the single-model OOF
predictions it is compared against.

> **Correction (round 10).** The metric identification is still the best
> explanation of the board's *level* — all four files the board has scored
> have board-implied RMSEs within 0.0007 of their OOF counterparts, and no
> high-risk subset of the rows reproduces that level. But it does **not**
> explain the board's *response*. Across the four scored files the score is
> almost a linear function of the submission's mean prediction
> (`score = 0.737021 + 0.28606 × (mean − 0.15)`, R² = 0.995), while 1-RMSE on
> a train-like population predicts a slope of ≈ 0 there. A distribution-free
> bound derived from the files themselves says the observed gap requires the
> scored rows' positive rate to be ≥ 0.2078, which the model's own test
> predictions (mean 0.1527, same spread as training) contradict. So the board
> has a level sensitivity that plain 1-RMSE cannot produce, and the metric
> question is reopened in that narrow form. See `docs/CLOSED_LEADS.md` §13 and
> `code/board_behaviour.py`.
>
> The identification above also rests on a **single** board point, and on
> candidates that were all close to 1-RMSE in value. Both external solution
> repos describe the competition metric as `0.6·LogLoss + 0.4·(1−ROC-AUC)`,
> which is far more sensitive to the prediction *level* than RMSE is, and
> whose gap signs fit three of our four observed board gaps better than
> 1-RMSE does.

Consequences, all of which change the modelling:

* The right offline target is `P.lb_metric` (`1 - RMSE`), now reported by
  `run_cv` next to the old composite.
* **LightGBM was not the best model.** Ranked by the real metric on identical
  5-fold OOF predictions:

  | model | 1-rmse |
  |---|---|
  | HistGB | **0.73277** |
  | LightGBM | 0.73381 |
  | CatBoost | 0.73580 |

  HistGB is *last* on logloss/AUC and *first* on RMSE. It also trains in 160 s
  vs 600 s+ for LightGBM.
* Model combination must minimise squared error, not logloss. `code/blend_rmse.py`
  fits three combiners (simplex weights in probability space, weighted logit
  average with bias, unconstrained least squares) under an outer CV, and picks
  the best by `1 - RMSE`.
* Post-processing tuned for RMSE gave nothing: nested MSE-optimal temperature
  scaling moved the score by +0.0001, and shrinking toward the base rate hurt.

### Why training with a squared-error objective did not help

`lgbreg` / `catreg` / `hgbreg` wrappers optimise L2 on the 0/1 target directly
(the Brier-score gradient). Results were flat:

| run | 5-fold 1-rmse |
|---|---|
| HistGB, logloss | 0.73277 |
| HistGB, squared error | 0.73293 |
| LightGBM, squared error | 0.73367 |
| CatBoost, squared error | 0.73407 |

The labels are binary, so any well-regularised fit is pulled to the same
conditional mean; only the loss's tail weighting differs, and that is handled
by early stopping.

### Where the remaining error lives

Squared error by decile of predicted risk (current stack, Brier 0.0696):

| decile | mean pred | observed rate | share of total SSE |
|---|---|---|---|
| 0-5 | 0.004-0.046 | 0.002-0.051 | 13.1% |
| 6 | 0.084 | 0.098 | 12.6% |
| 7 | 0.167 | 0.173 | 20.3% |
| 8 | 0.355 | 0.351 | 31.8% |
| 9 | 0.788 | 0.776 | 21.1% |

Calibration is right everywhere; the error is pure discrimination noise in the
0.1-0.8 band. There is no cheap win in the tails.

## 2. The data is a 10,000-customer panel

Hashing the eight profile columns (`arpu, age, gender, region, smartphone,
segment, earning_pattern, x_90_d_activity_rate`):

```
train rows: 40,000     unique profiles: 10,000     rows per profile: exactly 4
test  rows: 30,000     all 30,000 fall inside a train profile group
```

Every profile column is constant within a group, while the behavioural columns
are not — i.e. the profile is a customer key and each row is a different
observation period of the same customer (4 in train, 3 in test).

This looks like the exploitable structure of the challenge. It is not:

* **Labels do not persist.** Distribution of the per-customer stress rate over
  the 4 train rows:

  | stressed rows of 4 | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | observed | 5260 | 3629 | 973 | 127 | 11 |
  | binomial(4, 0.15) | 5220 | 3684 | 975 | 115 | 5 |

  Independence across periods, so a customer's train labels say nothing about
  its test rows beyond the base rate (and the AUC of a customer's historical
  stress rate on its own rows is ~0.5).
* **The month windows do not overlap.** Across all 120,000 ordered
  within-customer row pairs there is not a single exact 1-month or 2-month shift
  match in the balance series, so the panel cannot be stitched into one long
  timeline and there is no "future row" that reveals the target window.

The one legitimate use of the panel is transductive normalisation: a
customer-level statistic over its 7 rows uses features only, never labels, so
it is available at prediction time. `code/exp_cust.py` adds within-customer
z-scores and deviations for balances and flows, built over train+test together:

| run | 5-fold 1-rmse |
|---|---|
| HistGB v3 | 0.73277 |
| HistGB v3 + customer-normalised features | 0.73256 |

+0.0002 — noise. The customer's own scale is already implied by the
within-row `r3/o3` ratios.

## Conclusion

The panel structure and the metric re-identification between them do not unlock
a large gain, but the metric correction did change which model is considered
best and how models are combined. Remaining headroom is in ensembling and
hyper-parameter search on HistGB, not in new structure.

## 3. Final assembly under the corrected metric

HistGB was tuned with Optuna (60 trials, 3-fold on a 60% subsample, objective
= RMSE). Winning config: `lr 0.0163, max_leaf_nodes 15, min_samples_leaf 149,
l2 0.62, max_bins 255, early stopping on a 10% split`.

| model | folds | 1-rmse |
|---|---|---|
| LightGBM (tuned, seed-avg) | 10 | 0.73513 |
| CatBoost (seed-avg) | 10 | 0.73603 |
| HistGB default | 10 | 0.73361 |
| **HistGB Optuna-tuned** | 10 | **0.73446** |
| HistGB squared-error | 5 | 0.73293 |
| CatBoost squared-error | 5 | 0.73407 |
| MLP (quantile-scaled, 256-128) | 5 | 0.70684 |

Final blend (non-negative simplex weights fitted on OOF, nested-validated):

| combiner | nested 1-rmse |
|---|---|
| simplex weights, probability space | **0.73623** |
| weighted logit average + bias | 0.73628 |
| unconstrained least squares | 0.73630 |

Weights: LightGBM 0.287, CatBoost 0.643, CatBoost-RMSE 0.068, HistGB ~0.002.
The three GBMs are correlated above 0.99, so the blend saturates at ~0.7362 -
the extra models add nothing beyond the two strongest.

Shipped: `submission_final_rmse.csv`, expected public ~0.7374 (the previous
submission had OOF 0.73618 and scored 0.737296; test-time fold averaging
consistently lifts OOF by about +0.0011).

Things that were tried and did **not** help, so they can be skipped next time:
squared-error objectives, native HistGB categorical partitions, customer-level
normalisation, MLP diversity, RMSE-optimal temperature scaling, shrinking toward
the base rate, and adding more correlated GBMs to the blend.

## 4. v4 feature-family ablation

Stage A built a **paired** ablation harness (`code/ablate.py`): the same model,
the same folds and the same seeds are used with and without a feature family,
so the delta is attributable to the family rather than to fold luck. Measured
noise of the paired comparison is ~1e-4, far below the +0.0005 ship gate.
Baseline: v3 features, Optuna-tuned HistGB, 5-fold -> 1-RMSE 0.73419 (seed 42)
/ 0.73470 (seed 1337).

| family | what it adds | delta seed 42 | delta seed 1337 | verdict |
|---|---|---|---|---|
| B1 runway | liquidity runway / coverage / income-normalised flow | +0.00004 | -0.00003 | DROP |
| B2 shock | drawdowns, outflow bursts, deficit months, consecutive declines | -0.00005 | +0.00009 | DROP |
| B3 recency | exponentially decayed windows, alternative split points | -0.00007 | -0.00007 | DROP |
| B4 regime | category mix shift r3 vs o3, activity x flow | +0.00012 | -0.00020 | DROP |
| B5 segment | segment-relative normalisation and percentile of key ratios | +0.00012 | -0.00014 | DROP |
| B7 flags | indicators at the observed stress-rate breakpoints | -0.00002 | +0.00009 | DROP |
| B8 timing | cross-window cash timing mismatch, composite indices | -0.00003 | -0.00019 | DROP |
| **B6 interact** | **pairwise products/ratios of the top-20 features by gain** | **+0.00096** | **+0.00079** | **KEEP** |

Eight of the nine families are worth nothing: v3 already extracts essentially
everything the raw 182 columns contain, and more derived aggregates of the same
quantities add no information.

The exception is **interactions**, and the direction is informative. Every
family that summarised a series differently failed; the one family that let the
model *multiply* the strong summaries against each other helped, and it
improved AUC (0.9174 -> 0.9183), logloss (0.2355 -> 0.2338) **and** RMSE at the
same time. That is the signature of a genuinely missing interaction, not of a
calibration artefact (nested temperature scaling on the interaction model
changes the score by +0.00005, so it is already well calibrated).

### The panel, checked properly

The customer label history was re-tested with a proper power calculation rather
than an eyeball match against a binomial:

```
variance of the per-customer stress rate: observed 0.032753, binomial 0.031875
ICC estimate ~0.0069
leave-one-out AUC of a customer's other 3 labels: 0.5081 (sd 0.0049)
```

So a customer's stress history is worth nothing (AUC 0.508), and the earlier
observation that the per-customer rate distribution "looks binomial" was
correct. The panel is a dead end for labels.


