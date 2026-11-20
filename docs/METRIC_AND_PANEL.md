# Metric identification and panel structure

Two things were established empirically after the first leaderboard feedback.
Both matter more than any further feature engineering.

> **Round 11 rewrite.** The metric identification below was wrong, and so was
> every decision it drove. The board is **not** `1 - RMSE`. It is the
> competition's published multi-metric rule — **Log Loss 60% + ROC-AUC 40%**,
> each normalised by the platform — and the level probes of round 11 falsify
> the RMSE reading directly. This document has been corrected; the numbers in
> §4 have been re-measured under the real metric.

## 1. The leaderboard metric is Log Loss + ROC-AUC (round 11)

### What round 4 believed, and why

Round 4 compared an *un-normalised* composite (`0.6·LogLoss + 0.4·(1−AUC)`)
against the board's *normalised* score, saw a ≥ 0.015 mismatch, and concluded
that the board used RMSE instead. The mismatch was an artefact of comparing
two differently-normalised quantities, not evidence about the loss function.

The confusion was reinforced by a coincidence: the shipped model's OOF RMSE
(0.2628) implies a board value (0.7372) within 0.0011 of what the board
actually returned (0.73730). The *level* of `1 - RMSE` matches the board
almost exactly — and it still does — but the level is not the metric. The
board's *response* to a change in the submission is what identifies the loss,
and that response is log loss.

### The falsification (round 11 level probes)

Five files were submitted that differ from the shipped `poly3` submission only
by a **constant shift** of the probabilities (the rows pinned at the clipping
ceiling excepted). Their board scores:

| file | mean prediction | board score |
|---|---|---|
| `cal` (recentred) | 0.150317 | 0.737074009 |
| `logit` | 0.150373 | 0.737165114 |
| `inc` (incumbent) | 0.152726 | 0.737806961 |
| `poly3` (shipped) | 0.153199 | **0.737930402** |
| `p005` | 0.158133 | 0.737361044 |
| `p015` | 0.167974 | 0.733649667 |
| `p030` | 0.182687 | 0.726385180 |

Three independent arguments kill the RMSE reading:

1. **The literal RMSE algebra is impossible.** Under a literal `1 - RMSE`
   reading, each shifted file implies a positive rate on the scored rows;
   the implied rates are 0.2296 / 0.1254 / 0.0841 / 0.0633 — a spread of
   0.166, where a 6,000-row split carries a sampling error of about ±0.006.
   The four files cannot all be scoring the same rows.
2. **The response is the log-loss response.** The board's sensitivity to the
   shift is `dScore/dLogLoss = −0.97 / −1.07 / −1.03` for the three probes,
   while the AUC part of the metric does not move at all (a shift is monotone,
   so |ΔAUC| < 1e-5) and RMSE moves 5–12× less than the board score does.
   One unit of OOF log loss ≈ one unit of board score.
3. **The written rule fits the board better.** Fitted to the five board
   scores of the family, the LogLoss+AUC rule leaves an rms residual of
   0.000140; any affine function of RMSE leaves 0.000437 — 3.1× worse.

The regression test that pins all of this down is `code/test_board_metric.py`.

### Consequences (all of them)

* Every decision site now consumes `P.board_score` (= `−comp_metric`, higher
  is better) instead of `P.lb_metric`. `lb_metric` survives only as a
  documented legacy diagnostic, so the numbers recorded in rounds 4–10 stay
  reproducible.
* The blend-combiners' tie margin had to be rescaled (0.00015 → 0.003): the
  board metric is ~20× more sensitive than `1 - RMSE`.
* The selection thresholds were re-derived in board-score units.
* Because one board-score unit ≈ one log-loss unit, **the gap to the leader
  (0.006692) is ≈ 0.0067 of OOF log loss** — a 3% relative improvement on the
  blend's 0.2298. That is the size of the prize, and it is a *model* prize:
  refitting the blend weights buys −0.000015, greedy member selection
  −0.000020, the best calibration variant −0.000044.

### What did *not* change

The board's *absolute level* still coincides with `1 - RMSE` (OOF RMSE 0.2628
vs an implied 0.2621). That coincidence is what misled round 4, and it is
still there — it just says nothing about the metric.

### Why training with a squared-error objective did not help

`lgbreg` / `catreg` / `hgbreg` wrappers optimise L2 on the 0/1 target directly
(the Brier-score gradient). Results were flat, under either metric:

| run | board comp (lower is better) |
|---|---|
| HistGB, logloss | 0.17650 |
| HistGB, squared error | 0.17885 |
| LightGBM, squared error | 0.17767 |
| CatBoost, squared error | 0.18025 |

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

## 2. The data is a 10,000-customer panel with four periods

Hashing the eight profile columns (`arpu, age, gender, region, smartphone,
segment, earning_pattern, x_90_d_activity_rate`):

```
train rows: 40,000     unique profiles: 10,000     rows per profile: exactly 4
test  rows: 30,000     all 30,000 fall inside a train profile group
```

Every profile column is constant within a group, while the behavioural columns
are not — i.e. the profile is a customer key and each row is a different
observation period of the same customer (4 in train, 3 in test).

### The period structure (new in round 11)

Train is **customer-major**: customer *i* owns rows 4i … 4i+3, and the period
of a row is `row index mod 4`. Every period holds exactly 10,000 rows and
exactly 1,500 positives (base rate 0.150000 in each). Test is the same 10,000
customers × 3 further periods, in the same customer order.

This makes the board's task structurally "train on the periods before P,
predict period P", which random StratifiedKFold does not reproduce. It is the
reason `code/pipeline.py` now has `run_lopo_cv` (leave-one-period-out) and
`code/lopo.py`.

Two cautions:

* The per-period spread of the shipped pipeline under random CV
  (0.173372 / 0.169760 / 0.166322 / 0.169368, spread 0.00705) is *larger*
  than the whole gap to the leaderboard leader, so per-period reporting is
  mandatory — a candidate that wins on the pooled number and collapses in one
  period is a bad bet.
* Leave-one-period-out is a **different estimator** (each fold sees three
  periods, not 80% of the rows), so it is a candidate pipeline that has to be
  gated like any other, not a free upgrade.

### The panel is not exploitable for labels

* **Labels do not persist.** Distribution of the per-customer stress rate over
  the 4 train rows:

  | stressed rows of 4 | 0 | 1 | 2 | 3 | 4 |
  |---|---|---|---|---|---|
  | observed | 5260 | 3629 | 973 | 127 | 11 |
  | binomial(4, 0.15) | 5220 | 3684 | 975 | 115 | 5 |

  Independence across periods (ICC ≈ 0.007, leave-one-out AUC of a customer's
  other three labels 0.508), so a customer's train labels say nothing about its
  test rows beyond the base rate.
* **The month windows do not overlap.** Across all 120,000 ordered
  within-customer row pairs there is not a single exact 1-month or 2-month shift
  match in the balance series, so the panel cannot be stitched into one long
  timeline and there is no "future row" that reveals the target window. The
  four train rows are independent six-month snapshots, not a rolling window.

The one legitimate use of the panel is transductive normalisation: a
customer-level statistic over its 7 rows uses features only, never labels, so
it is available at prediction time. Under the board metric the `custagg`
family is worth about +0.0001 — noise.

## 3. Where the signal actually lives: the feature-level curve

Rounds 4–10 read "no feature family helps" off a table of hand-designed
liquidity formulas. Re-measured under the board metric, that conclusion is
right about the *hand-designed* families and wrong about *feature engineering*
in general. The steepest curve in the project is the feature level itself
(LightGBM proxy, identical folds and params, board metric):

| feature set | columns | comp | logloss | AUC |
|---|---|---|---|---|
| v1 (raw monthly aggregates + per-category summaries) | 707 | 0.216222 | 0.279799 | 0.879142 |
| v2 (+ behavioural dynamics: ticket size, burstiness, volatility, trends) | 979 | 0.189040 | 0.251932 | 0.905297 |
| v3 (+ systematic 3-vs-3 window features per series) | 1211 | 0.176700 | 0.238285 | 0.915679 |
| v3 + `interact` (pairwise products of the top-20 features) | 1442 | **0.175959** | 0.237254 | 0.915984 |

v2 → v3 alone is worth +0.0123, and v1 → v2 +0.0272: **the only two things
that ever moved this project are systematic per-series window transforms.**
Every hand-written liquidity family (runway, shock, recency, regime, segment,
flags, timing) is *negative* under the board metric.

## 4. v4 feature-family ablation, re-measured under the board metric

Stage A built a **paired** ablation harness (`code/ablate.py`): the same model,
the same folds and the same seeds are used with and without a feature family,
so the delta is attributable to the family rather than to fold luck. Measured
noise of the paired comparison is ~1e-4. The table below is the round-8
sweep re-scored under the real metric (HistGB, 5-fold, seeds 42/1337; the
`1-RMSE` verdict that closed these leads is in parentheses):

| family | what it adds | delta seed 42 | delta seed 1337 | verdict |
|---|---|---|---|---|
| B1 runway | liquidity runway / coverage / income-normalised flow | −0.00014 | −0.00019 | DROP (was flat) |
| B2 shock | drawdowns, outflow bursts, deficit months, consecutive declines | −0.00010 | −0.00000 | DROP (was flat) |
| B3 recency | exponentially decayed windows, alternative split points | −0.00019 | −0.00031 | DROP (was flat) |
| B4 regime | category mix shift r3 vs o3, activity x flow | −0.00014 | +0.00000 | DROP (was flat) |
| B5 segment | segment-relative normalisation and percentile of key ratios | +0.00010 | +0.00004 | DROP (was flat) |
| B7 flags | indicators at the observed stress-rate breakpoints | −0.00003 | −0.00007 | DROP (was flat) |
| B8 timing | cross-window cash timing mismatch, composite indices | −0.00028 | −0.00052 | DROP (was flat) |
| B9 custagg | customer-level aggregates over the 7 rows | +0.00009 | +0.00009 | flat |
| **B6 interact** | **pairwise products/ratios of the top-20 features by gain** | **+0.00136** | **+0.00106** | **KEEP** |
| B6b interact3 | deeper interaction set | +0.00067 | +0.00072 | keep under test |

The direction is informative. Every family that summarised a series
*differently* failed; the one family that let the model *multiply* the strong
summaries against each other helped, and it improved AUC, logloss **and**
RMSE at the same time — the signature of a genuinely missing interaction, not
of a calibration artefact.

## Conclusion

The metric is Log Loss + ROC-AUC; the panel is real but inert for labels; the
signal lives in the systematic per-series window transforms and in their
interactions. The remaining headroom is in **feature engineering of that
systematic kind** (round 11's v5 window expansion) and in **better models**,
not in blending — every blending, calibration, weighting and clipping lever
has been measured and is worth ≤ 0.00005.
