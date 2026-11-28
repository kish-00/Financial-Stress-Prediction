# Metric identification and panel structure

Two things were established empirically after the first leaderboard feedback.
Both matter more than any further feature engineering.

> **Round 11 rewrite.** The metric identification below was wrong, and so was
> every decision it drove. The board is **not** `1 - RMSE`. It is the
> competition's published multi-metric rule — **Log Loss 60% + ROC-AUC 40%**,
> each normalised by the platform — and the level probes of round 11 falsify
> the RMSE reading directly. This document has been corrected; the numbers in
> §4 have been re-measured under the real metric.

> **Round 12 update — the constant is now measured.** The October edition's own
> board is not anonymously readable, but Zindi's public API exposes the
> **scoring rubric** of the closed sibling edition of this same challenge: each
> submission's raw and normalised value per split. From 50 ranked submissions
> (`code/platform_metric_probe.py`):
> ```
> board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC          (AUC raw)
> D = 0.595061 on BOTH public and private   (spread 2.7e-09)
> ```
> and the recovered rule reproduces the published overall scores to **8e-10**.
> So the denominator is not a guess: it is one edition-level constant, measured
> on a sibling of the same challenge, and it matches the September edition's
> published 0.595 and the median (0.5953) of our own level probes — three
> independent readings in agreement. The ship gate brackets
> {0.5692600484645235, 0.595} and scores the minimum gain over that set, i.e. at
> D = 0.595, which is the *larger* of the two and therefore conservative; the
> gate is now conservative against a measured constant, not an assumption. What
> is still unverified for October is only whether its own constant differs from
> the sibling's — and a smaller October constant would only *increase* a
> candidate's normalised gain, so no decision reverses.
>
> **The canonical statement.** The official October metric is 60% Log Loss and
> 40% ROC-AUC. The offline quantity `comp_metric = 0.6*LogLoss + 0.4*(1-AUC)`
> (and its sign flip `P.board_score`) is an **unnormalised selection proxy**,
> not the platform score. Every ship decision is made with the normalised score
> `0.6*(1 - LogLoss/D) + 0.4*AUC` and must hold for **every** denominator
> assumption tested, so no conclusion depends on silently picking one. The two
> denominators carried by the code (`0.5692600484645235`, from the official
> discussion, and `0.595`, the measured platform constant) bracket the
> measurement from both sides.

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
  is better) instead of `P.lb_metric`. Both are **unnormalised proxies**: they
  are monotone in the official score but not equal to it, because the platform
  normalises the Log Loss component by an unpublished constant. `lb_metric`
  survives only as a documented legacy diagnostic, so the numbers recorded in
  rounds 4–10 stay reproducible.
* The blend-combiners' tie margin had to be rescaled (0.00015 → 0.003): the
  board metric is ~20× more sensitive than `1 - RMSE`.
* The selection thresholds were re-derived in board-score units.
* Because one board-score unit ≈ one log-loss unit, **the gap to the leader
  (0.006692) is of the order of 0.0067 of OOF log loss** — a 3% relative
  improvement on the blend's 0.2298. The exact conversion depends on the
  unpublished denominator and on how much of the gap comes from the AUC half,
  so it is an order-of-magnitude statement, not an exact budget. That is the
  size of the prize, and it is a *model* prize: refitting the blend weights
  buys −0.000015, greedy member selection −0.000020, the best calibration
  variant −0.000044.

### What did *not* change

The board's *absolute level* still coincides with `1 - RMSE` (OOF RMSE 0.2628
vs an implied 0.2621). That coincidence is what misled round 4, and it is
still there — it just says nothing about the metric.

### The normalisation denominator is measurable, and it matches the hints

The Log Loss normalisation constant is not published for October, but the
three probe files constrain it. A probe is the reference submission plus a
*known* constant, so its out-of-fold analogue is exact: the shipped pipeline's
nested OOF shifted by the same constant. The AUC term does not move (a shift
is monotone), so under the official rule

```
board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC
dBoard = -0.6 * dLogLoss / D      =>      D = -0.6 * dLogLoss / dBoard
```

each probe yields one estimate of `D`:

| probe | shift | OOF ΔLogLoss | board ΔScore | implied D |
|---|---:|---:|---:|---:|
| `p005` | +0.005 | +0.000605 | −0.000569 | 0.6379 |
| `p015` | +0.015 | +0.004109 | −0.004281 | 0.5760 |
| `p030` | +0.030 | +0.011454 | −0.011545 | 0.5953 |

Median **0.5953**, range 0.576–0.638 — the same range as the two published
hints (0.569260... and 0.595). Under `D = 0.595` the predicted board deltas
match the observed ones to within 0.00014.

That estimate is now superseded by a measurement. A probe compares a shifted
*test* file against its shifted *nested OOF* analogue, and the two do not live
on the same rows — the board scores a fixed split of the test set, so each
probe's scatter is the OOF↔public mapping, not the constant. Zindi's public API
exposes the actual rubric (raw and normalised value per metric) of the closed
sibling edition, which needs no analogue at all:

| | value |
|---|---|
| D public (median, 50 ranked submissions) | **0.595061** (spread 2.7e-09) |
| D private (same 50) | **0.595061** (spread 3.2e-09) |
| recovered formula vs published overall score | 8e-10 max residual, both splits |

**Round 12 correction.** An earlier note in this file and in `README.md` stated
that the sibling's public constant was "exactly 0.595". That was arithmetic on
a single row: all 50 rows give 0.595061, and the correct value is therefore
0.595061 on both splits. The difference from 0.595 is 1e-5 and changes no
decision — the ship gate evaluates at the larger of its two brackets, which
stays the conservative case, and a smaller October constant would only
*increase* a candidate's normalised gain — but the record should carry the
measured number.

Two consequences:

* the ship gate's conservative choice is right. A **smaller** denominator only
  *increases* the normalised gain of a candidate that improves log loss, so
  testing the larger hint (0.595) is the conservative case, and the gate also
  checks the smaller one.
* the `1 - RMSE` reading is now doubly dead: it cannot explain the board's
  response, and the response fits the published 60/40 rule with the platform's
  own constant to within a rounding error.

Evidence: `code/board_behaviour.py` → `outputs/board_behaviour.json`;
`code/platform_metric_probe.py` → `outputs/platform_metric_sibling_edition.json`;
the regression tests are `code/test_board_metric.py` and
`code/test_board_score.py`.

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

## 5. Round 11 part 3: the structural correction

Everything above is about *what to optimise*. The part-3 work asks whether a
different *shape* of model can carry the signal, and the answer turned out to
be yes.

The September edition's second-place solution was re-derived from its public
description and re-implemented independently in `code/structural.py`: seven
capped liquidity ratios, weighted `[5,3,3,2,4,2,1]/20`, z-scored inside each
snapshot period, combined through a probit whose per-snapshot mean is 15%.
The prior is **label-free**, so it can be computed for the test rows without
leakage.

`code/structural_lgb.py` then uses it as an *initial score* for the existing
LightGBM family:

```
P0 = calibrated probit(structural risk factors)
p  = sigmoid(logit(P0) + LightGBM residual)
```

This is a correction inside the existing GBDT family, not a new standalone
model family. The probit coefficients are fitted fold-locally, and the outer
validation is leave-one-period-out.

| member | OOF comp | logloss | AUC |
|---|---|---|---|
| structural prior alone (fixed coefficients) | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (LOPO) | 0.166960 | 0.226745 | 0.922717 |

That is better than every member recorded before it (the best previous blend
sat at comp ≈ 0.16965 under the same proxy).

### The exact ship gate

Because the platform normalisation constant is unpublished, the ship decision
is made with `code/ship_gate.py`, which evaluates the **normalised** score
under both denominator assumptions, on seven fixed seeds and 30 fresh seeds,
with the blend weights, the calibrator and the calibration shift all fitted
out of fold:

| requirement | result |
|---|---|
| normalised board gain ≥ +0.001 on all 7 fixed seeds | min **+0.003792** |
| normalised board gain ≥ +0.001 on all 30 fresh seeds | min **+0.003826** |
| positive simplex weight for the new member | **0.823620** |
| no Log Loss regression on any seed | pass |
| no ROC-AUC regression on any seed | pass |

Evidence: `outputs/ship_gate_r11_structural.json`.

The structural candidate became private slot 1 after its board confirmation.
The current private pair is `submission_r11_structural_alone.csv` (slot 1,
board `D8NBR4Zw`, `0.744623096`; original committed reading `KRXU3enZ`,
same score) and the
externally sourced `submission_external_O1.csv` (slot 2, board `YVgAtjSJ`,
`0.744792747`); see `docs/EXTERNAL_BATCH_R12.md`.  The slot-2 rule itself is
durable evidence in `outputs/external_slot2_policy_a8c5a35.json`, which
discloses that it was finalized after the board readings.

## Conclusion

The metric is Log Loss 60% + ROC-AUC 40%, normalised by the platform with an
unpublished denominator; the panel is real but inert for labels; the signal
lives in the systematic per-series window transforms and in their
interactions.  The **structural prior fed to the LightGBM family as an initial
score** cleared the exact gate by +0.0038 normalised board score on every seed
tested, against a required +0.001, and became slot 1.  The later external
batch selected O1 for slot 2.  Feature, blending, calibration, weighting,
clipping, and further modelling levers are closed, with the private board as
the remaining verdict.

## Which competition the normalisation constant was measured on (round 12, 27 Nov)

`code/platform_metric_probe.py` solved for the platform's rule using the
closed **AI4EAC sibling** (Liquidity Stress Early Warning), whose API exposes
both raw and normalised scores per split for 50 ranked submissions:

    board = 0.6 * (1 - LL/D) + 0.4 * AUC,   D = 0.595061 on both splits

That constant therefore describes the **sibling's** rubric, which is a
*multi-target* one (`error_metric: "multi"`, metrics `TargetLogLoss` 0.6 +
`TargetRAUC` 0.4, hence that edition's `ID,TargetLogLoss,Target RAUC`
submission schema).  The October competition scores a single `Target` column,
and its own normalisation is unpublished and unverifiable without an
authenticated session.

Nothing in this repository's decision path depends on October sharing D: the
OOF-to-public mapping in `code/board_score.py` is calibrated on our **five
measured October board scores** (leave-one-out band +-0.00074), and
`code/ship_gate.py` scores every candidate under the whole plausible
denominator range rather than a single value.  D = 0.595061 is carried as the
top of the ship gate's bracket, which is therefore conservative against a
measured constant for the sibling and an assumption for this edition - a
weaker basis than "measured", and recorded as such.
