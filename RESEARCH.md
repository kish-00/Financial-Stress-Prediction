# Research record

External research into this competition's top solutions, what an audit of our own
feature matrix says about them, and the resulting experimental plan. Supersedes
the November-14 note this file used to contain; the operational record of closed
levers lives in `docs/CLOSED_LEADS.md` and the shipped-state story in `README.md`.

**Board metric:** `1 - RMSE` fits the board's *level* (see
`docs/METRIC_AND_PANEL.md`), but round 10 showed it does not fit the board's
*response*: across the four scored files the score is almost a linear function
of the submission's mean prediction (R² = 0.995), a level sensitivity the
offline protocol predicts to be ≈ 0. The old "public resolution ≈ 0.0016, so
public deltas are noise" rule rested on a re-drawn-split theory that is now
falsified — re-submitting a file reproduces its score exactly. See
`docs/CLOSED_LEADS.md` §13 and `code/board_behaviour.py`.

---

## 1. Where the gap to rank 1 actually is

| | our blend | 12th place (`taiki34`) | rank 1 snapshot (`Sharruk`) |
|---|---|---|---|
| OOF AUC | 0.92058 | 0.922525 | 0.9224 |
| LogLoss | 0.22998 (`_cal`) | — | 0.2277 |
| public board | 0.737807 | 0.738486 | 0.7394 |

The gap is **+0.002 AUC on a member**, not a blending artefact. Converting it
through our own measured curve:

| member | AUC | 1 - RMSE |
|---|---|---|
| `cat_tuned_gpu_r3_c6000_s42` (solo) | 0.91965 | 0.736368 |
| `blend_gpu_r3` (incumbent) | 0.92058 | 0.737190 |

→ ≈ **0.88 board points per AUC point**, so +0.002 AUC ≈ +0.0018 on the board,
which is what rank 1 has. Blending cannot supply it: over 100 pool members
`corr(solo, blend-residual) = +0.9959` (quadratic R² = 0.9990) — stronger members
move *along* the curve, not below it. Any real gain has to be new information
reaching the trees.

Two independent external solutions corroborate this. `Sharruk`'s 488-feature
engine reached rank 1 with a better LogLoss *and* AUC; `taiki34` (12th, same
dataset, 40k/30k rows) reported a local calibration gain that **failed to
transfer** to the hidden test — treat local-only gains with suspicion and prefer
gains that reproduce across model recipes and seeds.

---

## 2. External sources and what each reported

| source | what it reported |
|---|---|
| `esalimbacyberhub-lgtm/liquidity-stress-prediction` | full progression. Raw-month exposure was its single biggest gain (0.226→0.199) but from a weak base (AUC 0.865→0.896); **peer-relative z-scores on raw mid-month values +0.004 AUC** (0.896→0.899); finer `segment × earning_pattern` group 0.199→0.1945; MoM differences 0.1961; balance-reversal flag +0.001; stronger LGB regularisation `lambda_l1=5, lambda_l2=30` 0.1918→0.1916; `bal_slope_z_by_segment` its single most predictive feature; isotonic hurt; target encoding skipped; extra model families (LR, MLP, third GBDT) gave zero stack gain |
| `taiki34/financial-stress-prediction-study` | 12th of ~270 on the final board, OOF AUC 0.922525, public 0.738486 / private 0.731759. Docstring-level feature groups include **`_z_by_` (region/segment/earning) group-relative columns** and target encoding, alongside raw-month, log/capped and recent-vs-older blocks. Used CatBoost base + monotonic rank-preserving calibration; local win did not survive the hidden split |
| `Sharruk/financial-stress-prediction` | leaderboard snapshot only: rank 1 Multi 0.7394 (AUC 0.9224, LL 0.2277); rank 59 0.7193; rank 79 0.7040. 488-feature engine (entropy, Gini, EMA, drawdown, exhaustion, KMeans personas), 8-model suite, SLSQP blending, temperature scaling, prior alignment |
| `theerealhenry/...Prediction-System` | 825-feature / 23-block reference implementation (value+volume+highest caches, temporal, volatility, drawdown, cashflow, network blocks; SHAP-justified interaction block) |

The peer-relative lever is the one with independent support from two sources and
a reported effect size that matters at our scale.

---

## 3. Coverage audit of our v3 / 1211-feature matrix

Measured, not assumed. Counts are columns actually present.

| external lever | present? | evidence |
|---|---|---|
| expose all 6 raw months | **yes** | all 182 raw feature columns kept, incl. 174 monthly |
| EMA / exponential recency | yes | `fam_recency` (`b3_bal_ew`, …) — ablated flat |
| drawdown / max drop | yes | `fam_shock` (`b2_max_bal_drop`, `b2_bal_drop_from_max_r3`) — flat |
| target encoding | yes (natively) | CatBoost/LGB categorical splits on `segment`, `region`, … |
| **peer-relative z-scores on raw mid-month values** | **no** | 0 columns matching `_z_` / `z_by_` |
| **finer `segment × earning_pattern` peer group** | **no** | column exists as a *model input* but is never used as a group key |
| **`bal_slope_z_by_segment`** | **no** | our `fam_segment` normalises 6 derived ratios by median/percentile |
| **balance reversal flag** | **no** | 0 columns |
| **adjacent-month per-type total_value differences** | **no** | only `*_r3_minus_o3` half-window diffs + slopes |
| **entropy / Gini / concentration** | **no** | 0 columns |
| **acceleration (2nd difference)** | **no** | 0 columns |
| **KMeans personas** | no | 0 columns |

Additional audit findings that shaped Round 9:

* `bal_m1_to_m6` in v3 is a **ratio** (m1/m6), not the `bal_m1_m6_diff` the
  external recipe uses — so that base column had to be rebuilt.
* `segment__earning_pattern` already exists in the matrix as a categorical input,
  with **9 groups whose smallest has 572 rows** — the same number the external
  repo observed, i.e. that repo is on this dataset, so its gains are comparable.
* `fev4.fam_segment` computes its statistics over **train+test concatenated**. The
  peer block deliberately does not copy that protocol (see §4).
* The historical `fam_*` ablation table was produced by `code/ablate.py`, whose
  default model is **HGB** (`ablation_baseline.json` holds `hgb_f5`), not LightGBM
  — so those baselines (e.g. AUC 0.9174 for `abl_base_s42`) are not directly
  comparable with a LightGBM screen.

---

## 4. Round 9 protocol

Four families in `code/fev5.py`, each independently toggleable so any one can be
abandoned without invalidating the others:

| family | columns | content |
|---|---|---|
| `peerz` (b12) | 42 | z-scores of 14 base columns within `segment`, `earning_pattern`, `segment×earning_pattern` |
| `reversal` (b13) | 9 | direction-flip flags on the two 3-month halves + months-below-own-median |
| `momdiff` (b14) | 85 | adjacent-month differences M1→M2 … M5→M6 (per type, value+volume, balance, inflow/outflow) |
| `shape` (b15) | 32 | entropy, Gini, acceleration, exhaustion, ticket size |

**Fold locality.** Peer mean/std are fitted on the fold-training rows only and
mapped onto train/val/test; `code/round9_peer.py` pre-allocates the 42 columns
and refills them per fold. The other three families are row-wise, so they are
built once and are identical for every fold. `code/test_round9_features.py`
hand-checks that a held-out row is standardised with fit-row statistics alone, so
an implementation that quietly standardises against the whole matrix fails the
test suite rather than the experiment.

**Screening (Phase 1, LightGBM).** One LightGBM run per family at 5 folds, seed
42, paired against the same runner's v3 baseline. Advance rule:
`ΔAUC ≥ +0.0008` **and** `Δ1-RMSE ≥ +0.0005`, then reproduce on seed 1337.

**Phase 2 (CatBoost).** Survivors re-run with the incumbent's model family; a
family must pass *both* models to be promoted. A family that only works for one
recipe is a recipe-specific artefact, not a feature.

**Phase 3 (GPU promotion).** Retrain the incumbent recipes — `cat_tuned_f10`,
`cat_tuned_gpu_r3_c6000_s42`, `xgb_tuned_gpu_multi_s1337`, all trained on
v3 + `interact` (the Colab notebook references the `interact` family) — on
v3 + `interact` + the winning family, save `cv_<tag>.npz` members in the existing
format, and run `select_members.py --calibrate` against the incumbent set.

**Ship gate (unchanged).** Positive simplex weight, calibrated `1 - RMSE` gain
≥ +0.001 on **all seven** gate seeds (13/21/101/202/303/404/505), plus ≥ 20 fresh
seeds, and no regression on the written metric (AUC / LogLoss). Only then is a
submission generated; otherwise the private-slot candidates stay as they are and
the lead is recorded as closed.

Deliberate deviations from the external recipe, documented in `code/fev5.py`:

1. `bal_m1_minus_m6` is rebuilt because v3's same-named feature is a ratio.
2. The reversal flag requires a genuine sign change between the halves. The
   external `sign(m1-m3) != sign(m4-m6)` flags every customer who moved in
   M1..M3 while staying flat in M4..M6 — for genuinely sparse transaction types
   that is nearly everyone, and it is not what the flag is supposed to mean.

---

## 5. Round 9 results

LightGBM (`outputs/best_params_lgb_v3.json`), 5-fold, seed 42. Every config came
out of the same fold-local runner, so the only difference between rows is the
feature block (`outputs/round9_sweep_lgb_f5_s42.json`):

| config | OOF 1-RMSE | Δ1-RMSE | OOF AUC | ΔAUC | OOF LL | verdict |
|---|---:|---:|---:|---:|---:|---|
| `i0` (v3 baseline) | 0.73500 | — | 0.91805 | — | 0.23449 | — |
| `peerz` (42) | 0.73510 | +0.00010 | 0.91837 | +0.00032 | 0.23425 | **below bar** |
| `reversal` (9) | 0.73467 | **-0.00033** | 0.91789 | -0.00016 | 0.23504 | negative |
| `momdiff` (85) | 0.73477 | **-0.00023** | 0.91803 | -0.00002 | 0.23480 | negative |
| `shape` (32) | 0.73470 | **-0.00030** | 0.91791 | -0.00014 | 0.23478 | negative |

Registered advance rule: `ΔAUC ≥ +0.0008` **and** `Δ1-RMSE ≥ +0.0005`. Nothing
reached it. Separately, the one external lever outside our searched space — strong
LGB regularization (`lambda_l1=5`, `lambda_l2=30`; our search capped
`reg_lambda` at 10) — was also negative on the same base: 0.73389 1-RMSE /
0.91754 AUC vs 0.73500 / 0.91805.

Because `peerz` was the only positive arm, it was cross-checked on the
incumbent's model family as well (CatBoost, the incumbents' params, paired
against Round 8's CatBoost no-interaction control `r8_s42_i0`, which is the same
recipe on the same v3 matrix):

| model | baseline 1-RMSE | `peerz` | Δ1-RMSE | baseline AUC | `peerz` | ΔAUC |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM (v3 params) | 0.73500 | 0.73510 | +0.00010 | 0.91805 | 0.91837 | +0.00032 |
| CatBoost (`interact` GPU-refine params) | 0.73621 | 0.73626 | +0.00005 | 0.91916 | 0.91936 | +0.00020 |

Same sign in both families: the peer-relative signal is **real but negligible**.
+0.0002 AUC converts to ≈ +0.00005 of 1-RMSE, i.e. **5% of the +0.001
all-seven-seed ship gate** — so a full GPU retrain of the incumbent members
could not be expected to clear it either. That closes Phase 3 and 4 rather than
just skipping them.

**Reading.** `peerz` is the only positive arm and it is far below the bar: its
+0.004 AUC in the competitor's project is worth +0.0003 here, because their
model was much weaker and their feature set much thinner. `peerz` also improved
LogLoss *and* AUC yet bought only +0.0001 of 1-RMSE — a reminder that on a
1-RMSE board, better ranking is not better score. The three temporal-shape
families are mildly negative, which is the same thing Round 8 and §8-§9 of
`docs/CLOSED_LEADS.md` already found: our 1211 columns over 174 raw monthly
values already express this information, and a denser hand-built block adds
cost without adding signal.

Second seed (1337) was budgeted as the confirmation step. Because no config
cleared the first-seed bar, that run was not spent. Recorded as closed in
`docs/CLOSED_LEADS.md` §12. No submission was generated; the private-slot
candidates are unchanged and the decision on them is recorded in `README.md`.

---

## 6. Levers considered and not pursued

* **Another model family.** Closed here (`docs/CLOSED_LEADS.md` §8–§9) and
  independently corroborated externally: the competitor's logistic-regression,
  MLP and third-GBDT stack members produced zero gain.
* **Interaction families.** Round 8 closed them under an honest fold-local
  selection protocol (+0.000008 calibrated nested mean).
* **Target encoding as a new feature.** CatBoost already does it internally and
  safely; adding it for LightGBM was not worth a run given the external repo's
  own finding that regions carry weak signal.
* **Isotonic / monotone post-processing.** The external repo found isotonic
  hurt, and `taiki34` found a local calibration win that did not transfer.
* **KMeans personas.** Absent from our matrix, but an unsupervised block that
  must be fitted fold-locally to stay honest; deferred to a later round because
  it is a larger implementation surface than the four families above.