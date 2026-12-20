# Research record

External research into this competition's top solutions, what an audit of our own
feature matrix says about them, and the resulting experimental plan. Supersedes
the November-14 note this file used to contain; the operational record of closed
levers lives in `docs/CLOSED_LEADS.md` and the shipped-state story in `README.md`.

**Board metric:** the official October rule is **Log Loss 60% + ROC-AUC 40%**,
with each component normalised by the platform. The Log Loss normalisation
denominator is **edition-specific**; round 13 measured October's directly from
hash-pinned platform receipts as **D = 0.595** (§10), while the sibling edition's
0.595061 remains its own value. The offline
`comp_metric = 0.6*LogLoss + 0.4*(1-AUC)` is still an *unnormalised selection
proxy*, not the platform score; every ship decision is re-checked with the
normalised score under every denominator assumption tested. Round 11's level
probes falsified the old `1 - RMSE` reading three ways, and the round-10
"score is a linear function of the submission mean" model was itself a
consequence of that wrong reading. The old "public resolution ≈ 0.0016, so
public deltas are noise" rule rested on a re-drawn-split theory that is
falsified — re-submitting a file reproduces its score exactly. See
`docs/CLOSED_LEADS.md` §13 and `code/board_behaviour.py`.

---

## 1. Where the gap to rank 1 actually is

*(Pre-structural analysis. The structural correction of §7 has since closed
most of this gap: the new member reaches AUC 0.922717 and LogLoss 0.226745
under leave-one-period-out CV, against the 0.92058 / 0.22998 blend below.)*

| | our blend | 12th place (`taiki34`) | rank 1 snapshot (`Sharruk`) |
|---|---|---|---|
| OOF AUC | 0.92058 | 0.922525 | 0.9224 |
| LogLoss | 0.22998 (`_cal`) | — | 0.2277 |
| public board | 0.737807 | 0.738486 | 0.7394 |

The gap was **+0.002 AUC on a member**, not a blending artefact. Converting it
through our own measured curve:

| member | AUC | 1 - RMSE |
|---|---|---|
| `cat_tuned_gpu_r3_c6000_s42` (solo) | 0.91965 | 0.736368 |
| `blend_gpu_r3` (incumbent) | 0.92058 | 0.737190 |

→ ≈ **0.88 board points per AUC point**, so +0.002 AUC ≈ +0.0018 on the board,
which is what rank 1 has. (That conversion is measured in board points of the
legacy `1 - RMSE` diagnostic; under the official normalised metric the same
improvement converts differently, and the exact factor depends on the
unpublished Log Loss denominator.) Blending cannot supply it: over 100 pool
members `corr(solo, blend-residual) = +0.9959` (quadratic R² = 0.9990) —
stronger members move *along* the curve, not below it. Any real gain has to be
new information reaching the trees.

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

### Round 12 addition: the winner's edge, measured

The September-edition repo we reconstructed from —
`AbderrahmaneTB/financial-stress-prediction-2nd-place`, created 2026-11-09 — now
publishes its full solution documentation (`docs/DOCUMENTATION.md`) and its
deterministic pipeline (`best_model_r1mzf.py`).  Three things in it matter for
October.

**Our reconstruction matches theirs to 0.000002 of log loss.**

| model | their leave-one-month-out log loss / AUC | ours |
|---|---|---|
| structural probit alone | 0.226702 / 0.922704 | 0.226702 / 0.922704 (`code/test_structural.py`) |
| probit + LightGBM residual | 0.226641 / 0.922772 | 0.226639 / 0.922776 (`struct_lgb_pub_s20`) |

Same five configurations, same tree counts, same caps, same 99-% quantile over
all 70,000 rows, same per-snapshot intercept solved to 15%.  The only
difference is the seed count (theirs 50, ours 20) and the seed list.

**Their board numbers, which is the only external board calibration available
outside our own five submissions.**

| submission | public | private |
|---|---|---|
| `v14_all_MZF_s50_avg5_mrank` (their slot 1) | **0.744624874** | **0.735747898** (rank 2) |
| same, `--round-scale 2.0` (twice the trees) | 0.744641337 | 0.735721276 |

Their public-minus-private gap is **-0.008877**, against the AI4EAC sibling
edition's mean of -0.0052 (+-0.0018) over 50 ranked submissions — so the split
shift is edition-specific and our shipped gate must keep evaluating on the
public board while treating private as the verdict, which is what
`docs/CLOSED_LEADS.md` section 19 now pre-registers.

**Their own ablations agree with every lever we closed.**  Caps on training rows
only -0.000073; caps per snapshot -0.000318; caps at 98.9%/99.1% -0.000222 /
-0.000297; noise 0.33/0.37 instead of 0.35 -0.000390 / -0.000275; logistic noise
-0.000703; Student-t noise -0.001543.  The 0.35 optimum, the link, and the
published weights are independently confirmed, which is the same conclusion
round 11 parts 4-5 and round 12's sigma(x) experiment reached from our side.
Their variant table also confirms the residual model's ceiling: doubling the
trees is +0.000002 validation, and dropping the profile columns or the
month-5 deposit group is worth less than our propagation rule's resolution.

**No public artefact explains the remaining gap.**  Their best public score is
0.744624874 and the October leader we read on 25 Nov is 0.745028417 —
**+0.0004 above the strongest published recipe**, i.e. inside their own
seed-count and rounding noise.  Round 12's sigma(x) experiment closed the last
generator hypothesis (comp -0.000004 out of fold), so there is no honest
mechanism left inside the reconstruction that a public source describes.  The
two other October-edition repositories found
(`abcreativeakshay/financial-stress-prediction-challenge-2026-10-09`,
`peter302/Financial-Stress-Prediction-Challenge`) are live competitors running
isotonic-calibrated LightGBM/XGBoost blends at CV log loss 0.258 / AUC 0.897 —
2.5x our log loss — so they are not the source of rank 1 either.  A local
run of the recipe at their exact 50-seed list is in `outputs/` as
`struct_lgb_pub_s50` to confirm the ceiling from our side.

Reading for the board decision: our member is the best-documented recipe on the
board, its OOF matches the recipe that scored 0.7446/0.7357, and the calibrated
prediction for it on our board is 0.74254 +- 0.00074.  That bracket still
contains the September performance, so the board outcome is a real measurement
rather than a prediction — which is exactly why the board batch goes out.

**Board reading (27 Nov 2026).**  The batch went out and the board confirmed
the recon at the 1.8e-6 level: our structural member scored **0.744623096**
against their published **0.744624874** (rank 8; +0.006692694 over our
incumbent; −0.000405321 to rank 1).  The format control came back at exactly
0.737930402, so the reading is clean.  Two consequences:

* the "ceiling" claim above is no longer an out-of-fold inference — it is a
  board measurement.  At that stage the remaining gap to rank 1 was
  **0.000405**, with no published artefact describing a mechanism for it;
  after the external batch it is **0.000235670** at O1's 0.744792747;
* the calibrated prediction (0.742541, band ±0.000741 fitted on three
  *old-family* readings) came in **+0.002082** low — 2.81 bands.  The
  OOF-to-public offsets are candidate-family dependent; refitting with the
  structural point moves both offsets and widens the band to 0.002082.  The
  old band must not be quoted for the structural family, and the private
  estimate rises from 0.737378 to ~0.739460 if the family bias carries
  (`docs/CLOSED_LEADS.md` §23).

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

**Ship gate (round 9 wording; superseded).** Positive simplex weight,
calibrated `1 - RMSE` gain ≥ +0.001 on **all seven** gate seeds
(13/21/101/202/303/404/505), plus ≥ 20 fresh seeds, and no regression on the
written metric (AUC / LogLoss). Only then is a submission generated; otherwise
the private-slot candidates stay as they are and the lead is recorded as
closed.

> **Superseded in round 11.** The metric is no longer `1 - RMSE`, so the gate
> now runs on the **normalised board score**:
>
> * normalised board gain ≥ +0.001 on all seven fixed seeds **and** ≥ 20
>   fresh seeds (30 are used today);
> * positive simplex weight for the new member;
> * no regression in either written component (Log Loss, ROC-AUC);
> * every measurement nested: blend weights, calibrator and calibration shift
>   are fitted out of fold;
> * because the official Log Loss normalisation denominator is unpublished, the
>   gate must pass under **every** denominator assumption tested rather than
>   silently picking one.
>
> Implementation: `code/ship_gate.py`.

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
LogLoss *and* AUC yet bought only +0.0001 of 1-RMSE — under the legacy
diagnostic, better ranking was not better score. (Under the official metric the
ranking *does* carry weight, at 40%; the round-9 tables above are kept as
recorded, in their original units.) The three temporal-shape families are
mildly negative, which is the same thing Round 8 and §8-§9 of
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

---

## 7. Round 11 part 3: the structural prior (the lever that was still open)

The external research above kept pointing at one thing: every published
solution that beat us built a **structural model of liquidity stress** rather
than another statistical learner. The September edition's second-place
solution describes exactly that recipe, and its description is public. It was
re-derived from first principles and re-implemented independently in
`code/structural.py`:

* seven capped liquidity ratios (balance runway, outflow/inflow ratios,
  deficit months, …), weighted `[5,3,3,2,4,2,1]/20`;
* z-scored **within each snapshot period**, so period-level scale drift cannot
  leak into the score;
* combined through a probit `P0 = Phi(c + S/0.35)` whose per-snapshot mean is
  pinned to 15%.

The prior uses **no labels**, so it is available for the test rows without
leakage, and it is not a new model family: it is an initial score for the
LightGBM family we already had.

```
P0 = calibrated probit(structural risk factors)
p  = sigmoid(logit(P0) + LightGBM residual)
```

`code/structural_lgb.py` fits the probit coefficients fold-locally and
validates the whole thing leave-one-period-out.

| member | OOF comp (proxy) | logloss | AUC |
|---|---|---|---|
| structural prior alone | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (LOPO) | 0.166960 | 0.226745 | 0.922717 |

For comparison the incumbent blend sat at comp ≈ 0.16965 / AUC 0.92058 under
the same proxy. The structural member alone is better than the entire
pre-structural blend.

### Gate result

`code/ship_gate.py`, nested calibrated blend (`prob` + `poly3`), seven fixed
seeds and 30 fresh seeds, normalised score under both denominator
assumptions:

| requirement | result |
|---|---|
| normalised gain ≥ +0.001 on all 7 fixed seeds | min **+0.003792** |
| normalised gain ≥ +0.001 on all 30 fresh seeds | min **+0.003826** |
| positive simplex weight for the new member | **0.823620** |
| Log Loss / ROC-AUC non-regression on every seed | pass |

Evidence: `outputs/ship_gate_r11_structural.json`,
`outputs/select_r11_structural_exact_gate.json`.

### What this changes about the research record

* §1's conclusion — "the gap is +0.002 AUC on a member, and blending cannot
  supply it" — was right about *blending* and about *feature engineering*, but
  it did not consider changing the **functional form** of the predictor. The
  structural prior does exactly that, and it is worth several times the
  required ship margin.
* The round-9 "no feature family helps" result still stands for hand-designed
  liquidity formulas. The structural factors are not another such family: they
  are a *prior over the label*, estimated from the problem's definition rather
  than from a fitted model.
* The remaining headroom is now in the residual that the LightGBM correction
  learns on top of the prior, and in whether the GPU members trained on the
  validated v6 window features can add anything on top of it.

### The generator's own definition space is also closed (§8 of the leads)

`code/structural_search.py` searched the generator's definition space rather
than the feature space: alternative window splits, smoothing constants, cap
quantiles, clipping, volatility and inactivity definitions, robust scaling,
and twelve candidate extra factors in a greedy search. Every alternative
window split is catastrophic (up to −0.33 comp), every cap and definition
change is worse, and **no extra factor carries information** (best candidate:
+0.000012). The freely fitted probit weights are also slightly *worse* than
the published ones (0.167075 vs 0.166939), because the fitted values are
noisy estimates of the generator's own constants.

Rebuilding the residual correction faithfully (five LightGBM configurations
averaged over twenty seeds, the prior kept label-free) moves the member from
comp 0.166960 to **0.166873** (logloss 0.226639, AUC 0.922776) — the
published September numbers are 0.226641 / 0.922772, so the reconstruction is
confirmed to three decimals from the other side.

### And the calibration is the Bayes ceiling, not just a good fit

The last open piece of the prior was its *link function*: the map from the
structural score to a probability. Under the generator `latent = S + N(0, σ²)`
with `label = top 15% of latent`, the published "match the period mean to
15%" calibration is not an approximation of the Bayes rule — moment matching
solves `P(S + ε > Q′) = 0.15`, which *is* the generator's threshold. The
measurements agree:

* the σ sweep has its minimum exactly at the published σ = 0.35 (0.166939),
  with 0.30 at 0.168517 and 0.40 at 0.167908 — σ is a shape lever, and the
  published value is the shape;
* isotonic regression, which can express *any* monotone map, loses by
  0.001349; a cubic logistic loses by 0.000118; Platt loses by 0.000420;
* ranking by `S` itself instead of by `S + ε` (the threshold rule) loses by
  0.012213 — the strongest single confirmation that the noise convolution in
  the probit is real and is doing the work;
* the decile calibration curve agrees with the observed rate to ≤ 0.003 in
  every decile, and a ±0.5 pp prevalence error costs ≤ 0.0002 of log loss.

Consequence for the research record: the structural member is the Bayes-optimal
predictor for this label generator (up to a +0.000066 residual correction), so
the remaining headroom is *not* in the model. It is in (a) getting the
candidate onto the board and (b) anything that is not a model at all —
submission slots, the private/public split, and the release calendar.

---

## 8. Round 11 part 3: the v6 window expansion (closed)

The last feature lever was the systematic per-series window pattern — the only
thing that ever moved this project. v6 adds four independently testable parts
on top of v3 (`months`, `splits`, `mom`, `vol`), and the admission rule
(`code/v6_decision.py`) requires a **measured** variant to improve the comp
proxy on **every** seed in the final feature context (v3 + interact +
interact3), with the union measured in its own right.

| variant | parts | features | comp | paired Δ vs reference (seed 42, seed 1337) |
|---|---|---:|---:|---|
| `base+interact+interact3` | — | 1602 | 0.173588 | reference |
| `target+vol` | vol | 1772 | 0.173604 | −0.000082 / **+0.000050** |
| `target+months` | months | 1772 | 0.173703 | −0.000203 / −0.000026 |
| `target+mom` | mom | 1772 | 0.173923 | −0.000196 / −0.000473 |
| `target+splits` | splits | 1806 | 0.174141 | −0.000839 / −0.000267 |
| `all+interact+interact3` | all four | 2316 | 0.174271 | −0.000671 / −0.000694 |

Nothing clears the rule: the validated part list is **empty**, and the union of
all four parts is worse on both seeds. The final feature context therefore
stays v3 + interact + interact3.

This is the same shape as the round-8 interaction result and the round-9
liquidity-family result, but it is stronger evidence: the window pattern that
built the feature-level curve stops paying once the systematic level/difference
/ratio block of v3 is already in the matrix, and adding *more* window
statistics on top of it actively costs signal. The feature lever is closed;
the structural prior (§7) is what remains open, and it is open in the
functional-form direction, not the feature-count direction.

---

## 9. Round 12 external batch: a published structural recipe and two blends

The final source audit covered three additional October-edition repositories.
`Sagacity-Wurld/Financial-Stress-Prediction`,
`Udeani4/Financial-Stress-Prediction`, and
`konatesouleymane/Financial-Stress-Prediction` contained exploratory notebooks
or weaker feature-engineering solutions and exposed no stronger mechanism.

`Izzytech254/Financial-Stress-Prediction@a8c5a355c947aab777a029be303b7192a44541f3`
was materially different: it independently reconstructed the structural probit
and LightGBM residual, published the four-column `drop_m5` and all-month
`drop_m5_all` variants, and included later blend/calibration candidates with
ready submission vectors.  `code/external_candidate_evidence.py` owns the
pinned commit and source/report/staged/manifest/board/raw-archive hashes;
`code/stage_external_candidates.py` consumes those contracts.  The raw
archive contains the pre-staging-clip vectors from the pinned commit and is
itself hash-pinned.

### Exact recipe reproduction

The external `drop_m5` mode was reimplemented locally rather than trusted from
a repository description.  It removes exactly

* `m5_deposit_volume`
* `m5_deposit_total_value`
* `m5_deposit_highest_amount`
* `m5_deposit_agents`

and uses the published 50 seeds, fold-specific early stopping (600-round cap,
patience 60), and median-of-fold final tree counts.  The result is exact:

| comparison | result |
|---|---:|
| local vs pinned raw test vector Pearson | **1.000000000** |
| local vs pinned raw test vector MAD / max abs | **1.67e-16 / 1.11e-15** (gate: ≤ 1e-12) |
| OOF Log Loss | 0.226687863842 vs 0.226687863810 (delta 3.3e-11) |
| OOF AUC | 0.922725254902 vs 0.922725254902 |

This independently validates the external `drop_m5` provenance and our
structural implementation.  The raw archive is also compared directly with the
pinned source CSV, and the local OOF metrics are recomputed from the committed
NPZ.  The scope is deliberately `drop_m5` only: it does not reproduce O1's
blend construction or O1's board score.  O1 is supported separately by its
hash-pinned source vector and report plus the confirmed board reading.  The
local duplicate is not submitted because its raw vector already agrees with the
pinned source within the registered tolerance.  The exact producing and
checking commands are:

```bash
python code/structural_lgb.py --drop-m5-deposit \
  --rounds-mode early --seed-style external --seeds external50 \
  --tag struct_lgb_external_dropm5_s50 --write
python code/check_external_reproduction.py
```

### Board readings and selection

| candidate | board ID | our public score | repository raw | Δ vs slot 1 |
|---|---|---:|---:|---:|
| `drop_m5_all` | `7m1qVWr9` | 0.744668836 | 0.744671189 | +0.000045740 |
| `B` | `TBtBEFBP` | 0.744692265 | 0.744694601 | +0.000069169 |
| `O1` | `YVgAtjSJ` | **0.744792747** | 0.744795320 | **+0.000169651** |

The table lists confirmed readings only.  These are manual operator
transcriptions because this edition's anonymous API returns 404; platform API
receipts are not committed, and the canonical artefact records that evidence
basis explicitly.  `drop_m5` was submitted and scored, but its exact board ID
and score transcription remains pending; the canonical board artifact records
three confirmed readings and four submitted candidates.  That omission cannot
change the O1/B result.

The 2.3-2.6e-6 differences from the repository's raw scores are explained by
the staging clip on 201-217 tail rows.  `O1` is
`0.80 K2 + 0.20 logistic_ix_all_C3`, with effective weights
`B=0.40`, `logistic_interactions_C3=0.40`, and
`logistic_ix_all_C3=0.20`.  Its 0.20 blend weight was selected through public
feedback, so it is not promoted on its public score alone.  The registered
transfer-haircut threshold is **0.000050**; O1 retains a **0.000100482** board
margin over B, exceeding that threshold.  Its frozen repeated-CV evidence over
B is positive on proxy, Log Loss, AUC, and held-out date 3.  That comparison
is like-for-like within the external report and is supporting evidence.
Normalized OOF deltas against slot 1 are diagnostics only: the external
repeated random-fold protocol is not comparable with slot 1's
leave-one-period-out protocol and is not an eligibility gate against slot 1.

**Evidence status of the O1-versus-B margin.**  The margin and the frozen CV
comparison are external-reported evidence: they come from the pinned external
report plus two board readings, not from an independently reproduced local run.
The local reproduction chain covers `drop_m5` only, so the gate records
`selected_candidate_reproduced_locally: false`.  No independently authenticated
board receipt exists for any reading, and none is claimed.

Final private slots:

1. `submission_r11_structural_alone.csv` (`D8NBR4Zw`, 0.744623096; the
   original committed reading is `KRXU3enZ` with the same score)
2. `submission_external_O1.csv` (`YVgAtjSJ`, 0.744792747)

Clean fallback: `submission_external_B.csv` (`TBtBEFBP`, 0.744692265).
Last-resort local fallback: `submission_blend_gpu_r3_poly3.csv`
(0.737930402).

The durable slot-2 decision policy is
`outputs/external_slot2_policy_a8c5a35.json` (SHA-256
`0a9b3745a0ef14fe78c63b9f9a10fa66bbdbc5a379afdf041735a25992e664b5`).  It binds
the candidate order, the board submission order, the selection order
(`O1, B, drop_m5, drop_m5_all`), the `0.000050` O1-over-B transfer cutoff, the
decision function, and the two fallback tiers.  It was finalized after the
board readings, so it discloses that no durable pre-reading receipt was
committed (`registration.pre_reading_durable_receipt_committed: false`) instead
of claiming advance registration.  Board readings, the reproduction report, and
the gate report are updated through two-phase workflows — generate a candidate,
inspect its payload digest, pin that digest, then regenerate the canonical
artefact — and a failed or noncanonical reproduction run is redirected to a
`.diagnostic` file rather than replacing committed evidence.  The gate compares
a freshly evaluated report with the complete committed report before replacing
it.

The canonical manifest is
`outputs/external_candidates_izzytech254_a8c5a35.json` (SHA-256
`90b2604f168940342ed4307bda4c41c296cf9a793a459007c6e90307502ff163`).
The canonical board artifact is `outputs/board_readings_external_a8c5a35.json`
(SHA-256
`2df4b232aa2c7c97b76d4e4149e01a964994635b4fee8556f8f323a127526676`) and
binds the manifest through `source_manifest` and `source_manifest_sha256`.
The gate rejects noncanonical or differently bound artifacts.
Artifacts: `outputs/board_readings_external_a8c5a35.json`,
`outputs/ship_gate_external_slot2.json`,
`outputs/reproduction_struct_lgb_external_dropm5_s50.json`, and
`docs/EXTERNAL_BATCH_R12.md`.

---

## 10. Round 13: October's metric, the leader gap, and the transfer filter

Round 13 was a web-only recon round. No GPU job, feature change, model refit, or
mass board probe was funded. Its purpose was to decide whether any *published*
recipe could beat the existing pair before the 30 Nov private reveal; the full
survey, including a negative result, is recorded in `docs/CLOSED_LEADS.md` §25.
Nothing in this section changes the private slots: slot 1 remains
`submission_r11_structural_alone.csv` and slot 2 remains
`submission_external_O1.csv`.

### October's denominator is measured, not borrowed

The pinned third-party commit
`Izzytech254/Financial-Stress-Prediction@a8c5a355c947aab777a029be303b7192a44541f3`
contains two October platform receipts with both raw components:

| candidate | public score | Log Loss | ROC-AUC | implied D |
|---|---:|---:|---:|---:|
| N2 | 0.744792129 | 0.223489094 | 0.925398208 | 0.5949999984514159 |
| O1 | 0.744795320 | 0.223485123 | 0.925396175 | 0.5949999980032229 |

Solving `board = 0.6·(1 − LL/D) + 0.4·AUC` gives a spread of `4.48e-10` between
the two receipts and reconstructs each published score exactly. October's
denominator is therefore **D = 0.595**. The sibling edition's 0.595061 is not
October's value, though the 6.1e-5 difference changes no decision. Evidence:
`outputs/october_metric_constant.json`; script: `code/round13_evidence.py`;
contract: `code/test_round13_evidence.py`.

The receipts are a *third-party transcription* of platform values. They identify
the October rule and constant, but they are not an authenticated platform receipt
for our own submission IDs. Target E (a per-metric receipt for `YVgAtjSJ` or
`D8NBR4Zw`) was not available, so the decomposition below is algebraic, not a
measurement of the leader's raw components.

### The public gap to the leader is one small metric move

With O1's raw components held fixed, the leader's `0.745028417` implies:

| held fixed | leader must have | delta vs O1 |
|---|---:|---:|
| AUC = 0.925396175 | public Log Loss ≤ **0.223253969** | −0.000231154 |
| Log Loss = 0.223485123 | public AUC ≥ **0.925978916** | +0.000582741 |

Against our staged O1 reading of `0.744792747`, the public gap is
`+0.000235670`. Either a ~2.3e-4 Log Loss gain or a ~5.8e-4 AUC gain closes it;
we do not know which half the leader won with. This is why a public-only reading
that is smaller than the promotion bar is not evidence of private superiority.

### OOF gain is not a ranking rule

`outputs/transfer_table_external_a8c5a35.json` audits every candidate in the
pinned repository for which the same frozen protocol produced both an OOF delta
and a public score. The decisive rows are:

| family | representative candidates | measured transfer ratio | verdict |
|---|---|---:|---|
| regularized logistic calibration | F2, F3, G1, H1, I1 | 0.45–0.71 | transfers |
| moderate logistic interaction | K2, L1, L2, N1, N2, O1 | 0.45–0.55 | transfers at moderate dose |
| high-weight expanded interaction | M1, M2, M3 | −0.43–0.05 | does not transfer |
| v8 structural blend | C, D | −0.63–−0.60 | does not transfer |
| rank/isotonic | A | −2.98 | does not transfer |

The trap is explicit: C and D had the repository's best OOF gains (`+5.18e-4`
and `+6.21e-4`) and still lost on the board by `−3.29e-4` and `−3.70e-4`.
A candidate from a family with no measured transfer ratio is treated as zero,
not as its OOF gain.

### The promotion bar is measured for a paired difference

`outputs/mdd_public_split.json` estimates the one-sigma sampling error of a
*difference* between near-identical predictions on a fixed public subset. It uses
labelled OOF rows, because the unlabelled test rows cannot expose paired
log-loss dispersion. The working local pair (`struct_lgb_lopo_s42` versus
`r11_structural_gated`) has test probability MAD `0.003306`, which is larger than
the actual O1-versus-slot-1 MAD `0.003029`; its 9,000-row board standard error is
`0.000220165`, confirming the plan's ≈`2.2e-4` estimate. The same calculation at
6,000 rows gives `0.000269646` and at 30,000 rows `0.000120589`. A smaller local
pair with test MAD `0.002424` gives `0.000175781`, so the working number is the
conservative end of the bracket. The public split is fixed: this is subset
sampling variability, not randomness in a repeated board score. A public-only
decision therefore needs at least **3.0e-4** before it can promote a candidate.

Artifacts: `outputs/october_metric_constant.json`,
`outputs/transfer_table_external_a8c5a35.json`,
`outputs/mdd_public_split.json`, `outputs/round13_recon_index.json`,
`code/round13_evidence.py`, `code/round13_recon_evidence.py`,
`code/test_round13_evidence.py`, `code/test_round13_recon_evidence.py`, and the
SHA-256 pins of the ten reports (the consolidated final report plus batches E,
F, G, H, I, K, L, M, N and the already-pinned O report) owned by
`ROUND13_TRANSFER_REPORTS` in `code/external_candidate_evidence.py`. The reports
come from the public `Izzytech254/Financial-Stress-Prediction@a8c5a35`
repository; its verbatim files are not vendored here (see `ATTRIBUTION.md`).
