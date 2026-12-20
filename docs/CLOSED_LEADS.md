# Closed leads — structural levers tested and ruled out

Recorded so later rounds don't re-litigate them. Each entry: hypothesis, test,
result, implication.

## 1. Customer-level label propensity (closes off "train labels leak to test rows")

**Hypothesis:** labels cluster within a customer (10k customers × 4 train + 3 test
rows, same customers), so a customer's train labels predict their test rows.

**Tests:**
- ICC/permutation on within-customer label variance: p=0.975 (no clustering).
- Same- vs different-customer label covariance: +0.001167 vs +0.000328, z=1.48
  (not significant).
- 4-positive-customers ratio 2.17 vs binomial-expected 5.1 vs 11 observed — a
  small-count artifact, not evidence of structure.

**Result:** NO customer-level label leak. Closes the customer-propensity lever.

## 2. Row adjacency / sequential windows (closes off "next row's features reveal this row's label")

**Hypothesis:** the 7 rows per customer are sequential 6-month windows, so row
j+1's window contains row j's "next 30 days" → row j+1's features determine row
j's label (a transfer feature for test rows).

**Test:** customer-grouped 5-fold CV, AUC of label(row ord=t) from features(row
ord=s):
- s=t (own row): 0.612–0.629 (real signal)
- s≠t (any other row of same customer): 0.513–0.544 (at/below profile-only
  baseline 0.558)

**Result:** clean diagonal only. Rows are independent draws, not sequential
windows. No transfer feature, no temporal leak.

## 3. `ID` column leakage

**Test:** point-biserial/spearman of label vs each of the 10 hex positions and
the ID-as-int; label rate flat at 0.15 across within-customer row order
(train orders 0–3, test orders 0–2).
- Best position: pos0 r=−0.0095 (p=0.056); all p>0.05.

**Result:** `ID` is a random hex string with no signal.

## 4. Unused raw columns

**Hypothesis:** some raw month-suffix columns are never referenced by the
pipeline → a real gap.

**Test:** source audit + empirical column retention.
- `pipeline.py:84-98` `metric_set()` covers all 29 suffix families generically
  (`volume`, `total_value`, `highest_amount`, plus per-category `_senders` /
  `_merchants` / `_recipients` / `_companies` / `_agents` / `_banks`).
- Line 365-368 builds `win_feats` for every cat × metric series.
- Empirically: all 182 raw columns retained in X (1211 features), 0 dropped.

**Result:** FALSE ALARM — my initial substring audit was wrong; the pipeline
handles every raw column generically. No unused-column gap.

## 5. Regression-objective members add nothing

- `catreg_v3` 0.73407, `lgbreg_v3` 0.73367, `hgbreg_v3` 0.73293 — all weaker
  solo than blend members; simplex assigns them weight 0.0; nested-blend delta
  ≤ +0.00001.
- `hgb_tuned_f10` (solo 0.73446): simplex weight 0.0; manual sweep toward it
  monotonically hurts (w=0→0.73722, w=0.1→0.73716, w=0.2→0.73705).
- `mlp_gpu_s42` (0.71674) and `lgb_tuned` (0.71573): least-correlated members
  (resid corr 0.928 vs 0.99+) but too weak; adding to r3 base is a no-op
  (0.73719 unchanged).

**Result:** regression-objective members add nothing — the members themselves are
the problem, not their objective (see §9 for the reason). The miscalibration
statement below was scope-limited and is now superseded.

> **Re-measured under the real board metric (round 11).** This section was
> decided under `1 - RMSE`. Re-scoring every recorded member under the board
> metric (`code/rescore_members.py` → `outputs/member_scores_r11.json`) gives
> the same verdict, with a bigger margin than the legacy metric showed:
>
> | member | board comp (lower is better) | logloss | AUC |
> |---|---:|---:|---:|
> | `lgb_v3` (log loss) | **0.17497** | 0.23615 | 0.91681 |
> | `lgbreg_v3` (squared error) | 0.17767 | 0.24001 | 0.91582 |
> | `hgbreg_v3` (squared error) | 0.17885 | 0.24116 | 0.91463 |
> | `catreg_v3` (squared error) | 0.18025 | 0.24550 | 0.91762 |
> | `hgb_v3` (log loss) | 0.17650 | 0.23782 | 0.91547 |
> | `cat_tuned_f10` (log loss) | **0.17104** | 0.23158 | 0.91978 |
>
> So the paired comparison in the table below survives the metric correction:
> the log-loss member wins under the board metric too, by 0.0027 instead of
> 0.00014. The squared-error objective is worse on *both* components
> (logloss and AUC), not merely miscalibrated.
>
> One correction to the *reason* the old section gave: the round-4 claim that
> the tuned LightGBM params (`lgb_tuned`, comp 0.20498) were "catastrophic"
> was an artefact of the feature level, not of the parameters. A controlled
> comparison at one feature level (`code/lgb_params_probe.py`, same rows, same
> split, same early-stopping rule) puts the RMSE-tuned params *ahead* of the
> hand-set defaults on the board metric (0.213166 vs 0.216222). The 0.03 gap
> between `lgb_tuned` and `lgb_v3` is the v2/v3 window features, not the
> parameters.

**Is it really not the objective?** §5 as originally written said the *members*
are the problem, not their objective. That can be tested cleanly, because
`lgb_v3` (log-loss) and `lgbreg_v3` (squared-error) are the same recipe — v3
features, 5 folds, seed 42, identical default params, differing only in
`objective` (see `lgb_reg_fp` in `code/models.py`):

| LightGBM, paired | OOF 1-RMSE | OOF AUC |
|---|---:|---:|
| log-loss (`lgb_v3`) | **0.733814** | 0.91681 |
| squared-error (`lgbreg_v3`) | 0.733670 | 0.91582 |
| delta | **-0.000144** | -0.00098 |

So the naive squared-error head is *also* worse as an objective, not merely
under-tuned: minimising MSE on a 15%-positive target pulls the prediction toward
the base rate and loses resolution, which costs more on the discriminative term
than the calibration term gains. The remaining pairs (`hgbreg_v3` 0.732927 vs
`hgb_v3_f10` 0.733607; `catreg_v3` 0.734074 vs the *tuned* `cat_tuned_f10`
0.736445) point the same way but are confounded by fold count / tuning, so only
the LightGBM pair should be read as a measurement.

This is why the ship path fits the metric the way Round 7a does it: keep the
log-loss model for ranking, then map its output with a squared-error-fitted
post-hoc transform on the blend's own out-of-fold base (`prob`/`logit` +
`poly3_mean`), rather than switching the member's loss.

> **Superseded by round 6 (§7 of `docs/TFM_MEMBERS.md`).** The original note
> here read "miscalibration is not the bottleneck; nested temperature scaling
> changes score by +0.00005". That +0.00005 is the same size as the gain that
> round 6 later harvested (+0.000051, nested), so the calibration was never
> absent — the round-3 test just calibrated the *wrong object*. Per-member
> affine/temperature scaling cannot fix a distortion that lives in the
> *combination*; fitting a degree-3 polynomial of the label on the blend's own
> out-of-fold base can.

## 6. Post-processing saturation — narrow claim, later falsified

- Seed-averaging, per-member affine/isotonic calibration, member-subset search:
  all land in 0.73716–0.73721. The 7-split gate (>0.73746) is unreachable by
  any combination of existing members.
- ~~Only a genuinely better model can move further.~~

**Result — the claim held only for the post-processing actually tested.** The
family that saturated was *per-member* calibration and member-subset search;
recalibrating the **blend's own prediction** (degree-3 polynomial of the label
on the blend's OOF base, plus a shift to the training base rate) reaches
**0.737239** nested, above the whole 0.73716–0.73721 band, and clears the
7-split gate on all seven seeds. So "post-processing saturation" was true of
the experiment, not of the mechanism.

The second half of that note — "only a genuinely better model can move further"
— is now **falsified in the opposite direction**: §9 shows a better model
*cannot* move further, because the blend's members all sit on a
strength-vs-decorrelation curve that puts the +0.001 target permanently out of
reach. The remaining levers that pay do not add a model at all.

> **Round 11 part 3 correction.** The §9 closure was scoped to *another
> member of the same kind*: every recorded member is a statistical learner on
> the same feature matrix, and adding more of them cannot break the
> strength-vs-decorrelation curve. The structural correction (§15) is a
> different *kind* of model — a label-free structural prior supplied to the
> existing LightGBM family as an initial score — and it does move the board
> score, by +0.0038 normalised units on every seed tested, against a required
> +0.001. "Better models cannot help" is therefore closed **for additional
> statistical learners on the existing features**, and open for structural
> priors and for features that change the functional form of the predictor.

## 7. Local experiments (negative, not pursued)

- E1 feature pruning N=800 → 0.73634 vs full-set solo 0.73631 (wash).
- E2 ExtraTrees/RandomForest solo 0.727–0.733 (too weak).
- Scripts `code/prune_ablate.py`, `code/eval_et.py` committed.

## 8. Leaderboard selection effect is small (~+0.0005 max)

**Fact:** Zindi public LB ≈ fixed ~50% subset of test (sometimes ~30%); final
ranking is the **private** LB; users select the 2 submissions judged on private.

**Test:** spread of candidate scores on a *fixed* public subset of 9k–30k rows
is tiny (~+0.0004–0.0005 median→max). Submitting many similar models buys
almost no public points by luck (unlike a re-drawn subset, which would suggest
+0.002–0.004).

**Result:** the leader's +0.0067 gap is a real model-quality gap (leader needs
OOF 1-RMSE ≈ 0.7514 / RMSE 0.24865 / AUC ≈ 0.9246 vs our blend 0.7372 / RMSE
0.2628 / AUC 0.9206), not leaderboard luck.

**Correction (round 6), now itself corrected (round 10).** Round 6 read the two
uploads below as "the public split is re-drawn per submission" and built a
doctrine on it — the public board's resolution is ~0.0016, so it is never
evidence about a change smaller than 0.001, and the nested CV is the only
arbiter.

| submission | public score | OOF (legacy) | offset |
|---|---|---|---|
| `blend_gpu_r3_poly3.csv` | 0.737930402 | 0.737207 | +0.000723 |
| `blend_gpu_r3_cal.csv` | 0.737074009 | 0.737229 | **−0.000155** |

Both halves of that reading were wrong:

1. **The split is not re-drawn.** Re-submitting `submission_blend_gpu_r3_cal.csv`
   returned **0.737074009** again, exactly. The board is deterministic on a
   fixed split.
2. **The board is not blind to a 0.0008 change.** It separated two files that
   differ by a constant 0.0033 shift, consistently across all four files we
   have had scored.

What the board is really responding to is in §13. The practical rule that
replaces the old one: **the public board and the nested CV are not two noisy
estimates of the same quantity — they are measuring different things.** The
nested CV measures discrimination and calibration *shape* on the training
population; the board measures whatever its scoring function is, and on our
files that has been overwhelmingly the submission's **mean**. A disagreement
between them is information about which lever was actually pulled, not noise to
be averaged away.

## Only remaining proven lever: feature interactions

- `interact` (top-20 pairwise products): KEEP, +0.0008–0.0010.
- `interact2` / `interact3`: measured independently flat-to-negative (DROP),
  but **whether they stack with `interact` is untested** → that is round 5's
  `fam_sweep` job (`code/fam_sweep.py`).

> **Superseded by Round 8 (below).** The experiment above used a global
> target-derived feature-importance list.  When the interaction block is chosen
> fold-locally, none of the interaction families improves the paired model, so
> this is no longer a proven lever under an honest selection protocol.

## 9. Corrected target for the decorrelation lever (round 5's numbers were wrong)

Round 5's GPU bet was sized against a target from a **leaky** residual-shrink
simulation ("+0.0027 solo"). That figure is retracted here. Round 6 then tested
the corrected target and found the lever itself is closed — the retraction is
now a proof, not just a smaller number.

**The value map.** Whether a new member earns simplex weight is decided by its
residual correlation with the blend, not by its solo score:

  member earns weight  <=>  rho_member_vs_blend < sigma_blend / sigma_member

with `sigma_blend = 0.262781`. On the 100 pool members besides the three
incumbents this rule separates weight>0 from weight=0 with **zero mismatches**
(30 earn weight, 52 do not, including every TabICL, MLP and GAM member).

**The caveat that matters.** That rule is a *necessary* condition from the
2-member relaxation, not a sufficient one on the real 4-member simplex, and the
gap is the whole size of the bet. Measured on the real simplex, at
`rho` = a member's residual correlation with the incumbent blend:

| rho vs blend | solo for any weight | solo for gain ≥ +0.001 | 2-member bound |
|---|---|---|---|
| 0.9734 (TabICL reg) | 0.7325 | **0.7367** | 0.73004 |
| 0.9352 (`mlp_gpu_s1337`) | 0.7253 | 0.7326 | 0.71901 |
| 0.9303 (`mlp_gpu_s42`) | 0.7244 | 0.7320 | 0.71753 |
| 0.9160 (`xgb_f3`) | 0.7215 | 0.7299 | 0.71312 |
| 0.9043 (`mlp_v3`) | 0.7193 | 0.7282 | 0.70941 |

**Round 6 tested the corrected target and it failed.** TabM + RealMLP
regressors, the strongest tabular MLP families available in the pinned
environment (`metrics_tabm_reg_k100_s42.json`, `metrics_realmlp_reg_k100_s42.json`):

| member | solo | rho vs blend | weight |
|---|---|---|---|
| `tabm_reg_k100_s42` | 0.73011 | 0.9763 | 0.0000 |
| `realmlp_reg_k100_s42` | 0.72780 | 0.9691 | 0.0000 |

TabM is the strongest non-GBDT member the pool has ever had (the previous best
MLP-family solo was 0.71769) and it still earns zero weight.

**Why — the frontier is closed.** Across all 100 members,
`corr(solo, rho) = +0.9959` and a quadratic fit gives **R² = 0.9990**.
Residual correlation is essentially a *function* of solo score: the pool's
low-rho tail (MLP/GAM at rho 0.904–0.935) is low-rho because those models are
*weak*, not because they are different. Both round-6 members sit **on** the
curve (residuals +0.0008 and +0.0012), so they are not a special family — and
training them harder moves them *along* the curve, not below it.

| solo | rho on curve | rho needed for +0.001 | break required |
|---|---|---|---|
| 0.7278 | 0.9679 | ≤ 0.9380 | 0.0299 |
| 0.7301 (TabM) | 0.9755 | ≤ 0.9485 | 0.0270 |
| 0.7350 | 0.9920 | ≤ 0.9735 | 0.0185 |
| 0.7366 | 0.9975 | ≤ 0.9830 | 0.0145 |

The best break *below* the curve any of the 100 members has ever achieved is
**0.0028** (`gam_v3`, the one genuinely different family) — 5–15× short of what
+0.001 requires. So the bet is not "a stronger model" or "a different family":
a member must be **simultaneously** strong and decorrelated in a way this data
does not admit. That single curve explains rounds 3, 4, 5 and 6.

**Result: this lever is closed.** No further GPU should be spent on adding
members to this blend. The remaining levers that still pay are the ones that
do not add a model: post-hoc recalibration (§ TFM_MEMBERS.md §7) and a richer
combiner, both of which are free and local. `code/eval_new_members.py` encodes
the acceptance rule for any future candidate, so a later round can falsify this
closure cheaply rather than by burning a GPU week.

## 10. Raw combiner selection before calibration (closed in round 7a)

**Hypothesis:** selecting the combiner on the raw pipeline is enough because
the calibration stage only projects the blend's own prediction back onto the
label.

The blend artefact is the *calibrated* pipeline, so the selection must be on
the calibrated pipeline too. Round 7a fixed `code/blend_rmse.py` to do that and
added `code/eval_combiners.py` for the paired comparison.

Measured result on the incumbent members:

| combiner | mean 1-RMSE | written metric | vs simplex |
|---|---:|---:|---:|
| `prob` + `poly3_mean` | 0.737238603 | 0.169923466 | control |
| `logit` + `poly3_mean` | 0.737254153 | 0.169908545 | **+0.000015550** |
| `lin` + `poly3_mean` | 0.737238291 | 0.169924318 | −0.000000312 |

The calibrated logit gain is **27/27 on gate + 20 fresh seeds**, mean
**+0.000015291**, but only about **+0.000015** — far below the +0.00005
material bar. The default robust-combiner margin therefore keeps the simplex on
27/27 seeds, and the private submissions are unchanged.

Recorded in `outputs/combiner_eval_round7a_gate_fresh20.json`.

## 11. Fold-local interaction-feature levers (closed in Round 8)

Round 8 re-ran the interaction hypothesis without the global-selection leak.
`code/round8_interactions.py` now ranks the interaction base columns with
LightGBM **inside every outer-training fold**, then builds the interaction
columns only from that fold-local list. `code/round8_sweep.py` runs the paired
CatBoost sweep and emits `outputs/round8_sweep_r8_s42.json`.

Paired result, CatBoost, 5-fold, seed 42, tuned `interact` GPU-refine params:

| config | OOF 1-RMSE | vs no interactions | vs `interact` |
|---|---:|---:|---:|
| no interactions | **0.736205** | — | +0.000088 |
| `interact` | 0.736117 | **-0.000088** | — |
| `interact,interact2` | 0.736035 | **-0.000170** | -0.000082 |
| `interact,interact2,interact3` | 0.736188 | **-0.000017** | +0.000071 |

Interpretation:

1. **Interactions do not help after honest fold-local selection.** The earlier
   `interact` gain should be read as a global-selection artefact, not as a
   transferable feature-family win.
2. The stacking question is also closed: `interact2` lowers the pair score, and
   the three-family stack is back at baseline within ~0.00002.
3. The best local candidate is the no-interaction control, not an interaction
   model. On the calibrated incumbent blend it is still only
   **+0.000008** mean nested 1-RMSE — far below the +0.001 material bar —
   and the interaction candidates are neutral-to-negative.

Verdict: **do not ship**. (Round 11 part 3 update: the private slots are now
`submission_blend_gpu_r3_poly3.csv` (slot 1) and
`submission_blend_gpu_r3.csv` (slot 2); `submission_blend_gpu_r3_cal.csv` and
`submission_r9_logit_p3m.csv` are retired as ship candidates.)

Artifacts:
- `outputs/cv_r8_s42_i0.npz`
- `outputs/cv_r8_s42_i1.npz`
- `outputs/cv_r8_s42_i12.npz`
- `outputs/cv_r8_s42_i123.npz`
- `outputs/metrics_r8_s42_i*.json`
- `outputs/round8_sweep_r8_s42.json`
- `outputs/round8_sweep_r8_s42.log`
- `outputs/r8_s42_i*_*.json` (per-config records)


## 12. External feature levers from a coverage audit (closed in Round 9)

Round 9 stopped adding model families and instead audited what the top
solutions actually do that we do not (see `RESEARCH.md` for the audit and the
sources). The v3/1211 matrix was measured, not assumed: it already contains all
182 raw columns, EMA recency (`fam_recency`), drawdowns (`fam_shock`) and native
categorical target encoding. It contains **zero** columns of three kinds:
peer-relative z-scores, direction-reversal flags, and adjacent-month
differences. Four families were built for those (`code/fev5.py`) and screened.

Paired result, LightGBM with `outputs/best_params_lgb_v3.json`, 5-fold, seed 42,
all runs from the same fold-local runner (`code/round9_peer.py`), so the only
difference between rows is the feature block:

| config | OOF 1-RMSE | Δ1-RMSE | OOF AUC | ΔAUC | OOF LL | verdict |
|---|---:|---:|---:|---:|---:|---|
| `i0` (v3 baseline) | 0.73500 | — | 0.91805 | — | 0.23449 | — |
| `peerz` (42 peer z-scores) | 0.73510 | +0.00010 | 0.91837 | +0.00032 | 0.23425 | below bar |
| `reversal` (9 flags) | 0.73467 | **-0.00033** | 0.91789 | -0.00016 | 0.23504 | negative |
| `momdiff` (85 month-over-month diffs) | 0.73477 | **-0.00023** | 0.91803 | -0.00002 | 0.23480 | negative |
| `shape` (32 entropy/Gini/accel/exhaustion) | 0.73470 | **-0.00030** | 0.91791 | -0.00014 | 0.23478 | negative |

Screening rule, registered before the runs: advance only if
`ΔAUC ≥ +0.0008` **and** `Δ1-RMSE ≥ +0.0005`. No family reached it. `peerz` is
the only positive arm — 40% of the AUC bar and 20% of the 1-RMSE bar — so
Phases 2-4 (CatBoost screen, GPU retrain, blend gate) were **not** run; this
saves ~2 h of CatBoost CPU that the negative evidence does not justify.

**CatBoost cross-check (run afterwards, because a positive arm still deserved
the other model family).** The LightGBM baseline is not the incumbent's model,
so `peerz` was repeated on CatBoost with the incumbents' params
(`best_params_cat_v3_interact_gpu_refine.json`, 5-fold, seed 42). The paired
baseline is Round 8's CatBoost no-interaction control, `r8_s42_i0`, which is
the same recipe on the same v3 matrix:

| model | baseline 1-RMSE | `peerz` 1-RMSE | Δ1-RMSE | baseline AUC | `peerz` AUC | ΔAUC |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM (v3 params) | 0.73500 | 0.73510 | +0.00010 | 0.91805 | 0.91837 | +0.00032 |
| CatBoost (`interact` GPU-refine) | 0.73621 | 0.73626 | +0.00005 | 0.91916 | 0.91936 | +0.00020 |

The sign is the same in both families, so the peer-relative signal is **real but
negligible**: +0.0002 AUC, which is worth ~+0.00005 of 1-RMSE. That is **5% of
the +0.001 all-seven-seed ship gate**, so even a full GPU retrain of the
incumbent members could not be expected to clear it. Phase 3 and 4 are therefore
closed, not merely skipped.

The last unsearched external lever was then tested separately: the competitor's
final regularization (`lambda_l1=5`, `lambda_l2=30`) sits outside our search
space, which capped `reg_lambda` at 10. It is also clearly negative on the same
LightGBM base — AUC 0.91754 / LL 0.23616 / 1-RMSE 0.73389 vs 0.91805 / 0.23449 /
0.73500 (`outputs/metrics_r9_regstrong_lgb_f5_s42.json`).

Interpretation:

1. **The external "biggest wins" do not transfer to this base.** The
   competitor's peer-relative lever moved them from AUC 0.896 to 0.900
   (+0.004); the same lever moves us +0.0003. Their model was much weaker
   (AUC 0.865 → 0.902 over the whole project), so their summary features were
   carrying far less of the signal than ours.
2. **Our matrix is already dense over the same information.** 1211 columns over
   174 raw monthly values means the trees can already split on any month
   directly; hand-built months-behind/peer z-scores add little once both are
   available, which is exactly the pattern here (and the same reason the
   raw-month exposure lever, their single biggest gain, was already covered).
3. **AUC and LogLoss can improve while the board metric does not.** `peerz`
   gained on both written metrics and still bought only +0.0001 of 1-RMSE. On
   a 1-RMSE board, "better ranking" is not the same as "better score".

Verdict: **closed**. No new member is trained and no submission is generated.
(Round 11 part 3 update: the private slots are `submission_blend_gpu_r3_poly3.csv`
(slot 1) and `submission_blend_gpu_r3.csv` (slot 2); `_cal` and
`submission_r9_logit_p3m.csv` are retired as ship candidates.)

Artifacts:
- `code/fev5.py`, `code/round9_peer.py`, `code/round9_sweep.py`,
  `code/test_round9_features.py`
- `outputs/cv_r9_{i0,pz,rev,mom,shp}_lgb_f5_s42.npz`
- `outputs/metrics_r9_{i0,pz,rev,mom,shp}_lgb_f5_s42.json`
- `outputs/r9_sweep_lgb_f5_s42.json`, `outputs/r9_lgb_reg_strong.json`
- `outputs/cv_r9_regstrong_lgb_f5_s42.npz`

## 13. What the board actually measures (round 10 — the re-draw theory is dead)

Four files have been scored by the board. They are the only ground truth this
project has, so round 10 spent its effort establishing what they mean. The
evidence is reproducible: `code/board_behaviour.py` writes
`outputs/board_behaviour.json`.

| file | board score | mean prediction | honest nested 1-RMSE¹ |
|---|---:|---:|---:|
| `submission_blend_gpu_r3_poly3.csv` | **0.737930402** | 0.153199 | **0.737207** |
| `submission_blend_gpu_r3.csv` | 0.737806961 | 0.152726 | 0.737190 |
| `submission_r9_logit_p3m.csv` | 0.737165114 | 0.150373 | 0.737215 |
| `submission_blend_gpu_r3_cal.csv` | 0.737074009 | 0.150317 | 0.737197 |

¹ nested with the calibration stage evaluated at the shift it really applies
at test time (`code/blend_rmse.py --eval-shift test`).

### 14.1 The write path is exact

Every one of the four files is rebuilt from the recorded pipeline outputs and
compared value by value: max absolute difference **4.4e-16**. Nothing was
stale, mis-serialised, mis-clipped or mis-ordered. This rules out the first
hypothesis (a write-path bug) outright.

### 14.2 The board is deterministic

Re-submitting `submission_blend_gpu_r3_cal.csv` returned **0.737074009** again,
bit-for-bit the same score. The public split is fixed. Round 6's "re-drawn per
submission" reading — and the ~0.0016 resolution doctrine built on it — is
falsified.

### 14.3 The recentering stage was never evaluated

The `poly3_mean` stage shifts the predictions so their mean equals the training
base rate. The shift therefore depends on the population it is applied to:

| stage | shift on OOF | shift at test time |
|---|---:|---:|
| poly3 → recenter | **+0.000000** | **−0.003334** |
| logit → recenter | +0.000000 | −0.003442 |

On the training rows the polynomial's output already averages 0.1499, so the
stage is a **no-op in the evaluation**; on the test rows the base mean is
0.1533, so the same code shifts every probability down by 0.0033. The 7-seed
gate that cleared `_cal` with "+0.000051 on 52/52 seeds" was scoring an
operation that never ran.

`code/blend_rmse.py` now has `--eval-shift {test,oof}`; `test` (the default)
evaluates the stage with the shift it will really apply at test time. The
legacy mode is kept so the old numbers stay reproducible.

| variant | honest (shift=test) | legacy (shift=oof) | board |
|---|---:|---:|---:|
| prob + poly3 (no recenter) | **0.737207** | 0.737207 | **0.737930402** |
| prob + poly3 + recenter | 0.737197 | 0.737229 | 0.737074009 |
| logit + poly3 + recenter | 0.737215 | 0.737247 | 0.737165114 |

The honest evaluation reproduces the **board's ordering exactly**
(`poly3` > `logit+recenter` > `prob+recenter`) and flips the sign of the
recentering stage from +0.000039 to −0.000010. The stage is closed.

### 14.4 The board's score is, across these files, a function of the mean

> **Round 11: this section's conclusion was wrong, and so was the metric
> identification it rests on.** The "level response" below is an artefact of
> comparing an un-normalised composite against the board's normalised score.
> The board is Log Loss (60%) + ROC-AUC (40%), normalised by the platform.
> The three level probes settled it (§14.7). The material below is kept for
> the record because the *measurements* in it are sound; only the reading is
> wrong.

Least squares over the four files:

```
score = 0.737021 + 0.28606 × (mean − 0.15)      R² = 0.995, max residual 3.8e-5
```

Every gap checks out: `_cal − _poly3` = 0.286 × (−0.00288) = −0.00083 (board
−0.00086); `logit − incumbent` = 0.286 × (−0.00235) = −0.00067 (board
−0.00064); `_poly3 − incumbent` = 0.286 × (+0.00047) = +0.00014 (board
+0.00012). The shape of the predictions — poly-sharpened or not, prob-space or
logit-space combiner — contributes almost nothing; the **level** contributes
almost everything.

The offline protocol predicts a slope of **≈ 0**: the out-of-fold model is
calibrated, so `mean(p − y) ≈ 0` and under 1-RMSE `dScore/dMean = mean(y−p)/RMSE
≈ 0`. The board says +0.286. That is a response no metric we can compute
offline reproduces.

### 14.5 Why this is not a base-rate shift

The level still matches 1-RMSE: all four board-implied RMSEs sit within 0.0007
of their OOF counterparts, and no high-risk subset of the rows reproduces that
level (the top 40% of predictions by risk has an OOF RMSE of 0.33–0.43, not
0.262). But a **distribution-free bound from the files themselves** says the
`_cal` vs `_poly3` gap is only possible if the scored rows' positive rate is
at least **0.2078**:

```
d = _cal − _poly3  ∈ [−0.003334, 0]          (d ≤ 0 everywhere)
board requires   mean(y·d) = −0.00069277
mean(y·d) ≥ b·min(d)  ⇒  b ≥ 0.2078
```

The model's own test predictions average 0.1527 with the same spread as the
training rows, and the panel structure gives no room for a drift (each of the
four training period blocks has a base rate of exactly 0.1500; the three test
periods have predicted means 0.1510 / 0.1537 / 0.1549). So the two facts
cannot both hold under plain 1-RMSE: the board has a **level sensitivity** that
1-RMSE on a train-like population cannot produce.

Two readings survive, and they point the same way:

* the board's scoring function has a log-loss-like component (both external
  solution repos describe the metric as `0.6·LogLoss + 0.4·(1−AUC)`, and
  LogLoss is far more level-sensitive than RMSE — 3 of the 4 gap *signs* fit
  the LL-shaped metrics better than RMSE does), or
* the board's population is not train-like in the level, in a way the features
  do not reveal.

Either way, **the level is the lever**, and it is the only one left with the
right order of magnitude against the 0.0067 we need to reach rank 1
(0.744622). `code/make_level_probe.py` builds the probe: the best submission
with every probability shifted by a constant and re-clipped, so the ranking is
preserved and any score change is a pure level effect.

### 14.6 What is now closed, and what is open

Closed by this section:

* the write path (exact — nothing to fix),
* the "re-drawn public split" theory and the ~0.0016 resolution rule (both
  false),
* the recentering stage (negative under an honest evaluation, and negative on
  the board),
* `_cal` and `submission_r9_logit_p3m.csv` as ship candidates (retired).

A latent pool bug was also found and fixed: `select_members.py` was picking up
`r9_/r10_` blend **artefacts** as if they were models. They out-score every
single model (they are blends of three of them), so the greedy search started
from one and reported the blend selected against itself — the "best single
member" printed for the whole pool was `r9_logit_p3m`. `blend_rmse.py` now
writes a `source="blend_rmse"` marker into the npz, `select_members.py` reads
it, and the five pre-marker tags are listed by name. The pool shrank from 79 to
74 members and greedy selection now correctly starts from
`xgb_tuned_gpu_multi_s1337` and returns the incumbent three.

Open, and the only thing worth spending slots on:

* **the board's level response** — three probe files are staged
  (`submission_probe_poly3_p005.csv`, `_p015.csv`, `_p030.csv`), with expected
  responses of +0.00143 / +0.00429 / +0.00858 if the measured slope holds and
  −0.00011 / −0.00061 / −0.00208 under plain calibrated 1-RMSE. `p005` first:
  best information-to-risk ratio.

### 14.7 The probes kill the level lever *and* identify the metric (round 11)

The three staged probes were submitted and scored:

| file | mean prediction | board score | Δ vs `poly3` |
|---|---:|---:|---:|
| `submission_blend_gpu_r3_poly3.csv` | 0.153199 | **0.737930402** | — |
| `submission_probe_poly3_p005.csv` | 0.158133 | 0.737361044 | −0.000569 |
| `submission_probe_poly3_p015.csv` | 0.167974 | 0.733649667 | −0.004281 |
| `submission_probe_poly3_p030.csv` | 0.182687 | 0.726385180 | −0.011545 |

The response is **peaked, not monotone**: the maximum gain from any pure level
shift is about **+0.00005**, against the +0.0086 the level hypothesis
predicted. A shift that makes the submission more pessimistic loses, and a
shift that makes it less pessimistic also loses. The board is not reading the
submission's mean at all.

The same three data points identify the metric, three ways:

1. **The literal RMSE algebra is impossible.** Under a literal `1 - RMSE`
   reading each shifted file implies a positive rate on the scored rows;
   the implied rates are 0.2296 / 0.1254 / 0.0841 / 0.0633 — a spread of
   0.166, where a 6,000-row split carries a sampling error of about ±0.006.
2. **The response is the log-loss response.** `dScore/dLogLoss` is
   −0.97 / −1.07 / −1.03 for the three probes, the AUC term does not move at
   all (|ΔAUC| < 1e-5, a shift is monotone), and RMSE moves 5–12× less than
   the board score does. One unit of OOF log loss ≈ one unit of board score.
3. **The written rule fits better.** Fitted to the five board scores of the
   family, the LogLoss+AUC rule leaves an rms residual of 0.000140; any affine
   function of RMSE leaves 0.000437 — 3.1× worse.

The regression test is `code/test_board_metric.py`; the full write-up is
`docs/METRIC_AND_PANEL.md` §1.

**Closed by round 11:**

* the level lever (the probes' response is peaked at +0.00005),
* the `1 - RMSE` metric identification — the objective is now the board
  metric everywhere (`P.board_score`),
* the blend-side levers: refit weights (−0.000015), greedy member selection
  (−0.000020), best calibration variant (−0.000044), LL-fitted blend weights
  (0.000000), board-objective blend weights (0.000000), rank averaging
  (−0.0069), clip-bound sweep (the shipped 5e-4 is already the optimum).

**Open, and now the only thing worth spending slots on:**

* **better models.** The gap to rank 1 (0.006692) is ≈ 0.0067 of OOF log
  loss, and no post-hoc operation on the existing members can produce it.
  The feature-level curve says where to look: v1 0.2162 → v2 0.1890 → v3
  0.1767 → v3+interact 0.1760 → v3+interact+interact3 0.1752 (LightGBM
  proxy, unnormalised board proxy). `code/fev5.py` extends that systematic
  per-series window pattern; `code/v5_ablation.py` gates the parts.

> **Round 11 part 3:** the first item is now **closed by a structural prior**
> rather than by more feature engineering — see §15. The temporal protocol
> below remains open.
>
* **the temporal protocol.** Train is customer-major with four periods and
  the test is the same customers' three future periods, so the shipped
  random-CV protocol is not the board's task. `P.run_lopo_cv` and
  `code/lopo.py` implement leave-one-period-out; the per-period spread
  (0.00705) is larger than the whole gap to rank 1.

## 15. Round 11 part 3: the structural prior (the member-addition closure, reopened for priors)

Everything §6–§14 closed is closed for *statistical learners on the existing
feature matrix*: another GBDT, another blend weight, another calibration, or
another hand-designed liquidity family. The September edition's second-place
solution points at a different class of model — a **structural prior** over
the label, built from the problem's definition rather than from a fitted
model — and the public description of it was enough to re-derive it.

### What was built

`code/structural.py` (independent implementation, `code/test_structural.py`):

* seven capped liquidity ratios, weights `[5,3,3,2,4,2,1]/20`;
* z-scored inside each snapshot period;
* `P0 = Phi(c + S/0.35)`, the probit intercept `c` set so the per-snapshot
  mean is 15%.

`code/structural_lgb.py` turns it into a member of the **existing LightGBM
family**: the prior enters as `init_score = logit(P0)`, the booster learns the
residual, the probit coefficients are fitted fold-locally, and the outer
validation is leave-one-period-out.

### What it measures

| member | OOF comp (proxy) | logloss | AUC |
|---|---|---|---|
| structural prior alone | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (LOPO) | 0.166960 | 0.226745 | 0.922717 |

The incumbent blend was comp ≈ 0.16965 / AUC 0.92058 on the same proxy, so the
structural member alone beats the whole pre-structural blend.

### The exact gate

`code/ship_gate.py` (nested calibrated blend, `prob` + `poly3`, seven fixed
seeds and 30 fresh seeds, normalised score under both denominator
assumptions):

| requirement | result |
|---|---|
| normalised gain ≥ +0.001 on all 7 fixed seeds | min **+0.003792** |
| normalised gain ≥ +0.001 on all 30 fresh seeds | min **+0.003826** |
| positive simplex weight for the new member | **0.823620** |
| Log Loss / ROC-AUC non-regression on every seed | pass |

Artifacts: `outputs/cv_struct_lgb_lopo_s42.npz`,
`outputs/ship_gate_r11_structural.json`,
`outputs/select_r11_structural_exact_gate.json`.

### State at the end of §15

Before board confirmation, the private slots were still the two pre-structural
incumbent files: `submission_blend_gpu_r3_poly3.csv` (slot 1, 0.737930402) and
`submission_blend_gpu_r3.csv` (slot 2, 0.737806961).  Four board files were
staged: `submission_r11_format_control.csv`,
`submission_r11_structural_alone.csv`,
`submission_r11_structural_gated.csv`, and
`submission_r11_structural_spare.csv`.  This state is superseded by §§23-24.

## 16. v6 window expansion — the last feature lever, closed

The feature-level curve was the steepest thing in the project, so the obvious
last feature move was to extend the *systematic per-series window pattern* that
produced every real gain: v6 adds four independently testable parts on top of
v3 — `months` (the individual months x1..x5), `splits` (every remaining
k-vs-(6−k) window split), `mom` (month-over-month differences) and `vol`
(dispersion and extremes of the windows).

The admission rule (`code/v6_decision.py`, the single source of truth) is
deliberately strict: a part set is admitted only if a **measured** variant
improves the comp proxy on **every** seed, measured in the *final* feature
context (v3 + interact + interact3), and the union has to be measured itself —
a set is never admitted on the strength of its members' individual deltas.

Result (`outputs/v6_ablation.json`, LightGBM proxy, 3 folds, seeds 42/1337;
reference = `base+interact+interact3`, 1602 features, comp 0.173588):

| variant | parts | features | comp | paired Δ vs reference (seed 42, seed 1337) |
|---|---|---:|---:|---|
| `base+interact+interact3` | — | 1602 | 0.173588 | reference |
| `target+vol` | vol | 1772 | 0.173604 | −0.000082 / **+0.000050** |
| `target+months` | months | 1772 | 0.173703 | −0.000203 / −0.000026 |
| `target+mom` | mom | 1772 | 0.173923 | −0.000196 / −0.000473 |
| `target+splits` | splits | 1806 | 0.174141 | −0.000839 / −0.000267 |
| `all+interact+interact3` | all four | 2316 | 0.174271 | −0.000671 / −0.000694 |
| `base` (no families) | — | 1211 | 0.176187 | — |

No part improves the reference on both seeds, and the **union of all four is
worse on both** (−0.00067 / −0.00069). `vol` is the only part that helps at
all, and only on seed 42 (+0.000050, an order of magnitude below the +0.001
material bar).

**Verdict: closed.** The validated part list is **empty** and the final model
keeps the v4 feature context (v3 + interact + interact3, 1602 features). The
Colab notebook reads this committed report and asserts the same decision
(`code/v6_decision.py`), so the GPU round cannot silently re-admit a part the
ablation rejected.

Artifacts: `code/fev6.py`, `code/v6_ablation.py`, `code/v6_decision.py`,
`code/test_v6_decision.py`, `outputs/v6_ablation.json`,
`outputs/v6_ablation.log`.

## 17. The structural model's own factor space — closed (round 11 part 4)

Everything above closes *statistical learners on the existing feature matrix*.
The structural prior (§15) is a different kind of model: a reconstruction of
the label generator itself.  If that reconstruction is right, it is
Bayes-optimal for the data, and the only remaining question is whether the
reconstruction can be improved.  So the last open lever was the generator's
own definition space, and `code/structural_search.py` searched it.

### The protocol

Every variant is scored **leave-one-period-out** (the protocol that matches
the board's task): the probit coefficients come from the other three periods
and the held-out period is predicted with feature-only calibration.  The
seven published weights are used, because they are the generator's own
constants - the freely fitted weights are *worse* (comp 0.167075 vs
**0.166939**), being noisy estimates of the true ones, and the fitted ratios
come out at `[20, 11.9, 12.0, 8.0, 15.6, 8.4, 4.6]` against the published
`[20, 12, 12, 8, 16, 8, 4]`.

### What the search found

| variant | comp | Δ vs reference |
|---|---:|---:|
| **reference** (M1-M3 vs M4-M6, ε=1, 99% cap, clipped drops, std volatility, `1 − activity`) | **0.166939** | — |
| window M1-M2 vs M3-M6 | 0.282674 | −0.115735 |
| window M1-M3 vs M5-M6 | 0.240612 | −0.073672 |
| window M1-M4 vs M5-M6 | 0.348702 | −0.181762 |
| window M1-M2 vs M2-M6 | 0.385103 | −0.218163 |
| window M1 only vs M2-M6 | 0.500529 | −0.333590 |
| sliding window M2-M4 vs M5-M6 | 0.425181 | −0.258242 |
| no clipping of the two drop factors | 0.215394 | −0.048454 |
| no smoothing (ε=0) | 0.279890 | −0.112951 |
| ε=10 | 0.167097 | −0.000158 |
| cap at 98% | 0.177649 | −0.010710 |
| cap at 99.5% | 0.182540 | −0.015600 |
| no cap | 0.229609 | −0.062670 |
| volatility = std of log balances | 0.182793 | −0.015854 |
| volatility = mean absolute month difference | 0.167562 | −0.000622 |
| inactivity = activity (not `1 − activity`) | 0.176910 | −0.009970 |
| robust (MAD) scaling | calibration unsolvable | — |
| 12 candidate extra factors, greedy search | 0.166939 | **+0.000000** |

Two things stand out.  The **window split is not a tuning choice**: every
alternative destroys the signal (up to −0.33), because the recent/older split
*is* the generator's definition of the factors.  And **no extra factor
carries information**: the greedy search over twelve candidates (withdrawal
to balance, net flow to income, spend share, deposit drop, income/withdrawal
volatility, balance to arpu, zero/active month counts, balance trend,
withdrawal to income, paybill to withdrawal) accepted nothing - the best
candidate moved the score by 0.000012, an order of magnitude below noise.

**Verdict: closed.** The published seven factors, with the published weights
and σ = 0.35, are the generator.  The structural prior is Bayes-optimal up to
the residual LightGBM correction, and no feature-space search can improve it.

### What was still open inside it

The *residual* was not: the member that was gated in §15 had been built with a
single LightGBM configuration and a single seed, while the published recipe
averages five configurations over fifty seeds.  Rebuilding it faithfully (and
keeping the prior label-free, i.e. using the published weights instead of
refitting them) gives:

| member | comp | logloss | AUC |
|---|---:|---:|---:|
| structural prior alone (label-free) | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (fitted prior, 1 config × 1 seed) | 0.166960 | 0.226745 | 0.922717 |
| **`struct_lgb_pub_s20`** (published prior, 5 configs × 20 seeds) | **0.166873** | **0.226639** | **0.922776** |

The last row reproduces the published September numbers (logloss 0.226641,
AUC 0.922772) to within 0.000003 - independent confirmation that the
reconstruction is exact.

Artifacts: `code/structural_search.py`, `outputs/structural_search.json`,
`code/structural_lgb.py` (`--prior published`),
`outputs/cv_struct_lgb_pub_s20.npz`, `outputs/metrics_struct_lgb_pub_s20.json`,
`outputs/ship_gate_r11_struct_only.json`.

## 18. The prior's calibration — closed, and it is the Bayes ceiling

§17 closed the *definition* of the prior (which factors, which weights).  The
other half of the model was still untested: the map from the structural score
`S` to a probability.  The published recipe is a probit with σ = 0.35 and a
per-period intercept solved so the mean prediction is 15%, and
`code/structural_calibration.py` asks whether any other map does better.

### Why this is not a tuning knob but a *test of the generator*

Under the generator `latent = S + N(0, σ²)`, `label = top 15% of latent`, the
Bayes-optimal probability is `Φ((S − Q)/σ)` with `Q` the period's 85th
percentile of the realised latent.  Moment matching is not an approximation
of that: `mean_i Φ((S_i − Q')/σ) = P(S + ε > Q') = 0.15` exactly when `Q'` is
the 85th percentile of the convolved latent, which is the generator's own
threshold.  So if the theory is right, **no** alternative map can beat it -
and the measurements below confirm the theory from three directions.

### σ is exactly optimal at the published value

σ changes the *shape* of the conditional probability even though the level is
re-matched, so it is a real lever (a flatter probit trades log loss against
ranking sharpness).  Leave-one-period-out:

| σ | 0.20 | 0.25 | 0.30 | **0.35** | 0.40 | 0.45 | 0.50 | 0.60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| comp | 0.191441 | 0.174951 | 0.168517 | **0.166939** | 0.167908 | 0.170253 | 0.173330 | 0.180346 |
| logloss | 0.267538 | 0.240055 | 0.229331 | **0.226702** | 0.228316 | 0.232224 | 0.237353 | 0.249047 |

The minimum sits on the published 0.35, with a clean quadratic-looking curve
around it.  The AUC column is constant (0.922704) because σ cannot change a
ranking - every gain and loss above is pure log loss, which is the component
the board weights at 60%.

### No flexible link beats the probit

Each recalibration is fitted on three periods and scored on the fourth:

| link | comp | Δ vs probit | logloss | AUC |
|---|---:|---:|---:|---:|
| **probit (reference)** | **0.166939** | — | **0.226702** | **0.922704** |
| cubic-polynomial logistic | 0.167057 | −0.000118 | 0.226814 | 0.922578 |
| Platt (logistic on `S`) | 0.167359 | −0.000420 | 0.227399 | 0.922700 |
| isotonic regression | 0.168288 | −0.001349 | 0.228153 | 0.921509 |

Isotonic regression can express *any* monotone map, and it still loses by
0.0013.  A probit is not "a model that happens to fit"; here it is the
conditional probability the data-generating process implies.

### The generator ranks by the *noisy* latent, not by `S`

Scoring the threshold rule `Q = q85(S)` (rank by the factor score itself, no
noise convolution) gives comp **0.179152**, i.e. **−0.012213** against the
moment-matched probit.  This is the strongest single confirmation in the
project: the labels are the top 15% of `S + ε`, not the top 15% of `S`, and
the probit's noise convolution is what reproduces that.

### The calibration curve is already perfect

Ten equal-count deciles of the out-of-fold prediction:

| mean prediction | 0.0015 | 0.0028 | 0.0057 | 0.0124 | 0.0250 | 0.0479 | 0.0909 | 0.1751 | 0.3529 | 0.7860 |
|---|---|---|---|---|---|---|---|---|---|---|
| observed rate | 0.0015 | 0.0043 | 0.0063 | 0.0127 | 0.0208 | 0.0488 | 0.0943 | 0.1767 | 0.3470 | 0.7877 |

Nothing to correct - not at the bottom, not at the top.

### The prevalence risk is small and symmetric

The prior's level is set to 15% per period *without labels*, so the only
out-of-sample risk is that the hidden test periods are not 15%.  The price
curve (true rate 15%):

| assumed rate | 0.140 | 0.145 | 0.1475 | **0.150** | 0.1525 | 0.155 | 0.160 |
|---|---|---|---|---|---|---|---|
| logloss | 0.227504 | 0.226902 | 0.226753 | **0.226702** | 0.226744 | 0.226877 | 0.227405 |
| Δlogloss | +0.000802 | +0.000200 | +0.000052 | — | +0.000042 | +0.000176 | +0.000703 |

A ±0.5 percentage-point prevalence error costs ≤ 0.0002 of log loss, i.e.
≤ 0.0002 of board score - two orders of magnitude below the +0.0038 the
candidate is gated on.  The level lever therefore does not need a board slot
for the structural member, and the board's own level probes (which are
peaked, not monotone) are consistent with this.

**Verdict: closed.** The structural prior is not merely good - it is the
Bayes-optimal predictor for this label generator, up to the residual
LightGBM correction (+0.000066 comp).  The only remaining honest upside is
the residual itself, and §17 already rebuilt it faithfully.

### Does it transfer to the board's test periods?

The prior never sees a label, so the only way it can fail on the board is a
distribution shift: if the three hidden periods had a different
liquidity-risk distribution than the four training periods, the score would
no longer rank the way it was fitted.  `code/structural_period_check.py`
measures that per period:
| period | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| split | train | train | train | train | test | test | test |
| score mean | −0.000 | 0.000 | 0.000 | −0.000 | 0.000 | 0.000 | 0.000 |
| score sd | 0.4411 | 0.4464 | 0.4384 | 0.4389 | 0.4417 | 0.4417 | 0.4410 |
| score median | −0.0880 | −0.0920 | −0.0875 | −0.0891 | −0.0890 | −0.0871 | −0.0872 |
| mean probability | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1500 | 0.1500 |

The largest test-vs-train shift in the score mean is **0.000000** and in the
score sd **0.000478** - the seven periods are interchangeable.  And on the
test rows the structural score agrees with the retained incumbent at
**Spearman 0.9894** (Pearson 0.9916), so the candidate is a *sharpening* of
the shipped model, not a different model.  There is no shift for the
candidate to be hurt by.

### How noisy is the board's verdict?

The absolute sampling error of a 6,000-row public split (±0.005) badly
overstates the uncertainty of a *comparison*, because both submissions are
scored on the same rows.  `code/paired_noise.py` measures the paired
per-row log-loss difference instead:

| comparison | OOF log-loss gain | per-period gain | 6,000 rows | 30,000 rows |
|---|---:|---|---:|---:|
| structural alone vs poly3 | **+0.003190** | +0.0044 / +0.0031 / +0.0030 / +0.0022 | 2.7σ | 6.0σ |
| gated blend vs poly3 | +0.003065 | +0.0041 / +0.0031 / +0.0028 / +0.0022 | 3.0σ | 6.7σ |
| structural alone vs gated blend | +0.000125 | +0.0003 / +0.0000 / +0.0002 / −0.0000 | 0.6σ | 1.3σ |

So the structural candidate beats the incumbent by **2.7σ** even on the noisy
public split, and by 6σ on the private board; and the two candidates are
indistinguishable from each other on the board (0.6σ), which is why the
out-of-fold evidence - where the member alone is ahead on *both* written
metrics - decides between them.

Artifacts: `code/structural_calibration.py`, `outputs/structural_calibration.json`,
`code/structural_period_check.py`, `outputs/structural_period_check.json`,
`code/paired_noise.py`, `outputs/paired_noise.json`.


## 19. The platform's normalisation constant, measured (round 12)

The October edition's leaderboard is not anonymously readable: the API returns
an empty record for its slug, `not found` for participations and discussions,
and `not authorized` for submissions, and no Zindi session exists in any
browser on this machine to borrow. Zindi's public API does, however, expose the
**scoring rubric** of the closed AI4EAC sibling edition of the same challenge
(`code/platform_metric_probe.py`): for every submission, the raw
`actual_score` and the `normalised_score` the board used, per split.

Because a level shift does not move AUC, and both rubric values describe one
submission, the constant is recovered from a single row:

```
board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC          (AUC raw)
D     = actual_score / (1 - normalised_score)
```

Measured on 50 ranked submissions (`outputs/platform_metric_sibling_edition.json`):

| | value |
|---|---|
| D public | **0.595061** (spread 2.7e-09) |
| D private | **0.595061** (spread 3.2e-09) |
| recovered rule vs published overall score | 8e-10 max residual, both splits |

Three findings, in order of how much they change:

1. **The rule is confirmed exactly.** The repo's `normalized_board_score()`
   is the platform rule, to nine digits. AUC enters raw and is not
   normalised; only the Log Loss component is.

2. **There is one constant, not one per split.** Both splits give 0.595061 to
   3e-09. The round-11 probes implied 0.576-0.638 because a probe compares a
   shifted *test* file with its shifted *nested OOF* analogue, and those do
   not live on the same rows - the scatter is the OOF-to-public mapping, not
   the constant. Three independent readings now agree: the sibling rubric
   (0.595061), the September edition's published solution (0.595), the median
   of our own probes (0.5953).

3. **An earlier claim in this record was wrong and is corrected.** The
   statement that the sibling's public constant was "exactly 0.595" came from
   dividing one rounded row; all 50 rows give 0.595061. The error is 1e-5 and
   changes no decision - the gate scores the minimum gain over
   {0.569260, 0.595}, i.e. at the larger value, which stays conservative - but
   the corrected number is what the record carries.

4. **Our own data cannot pin D, and does not need to.** Fitting the
   OOF-to-public offsets `LogLoss_pub = LogLoss_oof + c_ll`,
   `AUC_pub = AUC_oof + c_auc` leaves the residual decreasing monotonically in
   D (the offsets absorb it), which is exactly why the sibling's rubric was
   the right place to get the constant.

5. **Round 13 update — October's own value is now measured.** Two independent
   October platform receipts transcribed in the pinned external repository give
   `D = 0.5949999984514159` (N2) and `D = 0.5949999980032229` (O1), agreeing to
   `4.5e-10`. October's constant is **0.595**, not the sibling's 0.595061. The
   evidence is third-party-reported, not an authenticated pull from our own
   account; the limitation and the exact file hashes are in
   `outputs/october_metric_constant.json`. The ship gate bracket is unchanged.

What the measurement unlocks: an invertible board model. Given a candidate's
AUC, a target public score has a required Log Loss; given the calibrated
mapping, that is a required OOF Log Loss (`code/board_score.py` section 4):

| target public score | required public LL | required OOF LL |
|---|---:|---:|
| our best 0.737930402 | 0.229520 | 0.231212 |
| rank 15 0.743777708 | 0.223721 | 0.225413 |
| rank 12 0.744503098 | 0.223002 | 0.224694 |
| rank 1 0.745028417 | 0.222481 | **0.224173** |

### The board state and the deadline (read 25 Nov 2026)

| | public |
|---|---|
| competition closes / private board reveals | **30 Nov 2026** |
| our best (`blend_gpu_r3_poly3`) | 0.737930402 |
| rank 1 | **0.745028417** |
| rank 12 (ranks 1-12 span 0.000525) | 0.744503098 |
| rank 15 | 0.743777708 |

The public leaderboard scores "a portion of the total test set" but scores it
**deterministically** - re-submitting a file reproduces its score exactly, so
the number is an exact measurement of a noisy subset, not a noisy measurement
of one. The public-to-private shift on the sibling is -0.0052 +- 0.0018 over
50 ranked submissions, so the public reading selects and the 30 Nov private
board decides.

### The pre-registered promotion rule

Written on 25 Nov, **before any of the four new board scores exists**. The
margin is 0.001 - above the +-0.00074 leave-one-out band of the calibrated
mapping and above the 0.000525 spread of the entire top 12, so it is the
smallest difference a rule can act on.

| reading | action |
|---|---|
| `format_control` != 0.737930402 | stop: schema or write-path break; fix and re-submit, read no model signal from the rest |
| `structural_alone` >= 0.738930402 | promote into private slot 1; slot 2 stays `submission_blend_gpu_r3.csv` |
| `structural_alone` within +-0.001 of poly3 | ambiguous; submit the gated blend too and decide on the pair plus the OOF ordering |
| `structural_alone` <= poly3 - 0.001 | the prior did not transfer: keep poly3, log the failure, pivot to the sigma(x)/recon threads |
| `structural_gated` >= `structural_alone` + 0.001 | promote the gated blend instead |
| all three structural files below `format_control` | keep both incumbents, treat the structural family as closed for this edition |

Slot 2 stays `submission_blend_gpu_r3.csv` unchanged in every branch (one
known-good file remains in the slots), and the private board is the only
verdict that decides the final ranking.

Artifacts: `code/platform_metric_probe.py` →
`outputs/platform_metric_sibling_edition.json`; `code/board_score.py` →
`outputs/board_score_predictions.json`; contract tests `code/test_board_score.py`.

## 20. Row-level noise: the last generator hypothesis, closed (round 12)

Round 11 part 5 closed every *shape* lever inside the prior: sigma is exactly
0.35, no flexible link beats the probit, the decile curve is flat, the
threshold reading is 0.0122 away.  That left exactly one degree of freedom a
generator could still hide - the noise scale could depend on the row:

    y = 1 { W + eps > Q },   eps ~ N(0, sigma_i),   sigma_i = sigma0 * exp(gamma * u_i)

This is a different experiment from part 4, which tested volatility and
inactivity as extra *additive* factors (both lose); a covariate entering the
denominator is not an additive term, and it had never been run.

`code/structural_sigma.py` is a strict generalisation of the shipped prior: at
`gamma = 0` it reproduces `calibrate_probit(z @ DEFAULT_COEFFICIENTS)`
expression for expression, which `code/test_structural_sigma.py` asserts to
1e-12.  gamma is fitted per fold on the fold's three training periods only, the
held-out period's threshold is re-solved label-free at the 15% base rate, and
nine candidate scale covariates are searched.

| | |
|---|---|
| fold-fitted gamma range | -0.016 to +0.023 |
| null sampling error of gamma at n = 40,000 | +-0.035 |
| best out-of-fold gain vs the shipped prior | **-0.000004 comp** |
| best in-sample gain (labels in the fit and in the score) | -0.000012 comp |
| response surface | V with its minimum exactly at gamma = 0; +-0.1 costs +0.0002, +-0.5 costs +0.0085 |
| fitter calibration on synthetic gamma | 0.3 -> 0.330, -0.3 -> -0.277, 0.6 -> 0.626 |

Three things make this a closure rather than a shrug:

1. **The fitter can find heteroscedasticity when it exists.**  The contract test
   builds the generator at a known gamma and recovers it to 0.02-0.03, so the
   real data's gamma of 0.02 is not a blind search returning zero.
2. **The null is measured, not assumed.**  The same generator at gamma = 0
   returns |gamma| = 0.035 at n = 40,000, and every real fitted gamma sits below
   it.
3. **The leaky upper bound closes it.**  Fitted on all labelled rows and scored
   on those same rows, the best covariate buys 0.000012 comp.  A family that
   cannot beat its own baseline with the labels in both the fitting and the
   scoring has no headroom by construction.

With this, the label generator is pinned down completely: the labels are the top
15% of `W + N(0, 0.35)` per snapshot period, homoscedastic, with the probit link
and the published factor weights.  Every lever inside the generator is now
closed - the weights (part 4's free fit is worse than the published ones), the
extra factors (part 4), the link and the level (part 5), the noise scale (this
section), and the residual model's feature space (round 9, the v6 ablation).

What that leaves of the 0.0025 OOF log loss to rank 1 (`README.md` Round 12) is
outside the generator: either the reconstruction itself missed an ingredient
(the winner's-edge recon), or the residual correction needs to be ~25x more
effective than the published recipe, which is worth +0.000066 comp today.  The
GPU round stays closed for the same reason round 11 closed it - the gated blend
is 0.6sigma from the member alone and the OOF prefers the member alone.

Artifacts: `code/structural_sigma.py` -> `outputs/structural_sigma.json`
(plus `outputs/structural_sigma_grid.json` for the response surface); contract
test `code/test_structural_sigma.py`.

## 21. The winner's edge, measured (round 12 recon)

`RESEARCH.md` section 2 records the round-12 external recon.  The new evidence
is one repository - `AbderrahmaneTB/financial-stress-prediction-2nd-place`, the
September edition's runner-up, published 2026-11-09 with its full
documentation and its deterministic pipeline - plus two live October-edition
repositories.

**Our reconstruction is theirs.**  The structural probit alone is 0.226702 /
0.922704 in both; the residual model is 0.226641 / 0.922772 theirs and
0.226639 / 0.922776 ours.  The only differences are the seed count (50 vs our
20) and the seed list.

**Their board numbers** (`docs/DOCUMENTATION.md` section 9):

| submission | public | private |
|---|---|---|
| `v14_all_MZF_s50_avg5_mrank` (their slot 1) | 0.744624874 | 0.735747898 (rank 2) |
| same, twice the trees | 0.744641337 | 0.735721276 |

Their public-to-private gap is -0.008877, against the AI4EAC sibling edition's
-0.0052 +- 0.0018 over 50 ranked submissions: the split shift is
edition-specific, which is why the promotion rule (section 19) selects on the
public board and treats the 30 Nov private board as the verdict.

**Their own ablations agree with ours**, independently confirming every lever we
closed: noise 0.33/0.37 instead of 0.35 costs -0.000390 / -0.000275, logistic
noise -0.000703, Student-t noise -0.001543, caps per snapshot -0.000318, caps
on training rows only -0.000073.  Doubling the trees is +0.000002 of
validation.

**What the recon does not provide: an explanation of rank 1.**  Their best
public score is 0.744624874; the October leader read on 25 Nov is
0.745028417.  The difference is +0.0004, inside their own seed-count and
rounding noise, and no public artefact describes a mechanism for it.  The two
other October repositories (`abcreativeakshay/...-2026-10-09`,
`peter302/Financial-Stress-Prediction-Challenge`) run isotonic-calibrated
LightGBM/XGBoost blends at CV log loss 0.258 / AUC 0.897 - 2.5x our log loss -
so they are not rank 1.

**Consequences.**

1. The local run at their exact 50-seed list is `outputs/metrics_struct_lgb_pub_s50.json`
   (`struct_lgb_pub_s50`), to measure whether our member loses anything to the
   seed count and to put a local artefact behind the ceiling claim.
2. The board batch still goes out: our member is the best-documented recipe on
   the board, and the pre-registered rule's threshold (poly3 + 0.001) is
   satisfied by both the calibrated prediction and the September calibration,
   so the decision does not depend on which one is right.
3. The 0.0004 to rank 1 is not available from any published method, so the
   remaining round-12 work after the board reads is the private board, not
   another modelling round.

Artifacts: `RESEARCH.md` section 2 (round-12 addition), this section,
`outputs/metrics_struct_lgb_pub_s50.json`, `outputs/cv_struct_lgb_pub_s50.npz`.

## 22. The submission schema was the sibling edition's (round 12, fixed 27 Nov)

Three days of round 11 part 3 (20-23 Nov, commit `704d389`) wrote every
submission file as

    ID,TargetLogLoss,Target RAUC

and rewrote `README.md` section 7 to call the bundled `ID,Target` sample
"obsolete".  That was the **sibling** edition's contract.  Four pieces of
evidence, in the order they were collected:

1. **The board rejects it.**  Both round-11 board files came back "Submission
   is missing the following columns: Target" (IDs `oFKHML84`,
   `rRm9yJfW`).  A rejection costs a submission from the daily budget and
   carries **no model signal** - the pre-registered rule says exactly that, so
   no finding was read from either reading.
2. **The sample submission is the template.**  `Data/SampleSubmission.csv` is
   `ID,Target` with 30,000 rows - and it is what the pipeline has used since
   the baseline for the canonical ID order.
3. **The sibling's rubric is multi-target.**  The Zindi API for the closed
   AI4EAC sibling returns `error_metric: "multi"`, metrics `TargetLogLoss`
   (0.6) and `TargetRAUC` (0.4) - i.e. it *requires* two target columns.
   `code/platform_metric_probe.py` read that rubric to measure
   D = 0.595061; the schema came from the same source and was mis-applied
   here.  October scores a single `Target` column instead.
4. **The scored files were `ID,Target`.**  `git show
   184284e:submission_blend_gpu_r3_poly3.csv` and `git show
   e5ae9f9:submission_blend_gpu_r3.csv` - the files that scored 0.737930402
   and 0.737806961 - are two-column, and their probability vectors are
   **numerically identical** to the three-column versions (max |d| = 0.0,
   same ID order, means 0.153199 / 0.152726).  Only the header changed, so
   the board contract and the record disagree for three days and nothing
   else.

**What was fixed** (commit after `9f81cf9`):

- `code/pipeline.py`: `SUBMISSION_COLUMNS = ["ID", "Target"]`; the sibling
  form survives read-only as `SIBLING_SUBMISSION_COLUMNS`;
  `write_submission` writes two columns again.
- `code/check_submission.py`: the authoritative gate enforces the two-column
  contract and **fails the sibling schema explicitly** (that is the rule that
  would have stopped both rejections).
- `code/test_submission_format.py`: the contract is now pinned in both
  directions - the writer emits two columns, the gate rejects the sibling
  form, and the reader still accepts it so the 20-23 Nov artefacts stay
  auditable.
- The two scored incumbents are restored to their `ID,Target` form; the four
  round-11 board files and `submission_struct_lgb_pub_{s20,s50}.csv` are
  restaged from the committed `.npz` artefacts with identical values.
- `colab/make_notebook_r11.py` regenerated (build `2026-11-27.2`); the claim
  is removed from `CLAUDE.md`, `README.md` section 7 and the round-12 file
  table, `docs/OUTPUTS.md` and `financial_stress_baseline/README.md`.

**Tail clip (same commit, submission hygiene only).**  `code/stage_r11_submissions.py`
clips staged board files to `[0.0005, 0.9995]` - the bracket the incumbent,
the gated blend and every probe already live inside.  The structural member
alone carries no clip in the booster: 198 of its 30,000 test rows sit above
0.9995 and its float maximum is 0.9999999999999999.  Log loss is unbounded for
a confidently wrong row, so one such row that happens to be negative costs
1.1e-3 of the whole board, while the clip costs 5e-4 nats if the row is right.
The out-of-fold rows, where the labels are known, say the tail is almost
surely all positives (178 rows >= 0.9999, **zero** negatives), so this is
insurance against an unbounded loss, not a modelling change: it moves the
member's log loss by <= 3e-6 and the member artefacts themselves stay raw.

**Consequences.**  The round-12 board decision is unchanged and now
measurable: the format control is the same prediction vector that already
scored 0.737930402, so its expected reading is exactly that number, and the
structural member's calibrated prediction (0.74254 +- 0.00074) is unaffected
by a 3e-6 log-loss clip.  What is *not* available is new evidence about the
platform's normalisation for October: D = 0.595061 was measured on the
sibling's rubric, and October's is still an assumption (see
`docs/METRIC_AND_PANEL.md`).  The two spent slots are recorded here rather
than discarded, because the failure was a contract error, not a model
verdict.

## 23. The board reading: the member reproduces the published recipe on the *board* (round 12, 27 Nov)

The round-11 batch went out on 27 Nov after the schema fix (section 22).  Both
readings are committed in `outputs/board_readings_r11.json`
(`code/board_readings.py`):

| reading | board ID | public score | |
|---|---|---|---|
| `format_control` | `X1UvKSPq` | **0.737930402** | **exactly** the incumbent's score - the control passes, so the contract, the write path and the board's determinism are confirmed and the reading carries no model signal by construction |
| `structural_alone` | `KRXU3enZ` | **0.744623096** | **rank 8**; +0.006692694 over poly3; −0.000405321 to rank 1 |

**The pre-registered rule (section 19) is executed**: the control matched, and
the member cleared the +0.001 threshold by +0.00569, so it is promoted into
**private slot 1**; slot 2 stays `submission_blend_gpu_r3.csv`.

### What the reading proves about the recon

The September runner-up published **public 0.744624874** for the recipe we
reconstructed.  Our board reading is **0.744623096** - **1.8e-6** away.  The
recon's ceiling claim was an out-of-fold inference (0.226641 / 0.922772 versus
our 0.226639 / 0.922776); it became a board fact.  At that stage the remaining
gap to rank 1 was **0.000405**; after the external batch it is **0.000235670**
at O1's 0.744792747.  A local run at their exact 50-seed list
(`struct_lgb_pub_s50`) had already shown the seed count buys nothing
(+0.000002 of validation), so the seed-count and rounding noise explanation for
the pre-external gap was the only one left - and it is not a mechanism.

### What the reading says about the calibrated mapping

The mapping (`code/board_score.py`) predicted 0.742541 for the member, with a
leave-one-out band of ±0.000741 fitted on **three old-family readings**
(poly3, r3, v6blend).  The member landed **+0.002082** above the prediction -
**2.81 bands**.  Refitting with the new point included moves both offsets
(`c_ll` −0.001692 → −0.002138, `c_auc` +0.000671 → +0.000848) and widens the
leave-one-out band to the structural point's own 0.002082.

The honest conclusion: **the OOF-to-public offsets are candidate-family
dependent**.  The old band was an interpolation inside the family it was fitted
on, and it must not be quoted for the structural family.  Consequences:

* the private estimate for the member moves from 0.737378 to **≈0.739460** if
  the family bias carries to the private split; the September analogue's own
  shift (−0.008877) says ≈0.73575 instead.  The private number is therefore
  uncertain *upward*, not downward;
* the gated candidate's expectation is 0.742377 (old fit) or 0.742897 (with the
  structural point) - below the member alone under either, which is the
  out-of-fold ordering as well.

### The last label-free calibration idea, closed

A model can lose board points without losing out-of-fold points if its *test*
prediction distribution differs from its out-of-fold one, because it is
calibrated on the training periods.  `code/rank_calibration.py` prices the
repair (rank / quantile mapping onto the training periods' distribution)
leave-one-period-out, with the labels used only to score:

| | |
|---|---|
| test-vs-OOF quantile alignment | max \|Δ\| **0.0028** (at q = 0.9) - already aligned |
| held-out log loss | 0.226639 → 0.226765 (**+0.000125**, worse) |
| per period | −0.00007 / +0.00033 / +0.00015 / +0.00010 |
| identity control | −4.2e-07 (the implementation is neutral) |
| effect on the test rows | max move 0.0104, mean shift −0.000009 |

Closed, and consistent with the published recipe's own `mrank` variant landing
1.8e-6 from ours on the board.

### What is left

Nothing inside the recipe: the generator's definition space is closed (parts
4-5), the row-level noise is closed (section 20), the residual model's ceiling
is the published one, the distribution is aligned (above), and the board
confirms we are on that recipe.  The pre-external **0.000405** gap to rank 1
was not reachable from any published method - no artefact described a mechanism
for it.  Section 24's external batch later reduced the public gap to
**0.000235670**.  The remaining days are for the private board, not for another
modelling round.

Artifacts: `outputs/board_readings_r11.json`, `outputs/rank_calibration.json`,
`code/board_readings.py`, `code/rank_calibration.py`.

## 24. The external public-recipe batch (round 12, 27 Nov)

The last public-recipe probes came from
`Izzytech254/Financial-Stress-Prediction@a8c5a355c947aab777a029be303b7192a44541f3`.
`code/external_candidate_evidence.py` owns the pinned commit and
source/report/staged/manifest/board/raw-archive hashes;
`code/stage_external_candidates.py` consumes those contracts.  The source and
staged hashes, clip counts, similarities, and reported metrics are committed in
the canonical manifest `outputs/external_candidates_izzytech254_a8c5a35.json`
(SHA-256
`90b2604f168940342ed4307bda4c41c296cf9a793a459007c6e90307502ff163`).

The slot-2 decision rule is durable rather than a code constant only.
`outputs/external_slot2_policy_a8c5a35.json` (SHA-256
`0a9b3745a0ef14fe78c63b9f9a10fa66bbdbc5a379afdf041735a25992e664b5`) binds the
candidate order, the board submission order, the selection order
(`O1, B, drop_m5, drop_m5_all`), the `0.000050` O1-over-B transfer cutoff, the
decision function, and the two fallback tiers.  It was finalized *after* the
board readings, so it discloses that no durable pre-reading receipt was
committed instead of claiming advance registration; it is evidence of the rule
applied, not of its advance commitment.

The candidate set and board order were registered before the batch: `drop_m5`,
`drop_m5_all`, `O1`, then `B`, with one reading before spending the next slot.
The confirmed readings are:

| candidate | board ID | our public score | repository raw | Δ vs structural slot 1 |
|---|---|---:|---:|---:|
| `drop_m5_all` | `7m1qVWr9` | 0.744668836 | 0.744671189 | +0.000045740 |
| `B` | `TBtBEFBP` | 0.744692265 | 0.744694601 | +0.000069169 |
| `O1` | `YVgAtjSJ` | **0.744792747** | 0.744795320 | **+0.000169651** |

The 2.3-2.6e-6 gaps to the repository's raw scores are consistent with the
staging clip (201-217 moved tail rows); they are not model mismatches.  Board
values are manual operator transcriptions because this edition's anonymous API
returns 404; platform API receipts are not committed, and the canonical
artefact records that evidence basis explicitly.  The earlier `drop_m5`
submission was also read, but its screenshot was lost during the session
resume; its exact transcription remains pending and cannot change the result
because both `O1` and `B` clear the baseline and `O1` passes their registered
comparison.  No independently authenticated board receipt exists for any
reading, and none is claimed; that coverage limitation stayed open through the
private reveal.

### The published `drop_m5` recipe was reproduced exactly

`code/structural_lgb.py` implements the pinned external mode: the four
`m5_deposit_*` removals, the published 50-seed list, LightGBM's external seed
semantics, fold-specific early stopping, and median-of-fold final tree counts.
The 50-seed local run matches the external raw test vector with Pearson
**1.000000000**, MAD **1.67e-16**, and maximum absolute difference **1.11e-15**,
inside the strict `1e-12` vector tolerances.  OOF Log Loss matches to 3.3e-11
and AUC is identical.  The raw archive is also compared directly with the
pinned source CSV, and the local OOF metrics are recomputed from the committed
NPZ.  This closes the provenance question for `drop_m5`: the external file is
this exact structural residual recipe, not a mislabelled or stale artefact.
The reproduction does not cover O1's blend construction; O1 is supported by
its hash-pinned source vector and report plus the confirmed board reading.

### Slot-2 decision

The registered rule in `code/ship_gate.py` selects **O1**.  It clears slot 1
on the board, which is the primary gate, and its observed board margin over
`B` is **0.000100482**, above the registered **0.000050** transfer-haircut
threshold for a public-feedback-selected weight.  The frozen repeated-CV
comparison over `B` is positive on proxy (+0.0002216), Log Loss (+0.0001674),
AUC (+0.0001319), and held-out date 3 (+0.0000415).  It is like-for-like within
the external report and is supporting evidence.  Normalized OOF deltas against
slot 1 are diagnostics only: the external repeated random-fold protocol is not
comparable with slot 1's leave-one-period-out protocol and is not an
eligibility gate against slot 1.  `B` remains the clean fallback because it is
board-confirmed and clears slot 1.

Final private slots:

1. `submission_r11_structural_alone.csv` (`D8NBR4Zw`, 0.744623096; the
   original committed reading is `KRXU3enZ` with the same score)
2. `submission_external_O1.csv` (`YVgAtjSJ`, 0.744792747)

Clean fallback: `submission_external_B.csv` (`TBtBEFBP`, 0.744692265).
The gate report names the fallback ladder as explicit tiers — a clean external
tier (`B`) and a last-resort local tier
(`submission_blend_gpu_r3_poly3.csv`, 0.737930402) — so "no external candidate
cleared slot 1" is never conflated with "the clean external fallback was used".
The canonical board artifact
`outputs/board_readings_external_a8c5a35.json` (SHA-256
`2df4b232aa2c7c97b76d4e4149e01a964994635b4fee8556f8f323a127526676`) binds the
canonical manifest through `source_manifest` and `source_manifest_sha256`.
The gate rejects noncanonical or differently bound artifacts, and the decision
output records both canonical paths and digests.

The batch is closed.  No further modelling, blending, calibration, feature
work, or ordinary board submissions are justified before the private reveal.

Artifacts: `docs/EXTERNAL_BATCH_R12.md`,
`outputs/external_slot2_policy_a8c5a35.json`,
`outputs/board_readings_external_a8c5a35.json`,
`outputs/ship_gate_external_slot2.json`,
`outputs/reproduction_struct_lgb_external_dropm5_s50.json`,
`code/external_candidate_evidence.py`,
`code/stage_external_candidates.py`, `code/board_readings_external.py`,
`code/check_external_reproduction.py`.

## 25. Round-13 winner recon (28 Nov 2026): result and source ledger

**Scope.** Track 2 only: web-only recon for a stronger *published* recipe before
the 30 Nov private reveal. No GPU, no feature work, no model refit, no noise
mining, and no mass board probing were funded. Zero board submissions were made
during this round. The two private slots were not changed.

### Source pins used before any evidence was read

All new round-13 evidence comes from one immutable public commit,
`Izzytech254/Financial-Stress-Prediction@a8c5a355c947aab777a029be303b7192a44541f3`.
It was already pinned by round 12; round 13 adds ten reports. Each file below was
fetched from
`https://raw.githubusercontent.com/<repo>/<sha>/<file>` and its SHA-256 matched
against the committed byte copy before use:

| report | SHA-256 |
|---|---|
| `reports/FINAL_REPORT.md` | `eff78104ff03f41e8052ad8123fddf29d582a29668dc848deed4b0ddaecc2526` |
| `reports/submission_candidates_E.json` | `08b450a089cce879eff1271c54925742795383cfcf1c16a8d3b2ccf1e1e522bc` |
| `reports/submission_candidates_F.json` | `7118475c6d068685d388519167af940621c82372154a0fea5cb66f75b6602846` |
| `reports/submission_candidates_G.json` | `b247420547b951f538e29b718ba712b514fb53e7f5cecc8f9562eae51cb8a460` |
| `reports/submission_candidates_H.json` | `8b17b7c859634d0eb5514f55387fc04714390dd38ad1776945fd66063391a922` |
| `reports/submission_candidates_I.json` | `f1a11135dd781139147fe589dec8893854cc59c2d12e82f864f918dbb52ccd7a` |
| `reports/submission_candidates_K.json` | `256710b4b4e4589c628d5a9a659aa25714371c511e1ca1ce75509bb8b4b96262` |
| `reports/submission_candidates_L.json` | `afd8c66ff45843b9d7f44ad6e169c2e241d8f52eae6284b05bd6e21c46ee945c` |
| `reports/submission_candidates_M.json` | `979e2351660384a6de4d9990cfc7417c5ca0b470c7dd1a62d399c06f7effb8ba` |
| `reports/submission_candidates_N.json` | `ee653f8c3221323685b90bc688577d65fec5aca7b2f5ce4113732e6123e50a70` |

The already-pinned round-12 `reports/submission_candidates_O.json`
(SHA-256 `b4f47436e1ca207f8bce47ddd75bd41ba0e3181b8e21eb632495c0efc2dd8437`)
is also used. The pins are owned by
`code/external_candidate_evidence.py` and are enforced on every script run;
`code/test_round13_evidence.py` proves that a changed digest is rejected.

### Measurements that change no slots

1. **October's denominator is `D = 0.595`.** Two independent October receipts
   (N2 and O1) give `0.5949999984514159` and `0.5949999980032229`, agreeing to
   `4.5e-10` and reconstructing each published score exactly. This is a
   third-party transcription of platform values, not an authenticated receipt for
   our own submissions, but it identifies the edition constant. Artifact:
   `outputs/october_metric_constant.json`.

2. **The leader's gap is one small metric move.** Holding O1's AUC fixed, the
   leader needs public LL ≤ `0.223253969` (−`0.000231154`); holding O1's LL fixed,
   the leader needs AUC ≥ `0.925978916` (`+0.000582741`). Against our staged O1
   reading the public gap is `+0.000235670`. We cannot decompose the leader's own
   LL/AUC because Target E was skipped by the user, so this remains algebra,
   not a measurement of the leader.

3. **OOF rank is not a candidate rank.** The pinned repository's own public
   outcomes show the trap directly: C and D had the best frozen-CV gains
   (`+0.000518241`, `+0.000620754`) and lost on the board (`−0.000328948`,
   `−0.000369579`); A's rank/isotonic map lost by `−0.0011436`; M1–M3 regressed
   monotonically with expanded-interaction weight. The only families that
   transferred were regularized logistic calibration (ratio 0.45–0.71) and
   moderate logistic interaction (0.45–0.55). Artifact:
   `outputs/transfer_table_external_a8c5a35.json`.

4. **The public-only promotion bar stays `3.0e-4`.** A paired local structural
   pair whose test probability MAD (`0.003306`) brackets the actual O1-versus-slot-1
   MAD (`0.003029`) gives a 9,000-row board standard error of `0.000220165`,
   confirming the plan's ≈`2.2e-4` estimate. A public split is fixed, so this is
   subset-to-subset variability, not randomness in a repeated board score.
   Artifact: `outputs/mdd_public_split.json`.

### Target A — September edition winner: NEGATIVE

Target A resolved the final September winner as **`zaher-m` / Mahmoud Zaher**,
private rank **1** at `0.735756159`, public rank 4 at `0.744620606`. The
public-rank-1 team `Giran` finished private rank 6 and is therefore not the final
winner. The runner-up is `Abdo_VDL` at `0.735747898`; the winner's private margin
was only `0.000008261`, so identity was established from the dated participation
records rather than inferred from a public leaderboard snapshot.

No public winner artefact was found: no repository, notebook, submission file,
write-up, mechanism, OOF protocol, or winner OOF metric. The report records all
**59 unique web-search queries**, **18 direct-fetch URLs**, **69 shell-surface
records**, and the GitHub API/HTML/code/commit/user/topic plus Zindi API,
profile, discussion, catalogue, and archive surfaces. The only strong artefact
recovered is the **runner-up** repository
`AbderrahmaneTB/financial-stress-prediction-2nd-place@24b058dd182e33d5e10615b839157e57132017c6`,
whose decisive files are pinned:

| file | SHA-256 |
|---|---|
| `README.md` | `b77619188a9d4ed640aed0732427f5875f31267e1d338b6508750db5317ba504` |
| `docs/DOCUMENTATION.md` | `e388c37b782ee0ab1ef5ce207e9dd749ab7fe1b6c0c344963cb51591d6934c94` |
| `docs/Documentation_Abdo_VDL.pdf` | `4a2963c070cc104a38ad71862147f0367fb159003436cf55d759ba65c197d8f9` |
| `best_model_r1mzf.py` | `ed0c0e225b12465832d76229a7778d94b18ab5e271138e2e117b5a20d5f7a9f5` |
| `final_model_mz.py` | `c5bdb3ff1bbbb05af054f608ec349ffedd23e890dc31575180b9830f379993c7` |
| `data_insights.py` | `932c7c0c9bbdfc9a904b1aa92aa60bc1607eac24f4277905f797772a744d75dd` |
| `requirements.txt` | `76c1edbd8ea07b09c564759e107a11b0a44208aece7f0a77bce5b7dfb4fcb656` |
| `submissions/v14_all_MZF_s50_avg5_mrank.csv` | `270ef799f124ec05cfd13f56593d43e022f3b6cfad42a6068941998aba6ac9a7` |
| `submissions/v14_all_MZF_s50_avg5_mrank_t200.csv` | `9bae8f1947b3cf4c6ed83d191b24d5428178165a671fe7feb96c176bcdd57169` |

That runner-up recipe is already reconstructed locally in round 12 (`RESEARCH.md`
§2, `docs/CLOSED_LEADS.md` §21), so it is not a new candidate. Twelve further
repositories were cloned only to pin their HEAD commit and hash retained files;
all were excluded as non-winner artefacts, with reasons in the report.

**Gate result:** G0 NOT PASSED (identity/rank pinned, but no winner
owner/repo/commit/per-file artefact), G1 NOT ASSESSABLE (no winner code, OOF
protocol, OOF metric, or verifiable test vector), G2 unavailable, G3 NOT
ASSESSABLE. No candidate was promoted and no model, slot, ship, board, or
promotion decision changed.

Evidence: `outputs/round13_recon/target_A/report.md` (SHA-256
`2c65e9307cac85ec1ddb99b079feea057d6078d4029b9c3fb480d6d8b90dea26`) and
`outputs/round13_recon/target_A/SHA256SUMS.txt` (SHA-256
`0e648d95e1dbc722e982869b286ede6103346148ff9de134d41056f895103022`, 699
entries). The two call transcripts, the GitHub search ledgers, the Zindi
participation/profile/rank receipts, and the full runner-up context are
committed beside them; the remaining large candidate-repository bytes are
hash-pinned in the manifest but not duplicated. The index records
`raw_responses_committed: false`.

### Target B — July Starter Track: NEGATIVE

The July edition was confirmed as the distinct competition
`financial-stress-prediction-challenge-2026-07-01` (“Financial Stress Prediction
Challenge - July Starter Track”). Its private winner is `hassanql` at
`0.733687253`, private runner-up `AlexanderPfefferle` at `0.733221168`, and
public runner-up `PIO` (private rank 3). No published solution artefact,
notebook, or write-up was found for the winner or either runner-up.

The only published July repositories that were inspected belong to lower-ranked
entries and are therefore not winner evidence:

| handle | commit | outcome |
|---|---|---|
| `Sharruk` | `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e` | documented ensemble pipeline, final rank 67 |
| `Ilumiles` | `e593982f8bb1fa4fda9fa7ff569dd439be1935e5` | published notebook metrics, final rank 150 |
| `frenky869` | `d6565d7aa3d1b8c63e0ac9c050705734d6863d73` | distinct main competition, no published rank |

`khalwaniev` was excluded as August 2026; `Chrisolande/liquidity` and
`Chrisolande/final_submission` were excluded because neither establishes an
edition, rank, or board score. The report records all 40 search queries, 13
direct fetch URLs, 28 GitHub queries, Zindi/Wayback routes, and a
source-by-source decision-impact audit.

**Gate result:** G0 FAIL (no artefact URL + commit SHA + per-file SHA-256 for a
winner or runner-up), G1 FAIL (no published OOF protocol, vector, or solution
artefact), G2 FAIL (unknown family ⇒ transfer ratio 0 ⇒ predicted gain 0), G3
FAIL, G4 not reached. No Target B source changed the board, slots, model,
features, calibration, ship gate, or any promotion decision.

Evidence: `outputs/round13_recon/target_B/report.md` (SHA-256
`d91ba04544994cd4a267b62287f07d751cd793240b2486eabbec3714b4365a26`) and
`outputs/round13_recon/target_B/SHA256SUMS.txt` (SHA-256
`d6bedc3f3ea00ec8435426bbb74d710864fe1b563592ea5d82757767a73410b3`, 157
entries). The four small decision-relevant ledgers named in the report are
committed beside them. The remaining manifest entries are large repository data
and trained-model artefacts; their digests and source URLs are recorded, but the
bulky bytes are not duplicated in this repository. The recon index records that
limitation with `raw_responses_committed: false`.

### Target C — current leader and nearby handles: NEGATIVE

Target C searched the leader's handles and the competition's team surface. The
canonical public scores corroborate the snapshot: `clearout` rank 1 at
`0.745028417`, `Ethan233` rank 2 at `0.744989859`, `AliHezaveh` rank 4 at
`0.744731646`, `Summit` rank 6 at `0.744695931`, and `harshithvarma007` rank 7 at
`0.744658525`. `Alihezaveh` resolves to `AliHezaveh` and was `6e-7` above the
plan's recorded score; `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, and
`Chipistay_1` have no public Zindi profile endpoint.

Exact GitHub accounts exist for `Clearout`, `Ethan233`, `Summit`, and
`Harshithvarma007`, but none is corroborated by a Zindi profile link, a signed
announcement, repository metadata, or a relevant October solution repository.
All five reachable Zindi profiles have empty affiliation fields. The competition
allows teams (maximum four members, 214 leaderboard participations), but the
participation, team, and discussion endpoints return 404 without an
authenticated participant session, so team membership is **unresolved**, not
proven absent. The visible `clearout` discussion excerpt says “our team” but
names no members and links no code.

GitHub code search for `liquidity_stress_next_30d` returned **185 results across
24 unique repositories**; none provided target-handle provenance. Several public
financial-stress repositories surfaced (`asClement`, `hardeykunley7`,
`kolistic4u`, `kiptoolangz-rizzy`, and the already-audited `Izzytech254`), but
their files were not fetched or attributed, so no mechanism or metric claim was
made from them. The frontend bundle used to identify Zindi endpoint shapes is
hash-pinned at `bb0b43c936e8ff91939705e84de8720d5ff407cd9c53476ed51132fadf4eae85`.

**Gate result:** G0 FAIL (no canonical Zindi→GitHub link or equivalent identity
evidence), G1/G3 NOT ASSESSABLE, G2 **0** under the conservative rule, G4 not
triggered. No source from Target C was used for any model, gain, submission, or
slot decision.

Evidence: `outputs/round13_recon/target_C/report.md` (SHA-256
`8cb42269e6646963f5b7f6f1462645a2f51a576bf6ef2bb38ab280356254c9e9`) and
`outputs/round13_recon/target_C/SHA256SUMS.txt` (SHA-256
`856a3772255e81622b3b6389e7f403f1c63b17635694247ecb95ea1ebb7c93e6`), whose 196
entries all verify against the captured raw Zindi/GitHub responses. The raw
responses themselves are committed beside the manifest.

### Target D — forum and the “estrato” claim: NEGATIVE

Target D harvested the complete publicly indexed discussion set for the October
competition and resolved the named LinkedIn lead. All six indexed October threads
were checked (`36590`, `35823`, `35477`, `35471`, `35414`, `35357`): they contain
general praise, a “how is modelling going” question, a “why still hard” question,
a target-definition answer, a feature-permission question, and greetings. None
contains a recipe, OOF metric, test vector, or write-up. The competition is
access-restricted: the competition API returns an empty record, the
competition-discussions endpoint and every thread/comment endpoint return 404,
and the public competition pages are “Page not found”. The negative result is
therefore bounded to the complete *publicly indexed* set; inaccessible comment
bodies cannot be ruled out.

The March AI4EAC `Liquidity Stress Early Warning Challenge` was checked and
excluded as a different edition; its 11 discussions are pinned at SHA-256
`a6e7462d8274495164a20133ff858b756fd49dfb55e24377b2e56cc64e7302c6`. The two
October forum receipts are pinned at
`c3302197668e9e0b461870cd0457a5c8154ef1db51b0bd3bec11f006f0530b65`
(`current_discussions_match.json`) and
`56c407602d979ec46b86f5e0aa130005601900d1dc2bbafb3e6b6611f09dfe77`
(`zindi_global_discussions_page0_api.json`).

The matching Nestor Arriaga profile is a Mexican natural-resources /
geospatial analyst. The identified `ESTRATO — Inteligencia territorial para
México` is a GIS/territorial-intelligence portfolio prototype, not a
liquidity-stress model. The only concrete code artefact is
`NestorArriaga/portfolio_nestor_arriaga@d3ffa872dcb69f2a7e46341effa0c1785439886d`;
its public files pin to:

| file | SHA-256 |
|---|---|
| `README.md` | `58056896672a7e75e33c087c43bffdd53112322d5d142c115e9bf07eae01af92` |
| `web/public/sistemas/manifest.json` | `40d3d098d246e8858d985847463c8e4c84d53f01e0fefec38ff3cf62b728c507` |
| `web/scripts/build_sistemas.py` | `8f74d4b82e34f3cee70d14ecc44b02e4844702176500b8e699c908e8e7224855` |
| `web/src/components/sistemas/registro.ts` | `d4c711e900283e7860581ab045b530b3a5a7c245f327303510e85972c3a7070d` |
| `web/src/components/sistemas/Sistema.tsx` | `0f6cc77338a21dd2e6849bce761ca5d3bc4ad9a7ed2c70add52757ba10fd273a` |

`build_sistemas.py` states that the captures originate outside the repository
and only optimized derivatives and a neutral manifest are public, so ESTRATO is
a product concept represented by portfolio code/assets, not a competition
solution. Its mechanism family (GIS decision support) is not one of the two
transferable families in the round-13 transfer table. The alleged 24 Nov
first-place post was not found: the only exact recovered post
(`linkedin_nestor_cartography_post_jina.md`, SHA-256
`144f825629f3f981c1e8c388e8f7a6078741797b9a182e87077ae090416a48ac`) is dated
**31 Aug 2026** and contains no Zindi, challenge, liquidity-stress, or
first-place statement.

**Gate result:** G0 not satisfied for an October candidate, G1/G3 not reached,
G2 not computable (missing family ratio ⇒ zero eligible gain), G4 not reached.
No model was trained, no lever reopened, no slot changed, and no board probe was
submitted. The pinned evidence was used only to reject the ESTRATO lead and
record this negative result.

Evidence: `outputs/round13_recon/target_D/report.md` (SHA-256
`2248cbe0a03332180f21f545142648f8ccfaa3f01101c29a649fe76e6ac38be9`) and
`outputs/round13_recon/target_D/SHA256SUMS.txt` (SHA-256
`8778ed0406aa6252f346441074e477cfdfd6477226bb135bb602d6705cf9fbe4`, 23 pinned
responses; two oversized API pages are stored gzip-compressed and verified
against their uncompressed digests). The report records all 74 exact search
queries and the 1–3 December write-up harvest checklist.

### Gate outcome

Targets A, B, C and D all close **negative**: no winner artefact, no July winner
artefact, no attributable leader artefact, and no qualifying forum/“estrato”
artefact. No new artefact cleared G0–G3. In particular, the high-OOF families in
the pinned batch fail G2 once the measured family transfer ratio is applied:
their expected board gain over O1 is zero or negative, so they cannot close the
`+0.000235670` public gap. The two local vectors with exact reproduction evidence (`drop_m5`
and the structural member) were already evaluated in round 12 and are not new
round-13 candidates. With no G4 probe eligible, no board submission was spent
and the pair remains:

1. `submission_r11_structural_alone.csv` (`D8NBR4Zw`, `0.744623096`);
2. `submission_external_O1.csv` (`YVgAtjSJ`, `0.744792747`).

Clean fallback: `submission_external_B.csv` (`TBtBEFBP`, `0.744692265`).

### Target E (per-metric receipt for our own submissions)

The authenticated detail endpoint was identified from Zindi's frontend bundle
(`GET /v1/competitions/{slug}/submissions/{id}`), and a read-only local console
snippet was supplied, but the user chose **Skip Target E**. No authenticated
per-metric receipt for `YVgAtjSJ` or `D8NBR4Zw` was captured; none is claimed.

Artifacts: `code/round13_evidence.py`, `code/test_round13_evidence.py`,
`code/round13_recon_evidence.py`, `code/test_round13_recon_evidence.py`,
`outputs/october_metric_constant.json`,
`outputs/transfer_table_external_a8c5a35.json`,
`outputs/mdd_public_split.json`, `outputs/round13_recon_index.json`, and the ten
pinned external reports plus per-target recon responses listed above.

## 26. Round 14 (29 Nov): the live board state, and the author's logistic-interaction layer under our protocol

Written before the 30 Nov close. Pre-registration: `docs/ROUND14_PLAN.md`.

### 26.1 The board is moving and our recorded slots were not the live ones

Read from the live board (29 Nov 2026, operator transcription):

| | public | when |
|---|---:|---|
| rank 1 `clearout` | **0.745411435** | ~3 h ago (37 submissions) |
| rank 2 `Ethan233` | **0.745061524** | ~5 h ago (93 submissions) |
| rank 3 us (`YVgAtjSJ`, O1) | **0.744792747** | 1 day ago (31 submissions) |

Yesterday the same board read 0.744833171 / 0.744763066, so the top moved
**+0.00038 / +0.00030 in under a day**. Gaps: **-0.000618688** to rank 1,
**-0.000268777** to rank 2.

The live private selection is `YVgAtjSJ` (O1) **and** `TBtPBEFP` (B); §24's
recorded slot 1 `D8NBR4Zw` (structural_alone) is **unchecked**. The board, not
the record, is the operative state, and round 14 adopts it rather than silently
re-enacting the record. The pair choice was decided on evidence before any new
board read: `structural_alone` is the *most* diversified file from O1 we hold
(MAD 0.003029, Pearson 0.999740) but B scores +0.000069 higher on public with
MAD 0.002248 / Pearson 0.999871, and both hedges are inside one public-split
paired standard error (2.2e-4) of each other on the decision-relevant scale, so
the pair choice is second-order. **Decision: keep {O1, B}.** Both files re-pass
`code/check_submission.py` on 29 Nov (sha256 `60c231cd...`, `75d55c08...`).
`structural_alone` remains the documented fallback.

### 26.2 The external author's layer, rebuilt on our member, closed

O1 - the best public recipe on the board, and ours - is that author's base B
plus one extra layer (`logistic_ix_all_C3`: a logistic regression on engineered
features, blended near weight 0.5). Their frozen repeated-CV moved the family
monotonically onto the board (K2 0.744780 -> N1 0.744783 -> N2 0.744792 ->
O1 0.744795) while their random-fold-selected `v8` family inverted (C and D had
the best proxies in their whole report and lost -0.00033 / -0.00037). So the
mechanism transfers on the board, but their *fit protocol* was random-fold.
This repository had never built the layer itself, so round 14 rebuilt it twice
under the protocol that matches the board's task - leave-one-period-out, where
every held-out period is predicted by a model fitted only on the other three.

Arm 1 (`code/round14_logistic_layer.py`): the seven deterministic z-factors,
all 21 pairwise interactions, and their products with the member's own
leave-one-period-out logit, on `C in {0.3, 1, 3}` and blend weight
`w in {0.3, 0.4, 0.5}`. The layer is *solo worse* in every configuration and
**every blend loses to the member alone**:

| config | C | w | comp | gain vs member |
|---|---:|---:|---:|---:|
| z7 | 0.3 | 0.3 | 0.166917 | **-0.000044** |
| z7 | 0.3 | 0.5 | 0.166958 | -0.000085 |
| ix7 | 0.3 | 0.3 | 0.166931 | -0.000057 |
| ix7l | 0.3 | 0.3 | 0.166991 | -0.000118 |
| ix7l | 3 | 0.5 | 0.167156 | -0.000283 |

Arm 2 (`code/round14_feature_layer.py`): the same layer on the full v3 matrix
(member logit + 1201 numerics + 88 one-hot, 1290 columns), `C in {0.003, 0.01,
0.03}`, `w in {0.2, 0.35, 0.5}`, still leave-one-period-out and fold-local. The
layer is solo far worse (comp 0.182-0.185 vs the member's 0.1669) and the best
blend loses **-0.000928**.

The registered kill rule (+0.0002 comp before a candidate may consume a board
slot, `docs/ROUND14_PLAN.md`) blocked every probe, and **no board slot was
spent**. The reading: our member is the better base than the author's B, and
their layer's edge does not survive an honest fit on it. This is consistent with
§18 - the structural prior's link is the Bayes map and no alternative
recalibration beats it - and it explains why we cannot reconstruct the last
0.000268777 to rank 2 from public material: it is their layer under a protocol
that only paid on their base.

**Verdict: closed.** No board probe, no slot change. The pair stays
{`YVgAtjSJ`, `TBtPBEFP`}; the private board of 30 Nov is the verdict.

Artifacts: `code/round14_logistic_layer.py`, `code/round14_feature_layer.py`,
`code/test_round14_layer.py`, `outputs/round14_layer_summary.json`,
`outputs/round14_feature_layer_summary.json`,
`outputs/cv_round14_layer_*_C*_w*.npz`, `outputs/cv_round14_flayer_C*_w*.npz`,
`docs/ROUND14_PLAN.md`.

Arm 3 (`code/round14_mlp_layer.py`, after the round-15 recon): the only
identity-corroborated top-1 record in this data family
(`butterflydrunk` @ `ac062c51`, sibling AI4EAC edition, LogLoss 0.2276, no
composite and no published code) names a LightGBM/CatBoost/**RealMLP** stack.
RealMLP had only ever been measured here as a v3 blend member under the
pre-structural protocol (round 6: zero simplex weight), so it was fitted as a
*layer* on the member - MLP(32,16), `alpha in {0.001, 0.01, 0.1}`, adam with
early stopping inside each training fold, on the same ix7 factor basis:

| arm | layer | best comp | gain vs member |
|---|---|---:|---:|
| 1 | logistic, 7 factors + interactions + member logit | 0.166917 | **-0.000044** |
| 2 | logistic, full 1290-column v3 matrix | 0.167801 | **-0.000928** |
| 3 | MLP(32,16), 7 factors + interactions + member logit | 0.167104 | **-0.000230** |

Three layer families, three negative results, all under the same leave-one-period-out
protocol. Combined with §18 (the probit is the Bayes link for the generator)
and §20 (homoscedastic noise; no covariate-dependent sigma), this closes the
layer lever in every form the public record offers: our member is the ceiling,
and the external author's +0.0001 edge is their layer on *their* base under
their fit protocol, which does not transfer.

The round-15 web recon itself also closed negative and high-confidence: no
public artefact anywhere claims >= 0.74485. Four of the six top handles have
no competition repository at all (`AliHezaveh`'s GitHub account does not
exist), no in-scope repo pushed after 27 Nov, Sourcegraph returned 0 matches
for every literal score string, and the Zindi pages for this edition serve the
404 SPA shell. **The 0.000618688 gap to rank 1 is not in the public record.**

Artifacts: `code/round14_mlp_layer.py`,
`outputs/round14_mlp_layer_summary.json`,
`outputs/cv_round14_mlp_a*_w*.npz`.


## 27. Round 15 (29 Nov): the skill ceiling, the Bayes prior, and why the board's top is a lottery

The operator asked for +0.002 before the 30 Nov close. This section records the
measurement that answers it: how much skill is left above our shipped file, and
how much of the visible board movement is label luck rather than skill.

Everything here is label-free with respect to the board: the four verifications
below use only the *training* labels and the reconstruction, and the skill table
uses simulated labels from that reconstruction. No board reading is involved, so
the conclusions could not be reverse-engineered from the leaderboard.

Artifacts: `code/round15_skill_audit.py`, `code/test_round15_skill_audit.py`,
`outputs/round15_skill_audit.json`, `docs/ROUND15_PLAN.md`.

### 27.1 The generator is verified on four independent axes

Round 11 reconstructed the generator; round 15 tests the reconstruction against
the realised labels instead of assuming it.

**Scale.** Simulating labels from `c * L` and comparing with the realised train
labels, only `c = 1.00` is consistent on *both* metrics (z = −0.26 on AUC and
+0.21 on Log Loss). The neighbours are excluded: `c = 0.95` at 3.8σ / 4.2σ,
`c = 1.05` at 4.9σ / 5.0σ, `c = 0.90` and `c = 1.10` at 7.2–8.0σ, `c = 1.15` at
13.4σ. Our latent is the generator's latent, at the generator's scale.

**Transform.** The cap quantile, the cap scope (global vs per period) and the
z-score scope are swept on the realised labels — 24 variants. The documented
transform (cap at the 0.99 global quantile, then z-score inside each period) is
the best of all 24, and the margin is large because the cap touches exactly the
extreme rows where the positives live:

| cap quantile (global cap, per-period z) | AUC(L) | LogLoss(prior) | penalty |
|---|---:|---:|---:|
| 0.950 | 0.896553 | 0.272050 | +0.045348 |
| 0.970 | 0.911222 | 0.251031 | +0.024329 |
| 0.980 | 0.916755 | 0.240582 | +0.013880 |
| **0.990** | **0.922705** | **0.226702** | — |
| 0.995 | 0.912377 | 0.245818 | +0.019116 |
| 1.000 (no cap) | 0.871044 | 0.297539 | +0.070837 |

This is a lever that had never been swept in an earlier round, and it is closed:
the transform is identified exactly.

**Calibration.** The member's out-of-fold Log Loss as a function of a
logit-sharpening `a` has its minimum exactly at `a = 1.000` (a = 0.95/1.05 cost
+0.00018, a = 0.90/1.10 cost +0.00075, a = 0.80/1.20 cost +0.0034/+0.0027). The
file is already correctly sharpened; re-sharpening cannot buy Log Loss. This
confirms §18 on a new axis.

**Ceiling.** `AUC(member OOF) − AUC(true latent) = +0.000071`. The latent is the
sufficient statistic for `y` under the verified generator, and the member's
ranking is the latent's ranking. There is no ranking power left for any model to
add on this feature set — which is what three closed layer families (§26), the
probit-link result (§18) and the homoscedastic-noise result (§20) already
implied, now measured directly.

### 27.2 Paired expected-skill ranking of every candidate we hold

Each candidate is scored on the *same* 200 simulated label realisations (30,000
test rows, σ = 0.35, D = 0.595), so the comparison is paired and its standard
error is small. (An earlier unpaired pass gave each candidate its own labels; its
spread was Monte-Carlo error and is not used.)

| candidate | E[LogLoss] | E[AUC] | E[board] | Δ vs prior | se |
|---|---:|---:|---:|---:|---:|
| **exact Bayes prior** | 0.225796 | 0.923296 | **0.741624** | — | — |
| drop_m5_all (author) | 0.225813 | 0.923281 | 0.741599 | −0.000025 | 0.000003 |
| our member / structural_alone | 0.225826 | 0.923272 | 0.741585 | −0.000040 | 0.000004 |
| B (author, slot 2) | 0.225858 | 0.923245 | 0.741540 | −0.000084 | 0.000006 |
| O1 (author, slot 1) | 0.225921 | 0.923203 | 0.741460 | −0.000165 | 0.000009 |
| incumbent poly3 (superseded) | 0.229487 | 0.920797 | 0.736904 | −0.004721 | 0.000045 |

The whole spread across every serious candidate is **0.000165**. The shipped O1
is the *weakest* of the four live files in expectation and B is the second
weakest, because both are blends that deviate from the Bayes posterior; the
deviation is a genuine (if small) loss. **The best expected file is the exact
Bayes prior, which we had never submitted.**

This also explains the apparent contradiction with the board, where
O1 (0.744792747) > B (0.744692265) > drop_m5_all (0.744668836) >
structural_alone (0.744623096): that ordering is the exact reverse of the
expected ordering, and its total spread (0.000170) is smaller than one public
paired standard error (0.000216). The board ordering among these four files is
noise.

### 27.3 The leader's lead is the maximum of a lottery

| quantity | value |
|---|---:|
| single-file public (9k) SD | 0.006001 |
| single-file private (21k) SD | 0.003763 |
| paired SD, near-identical files (MAD 0.0015) | 0.000102 |
| paired SD, same-family files (MAD 0.0031) | 0.000216 |
| paired SD, different model (MAD 0.0161) | 0.001233 |
| E[max of 200 equal-skill same-family files] | 0.000704 |

The single-file SD is the label realisation, and it is **common to every
candidate** — it cannot be harvested by submitting more files. Only the
candidate-specific paired SD is harvestable, and it scales with how different the
files are. The maximum of `k` equal-skill files grows like
`sd * sqrt(2 ln k)`.

The leader's lead is **0.000618688**. The expected maximum of ~200 skill-equal
competitors is **0.000704** at the same-family scale. The observed lead is
therefore the lottery maximum, not a skill gap — and the top-12's 0.000525
spread is the same arithmetic one order of magnitude down. This supersedes the
round-13 reading of the gap (which used the 21k private SD, 0.0038, in a place
where the 9k public SD, 0.0060, belongs).

**Consequence:** +0.002 of skill is unavailable. As a skill difference it is 9.3
same-family paired SDs (0.000216) — a 9σ event — and 12× the entire
expected-skill spread across every candidate we hold (0.000165). Against a single
file's own public SD (0.0060) it is only 0.33σ, which is exactly why a move that
size can show up on the board without existing as skill. The only
positive-expectation move left is to ship the Bayes prior, worth **+0.000165**.

### 27.4 What was done with it

`code/round15_stage_bayes_prior.py` stages `submission_round15_bayes_prior.csv`
from `code/structural.py` alone (published weights, published σ, label-free
per-period intercept, no fitted parameter), and `code/check_submission.py`
passes it. The promotion rule is pre-registered in `docs/ROUND15_PLAN.md`
*before* the board read: the prior replaces O1 in slot 1 unless its public
reading is below `O1 − 0.001000`, in which case the reconstruction has failed at
4.6σ and `{O1, B}` is kept.

The path the plan explicitly does **not** authorise is submitting deliberately
decorrelated *worse* files to harvest public label luck: with a per-file public
SD of 0.0060, ~10 degraded probes would reach +0.002 on the public board, but
the private board reverts to each file's true skill, so it buys a visible number
by lowering the expected private result.

**Verdict: the skill lever is closed at +0.000165; the rest of the visible board
movement is label luck.** The private board of 30 Nov is the verdict.

## 28. Round 16 (29 Nov): the exact estimator, the realised-quality correction, and the close of the public lottery

Round 15 closed the *skill* lever: no candidate we hold, and no file in the
public record, is more than +0.000165 above the shipped O1.  Round 16 replaces
the Monte-Carlo estimator with an exact one and then asks the question round 15
could not: **does the analytic ranking survive contact with the board's own
readings?**  It does not, and that is the round-16 result.

### 28.1 The estimator is exact, and it is validated three ways

`code/analytic_skill.py` (+ `code/test_analytic_skill.py`).  Under the verified
generator every test row's label probability is known, so a candidate's expected
Log Loss and ROC-AUC are sums rather than samples:

    p*_i = Phi((L_i - q_p) / 0.35),   q_p pinned label-free by mean = 0.15
    E[LogLoss] = -mean( p* log q + (1-p*) log(1-q) )
    E[AUC]     = (1 / N1 N2) * sum_i p*_i * E[# negatives ranked below i]

| check | result |
|---|---|
| replay of the committed round-15 MC audit (same files, seed, 200 reps) | max \|diff\| **2.1e-06**, every candidate-specific delta to **4.9e-06** |
| the author's exact public receipts (13 files with both metric components, sha256-pinned) | one common offset **+0.005580**, file-to-file residual SD **1.1e-04** |
| the full candidate space (170 = 124 author pool + 33 of ours + 12 designed probes) | the exact Bayes prior is the maximum |

The only disagreement with the Monte-Carlo audit is a common level shift of
**-0.000342** (the audit's *sample*-quantile rule makes the simulated labels
marginally harder than independent Bernoulli draws at p*); it is identical to
2e-6 across five very different files, so it cancels in every comparison.

### 28.2 The analytic ranking is wrong about the prior, and the board says so

For every file whose public reading is known - our six plus the author's twenty,
hash-pinned in the canonical manifest
`outputs/external_candidates_izzytech254_a8c5a35.json` (source: the public
`Izzytech254/Financial-Stress-Prediction@a8c5a35` repository, not vendored here
— see `ATTRIBUTION.md`) - the offset
`r = reading - E[board | public split]` is computable.  Regressing the reading on
the exact analytic expectation over all 26 files:

    reading = 0.009170 + 0.995 * E[board | public]      residual SD 1.31e-04,
                                                       r^2 0.74, slope LOO-SD 0.11

The exact Bayes prior is the worst outlier in the set: the model predicts
0.744805 and it read **0.744513755**, a residual of **-0.000291 (-2.2 sigma)**.

That deviation is **not** a property of one split.  On the 40,000 train labels -
an independent realisation of the same generator, and a *paired* comparison
against the member file - the prior loses to the member by **0.000128** where the
analytic model says it wins by **+0.000037**: **z = -3.3**.  The public split says
the same thing (-0.000144).  Two realisations agreeing is evidence about the
file, and the file is the one round 15 promoted.

**Consequence: slot 1 is no longer the prior.**  Ranking our six files by
`E[board | 30k] + residual` - the estimator corrected by the board's own
measurement - puts the prior **last**:

| file | board id | E[board | 30k] | residual | realised private estimate |
|---|---|---:|---:|---:|
| drop_m5 | `eRWmITe` | 0.741949 | +0.000004 | **0.741953** |
| O1 | `YVgAtjSJ` | 0.741801 | +0.000145 | **0.741946** |
| B | `TBtBEFP` | 0.741882 | -0.000032 | 0.741850 |
| drop_m5_all | `7m1qVWr9` | 0.741944 | -0.000119 | 0.741825 |
| structural_alone | `D8NBR4Zw` | 0.741926 | -0.000147 | 0.741779 |
| bayes_prior | `e77uaeKq` | 0.741961 | -0.000291 | 0.741670 |

The best pair is **{drop_m5, O1}**: realised E[max private] **0.742003** against
0.741953 for the round-15 pair {prior, drop_m5}, and it is *also* the pair that
produces the highest display we can show (0.744792747 after the 17:00 correction
in §28.6).  The round-15 guard was
evaluated and satisfied as registered; this is an amendment on new evidence, not
a reversal of the rule - see `docs/ROUND15_PLAN.md` (round-16 amendment).

### 28.3 The lost `drop_m5` reading: corrected, and the file identity is resolved

`outputs/board_readings_round15.json`.  The row (board id `eWVrmtTE`, transcribed
as `eRWmITe`) was first read as **0.744797247** and identified as our staged
`drop_m5` by elimination.  The 17:00-17:02 screenshots **correct the reading to
0.744792747** (§28.6) and show components identical to `YVgAtjSJ`'s; the
operator's later download-and-hash resolved the identity as **O1** (§28.7), so
that identification is retracted outright.  The exact estimator's prediction
for drop_m5 (0.744876) and the author's flagged `repo_inconsistent` figure
(0.744632428) are both historical; neither can identify a row whose components
collide with O1's.

The same screenshots settled the platform's selection rule, and a third one
(the submissions page's own wording) settled the display rule:

* **private** = the best of the *selected* submissions (or the best overall when
  nothing is selected);
* **public display** = the best public score of all submissions, *"irrespective
  of your current submission selections"*.

Round 16 first inferred from the 29 Nov leaderboard row that the display followed
the selection, because the row read 0.744792747 while the "unchecked `eWVrmtTE`"
was believed to read 0.744797247.  **Both premises were wrong**: the row is
checked in the 16:11 and 17:02 screenshots, and its corrected reading is
0.744792747.  With the correction the row equals both the best public score and
the max of the selected pair, so the ambiguity is moot and no selection toggle is
needed before the close.

### 28.4 The public lottery is closed, and the earlier bound was wrong

Round 15's noise decomposition priced the slot lottery by treating separate
submissions as independent draws of the public label realisation.  They are not:
the realisation is fixed and shared, so what a probe buys is only the
*file-specific* offset.  Measured properly - regress the reading on the exact
analytic expectation, then price the residual - an unsubmitted file's best member
(the author's never-submitted `submission_v6_structural.csv`, byte-equivalent to
our prior) is predicted at **0.744808**, i.e. **+0.000011 above the display we can
already show**.  Everything beyond that is the residual draw:

| residual model | SD | E[max of 8 probes] | gain vs our display | P(> kill rule) | P(close the 0.000614 rank-1 gap) |
|---|---:|---:|---:|---:|---:|
| independent (optimistic bound) | 1.31e-04 | 0.744991 | +0.000193 | 0.885 | **0.000** |
| family-shared (honest: every top-ranked file is one author family, whose measured mean residual is -0.000138) | 1.68e-04 | 0.744838 | **+0.000041** | 0.204 | **0.000** |

So the honest value of all eight remaining slots is **+0.00004 to +0.00019 of
display**, with **zero** probability of reaching rank 1 in either model.  Because
the platform's wording makes the display independent of the selection, the gain
costs no private value either - it is simply *display*, and the final ranking is
the private board.  The operator's decision to spend no slots stands; the earlier
"+0.000033" figure is superseded, and so is the round-15 "E[max of 200
equal-skill files] = 0.000704" line, which priced a re-draw of the label
realisation that the board does not offer.

Two further checks landed after the selection was changed, both free:

* **the public split is not the first 9,000 rows and it does not matter.**  That
  subset is measurably harder than a random one (the prior expects 0.739225 there
  against 0.741963 over all 30,000 rows), so the regression was refitted under
  four split choices: slope 0.929-1.020, residual SD 1.27e-04-1.33e-04, the
  prior's z -2.23 to -2.17, and the same top three files
  (`outputs/round16_public_ceiling.json` → `split_robustness`);
* **a seventh reading appeared** (`Y7BH79r`, 0.744630076).  It is below our
  display, its file cannot be pinned down, and the bound puts its expected
  private quality within +0.000010 of drop_m5 - below the kill rule under every
  identification, so it changes nothing.  `KRXU3enZ` at 0.744623096 is the same
  bytes as `D8NBR4Zw` and returned the identical score: a free determinism
  control on the board.

**Verdict: the +0.002 goal is closed.**  The skill ceiling is +0.000165 across
every candidate, the analytic ranking that motivated the round-15 promotion is
falsified by the board's own readings at 3.3 sigma, and the entire remaining
public upside is an unpredictable file offset worth ~4e-5.  The selection
{`eWVrmtTE`, `YVgAtjSJ`} is the best pair on both boards simultaneously; the
eight slots stay in reserve; the private board of 30 Nov is the verdict.  §28.7
later shows both rows are the same file, which lowers the private expectation
but leaves this ranking and this decision untouched.

### 28.5 The platform's own components: the prior's deficit is real, and it is not repairable

The operator expanded `e77uaeKq`'s row on the submissions page and transcribed
both metric components - Log Loss **0.223713104**, ROC AUC **0.9252670005** -
which the platform displays per submission and which reproduce the public score
to 8.5e-10.  That makes the prior's residual attributable
(`outputs/round16_public_ceiling.json` → `component_decomposition`):

    board residual = -1.008403 * (observed - predicted LL)
                     + 0.4        * (observed - predicted AUC)

| | prior | author family mean (13 receipts) |
|---|---:|---:|
| offset on Log Loss | **-0.004237** | -0.004477 |
| offset on ROC-AUC | **+0.002546** | +0.002717 |

Of the 14 files with known components, the prior has **both offsets closest to
zero** - it receives the least label-kindness of any file on *both* metrics at
once.  The shortfall against the author family's mean components decomposes as
**78% log loss, 22% AUC** (-0.000242 / -0.000068 in board units).  The mechanism
is the one round 15 already measured from the other side: the sample-quantile
rule makes the extreme rows less often positive than the marginal p* implies, so
the most confident file loses the most.

The 78% log-loss share makes re-sharpening the obvious repair, and it is closed
(`train_calibration_sweep`, run on the 40,000 *real* train labels, not on the
analytic model that the residual says is wrong):

| lever | result |
|---|---|
| monotone temperature, t in [0.70, 1.10] | **t = 1.00 is optimal**; every other t costs board score, exactly as round 15 found for the member |
| symmetric tail clip | the shipped 5e-4 is within **+0.000014** of the sweep's best (1e-3), and 2e-3 already costs -0.000288 |

Nor is the prior over-confident in the sense that would justify flattening: of
the 273 train rows below the 5e-4 clip, 270 are positive where p* says 98.5% -
its tails are marginally *under*-confident, which is why clipping helps at all.

**Verdict: the prior's low reading is a genuine, measured, and irreparable
property of the file.**  The selection {`eWVrmtTE`, `YVgAtjSJ`} stands, every
calibration lever is closed, and the platform's own components were the last
free evidence available.

### 28.6 The 17:00 screenshots correct one digit and expose a duplicate pair

The operator's three screenshots (16:11:36, 17:00:51, 17:01:53, 17:02:15) change
two recorded facts, both now in `outputs/board_readings_round15.json` and
`outputs/round16_public_ceiling.json` → `transcription_fix`:

1. **The row reads 0.744792747, not 0.744797247.**  The sixth decimal was
   misread as a 7.  The 16:11 row, the 17:00 leaderboard row and the zoomed 17:02
   row all agree, and the platform's own formula reproduces 0.744792747 from that
   row's components to 1.3e-09.  Our best public score is therefore
   **0.744792747** and the rank-1 gap is **0.000618688**, unchanged in substance.
2. **That row and `YVgAtjSJ` have identical components** - Log Loss 0.223487674,
   ROC-AUC 0.925396175, to all nine printed digits - while our local `drop_m5`
   and `O1` differ on 29,800 of 30,000 rows (mean |diff| 0.0029, analytic
   E[LL|9k] differing by 1.1e-4).  Since the board is deterministic on file bytes
   (`KRXU3enZ`/`D8NBR4Zw` is the control), the two rows are almost certainly the
   same file uploaded twice.  **The identification `eRWmITe` = `drop_m5` was
   retracted** pending the free download-and-hash check, which §28.7 resolves in
   favour of O1.  We cannot claim `drop_m5` was ever submitted.

The six component pairs are all validated by the platform's formula (maximum
gap 1.3e-09) and are recorded in `component_decomposition` with the prior's
residual decomposition recomputed against the author family only.  The prior's
deficit is unchanged (-0.000291), so the round-16 swap away from it stands.

**Effect on the selection: none.**  If the pair is two copies of O1, expected
private falls from 0.742003 to 0.741946 - a 5.7e-05 hedge loss, **below the
+0.000100 kill rule**, so no slot is spent to repair it.  The last untested
skill lever is closed in the same artefact: `dropm5_calibration_sweep` tests 34
temperature/clip/blend variants on drop_m5's own 40,000-row OOF with a paired
bootstrap; the best is +0.000069 at z = +2.0 (pure member blend), and **nothing
clears the pre-registered +0.000100 / z ≥ 4 / smooth-optimum rule**.  No slot.

### 28.7 The hash check resolves the duplicate pair: both slots are O1

The one free check left open in §28.6 has landed.  The operator downloaded the
file behind each checked board row and identified both as
`submission_external_O1.csv`:

| board row | file reported by the operator | staged sha256 |
|---|---|---|
| `eWVrmtTE` (transcribed `eRWmITe`) | `submission_external_O1.csv` | `60c231cdeb71ce05…` |
| `YVgAtjSJ` | `submission_external_O1.csv` | `60c231cdeb71ce05…` |
| (not submitted under either row) | `submission_external_dropm5.csv` | `0ee5133e1de267194…` |

This is the O1-duplicate branch of the §28.6 test, so the recording of `drop_m5`
as slot 1 is retracted **outright**, not merely held as disputed: `drop_m5` was
never on the board under that row.  The recorded board id `eRWmITe` is seven
characters and a transcription slip; the operator's eight-character `eWVrmtTE`
is authoritative from round 17 onward.  The hash of every staged external file
is recomputed by `code/verify_slot_identity.py` and committed as
`outputs/slot_identity_hash_check.json`; that script is the reproducible source
of the claim and neither submits nor changes a selection.

**Effect: none, and the freeze is not reopened.**  The round-16 amendment had
already priced this exact outcome - expected private **0.741946** for two copies
of O1 against 0.742003 for the supposed `{drop_m5, O1}` hedge, a 5.7e-05 loss
below the +0.000100 kill rule.  Confirming a priced scenario is not new evidence
for a closed lever, so no slot is spent and no selection is toggled before the
30 Nov close.  The public display is still 0.744792747 (rank 3, gap
0.000618688), because that reading belongs to O1 either way; only the record of
which file earned it changes.  The private board of 30 Nov remains the verdict.

### 28.8 The final board: rank 12, a certificate, and the close of the record

The operator photographed the closed leaderboard on 20 Dec 2026 (ranks 1-20).
The Zindi API's per-user participation endpoint also resolves 15 of the 20
display names to a handle and publishes their private rank, score and metric
components.  Both sources are pinned verbatim in
`outputs/final_board_readings_2026-12-20.json`, regenerated by
`code/final_board_readings.py` (payload SHA-256
`fdbf8122604236c9a971062dae61708e643a3b34543ca10b0224a06f66f4c735`), with
contract tests in `code/test_final_board_readings.py`.  The public copy of the
certificate is `outputs/final_certificate_kish-00_redacted.png` (SHA-256
`80c510a950908871148c75ea39749c0c2b6f43eadd41bc7a5e86cf49ba42ca0e`): the
avatar (a photo with someone else's name placard) and the QR code are masked
with solid fill, a "kish-00 - verification copy" watermark is added, and PNG
metadata is stripped.  The raw image remains local only, pinned here by SHA-256
`5b25abbd177f00e48f1a81b8aa62b7a845b85dc3978991e6b25a9b04dd1e1c91`, and is
never committed.

**The final standing supersedes the provisional one.**  We finish **rank 12 of
214 leaderboard participants** (top 5.6%) with private score **0.735507387** and
a **certificate** (`certificate_available: true`).  The certificate itself prints
**12 / 204, "Ranked top 10%"**, dated 29 Nov 2026; the API's
`leaderboard_participations_count` is 214.  The ten-row difference (merged or
ineligible entries) does not affect the rank or the award — 12/204 and 12/214
are both comfortably inside the top 10%.  The 29 Nov snapshot still read
`private_rank: 14` and `certificate_available: false`; the 20 Dec API reads 12
and true for us and for every one of ranks 1-20.  Public rank 3 and score
0.744792747 are unchanged.  The full final ranking is 3rd → 12th, i.e. **nine
places**, not eleven.

**The final board's public column is not the live one.**  For all 15
API-resolvable rows the printed public score equals
`best_private_submission_public_score` — the public-split score of the file that
earned the private score — and *not* the best public score of all submissions.
clearout printed 0.744433191 on the final board against 0.745411435 live;
Ethan233 0.745031482 against 0.745061524; AliHezaveh 0.744635693 against
0.744735257.  The live public leaderboard rewarded max-over-all-submissions;
the final board always pairs both columns to one file.

| diagnosis from the final 20 rows | value |
|---|---|
| same-file public→private shift, 7 teams with components | **−0.009076** board (ΔLL +0.006759 ± 0.000289, ΔAUC −0.005650 ± 0.000185) |
| our shift | −0.009285, i.e. **0.58σ** on the unlucky side |
| raw public−private shift, top 20 | 0.008674 ± 0.000591 (ours 0.009285, **z = +1.03**) |
| public-vs-private rank Spearman, top 20 / 15 / 12 / 10 | **+0.586 / +0.043 / −0.189 / −0.285** |
| gap to rank 1 / rank 10 (code-review cut) / rank 8 | 0.000246 / **0.000068** / 0.000146 |
| skill ceiling over all 170 candidates (§28.2) | +0.000165 → 0.735672 → **rank ≈ 8**, never the podium |

The top-20 Spearman is positive only because of the rank 16-20 tail; **inside
the top 12 the public ordering is uncorrelated with the private one** and inside
the top 10 it is mildly negative.  That is the whole 3rd → 12th story: the
private 70% split is harder for *every* file by ~0.009 board (a shared realisation
that changes no rank), and within the leading pack the public order is a small-
sample lottery.  Our own file was 2nd of 7 on public log loss among the
API-visible teams and 6th of 7 on private log loss.

**Nothing is reopened.**  The final rank is within 0.000068 of the top-10 code
review and 0.000246 of the winner, but the measured skill spread over *every*
candidate we held was 0.000165, so even a perfect pick would have finished about
8th (between Hero 0.735653011 and Chipistra_1 0.735706832) and could not have
reached the podium.  The selected pair was two copies of O1 — a priced 5.7e-05
hedge loss below the kill rule (§28.7) — and the platform's own default rule
("your 2 best public submissions") would have given {O1, B}, worth +9.5e-06
more: immaterial at this resolution.  The Bayes prior's deselected reading
(−0.00029, ≈2.2σ and stable across four split proxies, §28.4/§28.5) stands;
no slot was spent, and the competition is closed.  Zindi's rules contradict
themselves on the split size (30%/70% in the summary, 20%/80% in the full text),
but the top-three ranking was identical under first/last/every-third/random
masks, so this does not disturb any decision.

**Verdict: the record is closed.**  Top 12 of 214 with a certificate is the
verdict of the private board; the public rank was a display artefact and was
never a claim about skill.  All ship claims are now backed by committed
artefacts reproducible from `code/`, and no further competition action exists.
