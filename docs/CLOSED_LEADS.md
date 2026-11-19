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

**Correction (round 6): the public split is re-drawn per submission.** The
"fixed ~50% subset" line above was an inference, and round 6's two uploads
disproved it. Both files were downloaded back from Zindi and confirmed
byte-identical to the repo copies first, so the mapping was not in doubt:

| submission | public score | OOF | offset |
|---|---|---|---|
| `blend_gpu_r3_poly3.csv` | 0.737930402 | 0.737207 | +0.000723 |
| `blend_gpu_r3_cal.csv` | 0.737074009 | 0.737229 | **−0.000155** |

The two files differ only by a constant shift (max 0.003334, mean 0.002882),
which can move 1-RMSE by at most ~0.0001 on any row subset: matching the
observed 0.000856 gap would need the test base rate to be **0.2404**, not 0.15.
Over 400 simulated random half-samples the largest gap these files can produce
is **0.000085**. So the two public scores cannot both be 1-RMSE on the same
rows, and the public split is re-drawn per submission.

**Consequence:** the public board's resolution is ~0.0016, not ~0.00004 as the
old "fixed subset" claim implied. That is the same order the project always
assumed (±0.001–0.002), so the doctrine was right by luck. The practical rule
this adds: **a public score is never evidence about a change smaller than
0.001**, and a public reading that disagrees with the nested estimate should be
discarded, not averaged in. Round 6's calibration is +0.000051 nested, well
below the public board's resolution — the public board could not have told us
whether it worked, and did not.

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

Verdict: **do not ship**. `submission_blend_gpu_r3_cal.csv` and
`submission_blend_gpu_r3_poly3.csv` remain the private slots.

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
`submission_blend_gpu_r3_cal.csv` and `submission_blend_gpu_r3_poly3.csv`
remain the private slots, and `submission_blend_gpu_r3.csv` stays the public
best at 0.737806961.

Artifacts:
- `code/fev5.py`, `code/round9_peer.py`, `code/round9_sweep.py`,
  `code/test_round9_features.py`
- `outputs/cv_r9_{i0,pz,rev,mom,shp}_lgb_f5_s42.npz`
- `outputs/metrics_r9_{i0,pz,rev,mom,shp}_lgb_f5_s42.json`
- `outputs/r9_sweep_lgb_f5_s42.json`, `outputs/r9_lgb_reg_strong.json`
- `outputs/cv_r9_regstrong_lgb_f5_s42.npz`
