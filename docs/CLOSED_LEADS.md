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

**Result:** miscalibration is not the bottleneck; the classifier blend is already
well calibrated (nested temperature scaling changes score by +0.00005).

## 6. Post-processing saturation

- Seed-averaging, per-member affine/isotonic calibration, member-subset search:
  all land in 0.73716–0.73721. The 7-split gate (>0.73746) is unreachable by
  any combination of existing members.
- Only a genuinely better model can move further.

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

## Only remaining proven lever: feature interactions

- `interact` (top-20 pairwise products): KEEP, +0.0008–0.0010.
- `interact2` / `interact3`: measured independently flat-to-negative (DROP),
  but **whether they stack with `interact` is untested** → that is round 5's
  `fam_sweep` job (`code/fam_sweep.py`).
