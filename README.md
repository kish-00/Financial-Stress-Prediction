# Zindi Financial Stress Prediction Challenge — Baseline

Reproducible baseline for the Zindi **Financial Stress Prediction Challenge (October Edition)**:
predict `liquidity_stress_next_30d` (binary) for each customer from 6 months of
mobile-money transaction history. Output is a probability per `ID`.

---

## 1. Competition context

| Item | Value |
|---|---|
| Objective | Predict P(customer experiences financial stress in next 30 days) |
| Train rows | 40,000 |
| Test rows  | 30,000 |
| Target rate | 15 % positive |
| Metric (public) | **60% Log Loss + 40% ROC-AUC**, each component normalised by the platform. The Log Loss normalisation denominator is edition-specific; round 13 measured October's own value as **D = 0.595** from hash-pinned platform receipts (third-party-reported, not an authenticated pull for our IDs), so the offline `0.6*LogLoss + 0.4*(1-ROC-AUC)` remains an *unnormalised selection proxy*, not the platform score (see below) |
| Per-row features | 184 raw columns, expanded to 707 engineered features |
| Key constraint | Probabilities only — **no thresholding / rounding**; open-source libs only; max 10 submissions/day, 200 total |

---

## License and attribution

- **Code and docs:** MIT — see [`LICENSE`](LICENSE), © 2026 kish-00.
- **Competition data and anything derived from it** (`Data/`, model artefacts,
  submissions): **CC BY-SA 4.0**, credited to Zindi and the challenge
  organisers — see [`ATTRIBUTION.md`](ATTRIBUTION.md). It is not MIT-licensed.
- **Third-party reference:** the public `Izzytech254/Financial-Stress-Prediction`
  work is credited but not vendored (upstream has no licence); only our own
  hash-pinned derived numbers remain. Full details in `ATTRIBUTION.md`.

---

## 2. Repository layout

```
zindi_financial_stress_baseline/
├── README.md                       <- this file
├── code/
│   └── baseline_model.py           <- end-to-end pipeline (FE + CV + ensemble + submit)
├── data/                           <- competition source data
│   ├── Train.csv
│   ├── Test.csv
│   ├── SampleSubmission.csv
│   ├── data_dictionary.csv
│   └── StarterNotebook.ipynb
└── outputs/                        <- generated artifacts
    ├── submission_baseline.csv         <- LightGBM 5-fold (preferred)
    ├── submission_baseline_folds3.csv  <- LGB+XGB ensemble, 3-fold
    ├── oof_baseline.csv                <- out-of-fold predictions (for stacking)
    ├── oof_baseline_folds3.csv
    ├── cv_metrics.json
    └── cv_metrics_folds3.json
```

---

## 3. Reproduce

```bash
# (1) LightGBM 5-fold baseline — ~4 min — produces submission_baseline.csv
python code/baseline_model.py

# (2) Full LGB+XGB ensemble, 3 folds — ~6 min — produces submission_baseline_folds3.csv
N_SPLITS=3 python code/baseline_model.py

# (3) LightGBM-only quick sanity check (skips XGBoost)
SKIP_XGB=1 python code/baseline_model.py
```

Environment tested: Python 3.x with `lightgbm==4.5.0`, `xgboost==2.1.3`,
`scikit-learn==1.5.2`, `pandas`, `numpy`. All seeds fixed (`SEED=42`).

Data paths inside `baseline_model.py` are absolute (`/home/z/my-project/upload/`
and `/home/z/my-project/download/`); edit `DATA_DIR` and `OUT_DIR` constants at
the top of the file to relocate.

---

## 4. Feature engineering summary

For each row the raw CSV provides 6-month snapshots (M1=most recent, M6=oldest)
across 7 transaction categories × 4 metrics. We add the following:

1. **Per-category × per-metric 6-month aggregates** — `sum6, mean6, std6, max6,
   m1, m6, wma` (weighted moving average, weights 6→1), `recent_minus_old`,
   `m1_share`, `zero_months`.
2. **Balance trends** — `mean6, std6, min6, max6, recent_minus_old,
   recent_minus_old_pct` over the six monthly `daily_avg_bal` values.
3. **Cross-category aggregates** — per-month total volume/value, 6-month totals,
   inflow (`received + deposit + transfer_from_bank`), outflow
   (`mm_send + withdraw + paybill + merchantpay`), and `net_flow` features.
4. **`log1p` transforms** on all heavy-tailed monetary features
   (`total_value`, `highest_amount`, `wma`, `sum6`, `mean6`, `max6`).
5. **Categorical handling** — kept as `category` dtype for LightGBM, plus
   integer codes (`_code` suffix) for XGBoost.

Final feature matrix: 707 numeric features.

---

## 5. Modeling approach

- **Cross-validation:** stratified K-fold (no time column available per row — each
  row is itself a 6-month aggregate), `shuffle=True`, `random_state=42`.
- **LightGBM** — `objective=binary`, `lr=0.05`, `num_leaves=31`,
  `min_data_in_leaf=30`, `feature_fraction=0.8`, `bagging_fraction=0.8`,
  `lambda_l2=1.0`, early stopping at 60 rounds, max 1500 rounds.
- **XGBoost** — `binary:logistic`, `lr=0.05`, `max_depth=6`,
  `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.7`,
  `reg_lambda=1.0`, early stopping at 40 rounds, max 600 rounds.
- **Ensemble** — grid search over `w` in 21 steps; final prediction =
  `w * lgb + (1-w) * xgb` chosen by OOF logloss.
- **No `scale_pos_weight`** — important because LogLoss is calibration-sensitive;
  reweighting would inflate AUC but worsen logloss.

---

## 6. Cross-validation results

| Variant | CV LogLoss | CV AUC | Notes |
|---|---|---|---|
| LightGBM (5 folds) | **0.2700** | **0.8892** | preferred submission |
| LGB + XGB ensemble (3 folds) | 0.2721 | 0.8875 | `w_lgb = 0.70` |

Per-fold LightGBM logloss ranged 0.265 – 0.275, indicating stable CV.

---

## 7. Submission format

The October edition requires **two** columns:

```
ID,Target
```

A single probability column: the platform computes Log Loss and ROC-AUC from it
internally. The bundled `Data/SampleSubmission.csv` **is** this template, and it
is the source of the canonical ID order.

Checks that every generated file must pass (`code/check_submission.py`):
- exactly the two columns above, in that order;
- 30,000 unique IDs matching `SampleSubmission.csv` **in order**;
- finite probabilities strictly inside `(0, 1)` — no thresholding;
- prediction mean close to the train base rate (0.15);
- a non-degenerate target column.

**Do not write `ID,TargetLogLoss,Target RAUC`.** That is the *sibling* edition's
multi-target rubric (AI4EAC Liquidity Stress Early Warning Challenge, whose API
rubric is `error_metric: "multi"` with metrics `TargetLogLoss` 0.6 +
`TargetRAUC` 0.4). It was used here for three days (20–23 Nov, commit
`704d389`) and every file written that way was rejected by this board:
"Submission is missing the following columns: Target" (submission IDs `oFKHML84`
and `rRm9yJfW`). The two files already on record — `poly3` (0.737930402) and the
incumbent (0.737806961) — were uploaded in the `ID,Target` form and are
restored to it, so the predictions and the board contract agree again.

Predicted probability mean (≈ 0.14–0.15) is close to the train base rate
(0.15), indicating reasonable calibration.

---

## 8. Suggested next iterations

1. **Hyperparameter tuning** — Optuna sweep over `num_leaves`,
   `min_data_in_leaf`, `learning_rate`, regularization.
2. **Add diversity** — CatBoost and LogisticRegression-on-engineered-features
   for ensemble variance reduction.
3. **Feature selection** — drop low-gain features via LightGBM importance.
4. **Target encoding** for high-cardinality categoricals like
   `region × segment × earning_pattern`.
5. **Stacking** — train a meta-LR on `outputs/oof_*.csv`.
6. **Adversarial validation** — verify train/test distribution alignment so
   CV rank is a reliable proxy for leaderboard rank.

---

## 9. Reproducibility checklist

- [x] Single seed (`SEED=42`) used for `numpy`, `random`, LightGBM, XGBoost,
      `StratifiedKFold`.
- [x] Deterministic CV split (`shuffle=True, random_state=42`).
- [x] All outputs saved as CSV/JSON.
- [x] No external pre-trained models.
- [x] No automated ML frameworks (AutoML, TPOT, etc.).
- [x] Submission contains probabilities only — no thresholds or rounding.

---

# v2 improvements (score iteration)

## What was done

| Step | Script | Result |
|---|---|---|
| Adversarial validation | `code/adv_validation.py` | Adv AUC = **0.5057** — train/test aligned, stratified CV is a trustworthy proxy |
| Feature audit | `code/adv_validation.py` | 32 zero-gain + 161 tiny-gain (<0.01%) features; top signal = balance/net-flow block |
| LGB tuning (optuna) | `code/tune_lgb.py` | best: lr=0.049, leaves=25, min_data=138, ff=0.69, bf=0.88, l1=0.06, l2=0.04 |
| Diversified CV models | `code/cv_model.py` | LGB-tuned 0.2686, CatBoost 0.2723, XGB 0.2771, LGB-base 0.2700 (OOF logloss) |
| Blending | `code/blend_v2.py` | prob-blend 0.26665, logit-blend 0.26647, **nested logistic stack 0.26337 (winner)** |

## Score progression (OOF logloss / AUC)

| Version | LogLoss | AUC | Method |
|---|---|---|---|
| v1 baseline | 0.2700 | 0.8892 | LightGBM 5-fold |
| v2 single tuned | 0.2686 | 0.8905 | tuned LightGBM 5-fold |
| **v2 stacked (final)** | **0.2634** | **0.8931** | logistic stack on 4 model logits |

## Pipeline for v2

```bash
python3 code/cv_model.py --model lgb --folds 5 --tag lgb_base   # baseline LGB
python3 code/cv_model.py --model lgb --folds 5 --tag lgb_tuned --params outputs/lgb_best_params.json
python3 code/cv_model.py --model cat --folds 3 --tag cat_f3
python3 code/cv_model.py --model xgb --folds 3 --tag xgb_f3
python3 code/blend_v2.py                                        # -> submission_v2.csv
```

## Key learnings

1. **No `scale_pos_weight`** — LogLoss is calibration-sensitive; self-calibrating models win.
2. **Nested stacking is honest** — the meta-LR is fit out-of-fold, so 0.26337 is a
   trustworthy estimate (unlike in-sample stacking which showed an inflated 0.263).
3. **XGBoost adds nothing here** — weakest and highly correlated with LGB; gets ~zero
   stack weight. Drop it in future iterations to save compute.
4. **CatBoost is the best diversity source** — symmetric trees on the same features.
5. Prune the 32 zero-gain features for faster runs (no accuracy loss expected).

## Final submission file

`outputs/submission_v2.csv` — 30,000 rows, row order matches SampleSubmission.csv exactly,
probabilities in (0.0009, 0.9984), mean 0.1548 (base rate 0.15 — well calibrated).

---

# v3 improvements (structural feature engineering) — see `docs/V3_NOTES.md`

## The key insight

Signal is **not** in the 6-month averages. Univariate AUC by month shows the
label depends on a **recent (M1-M3) vs older (M4-M6)** contrast:

| series | M1 | M2 | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| `daily_avg_bal` | .561 | .562 | .561 | .515 | .513 | .517 |
| `deposit_total_value` | .569 | .572 | .572 | .509 | .516 | .513 |
| `withdraw_total_value` | .518 | .513 | .514 | .547 | .536 | .542 |

The best single engineered feature, `bal_r3 / bal_o3` (mean balance M1-M3 over
mean balance M4-M6), reaches **AUC 0.726** on its own; `inflow_r3 / outflow_r3`
reaches 0.719. v3 therefore adds a systematic window-statistic block for every
series (`r3`/`o3` level, difference, ratio, relative change, plus an `r2`/`o4`
variant) together with coverage and runway ratios.

## Score progression (OOF, 5-fold, seed 42)

| run | features | score ↓ | logloss | AUC |
|---|---|---|---|---|
| LightGBM v1 baseline | 707 | 0.2067 | 0.2706 | 0.8893 |
| LightGBM v2 | 979 | 0.1829 | 0.2452 | 0.9104 |
| CatBoost v2 | 979 | 0.1812 | 0.2428 | 0.9111 |
| LightGBM v3 | 1211 | 0.1750 | 0.2362 | 0.9168 |
| CatBoost v3 | 1211 | 0.1720 | 0.2327 | 0.9190 |
| stacked (v3) | 1211 | **0.1718** | 0.2323 | 0.9190 |

`score = 0.6*LogLoss + 0.4*(1-ROC_AUC)` (lower is better) is the
**unnormalised proxy** used for selection; the platform's own score applies its
own Log Loss normalisation constant (unpublished for this edition). The v1 row
reproduces the original baseline exactly, which validates the harness.

## Reproduce

```bash
./run_all.sh     # creates .venv, runs 5-fold LGB + CatBoost, stacks, writes submission
```

Code: `code/pipeline.py` (features + metric + CV), `code/models.py` (wrappers),
`code/exp.py` (single run), `code/tune.py` (Optuna), `code/blend.py`
(weight search + nested stack), `code/final.py` (multi-seed ensemble),
`code/eda*.py` (structural analysis).


---

# Metric correction — **falsified in round 11** (see `docs/METRIC_AND_PANEL.md`)

This section is kept for the record. What it says was **wrong**.

Leaderboard feedback appeared to identify the scoring rule as **1 - RMSE**
(OOF 1-RMSE 0.73618 matched the observed public 0.737296 to 0.0011, while every
logloss/AUC formula was off by at least 0.015). The comparison was invalid: it
compared an *un-normalised* composite (`0.6·LogLoss + 0.4·(1−AUC)`) against the
board's *normalised* score, and the ≥0.015 "mismatch" was that artefact, not
evidence about the loss function. Round 4's conclusions were built on it:

* HistGB, not LightGBM, was declared the strongest single model.
* Blending was switched to minimise squared error (`code/blend_rmse.py`).
* `pipeline.lb_metric()` became the metric to optimise.

**The board is the competition's published multi-metric rule: Log Loss 60% +
ROC-AUC 40%, normalised by the platform.** Round 11's level-shift probes
falsify the RMSE reading three ways (details and the regression test in
`code/test_board_metric.py`, full write-up in `docs/METRIC_AND_PANEL.md`):

1. Under a literal 1-RMSE reading the four shifted files imply mutually
   impossible positive rates (0.2296 / 0.1254 / 0.0841 / 0.0633 — a spread of
   0.166, where a 6,000-row split carries ±0.006 of sampling error).
2. The board's response to a pure level shift **is** the log-loss response:
   `dScore/dLogLoss = −0.97 / −1.07 / −1.03`; the AUC term does not move at
   all (|ΔAUC| < 1e-5) and RMSE moves 5–12× less.
3. Fitted to the five board scores of the family, the LogLoss+AUC rule leaves
   an rms residual of 0.000140 where any affine function of RMSE leaves
   0.000437 — 3.1× worse.

Consequences now in force:

* Every decision site consumes `P.board_score` (= `−comp_metric`, higher is
  better). Both are **unnormalised proxies**: they are monotone in the official
  score but not equal to it, because Zindi normalises the Log Loss component
  by an edition-specific constant that is not published for October. `lb_metric`
  survives only as a documented legacy diagnostic.
* Ship decisions are made on the **normalised** score
  (`0.6*(1 − LogLoss/D) + 0.4*AUC`) under every denominator assumption
  tested, so no conclusion depends on silently choosing one — see
  `code/ship_gate.py`.
* **The denominator is not just an assumption.** The three board-scored level
  probes constrain it: each is the reference submission plus a *known*
  constant, so its OOF analogue is exact and `D = −0.6·ΔLogLoss/ΔBoard` is
  measurable. The three estimates are **0.638 / 0.576 / 0.595** (median
  **0.5953**) — the same range as the published hints (0.569260... and
  0.595), and under `D = 0.595` the predicted board deltas match the observed
  ones to within 0.00014. A smaller denominator only *increases* the
  normalised gain of a candidate that improves log loss, so the gate's
  conservative case is the larger hint. Evidence:
  `code/board_behaviour.py` → `outputs/board_behaviour.json`.
* The blend-combiners' tie margin was rescaled (0.00015 → 0.003) and the
  selection thresholds re-derived in board-score units.
* Because one board-score unit ≈ one log-loss unit, the **0.006692** gap to
  rank 1 is of the order of 0.0067 of OOF log loss on the blend's 0.2298 — a
  3% relative improvement (the exact conversion depends on the denominator and
  on how much of the gap comes from the AUC half). That is a model prize, not
  a blending prize: refitting the blend weights buys −0.000015, greedy member
  selection −0.000020, the best calibration variant −0.000044.

The board's *absolute level* still coincides with 1-RMSE (OOF RMSE 0.2628 vs
an implied 0.2621). That coincidence is what misled round 4, and it is still
there — it just says nothing about the metric.

The data also turned out to be a 10,000-customer panel (4 train + 3 test rows
per customer). Labels are independent within customer and the month windows do
not overlap, so it offers no leakage - see the doc for the evidence.

---

# v4 — feature-family ablation, model tuning, final assembly

`docs/METRIC_AND_PANEL.md` has the full analysis. Summary of this round:

## What was tested

A **paired** ablation harness (`code/ablate.py`) runs the same model on the same
folds with and without a feature family, so the delta is attributable to the
family rather than to fold luck (measured paired noise ~1e-4; ship gate
+0.0005 on every seed). Nine families were built in `code/fev4.py`:

| family | delta (seed 42 / 1337) | verdict |
|---|---|---|
| runway, shock, recency, regime, segment, flags, timing | ≈ ±0.0001 | DROP |
| **interact** (pairwise products/ratios of the top-20 features) | **+0.00096 / +0.00079** | **KEEP** |

Eight of nine families are worth nothing: v3 already extracts what the raw 182
columns contain. The exception lets the model *multiply* the strong summaries
against each other, and it improved AUC (0.9174 → 0.9183), logloss and RMSE at
once — a missing interaction, not a calibration artefact.

## What else was ruled out

* **The panel is a dead end.** 10,000 customers x (4 train + 3 test rows).
  Labels are independent within customer (leave-one-out AUC of a customer's
  other three labels: **0.5081**, ICC 0.0069), and the month windows never
  overlap, so there is no cross-row leak. Customer-level aggregates and
  z-scores add ≈0.
* **Squared-error objectives** (LGB/Cat/HGB regressors) are neutral: 0.73293 /
  0.73407 / 0.73367 vs 0.73277 for the logloss HistGB.
* **Metric re-identification** (round 4 claim, **falsified in round 11**):
  the leaderboard was believed to be `1 - RMSE` (OOF 0.73618 → public
  0.737296, while every logloss/AUC formula was off by ≥0.015). The board is
  the published 60/40 LogLoss + ROC-AUC rule; `P.lb_metric` survives only as a
  legacy diagnostic and `P.comp_metric` is the unnormalised selection proxy.
* IDs are random 40-bit hex, no train/test overlap (AUC 0.492).
* MLP (0.70684) is too weak to add ensemble diversity.

## Code

| file | purpose |
|---|---|
| `code/fev4.py` | switchable v4 feature families |
| `code/ablate.py` | paired ablation harness + decision log |
| `code/importance.py` | LightGBM gain importance → `outputs/top_feats.json` |
| `code/tune.py` | Optuna search, RMSE objective (`--metric rmse`) |
| `code/assemble_v4.py` | Stage D: families × seeds × models → blend → submission |
| `code/candidates.py` | emit several distinct candidate submissions |
| `code/blend_rmse.py` | RMSE-optimal combiners (simplex / logit / lstsq / GBM stack) |
| `code/select_members.py` | choose the blend members (greedy search + multi-seed validation) |
| `code/check_submission.py` | gate a submission file before a slot is spent on it |
| `code/test_blend_selection.py` | pins down the combiner-selection rule |


---

# v5 — choosing what to submit

The models were never the bottleneck; the *combination* was. Every member's
residual correlates with every other's at 0.986–0.995, so which models go
into the blend matters more than how they are weighted — and adding a member
can make things worse.

## The member search

`code/select_members.py` picks the blend members under the leaderboard metric
(then believed to be `1 - RMSE`, **higher is better**; round 11 replaced it
with the board-objective proxy, and the exact normalised ship gate):

1. greedy forward selection on one outer split (seed 7), starting from the
   best single member;
2. validation on seven *other* outer splits (13 / 21 / 101 / 202 / 303 / 404 /
   505), so the recommendation is not an artefact of the split it was chosen on.

| member set | mean nested 1-RMSE (7 unseen splits) |
|---|---|
| **`cat_tuned_f10` + `abl_interact_s1337` + `cat_seedavg`** | **0.73696** |
| `cat_tuned_f10` + `abl_interact_s1337` + `hgb_inter_f10` + `cat_seedavg` | 0.73695 |
| `cat_tuned_f10` + `abl_interact_s1337` | 0.73693 |
| previous v5 set (5 members) | 0.73682 |
| best single member (`cat_tuned_f10`) | 0.73645 |
| previous shipped set (`final_rmse`, 6 members) | 0.73623 |

The top four are within 0.00003 of each other — far below the +0.0005 ship
gate — so for practical purposes they are the same model. The shipped
candidate is the three-member set: simplest of the four, best point estimate,
and its weights are stable (0.456 / 0.341 / 0.203).

One caveat that applies to every member: the boosters early-stop on their own
validation fold, so their OOF scores carry a small optimism. The bias is
*uniform* — the same pattern in every wrapper, local and GPU — which is what
keeps the members comparable with each other, and the observed LB offset
(OOF 0.73618 → public 0.737296) covers it.

`submission_v6blend.csv` is that blend. The combiner is the simplex in
probability space (`prob`); `lin` is 0.00005 behind it, inside the margin, so
the robust combiner is kept.

## The submission gate

`code/check_submission.py <file.csv>` validates a candidate before a daily
submission slot is spent on it: columns, row count, IDs against
`SampleSubmission.csv` *in order*, finite values, probabilities strictly
inside (0, 1), mean against the 0.15 base rate, and a non-degenerate target
column. It exits non-zero on failure.

## Fixes made while verifying this

* **the saved blend artefact disagreed with its own metrics file** —
  `blend_rmse.py` saved the OOF of the *last* combiner evaluated rather than
  the one it shipped, so `cv_v5blend.npz` held the `gbm` OOF (0.73621) while
  its metrics said `prob` (0.73683). The artefact is now the shipped
  combiner's OOF.
* **the simplex weight fit could die** — Nelder-Mead on the normalised
  objective can collapse to all-zero weights, which divides by zero and kills
  the optimiser. The weights are now the exact solution of the constrained
  least squares (enumerate the faces of the simplex), which is both robust
  and fast enough to run a member search.
* **the combiner choice had no test** — `choose_combiner` is now a named
  function, with `code/test_blend_selection.py` pinning down the direction of
  the comparison (the legacy objective was 1-RMSE, so *higher* was better;
  round 11 replaced it with the board-objective proxy, where *lower* is
  better).
* **the blend scripts passed the sample IDs as the prediction IDs**, which
  would have hidden a mismatch between the test-prediction order and the
  submission order. They now pass the real test IDs, and `write_submission`
  reorders them onto `SampleSubmission.csv`.


# v6 — GPU round 2 (refined tuning)

Round 1 landed three GPU members (`cat_tuned_gpu_s42` 0.73631,
`xgb_tuned_gpu_s42` 0.73639) plus seed-averaged multi-seed runs of the same
configs (seeds 42/1337/2024). Round 2 ran on Colab with a refined search
space extended past where round 1 stopped:

* XGBoost: `max_depth 2–4` (round-1 hit the lower edge at 3),
  `learning_rate 0.005–0.03` (winner 0.019), `colsample 0.15–0.5` (winner
  0.302), `grow_policy` depthwise/lossguide, `max_leaves 8–48`, adaptive
  `n_estimators`.
* CatBoost: `depth 3–7` (winner 5), `learning_rate 0.012–0.04` (winner
  0.0256), `random_strength 2–8` (winner 3.67), `border_count {128,254}`
  (winner 254 at the old cap), `one_hot_max_size {16,64}` (winner 64 at the
  old cap), `rsm 0.4–0.8`, Plain only, adaptive iterations.

Three things limited round 2:

1. **GPU detection failed** — `torch` wasn't installed on the runtime, so
   `ON_GPU` was false and every job trained at CPU budgets
   (`CAT_ITERS=800`, `XGB_ITERS=1500`). CatBoost at 800 iterations scored
   0.73590 vs 0.73631 at 3000; XGBoost at 1500 scored 0.73650 vs 0.73639 at
   6000 — the two models want opposite budgets. Fixed: the probe now also
   checks `nvidia-smi`, and `run_manifest.json` records `on_gpu` so a
   reduced-budget run is visible in the artifacts.
2. **Invalid refine space** — XGBoost set `max_depth` and `max_leaves`
   simultaneously (rejected by XGBoost ≥2.0), and CatBoost used
   `border_count=512/1024` and `one_hot_max_size=256` (above CatBoost's
   255 cap). Fixed both; a diagnostic now exits non-zero if no trial
   completes within the budget.

Round 2's six new members are saved under `outputs/cv_*_multi_*.npz` (3 cat +
3 xgb, seeds 42/1337/2024). The member search over the expanded pool picks
`xgb_tuned_gpu_multi_s1337` + `cat_tuned_f10` (2 members, nested 0.73715,
spread 0.00002) — **+0.00019 over v6's 0.73696**, still below the +0.0005
ship gate, so `submission_v6blend.csv` remains the champion at public
0.73767 and no slot was spent.

`submission_gpu_blend.csv` (notebook's own all-member blend, 0.73665) and
`submission_gpu_single.csv` (tuned CatBoost, 0.73631) both pass the gate but
are not submitted for the same reason.


# v7 — next GPU round (BUILD `2026-11-13.7`)

Round 3 ran `colab/run_colab.ipynb` (BUILD `2026-11-13.7`) on Colab. What it
fixes over round 2:

1. **NameError: `MANIFEST` undefined** — my edit to the job runner cell
   replaced the only `MANIFEST = OUT / "run_manifest.json"` assignment with the
   `_runtime` block, so the cell crashed at its first use. Fixed: the manifest
   is loaded before any write, and `done["_runtime"]` records `on_gpu`,
   `cat_iters`, `xgb_iters`.
2. **GPU detection failed (round 2)** — `torch` wasn't installed, so `ON_GPU`
   was false and every job trained at CPU budgets (`CAT_ITERS=800`,
   `XGB_ITERS=1500`). Fixed: the probe now also checks `nvidia-smi`.
3. **Invalid refine space** — XGBoost set `max_depth` and `max_leaves`
   simultaneously (rejected by XGBoost ≥2.0), and CatBoost used
   `border_count=512/1024` / `one_hot_max_size=256` (above CatBoost's 255
   cap). Fixed both; a diagnostic exits non-zero if no trial completes within
   the budget.
4. **Round-2 tag collision** — `best_gpu_multi` wrote `cat_tuned_gpu_multi_s*`
   / `xgb_tuned_gpu_multi_s*` which round 2 had already saved to Drive, so the
   job was silently skipped. Round 3 uses fresh `cat_tuned_gpu_r3_s*` /
   `xgb_tuned_gpu_r3_s*` tags plus a `budget_probe` job
   (`cat_tuned_gpu_r3_c6000_s42`, `xgb_tuned_gpu_r3_x1500_s42`) to confirm
   the opposite tree-count preference each model showed on round 2.
5. **Tuned params were incomplete** — `tune.py` saved only `study.best_params`,
   dropping the fixed tree-count (`n_estimators`/`iterations`) and
   `early_stopping_rounds`. It now saves the full effective parameter set,
   rebuilt from `study.best_params` with the same formulas the objective used.
   Fold-level `metrics_{tag}.json` is copied to Drive too, so the effective
   param record survives the session.

Round-3 jobs (each checkpoints to Drive, resumable):

- `tune2_cat` / `tune2_xgb` — Optuna refine searches (full data, RMSE, 3
  folds) on GPU (~45 min each).
- `budget_probe` — cat at 6000 iters + xgb at 1500 estimators, seed 42 (~1 h),
  decisive on tree counts.
- `best_ref` — refine winners at 3 seeds each (~3 h).
- `best_gpu_multi` — round-1 params at full budget, 3 seeds each, `r3` tags
  (~3.5 h).

After it lands:

```bash
cp outputs_gpu/cv_*.npz outputs/
.venv/bin/python code/select_members.py --extra-dir outputs_gpu --out outputs/member_selection_gpu_r3.json
.venv/bin/python code/blend_rmse.py --runs <recommended tags> --tag blend_gpu_r3 --write
.venv/bin/python code/check_submission.py submission_blend_gpu_r3.csv
```

Submit `submission_blend_gpu_r3.csv` **only if** it clears v6's 0.73696 by
>+0.0005 on all 7 validation splits. Round 2's best was +0.00019 (below gate)
— round 3's refined searches at full GPU budget are the shot at clearing it.


# v8 — after round 3

If round 3 clears the gate, ship `submission_blend_gpu_r3.csv`. Otherwise fall
back to round-1 tuned params at full GPU budget with multi-seed averaging
(`cat_tuned_gpu_s42` 0.73631, `xgb_tuned_gpu_s42` 0.73639 at 3000/6000
iters), re-run the member search over the expanded pool, and blend. The MLP
stays dropped (0.7167, never selectable).




---

# Round 3 — result (landed 2026-11-13)

Round 3 ran `colab/run_colab.ipynb` (BUILD `2026-11-13.7`) and its artifacts
were landed into `outputs_gpu/` (10-fold CatBoost/XGBoost at seeds 42/1337/2024
plus the `c6000`/`x1500` budget probes).

**Finding:** despite the "GPU" tags, no GPU was granted on the Colab runtime
(`run_manifest.json` records `on_gpu=false`, `cat_iters=800`, `xgb_iters=1500`;
every CatBoost fold reports `task_type="CPU"`). Round 3 was therefore another
CPU-fallback round, not the intended refined GPU round.

Disciplined member search (greedy on seed 7, validated on 7 unseen splits
13/21/101/202/303/404/505):

| candidate | mean nested 1-RMSE |
|---|---:|
| `xgb_tuned_gpu_multi_s1337` + `cat_tuned_f10` + `cat_tuned_gpu_r3_c6000_s42` | **0.73719** |
| `xgb_tuned_gpu_multi_s1337` + `cat_tuned_f10` (round-2 set) | 0.73715 |
| v6 champion (`cat_tuned_f10` + `abl_interact_s1337` + `cat_seedavg`) | 0.73696 |

Ship gate: beat v6 by `>+0.0005` on **all** splits → need `>0.73746`. Round 3
delivers `+0.00023`, so the strict gate is **not cleared**; no combination of
existing members reaches it (all land 0.73716–0.73721). Submitted under the
user's override (one of two private-LB slots): `submission_blend_gpu_r3.csv`
passes `code/check_submission.py` (format/calibration) and was uploaded to Zindi
→ **public 0.737806961** (new personal best, ~+0.00014 over v6's 0.737670662).
`submission_v6blend.csv` (public 0.73767) is now the second submission.

Artifacts: `outputs/member_selection_gpu_r3.json`, `outputs/metrics_blend_gpu_r3.json`,
`outputs/cv_blend_gpu_r3.npz`, `submission_blend_gpu_r3.csv`.

---

# Round 4 — result (landed 2026-11-14)

Round 4 ran `colab/run_colab.ipynb` (BUILD `2026-11-13.8`) and its artifacts
were landed into `outputs_gpu/` (same 6 tags as round 3: `cat_tuned_gpu_r4_s*`,
`xgb_tuned_gpu_r4_s*` at seeds 42/1337/2024).

**Finding:** round 4 is byte-for-byte identical to round 3 — MD5 verified for
all 6 member `.npz` files, and `run_manifest.json` again records
`on_gpu=false, cat_iters=800, xgb_iters=1500` with every CatBoost fold on
`task_type="CPU"`. Another CPU-fallback session; no refined params were trained
(and none exist on Drive). The member search is **unchanged**:
`xgb_tuned_gpu_multi_s1337` + `cat_tuned_f10` + `cat_tuned_gpu_r3_c6000_s42`
= **0.73719** mean nested 1-RMSE over splits 13/21/101/202/303/404/505, i.e.
**+0.00023 over v6 on every split** — below the `+0.0005` ship gate (needs
`>0.73746`).

**Round-4 GPU/CPU timing forensics** (per-fold seconds from `run_manifest.json`):
- round-1 base (`cat_gpu_s*`, `xgb_gpu_s42`, `mlp_gpu_s*`): **13–32 s/fold** → GPU
- round-2 tuned seed-avg (`*_multi_s*`): **24–32 s/fold** → GPU
- round-1 tuned, round 3, round 4: **172–322 s/fold** → CPU

GPU access is available on this Colab account; rounds 3 and 4 simply drew CPU
runtimes.

**Blocker found and fixed:** `code/tune.py` writes `best_params_<model>_v3_interact_gpu.json`
regardless of `--space refine`, but `colab/make_notebook.py` reads `..._refine.json`
and only copies it to Drive when it exists. A refine search therefore produces
nothing on Drive, `best_ref` silently skips, and rounds 3–4 trained zero refined
models. `tune.py` now writes the refine filename with a `_refine` suffix, so
refined params actually reach Drive and `best_ref` trains them.

**Post-processing is exhausted** — every untried cheap lever landed inside
0.73716–0.73721 (v6 = 0.73696; gate needs >0.73746):

| variant | mean nested 1-RMSE | vs v6 |
|---|---:|---:|
| r3 blend (current best) | 0.73719 | +0.00023 |
| + per-member affine calibration | 0.73720 | +0.00024 |
| seed-averaged GPU members (solo 0.73683 > best single 0.73662) | 0.73719 | +0.00023 |
| seed-avg + affine (best found) | 0.73721 | +0.00025 |
| + isotonic calibration | 0.73708 | +0.00012 |

Seed residuals correlate 0.996–0.997, so no re-blend of existing members can
clear the gate — only a genuinely better model can.

**Ship decision:** `submission_blend_gpu_r3.csv` passes `code/check_submission.py`
(format/calibration) and **was submitted to Zindi** under the user's override.
Actual public: **0.737806961** (~+0.00014 over v6's 0.737670662, new personal
best). `submission_v6blend.csv` (public 0.73767) is the second submission.

Artifacts: `outputs/member_selection_gpu_r3.json`, `outputs/member_selection_gpu_r4.json`,
`outputs/metrics_blend_gpu_r3.json`, `outputs/cv_blend_gpu_r3.npz`,
`submission_blend_gpu_r3.csv` (uploaded to Zindi).

**Next (round 5):** with `tune.py` fixed, run the Colab notebook on a confirmed
GPU runtime (`RUNNING ON GPU` in the probe cell). Then `select_members.py`,
`blend_rmse.py`, and `check_submission.py`. Ship gate: beat round 3's nested
1-RMSE **0.73719** on **all** seven splits (13/21/101/202/303/404/505); the
strict `>0.73746` gate is unreachable by existing members.


---

# v9 — different model families (TabICLv2, TabM)

Full write-up, rules audit and runbook: **`docs/TFM_MEMBERS.md`**.

## Why

Every member in the pool is a GBDT and their residuals correlate at
0.986–0.995. Rounds 3–4 proved that no re-blend of near-identical models
clears the ship gate — the bottleneck is a missing *inductive bias*, not a
missing tuner. The 2026 literature says the missing bias is the tabular
foundation model / modern-tabular-DL family:

* **TabICLv2** (Inria, ICML 2026) beats tuned+ensembled XGBoost/CatBoost/
  LightGBM on ~80% of TabArena datasets with *no* hyper-parameter search. It
  is pre-trained on 300–48K samples and 2–100 columns — this dataset (40K
  rows) sits inside that range.
* **TabM** (Yandex, ICLR 2025) is a parameter-efficient ensemble of MLPs and
  overtakes GBDTs at high label volume (~40K rows), which is this regime. The
  old MLP member scored 0.7167, but it was a plain PyTorch MLP, not the
  recipe that actually matches boosting.

## Rules

The competition rules were checked before anything was written. They allow
pretrained models ("*as long as they are openly available to everyone*"),
open-source packages, and only the provided datasets — so both members are
legal, and no AutoML framework is used.

**TabPFN was removed from the plan**: its weights sit behind an account-gated
licence (Prior Labs account + `TABPFN_TOKEN`), and the hosted API is a paid
service — both conflict with "*tools available to everyone*". The wrapper
remains in the code but refuses to run and says why.

## What was added

| file | what |
|---|---|
| `code/tfm.py` | `tabicl_fp`, `tabpfn_fp` (blocked), `tabm_fp`, `rank_features` |
| `code/tfm_members.py` | driver; writes standard `cv_<tag>.npz` + `metrics_<tag>.json` |
| `code/test_tfm_members.py` | fast API-contract test (synthetic data, no GPU) |
| `code/select_members.py` | new `--min-solo` flag (default unchanged) |
| `colab/make_notebook.py` | new `tfm` job; BUILD `2026-11-15.1` |

The members write the same artefacts as the tree models, so
`select_members.py` → `blend_rmse.py` → `check_submission.py` pick them up
**unchanged**.

## Run

```bash
# Colab (GPU): open colab/run_colab.ipynb, runtime = GPU, run all,
# then copy MyDrive/zindi-financial-stress/out/ -> outputs_gpu/
#
# local contract test
.venv/bin/python code/test_tfm_members.py

# selection over the widened pool
.venv/bin/python code/select_members.py --extra-dir outputs_gpu --min-solo 0.02 \
    --validate-seeds 13 21 101 202 303 404 505 \
    --out outputs/member_selection_tfm.json
.venv/bin/python code/blend_rmse.py --runs <selected> --tag blend_tfm --write
.venv/bin/python code/check_submission.py submission_blend_tfm.csv
```

Members trained (Kaggle kernel v9, BUILD 2026-11-15.7): `tabicl_clf_k100_s42`,
`tabicl_reg_k100_s42` (conditional mean — the quantity 1-RMSE scores).
`tabm_clf_s42` was **not** run this round — it was kept off the Kaggle run and
deferred to a Colab pass.

## Ship gate

Unchanged: beat round 3's nested 1-RMSE of **0.73719** on all seven
validation splits (13/21/101/202/303/404/505). Judge the new members on the
*blend* score, not their solo score — a decorrelated member earns its place
even when it is weaker on its own.

Results: **ship gate NOT cleared in this round — incumbent retained.** TabICL's
residuals are genuinely decorrelated (0.972/0.974 vs the best GBDT, vs
0.991/0.994 among the GBDTs), but ~0.007 weaker solo, so the simplex blend
gives it ≈0 weight and `incumbent-3 + TabICL` ties the incumbent (0.73719) to
five decimals on all seven splits — a tie is not a beat. Greedy selection
returns the incumbent three, so `submission_blend_gpu_r3.csv` (0.73719) stays
the shipped candidate.

**The gate then cleared in round 6, by recalibrating that blend rather than by
adding a member.** The blend is already the best combination of those three
models, but what it predicts is not quite the probability the board scores:
`code/blend_rmse.py --calibrate poly3_mean` projects the blend's own
predictions back onto the labels with a degree-3 polynomial fitted on its
out-of-fold base plus a shift to the training base rate. Nested 1-RMSE
**0.737187 → 0.737239**, all seven splits pass (min margin **+0.000027**),
10 folds pass with +0.000035, and on 52 fresh seeds the calibrated blend beats
the incumbent **52/52 paired** (mean delta +0.000051, worst +0.000001 — never a
loss). Full write-up in §7 of `docs/TFM_MEMBERS.md`.

**Round 6's GPU round failed — and that is the more useful result.** One Kaggle
kernel trained TabM and RealMLP regressors, the strongest tabular MLP families
available in the pinned environment (37 min of GPU). Both earn **zero** blend
weight:

| member | solo | rho vs blend |
|---|---|---|
| `tabm_reg_k100_s42` | 0.73011 | 0.9763 |
| `realmlp_reg_k100_s42` | 0.72780 | 0.9691 |

TabM is the strongest non-GBDT member the pool has ever had (the previous best
MLP-family solo was 0.71769) and is still blocked, because at rho 0.9763 it
needs solo ≈ 0.7371. The cause is structural: across 100 members
`corr(solo, rho) = +0.9959` and a quadratic fit gives **R² = 0.9990** —
decorrelation in this pool is a *consequence of weakness*, not an independent
model property. A member worth +0.001 would have to sit 0.012–0.043 below that
curve, and the best break any member has ever achieved is **0.0028**. So
**adding members to this blend is a closed lever**, established by measurement
rather than by a failed attempt (`docs/CLOSED_LEADS.md` §9). No further GPU is
being spent on it.

Two candidates went to the board — `submission_blend_gpu_r3_cal.csv`
(poly3 + recenter) and `submission_blend_gpu_r3_poly3.csv` (poly3 without
recentering) — and both were downloaded back and compared numerically against
the repo copies before any score was believed (`7f8df30…` and `2426d2c…`,
byte-identical). Public scores: `_cal` **0.737074009**, `_poly3` **0.737930402**.

**That reading was wrong, and so was the explanation built on it.** Round 6
concluded that the public split is re-drawn per submission, and therefore that
the public board says nothing below ~0.0016. Both halves are now falsified:

* **The split is not re-drawn.** Re-submitting `submission_blend_gpu_r3_cal.csv`
  returned **0.737074009** again, exactly. The board is deterministic on a
  fixed split.
* **The board is not blind to a 0.0008 change.** It separated two files that
  differ by a constant 0.0033 shift, and it did so consistently across all
  four files we have had scored.

What the board is actually doing is in `code/board_behaviour.py` and
`docs/CLOSED_LEADS.md` §13. The short version: the board's score across our
four files is almost a linear function of the submission's **mean** prediction
(R² = 0.995), a level response our CV cannot see, because the out-of-fold
model is calibrated and therefore has a mean-sensitivity of about zero. The
CV was blind to the one operation in the pipeline that moves the mean — and
that operation is what the board punished.

**Private slots: `_poly3` + the incumbent.** `submission_blend_gpu_r3_poly3.csv`
(poly3 without recentering, public **0.737930402**) is now the best-measured
file we have and the only one of the four that beat the incumbent. Hold the
incumbent `submission_blend_gpu_r3.csv` (public 0.737806961) as the second
slot. Both recentered files are retired: `_cal` scored 0.737074009 and
`submission_r9_logit_p3m.csv` scored 0.737165114, and the honest re-evaluation
of the recentering stage (§13) agrees with the board — it is **negative**.

---

# Round 7a — recalibration-aware combiner selection

The last documented local lever was the “richer combiner.” The blocker was a
selection-order bug: `code/blend_rmse.py` chose the combiner **before**
calibration, even though the calibrated blend was what shipped.

### Result

On the same three incumbent members and the full calibrated pipeline:

| combiner | mean 1-RMSE | written metric |
|---|---:|---:|
| `prob` + `poly3_mean` | 0.737238603 | 0.169923466 |
| `logit` + `poly3_mean` | 0.737254153 | 0.169908545 |
| `lin` + `poly3_mean` | 0.737238291 | 0.169924318 |

Calibrated `logit` beats calibrated `prob` **7/7 gate seeds** and **27/27 with
20 fresh seeds**, mean gain **+0.0000153**. It is also better on the written
metric, but the gain is far below the **+0.00005** material bar and the robust
combiner rule correctly keeps `prob` on 27/27 seeds.

### Decision

The rich-combiner lever is closed for practical purposes: the selection-order
bug is fixed and the winner is now evaluated as the pipeline that would
actually ship, but no candidate reaches the material bar.

> **Superseded in round 11.** The private slots are now
> `submission_blend_gpu_r3_poly3.csv` (slot 1) and
> `submission_blend_gpu_r3.csv` (slot 2); `_cal` and
> `submission_r9_logit_p3m.csv` are retired as ship candidates.

Artifacts:
- `outputs/combiner_eval_round7a_gate.json`
- `outputs/combiner_eval_round7a_gate_fresh20.json`

Runbook:

```bash
# reproduce the round-7a audit
PYTHONWARNINGS=ignore .venv/bin/python code/eval_combiners.py \
  --seeds 13 21 101 202 303 404 505 --fresh-seeds 20

# regression-test the calibrated selector
.venv/bin/python code/test_blend_selection.py
```

---

# Round 8 — fold-local interaction-feature sweep

Round 8 tested the last documented local feature lever without the old global
target-derived feature-selection leak. `code/round8_interactions.py` now chooses
the interaction base columns with a LightGBM importance fit inside each
outer-training fold, generates the interaction families from that fold-local
list, and trains the main CatBoost model on the result.

`code/round8_sweep.py` runs the paired configs with identical folds, seed 42,
top-40 fold-local columns and the same tuned CatBoost parameters:

| config | OOF 1-RMSE | vs no interactions | vs `interact` |
|---|---:|---:|---:|
| no interactions | **0.736205** | — | +0.000088 |
| `interact` | 0.736117 | **-0.000088** | — |
| `interact,interact2` | 0.736035 | **-0.000170** | -0.000082 |
| `interact,interact2,interact3` | 0.736188 | **-0.000017** | +0.000071 |

Against the calibrated incumbent blend, the best Round 8 member is still only
**+0.000008** mean nested 1-RMSE — far below the +0.001 material bar — and the
interaction members are neutral or worse. So the feature-interaction lever is
closed for practical purposes.

> **Superseded in round 11.** The private slots are now
> `submission_blend_gpu_r3_poly3.csv` (slot 1) and
> `submission_blend_gpu_r3.csv` (slot 2); `_cal` and
> `submission_r9_logit_p3m.csv` are retired as ship candidates.

Full analysis and artifacts: `docs/CLOSED_LEADS.md` §11 and
`outputs/round8_sweep_r8_s42.json`.

Runbook:

```bash
# reproduce the corrected Round 8 paired sweep
.venv/bin/python code/round8_sweep.py --folds 5 --seed 42 --model cat \
    --top-k 40 --tag r8_s42

# contract test for fold-local interaction generation
.venv/bin/python code/test_round8_interactions.py
```

---

# GPU models on Google Colab — see `colab/README.md`

The dev box has 4 cores / 7 GB, so a tuned CatBoost 10-fold run takes three hours and XGBoost is 900 s per fold. The GPU models run on Colab:

| job | model | why |
|---|---|---|
| `cat_gpu` | CatBoost GPU, 3 seeds x 10-fold | best *ranking* model (AUC 0.91978), 3 h per 10-fold locally |
| `xgb_gpu` | XGBoost GPU, 10-fold | first genuinely decorrelated stack member |
| `mlp_gpu` | PyTorch MLP + embeddings, 3 seeds x 5-fold | squared-error loss; a round-4 member built for the (then believed) RMSE metric, not part of the current search |
| `tune_cat`, `tune_xgb` | Optuna on GPU, full data | both local searches used a 60% subsample and over-regularised |

**Your side: three clicks.** Set the runtime to GPU, press *Run all*, then
download `MyDrive/zindi-financial-stress/out/` into the repo as `outputs_gpu/`.

The repository is public, so the badge link below opens without a GitHub
account or token; alternatively upload `colab/run_colab.ipynb`
(**File → Open notebook → Upload**). A `GH_TOKEN` Colab secret is optional —
only for a private fork or to avoid anonymous clone rate limits. See
`colab/README.md` for the full runbook.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kish-00/Financial-Stress-Prediction/blob/v3/colab/run_colab.ipynb)

Every job checkpoints its own `.npz` to Drive, so a session death costs at most one job; the tuned parameters are copied to Drive too, so a search is not thrown away.

---

# Round 9 — external feature levers (closed)

Round 9 stopped adding model families and audited what the top solutions
actually *do* that we do not (`RESEARCH.md` has the sources and the audit).
The v3/1211 matrix was measured rather than assumed: it already contains all 182
raw columns, EMA recency (`fam_recency`), drawdowns (`fam_shock`) and native
categorical target encoding. It contains **zero** columns of three kinds —
peer-relative z-scores, direction-reversal flags, and adjacent-month
differences. Four families were built for those in `code/fev5.py`, each with its
own contract tests (`code/test_round9_features.py`) and a fold-local runner
(`code/round9_peer.py`) that fits the peer statistics on the fold's training
rows only.

| config | 1-RMSE | Δ1-RMSE | AUC | ΔAUC | CatBoost 1-RMSE | CatBoost ΔAUC | verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| v3 baseline | 0.73500 / 0.73621 | — | 0.91805 / 0.91916 | — | — | — | — |
| `peerz` (42 z-scores) | 0.73510 | +0.00010 | 0.91837 | +0.00032 | 0.73626 | +0.00020 | below bar |
| `reversal` (9 flags) | 0.73467 | −0.00033 | 0.91789 | −0.00016 | — | — | negative |
| `momdiff` (85 diffs) | 0.73477 | −0.00023 | 0.91803 | −0.00002 | — | — | negative |
| `shape` (32 entropy/Gini/accel) | 0.73470 | −0.00030 | 0.91791 | −0.00014 | — | — | negative |

LightGBM columns are 5-fold seed-42 runs from the fold-local runner; CatBoost
columns pair `peerz` against Round 8's CatBoost no-interaction control, both on
the incumbents' params. The registered advance rule was `ΔAUC ≥ +0.0008` and
`Δ1-RMSE ≥ +0.0005`; nothing reached it.

`peerz` is the only positive arm and it is the same sign in **both** model
families, so it is a real signal — but a negligible one: +0.0002 AUC converts to
≈ +0.00005 of 1-RMSE, which is 5% of the +0.001 all-seven-seed ship gate. A full
GPU retrain of the incumbent members therefore could not be expected to clear
it either, so Phase 3/4 are closed rather than merely skipped (`docs/
CLOSED_LEADS.md` §12). The competitor's other final lever, strong LightGBM
regularization (`lambda_l1=5`, `lambda_l2=30`, outside our searched
`reg_lambda` cap of 10), was also negative.

The reason the external gains do not transfer: their `+0.004 AUC` peer-relative
win came from a much weaker model (0.865 → 0.902 over their whole project). Our
1211 columns over 174 raw monthly values already express the same information,
which is also why their single biggest lever — exposing all six raw months —
was already covered.

# Private-slot decision

**Four files have been scored by the board. They are the only ground truth we
have, and the write path behind all four is verified exact**
(`code/board_behaviour.py` rebuilds each one from the recorded pipeline
outputs; max difference 4.4e-16).

| file | board score | mean pred | honest nested 1-RMSE¹ |
|---|---:|---:|---:|
| `submission_blend_gpu_r3_poly3.csv` | **0.737930402** | 0.1532 | **0.737207** |
| `submission_blend_gpu_r3.csv` (incumbent) | 0.737806961 | 0.1527 | 0.737190 |
| `submission_r9_logit_p3m.csv` | 0.737165114 | 0.1504 | 0.737215 |
| `submission_blend_gpu_r3_cal.csv` | 0.737074009 | 0.1503 | 0.737197 |

¹ nested with the calibration stage evaluated at the shift it really applies
at test time (`code/blend_rmse.py --eval-shift test`), not at the no-op shift
the legacy evaluation used. See §13 of `docs/CLOSED_LEADS.md`.

**Hold `submission_blend_gpu_r3_poly3.csv` in slot 1 and
`submission_blend_gpu_r3.csv` in slot 2.** Two independent lines of evidence
now agree on the ordering:

* The board put `_poly3` first, and it is the only one of the four that beat
  the incumbent.
* The honest nested evaluation puts `_poly3` first too — and, importantly,
  reproduces the board's ordering of the two recentered files as well
  (`_poly3` > `logit+recenter` > `_cal`), which the legacy evaluation did
  not.

Both recentered files are retired. Their nested numbers looked better
*because the evaluation never exercised the stage*: on the training rows the
recentering shift is **+0.000000** (a no-op), while on the test rows the same
code shifts by **−0.003334**. The board charged us for that.

`submission_r9_logit_p3m.csv` was the highest-*mean* candidate in the offline
protocol and it lost on the board by 0.00077 — the same lesson, same cause.

# Level-response probe — **result: the level lever is dead** (round 11)

This section is kept for the record. What it says was **wrong**.

The board's score across the four scored files is almost a linear function of
the submission's mean prediction:

```
score = 0.737021 + 0.28606 × (mean − 0.15)      R² = 0.995, max residual 3.8e-5
```

Every gap checks out: `_cal − _poly3` = 0.286 × (−0.00288) = −0.00083 (board
−0.00086); `logit − incumbent` = 0.286 × (−0.00235) = −0.00067 (board
−0.00064); `_poly3 − incumbent` = 0.286 × (+0.00047) = +0.00014 (board
+0.00012). The offline protocol predicts a slope of **≈ 0**, because the
out-of-fold model is calibrated — so this looked like a level response the CV
cannot see, and the only lever left with the right order of magnitude against
the **0.0067** we need to reach rank 1 (0.744622).

`code/make_level_probe.py` builds the probe: the best submission with every
probability shifted by a constant and re-clipped. The ranking is preserved, so
any score change is a pure level effect.

| file | delta | new mean | if the slope holds | if plain 1-RMSE at base 0.15 |
|---|---:|---:|---:|---:|
| `submission_probe_poly3_p005.csv` | +0.005 | 0.1581 | **+0.00143** | −0.00011 |
| `submission_probe_poly3_p015.csv` | +0.015 | 0.1680 | **+0.00429** | −0.00061 |
| `submission_probe_poly3_p030.csv` | +0.030 | 0.1827 | **+0.00858** | −0.00208 |

### What the board actually said

The three probes were submitted and scored:

| file | mean | board score | Δ vs poly3 |
|---|---:|---:|---:|
| `poly3` | 0.153199 | 0.737930402 | — |
| `p005` | 0.158133 | 0.737361044 | −0.000569 |
| `p015` | 0.167974 | 0.733649667 | −0.004281 |
| `p030` | 0.182687 | 0.726385180 | −0.011545 |

The response is **peaked, not monotone**: the maximum gain from any pure
level shift is about **+0.00005**, against the +0.0086 the level hypothesis
predicted. A shift that makes the submission *more* pessimistic loses, and a
shift that makes it less pessimistic also loses. The board is not reading the
submission's mean at all — it is reading its log loss (and its AUC), and the
shift's effect on log loss is itself peaked around the calibrated level.

This is also what exposed the metric error: under the literal 1-RMSE reading
the five board scores imply the impossible positive rates listed in
`docs/METRIC_AND_PANEL.md` §1, whereas the log-loss reading explains the whole
family (rms residual 0.000140) *and* the peak.

**Level lever: closed.** The probe files stay in the repo as evidence.

# Round 11 — the objective reversal

Round 11 reversed the optimisation objective from `1 - RMSE` to the real board
metric and re-measured everything that had been decided under the wrong one:

* `code/rescore_members.py` re-scores all 101 recorded members under the board
  metric (per-period breakdown included) → `outputs/member_scores_r11.json`.
  The shipped blend is the best artefact on the board metric; the best single
  member is `xgb_tuned_gpu_multi_s1337` (0.17096).
* The round-8 feature families were re-opened: `interact` (+0.0012) and
  `interact3` (+0.0007) are **positive** under the board metric, while every
  hand-designed liquidity family is negative. The shipped pipeline was
  carrying `interact` only.
* The feature-level curve (`code/feature_level_curve.py`) is the steepest
  curve in the project: v1 0.2162 → v2 0.1890 → v3 0.1767 → v3+interact
  0.1760 → v3+interact+interact3 **0.1752** (LightGBM proxy, board metric).
* The period structure is now explicit (`P.period_index`, `P.period_metrics`,
  `P.run_lopo_cv`): train is customer-major, the period is `row index mod 4`,
  every period holds exactly 10,000 rows and 1,500 positives, and the shipped
  pipeline's per-period spread (0.00705) is larger than the whole gap to
  rank 1.
* `code/fev5.py` + `code/v5_ablation.py` extend the *systematic per-series
  window* pattern that produced every real gain so far (months, window
  splits, month-over-month differences, dispersion) and ablate the parts
  against the v3 baseline under the board objective.

# Round 11 part 3 — the structural correction and the exact ship gate

Part 3 changed the *shape* of the model rather than the objective or the
blend.

## The structural prior

The September edition's second-place solution was re-derived from its public
description and re-implemented independently in `code/structural.py`: seven
capped liquidity ratios, weights `[5,3,3,2,4,2,1]/20`, z-scored inside each
snapshot period, combined through a probit `P0 = Phi(c + S/0.35)` whose
per-snapshot mean is 15%. It is **label-free**, so it can be computed for the
test rows without leakage.

`code/structural_lgb.py` then uses it as an *initial score* for the existing
LightGBM family:

```
P0 = calibrated probit(structural risk factors)
p  = sigmoid(logit(P0) + LightGBM residual)
```

This is a correction inside the existing GBDT family, not a new standalone
model family. The probit coefficients are fitted fold-locally; the outer
validation is leave-one-period-out.

| member | OOF comp (proxy) | logloss | AUC |
|---|---|---|---|
| structural prior alone | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (LOPO) | 0.166960 | 0.226745 | 0.922717 |

The pre-structural incumbent blend was comp ≈ 0.16965 / AUC 0.92058 on the
same proxy: the structural member alone beats the whole blend.

## The exact ship gate

`code/ship_gate.py` is the decision procedure, and it still evaluates every
denominator assumption rather than trusting one receipt:

* nested calibrated blend (`prob` + `poly3`) — weights, calibrator and
  calibration shift are all fitted out of fold;
* seven fixed seeds (13/21/101/202/303/404/505) plus 30 fresh seeds;
* **≥ +0.001 normalised board gain on every seed**, under **both** denominator
  assumptions (`0.5692600484645235` and `0.595`);
* positive simplex weight for the new member;
* no regression in either written component (Log Loss, ROC-AUC).

Result for the structural candidate:

| requirement | result |
|---|---|
| normalised gain on the 7 fixed seeds | min **+0.003792** |
| normalised gain on the 30 fresh seeds | min **+0.003826** |
| new-member weight | **0.823620** |
| Log Loss / ROC-AUC non-regression | pass |

Evidence: `outputs/ship_gate_r11_structural.json`,
`outputs/select_r11_structural_exact_gate.json`.

## The four board files

All four use the official October schema `ID,Target` — one probability column
(the sibling edition's `ID,TargetLogLoss,Target RAUC` form is rejected by this
board; see §7):

| file | content | board score |
|---|---|---|
| `submission_r11_format_control.csv` | the retained calibrated incumbent, unchanged (a reproducibility + format check against private slot 1) | **0.737930402** — read 27 Nov, exactly as expected |
| `submission_r11_structural_alone.csv` | the structural member on its own — **the primary candidate** | **0.744623096** — read 27 Nov, **rank 8**, promoted to private slot 1 |
| `submission_r11_structural_gated.csv` | the blend the exact gate cleared (structural + the three ML members, `prob` + `poly3`) | not read; expected 0.74238–0.74290 (below the member alone) |
| `submission_r11_structural_spare.csv` | halfway between the format control and the structural member | not read |

The expectations are not estimates: `code/board_score.py` calibrates the
OOF-to-public mapping on the five submissions already on record with a board
score (leave-one-out band **±0.00074**) and inverts the platform's rule.  The
two candidate files differ by only ~0.0002 in expectation, so the
out-of-fold evidence is what separates them — and there the structural member
**alone** is ahead on *both* written metrics (log loss 0.226639 vs 0.226764,
ROC-AUC 0.922776 vs 0.922680).

`code/stage_r11_submissions.py` rebuilds all four from the committed
artefacts, and `code/check_submission.py` validates every one of them before
a slot is spent. Staging also clips to `[0.0005, 0.9995]` — the bracket the
incumbent and the gated blend already live inside — which is insurance against
an unbounded log-loss tail, not a modelling change (`docs/CLOSED_LEADS.md`
§22).

## What the board should say, and how noisy that is

`code/paired_noise.py` turns the out-of-fold predictions into the quantity a
promotion decision actually needs: the **paired** standard error of the
log-loss difference on a split of *n* rows (the absolute sampling error of a
6,000-row split, ±0.005, badly overstates it — two submissions are scored on
the same rows).

| comparison | OOF log-loss gain | per-period gain | 6,000-row split | 30,000-row split |
|---|---:|---|---:|---:|
| structural alone vs poly3 | **+0.003190** | +0.0044 / +0.0031 / +0.0030 / +0.0022 | 2.7σ | 6.0σ |
| gated blend vs poly3 | +0.003065 | +0.0041 / +0.0031 / +0.0028 / +0.0022 | 3.0σ | 6.7σ |
| structural alone vs gated blend | +0.000125 | +0.0003 / +0.0000 / +0.0002 / −0.0000 | 0.6σ | 1.3σ |

Reading it out:

* against the incumbent the structural candidate is a **2.7σ** result on the
  public split and **6σ** on the private one, and it wins in *every* period;
* the two candidates are indistinguishable on the board (0.6σ), so the board
  cannot pick between them — the out-of-fold evidence does, and it prefers
  the structural member alone.

Expected board effect of the structural member, calibrated rather than
estimated (`code/board_score.py`): **+0.0046 ± 0.0007**, i.e. a public score
of **0.74254 ± 0.00074** against poly3's 0.737930402 — and, on the sibling
edition's measured public-to-private shift (−0.0052 ± 0.0018), a private score
of **≈ 0.7374 ± 0.0018**. The board read **0.744623096** on 27 Nov: +0.00669
over the incumbent, i.e. **+0.00208 above** that old calibration. The
expectation was right in sign and magnitude but the band did not cover a new
candidate family (see *The rule, executed* above).

## The platform's rule is now measured, not inferred

The metric's *names* were always published (Log Loss 60%, ROC-AUC 40%, "each
normalised by the platform") but not the constant, and our own edition's board
is not anonymously readable. Zindi's public API does expose the **scoring
rubric** of the closed sibling edition of this same challenge — each
submission's raw and normalised value per metric — and that is enough to solve
for the constant (`code/platform_metric_probe.py`):

    board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC          (AUC raw)

* on **50 ranked submissions** the recovered rule reproduces the published
  overall score to **8e-10**, on both splits;
* the constant is **D = 0.595061 on both public and private** (spread 2.7e-09,
  i.e. rounding noise in the API's nine-digit values) — one edition-level
  constant, not one per split;
* the September edition's published solution reported the same 0.595, and our
  own level probes implied 0.576–0.638 with a median of 0.5953, so three
  independent readings now agree;
* the ship gate brackets {0.569260, 0.595} and scores the **minimum** gain over
  that set, i.e. at D = 0.595 — the larger, therefore more conservative, of the
  two — so the gate is now conservative against a **measured** constant instead
  of a guess. (An earlier note that the sibling's public constant was "exactly
  0.595" was arithmetic on a single row; all 50 rows give 0.595061, and the 1e-5
  difference changes no decision.)

## Where we stand on the board (read 27 Nov 2026, after the external batch)

| | public |
|---|---|
| competition closes / private board reveals | **30 Nov 2026** |
| our best (`submission_external_O1.csv`, board `YVgAtjSJ`) | **0.744792747** |
| observed leaderboard position for that score | **rank 3 at the snapshot** |
| rank 1 (`clearout`) | **0.745028417** |
| rank 2 (`Ethan233`) | 0.744989859 |
| rank 3 before O1 (`AliHezaveh`) | 0.744731646 |
| the published September recipe's public score | 0.744624874 |

O1 is **0.000235670** behind rank 1 and **0.000061101** above the observed
rank-3 score.  The structural member remains the private slot-1 choice by the
user's pre-registered strategy, while O1 replaces the weak old incumbent in
private slot 2.  The public split is fixed, so these are exact measurements on
a noisy subset rather than estimates of the private score.

The following inversion is a **pre-external-batch snapshot**. At that point,
inverting the rule (`code/board_score.py` section 4) said exactly what a target
public score required at the structural member's predicted public AUC of
0.923447:

| target | public score | required public LL | required **OOF LL** |
|---|---:|---:|---:|
| poly3 incumbent (pre-external snapshot) | 0.737930402 | 0.229520 | 0.231212 |
| rank 15 | 0.743777708 | 0.223721 | 0.225413 |
| rank 12 | 0.744503098 | 0.223002 | 0.224694 |
| rank 1 | 0.745028417 | 0.222481 | **0.224173** |

So the structural member was worth **+0.0046** in expectation and delivered
**+0.00669** on the board, leaving a further **0.0025 of OOF log loss** between
it and rank 1. That residual was the honest target left at that stage, and it
is what the σ(x) experiment and the winner's-edge recon were for (§Round 12
below).  After the external batch, O1 scored 0.744792747 and reduced our best
public gap to rank 1 to **0.000235670**.

## The pre-registered promotion rule (written before any new score was read)

Decisions are made on the **public** score and take effect on the **private**
slots, because the public board is the only thing readable before 30 Nov. The
margin is 0.001 — larger than the ±0.00074 mapping band and larger than the
0.000525 spread of the entire top 12, so it is the smallest difference that
can be acted on.

| reading | action |
|---|---|
| `format_control` ≠ 0.737930402 | **stop** — a schema or write-path break; fix and re-submit, and read no model signal from the other three |
| `structural_alone` ≥ 0.738930402 (poly3 + 0.001) | promote it into **private slot 1**; slot 2 stays `submission_blend_gpu_r3.csv` |
| `structural_alone` within ±0.001 of poly3 | ambiguous; submit the gated blend too and decide on the pair plus the OOF ordering (the OOF prefers the member alone on both written metrics) |
| `structural_alone` ≤ poly3 − 0.001 | the prior did not transfer to this edition's hidden periods: keep poly3, log the failure, pivot to the σ(x) / recon threads |
| `structural_gated` ≥ `structural_alone` + 0.001 | promote the gated blend instead |
| all three structural files below `format_control` | keep both incumbents in the slots and treat the structural family as closed for this edition |

Slot 2 stays `submission_blend_gpu_r3.csv` unchanged in every branch (the
policy the user chose: one known-good file always remains in the slots), and
the private board of 30 Nov is the only verdict that decides the final ranking.

### The rule, executed (27 Nov 2026)

| reading | board ID | score | branch |
|---|---|---|---|
| `format_control` | `X1UvKSPq` | **0.737930402** | **exactly** the incumbent's score → the control passes: the contract, the write path and the board's determinism are confirmed, and the reading carries no model signal by construction |
| `structural_alone` | `KRXU3enZ` | **0.744623096** | ≥ 0.738930402 by **+0.00569** → **promote into private slot 1** |

Two measurements came out of the batch that were not predictions:

* **The member reproduces the published recipe on the *board*.** The September
  runner-up's public score was 0.744624874; we are 1.8e-6 away. The recon's
  "ceiling" claim was an OOF inference and is now a board fact.
* **The calibrated mapping missed it by +0.002082 — 2.81× its ±0.00074 band.**
  The mapping was fitted on three *old-family* readings (poly3, r3, v6blend);
  the structural member is a new family, so its offsets are different. Refit
  with the new point included (`code/board_readings.py`), the offsets move
  (`c_ll` −0.001692 → −0.002138, `c_auc` +0.000671 → +0.000848) and the
  leave-one-out band widens to the structural point's own 0.002082. **The old
  ±0.00074 band must not be quoted for the structural family**, and the
  private estimate moves from 0.737378 to **≈0.739460** if the family bias
  carries to the private split (the September analogue's own shift says
  ≈0.73575).

## State

The structural member remains the private slot-1 choice by the pre-registered
strategy: **private slot 1 = `submission_r11_structural_alone.csv`**
(`D8NBR4Zw`, 0.744623096; the original committed round-11 reading
`KRXU3enZ` records the same score).  The external batch then replaced the weak
old slot-2 incumbent:
**slot 2 = `submission_external_O1.csv`** (`YVgAtjSJ`, 0.744792747), selected
by `outputs/ship_gate_external_slot2.json` over the clean fallback `B`.
`structural_gated` and `structural_spare` remain retired; the gated blend's
expectation under either mapping (0.742377 old / 0.742897 with the structural
point) is below the member alone, and the out-of-fold evidence prefers the
member alone on both written metrics.

# Round 12 — the pre-external 0.0025 target

At the start of round 12 there were five days to the 30 Nov close, 0.007098
between the then-best incumbent and rank 1, and a measured claim that the
structural member was worth **+0.0046** of it.  `code/board_score.py` section
4 priced the remaining target as **0.0025 of OOF log loss**.  The GPU round
stayed closed: the gated blend was 0.6σ from the member alone, the OOF
preferred the member alone, and the prior was already at its Bayes ceiling for
the S→P map (§Round 11 part 5).  The later external batch superseded this
snapshot and selected O1 for slot 2.

## The σ(x) experiment ran first, and closed the last generator hypothesis

Round 11 part 5 proved that *conditional on the structural score S*, the label
map is exactly the probit — so the only degree of freedom a generator could
still hide is a **row-level noise scale**:

```
y = 1 { W + eps > Q },   eps ~ N(0, sigma_i),   sigma_i = sigma0 * exp(gamma * u_i)
```

which is a strict generalisation of the shipped prior (at `gamma = 0` it
reduces to it expression for expression, asserted in
`code/test_structural_sigma.py`). `code/structural_sigma.py` fits `gamma` per
fold on the training periods only, re-solves each period's threshold
label-free at the 15% base rate, and scores the held-out period:

| | |
|---|---|
| candidate scale covariates | inactivity, activity rate, ARPU, balance, volume, transaction count, counterparty breadth, balance volatility, balance trend |
| fold-fitted `gamma` range | **−0.016 to +0.023** |
| null sampling error of `gamma` at n = 40,000 | ±0.035 (measured by the positive control) |
| best out-of-fold gain vs the shipped prior | **−0.000004 comp** |
| best *in-sample* gain (labels in the fit and the score) | −0.000012 comp |
| response surface | a V with its minimum **exactly** at γ = 0; `\|gamma\| = 0.1` costs +0.0002, `\|gamma\| = 0.5` costs +0.0085 |
| fitter calibration | on a synthetic generator at γ = 0.3 / −0.3 / 0.6 it recovers 0.330 / −0.277 / 0.626 |

So: the generator's noise scale is **homoscedastic**. `gamma` is not merely
insignificant, it is below the sampling error of the estimator, and the surface
is flat around zero in both directions. Part 5's Bayes ceiling and this
experiment now pin the label generator down completely: **the labels are the top
15% of `W + N(0, 0.35)`**, and nothing inside the generator's own definition
has headroom left. Analysis: `docs/CLOSED_LEADS.md` §20.

That leaves exactly two honest possibilities for the remaining 0.0025: the
**generator reconstruction** (an ingredient the published recipe missed — the
winner's-edge recon), or the **residual model** (worth +0.000066 comp today,
which is 25× too small). Both are outside the space we closed, which is why
the recon is the remaining round-12 thread.

## The recon: our member *is* the best-published recipe, and rank 1 is +0.0004 above it

`RESEARCH.md` §2 records the round-12 external recon. The September edition's
runner-up published their full solution on 9 Nov, and it matches ours:

| model | their leave-one-month-out log loss / AUC | ours |
|---|---|---|
| structural probit alone | 0.226702 / 0.922704 | 0.226702 / 0.922704 |
| probit + LightGBM residual | 0.226641 / 0.922772 | 0.226639 / 0.922776 |

Their measured board performance is **public 0.744624874 / private
0.735747898** (September rank 2), and their own ablations independently confirm
every lever we closed (noise 0.33/0.37 worse, logistic worse, Student-t worse,
caps per snapshot worse, doubling the trees +0.000002). Their public-to-private
gap is **−0.008877**, against the AI4EAC sibling's −0.0052 ± 0.0018 — the split
shift is edition-specific, which is why the promotion rule selects on public and
treats the 30 Nov private board as the verdict.

No public artefact explains the remaining gap: the October leader (0.745028417)
is **+0.0004** above the strongest published recipe, and the only other October
repositories found run isotonic-calibrated LightGBM/XGBoost blends at CV log
loss 0.258 / AUC 0.897 — 2.5× our log loss. A local run at their exact
50-seed list (`struct_lgb_pub_s50`) is committed so the ceiling claim has an
artefact behind it.

**And the board has now confirmed it.** Our structural member scored
**0.744623096** on 27 Nov, **1.8e-6** from their published public score of
0.744624874. The recon's ceiling claim was an out-of-fold inference; it became
a board measurement.  At that stage the remaining gap to rank 1 was
**0.000405**; after the external batch it is **0.000235670** at O1's
0.744792747.

## The last calibration idea, measured and closed

One label-free way to lose board points without losing out-of-fold points is a
*distribution* shift between the training periods and the test periods: the
member is calibrated on the former, and a monotone (rank / quantile)
recalibration of its test predictions would repair any such shift.
`code/rank_calibration.py` prices it honestly — the mapping is applied to a
held-out period's predictions using only the other periods' predictions, and
the labels are used only to score:

| | |
|---|---|
| test-vs-OOF quantile alignment | max \|Δ\| **0.0028** (at q = 0.9); the two distributions already agree |
| leave-one-period-out log loss | 0.226639 → 0.226765 (**+0.000125**, worse) |
| per period | −0.00007 / +0.00033 / +0.00015 / +0.00010 |
| identity control (map the OOF onto itself) | −4.2e-07, i.e. the implementation is neutral |
| what the mapping does to the test rows | max move 0.0104, mean shift −0.000009 |

So the member's test predictions are already distribution-aligned and the
recalibration **loses** 0.000125 of log loss out of fold. Closed — and
consistent with the published recipe's own `mrank` variant landing 1.8e-6 from
ours on the board. Artefact: `outputs/rank_calibration.json`.

# Round 11 part 4 — the generator's definition space is closed too

The structural prior is not one more feature family: it is a reconstruction of
the label generator (latent = weighted sum of seven liquidity factors +
Gaussian noise, label = top 15% per snapshot month). If the reconstruction is
right it is Bayes-optimal, and the only remaining question is whether the
reconstruction itself can be improved.

`code/structural_search.py` searched exactly that space, leave-one-period-out
under the board metric, with the published (generator) weights:

| search dimension | outcome |
|---|---|
| alternative recent/older window splits | every one catastrophic (−0.074 to −0.334) — the split *is* the generator's definition |
| smoothing constant ε | 0.1 ties (±0.000002), 10 and 0 are worse |
| cap quantile | 99% is the optimum; 98%, 99.5% and no cap all lose |
| drop-factor clipping, volatility, inactivity sign | all worse when changed |
| robust (MAD) scaling | calibration no longer solvable |
| 12 candidate extra factors, greedy search | **nothing accepted** (best +0.000012) |
| freely fitted probit weights | worse (0.167075 vs 0.166939) |

So the seven published factors are the generator. What *was* still open inside
it was the residual correction: the gated member had been built with one
LightGBM configuration and one seed, while the published recipe averages five
configurations over fifty seeds.

| member | OOF comp (proxy) | logloss | AUC |
|---|---|---|---|
| structural prior alone (label-free) | 0.166939 | 0.226702 | 0.922704 |
| `struct_lgb_lopo_s42` (fitted prior, 1 config × 1 seed) | 0.166960 | 0.226745 | 0.922717 |
| **`struct_lgb_pub_s20`** (published prior, 5 configs × 20 seeds) | **0.166873** | **0.226639** | **0.922776** |

The last row reproduces the published September-edition numbers (0.226641 /
0.922772) to three decimals — independent confirmation from the other side.

The structural member **alone** also clears the exact gate
(`outputs/ship_gate_r11_struct_pub_only.json`: min normalised gain +0.003881
over the 7 fixed seeds and +0.003890 over the 30 fresh seeds; the blend with
the pre-structural members reaches +0.003884 / +0.003915, and the gain stays
above +0.0026 with the Log Loss normalisation denominator swept from 0.40 to
1.00). So the candidate is not dependent on the pre-structural ML members.

# Round 11 part 5 — the calibration is the Bayes ceiling

Part 4 closed the prior's *definition* (which factors, which weights). Part 5
closes the other half: the map from the structural score `S` to a probability.
`code/structural_calibration.py` asks whether any other map beats the published
probit, leave-one-period-out.

Under the generator `latent = S + N(0, σ²)`, `label = top 15% of latent`, the
Bayes-optimal probability is `Φ((S − Q)/σ)` — and the published "match the mean
to 15%" calibration is *not* an approximation of it: moment matching solves
`P(S + ε > Q′) = 0.15`, which is exactly the generator's own threshold. The
measurements confirm the theory from three directions:

| test | result | reading |
|---|---|---|
| σ sweep (shape lever, level re-matched) | minimum at the published **0.35** (0.166939); 0.30 → 0.168517, 0.40 → 0.167908 | the noise scale is exactly right |
| cubic-polynomial logistic on `S` | 0.167057 (**−0.000118**) | no better link |
| Platt (logistic on `S`) | 0.167359 (−0.000420) | no better link |
| isotonic regression (any monotone map) | 0.168288 (−0.001349) | no better link |
| threshold rule `Q = q85(S)` (rank by `S`, no noise) | 0.179152 (**−0.012213**) | the labels are the top 15% of `S + ε`, not of `S` |
| decile calibration curve | predicted vs observed agree to ≤ 0.003 in every decile | nothing left to correct |

The prevalence risk is also priced: the prior's 15% level is label-free, and a
±0.5 pp error in the hidden test prevalence would cost ≤ 0.0002 of log loss —
two orders of magnitude below the +0.0038 the candidate is gated on.

And the prior transfers: `code/structural_period_check.py` shows the score
distribution is identical in all seven periods (max test-vs-train shift:
0.000000 in the mean, 0.000478 in the standard deviation), and on the test
rows the structural score agrees with the retained incumbent at **Spearman
0.9894**. The candidate is a *sharpening* of the shipped model, not a
different model, and there is no distribution shift for it to be hurt by.

**So the structural prior is the Bayes-optimal predictor for this label
generator**, up to the residual LightGBM correction (+0.000066 comp). There is
no honest modelling headroom left inside it, and no board slot needs to be
spent probing its level.

## The GPU round

`colab/run_colab_r11.ipynb` (build 2026-11-23.1) runs the GPU half of round
11: it reads the committed v6 ablation and decides the validated window
features (`code/v6_decision.py`), re-tunes CatBoost and XGBoost on the **board
objective** over that feature set, trains the members and their seed averages,
re-runs the exact gate on the Colab runtime, and writes the final blend with
the same `prob` + `poly3` pipeline the gate judged. It now also gates the
structural member *alone* (`structural_alone`) and writes the same four board
files the local staging script writes.

## The v6 window expansion: closed

The ablation ran to completion (`outputs/v6_ablation.json`, LightGBM proxy,
3 folds, seeds 42/1337). Measured in the final feature context
(v3 + interact + interact3, reference comp 0.173588), **no part set clears the
every-seed rule**:

| variant | features | comp | paired Δ vs reference (seed 42, seed 1337) |
|---|---:|---:|---|
| `base+interact+interact3` | 1602 | 0.173588 | reference |
| `target+vol` | 1772 | 0.173604 | −0.000082 / **+0.000050** |
| `target+months` | 1772 | 0.173703 | −0.000203 / −0.000026 |
| `target+mom` | 1772 | 0.173923 | −0.000196 / −0.000473 |
| `target+splits` | 1806 | 0.174141 | −0.000839 / −0.000267 |
| `all+interact+interact3` | 2316 | 0.174271 | −0.000671 / −0.000694 |

The validated part list is **empty** and the union of all four parts is worse
on both seeds, so the final model keeps the v4 feature context (1602
features). The notebook asserts this decision from the same committed report,
so the GPU round cannot silently re-admit a part the ablation rejected.
Analysis: `docs/CLOSED_LEADS.md` §16, `RESEARCH.md` §8.

## Round 12 external batch: O1 promoted into private slot 2

The final external audit found a pinned October repository with an independently
reconstructed structural residual recipe, two published feature-drop variants,
and two blend candidates.  We did not accept its repository-reported scores.
`code/external_candidate_evidence.py` owns the pinned commit and the
source/report/staged/manifest/board/raw-archive hashes;
`code/stage_external_candidates.py` consumes those contracts, stages the raw
vectors through the October writer, and validates them on our own board.

| candidate | board ID | our public score | Δ vs structural slot 1 | result |
|---|---|---:|---:|---|
| `drop_m5_all` | `7m1qVWr9` | 0.744668836 | +0.000045740 | clears public baseline; local OOF slightly regressive |
| `B` | `TBtBEFBP` | 0.744692265 | +0.000069169 | qualified clean fallback |
| `O1` | `YVgAtjSJ` | **0.744792747** | **+0.000169651** | **promoted to slot 2** |

The table lists confirmed readings only.  These are manual operator
transcriptions because this edition's anonymous API returns 404; platform API
receipts are not committed, and the canonical artefact records that evidence
basis explicitly.  `drop_m5` was submitted and scored, but its exact board ID
and score transcription remains pending; the canonical board artifact records
three confirmed readings and four submitted candidates.  That omission cannot
change the O1/B result.

`O1` clears slot 1 on the board, which is the primary gate, and retains a
**0.000100482** board margin over `B`, above the registered **0.000050**
transfer-haircut threshold for its public-feedback-selected weight.  Its frozen
repeated-CV evidence over `B` is positive on proxy, Log Loss, AUC, and held-out
date 3.  That comparison is like-for-like within the external report and is
supporting evidence.  Normalized OOF deltas against slot 1 are diagnostics only:
the external repeated random-fold protocol is not comparable with slot 1's
leave-one-period-out protocol and is not an eligibility gate against slot 1.

The external `drop_m5` recipe was also reproduced locally.  The raw prediction
vector matches the pinned source within the strict `1e-12` vector tolerances
(Pearson 1.000000000, MAD `1.67e-16`, maximum absolute difference
`1.11e-15`), while OOF Log Loss differs by 3.3e-11 and AUC is identical.  This
reproduction is scoped to `drop_m5`; it does not reproduce O1's blend.  O1 is
supported by its hash-pinned source vector and report plus the confirmed board
reading.  No duplicate submission is needed.

The durable slot-2 decision policy is
`outputs/external_slot2_policy_a8c5a35.json` (SHA-256
`0a9b3745a0ef14fe78c63b9f9a10fa66bbdbc5a379afdf041735a25992e664b5`).  It binds
the candidate order, the board submission order, the selection order
(`O1, B, drop_m5, drop_m5_all`), the `0.000050` O1-over-B transfer cutoff, the
decision function, and the two fallback tiers.  It was finalized *after* the
board readings, so it discloses that no durable pre-reading receipt was
committed (`registration.pre_reading_durable_receipt_committed: false`) instead
of claiming advance registration.  Board readings, the reproduction report, and
the gate report are updated through two-phase workflows — generate a candidate,
inspect its payload digest, pin that digest, then regenerate the canonical
artefact — and a failed or noncanonical reproduction run is redirected to a
`.diagnostic` file rather than replacing committed evidence.

Final private slots:

1. `submission_r11_structural_alone.csv` (`D8NBR4Zw`, 0.744623096; the
   original committed reading is `KRXU3enZ` with the same score)
2. `submission_external_O1.csv` (`YVgAtjSJ`, 0.744792747)

Clean fallback: `submission_external_B.csv` (`TBtBEFBP`, 0.744692265).
Last-resort local fallback: `submission_blend_gpu_r3_poly3.csv`
(0.737930402), retained only if no registered external candidate clears slot 1.

The canonical external manifest is
`outputs/external_candidates_izzytech254_a8c5a35.json` (SHA-256
`90b2604f168940342ed4307bda4c41c296cf9a793a459007c6e90307502ff163`).
The canonical board artifact is `outputs/board_readings_external_a8c5a35.json`
(SHA-256
`2df4b232aa2c7c97b76d4e4149e01a964994635b4fee8556f8f323a127526676`) and
binds that manifest through `source_manifest` and `source_manifest_sha256`.
The gate rejects noncanonical or differently bound artifacts;
`outputs/ship_gate_external_slot2.json` records both canonical paths and
digests, the durable policy digest, the two fallback tiers, the
external-reported basis of the O1-versus-B evidence
(`selected_candidate_reproduced_locally: false`), and the `drop_m5`-only scope
of the local reproduction artifact.

The batch is closed; no further modelling or ordinary submissions are
justified.  Full record: `docs/EXTERNAL_BATCH_R12.md`,
`docs/CLOSED_LEADS.md` §24, `RESEARCH.md` §9.
