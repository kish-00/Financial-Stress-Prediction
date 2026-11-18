# Output file manifest

All files live under `outputs/`.

> This manifest describes the **v1 baseline**. The current private-slot
> candidates are `submission_blend_gpu_r3_cal.csv` and
> `submission_blend_gpu_r3_poly3.csv` at the repository root — see the
> *Round 6* sections of `README.md` and `docs/TFM_MEMBERS.md`. Every current
> candidate is checked with `python code/check_submission.py <file.csv>`
> before a submission slot is spent on it.

| File | Rows | Cols | Description |
|---|---|---|---|
| `submission_baseline.csv` | 30,000 | `ID, Target` | **Preferred** submission. LightGBM 5-fold CV (LogLoss 0.2700 / AUC 0.8892). |
| `submission_baseline_folds3.csv` | 30,000 | `ID, Target` | LGB+XGB ensemble, 3-fold CV (LogLoss 0.2721 / AUC 0.8875). |
| `oof_baseline.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 5-fold LightGBM run — feed into a stacking meta-learner. |
| `oof_baseline_folds3.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 3-fold LGB+XGB ensemble. |
| `cv_metrics.json` | — | — | JSON with CV logloss/auc for both models + ensemble, n_splits, seed, n_features. |
| `cv_metrics_folds3.json` | — | — | Same, for the 3-fold run. |
| `cv_<tag>.npz` | — | — | OOF (`oof`) and test (`test`) predictions of one model run. These are the reusable state: blends read them, so they are tracked. |
| `metrics_<tag>.json` | — | — | Per-run metrics: score, logloss, AUC, per-fold detail, seeds. |
| `ablation_log.json` | — | — | Paired-ablation decision log: one entry per feature family with its per-seed delta and verdict. |
| `member_selection.json` | — | — | The member search result: selected members, simplex weights, and the validation scores of every contender. |
| `combiner_eval_<tag>.json` | — | — | Round 7a combiner audit: per-seed calibrated 1-RMSE for `prob`/`logit`/`lin`, written-metric results, paired deltas versus `prob`, and the robust-rule selection counts. |

## Submission validation

Both submission CSVs match `data/SampleSubmission.csv` exactly:
- Same shape (30000, 2) and column names (`ID`, `Target`).
- Same set of `ID` values in the same order.
- `Target` is a float in `[1e-6, 1-1e-6]` — no NaNs, no hard rounding, no thresholds.

The same checks are automated in `code/check_submission.py`, which is the
authoritative gate for current candidates.

## Reproducibility

Re-generating any output above requires only `python code/baseline_model.py`
(optionally with `N_SPLITS=3` or `SKIP_XGB=1`). All random seeds fixed at 42.
