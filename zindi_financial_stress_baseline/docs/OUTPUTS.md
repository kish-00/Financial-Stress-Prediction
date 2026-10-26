# Output file manifest

All files live under `outputs/`.

| File | Rows | Cols | Description |
|---|---|---|---|
| `submission_baseline.csv` | 30,000 | `ID, Target` | **Preferred** submission. LightGBM 5-fold CV (LogLoss 0.2700 / AUC 0.8892). |
| `submission_baseline_folds3.csv` | 30,000 | `ID, Target` | LGB+XGB ensemble, 3-fold CV (LogLoss 0.2721 / AUC 0.8875). |
| `oof_baseline.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 5-fold LightGBM run — feed into a stacking meta-learner. |
| `oof_baseline_folds3.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 3-fold LGB+XGB ensemble. |
| `cv_metrics.json` | — | — | JSON with CV logloss/auc for both models + ensemble, n_splits, seed, n_features. |
| `cv_metrics_folds3.json` | — | — | Same, for the 3-fold run. |

## Submission validation

Both submission CSVs match `data/SampleSubmission.csv` exactly:
- Same shape (30000, 2) and column names (`ID`, `Target`).
- Same set of `ID` values in the same order.
- `Target` is a float in `[1e-6, 1-1e-6]` — no NaNs, no hard rounding, no thresholds.

## Reproducibility

Re-generating any output above requires only `python code/baseline_model.py`
(optionally with `N_SPLITS=3` or `SKIP_XGB=1`). All random seeds fixed at 42.
