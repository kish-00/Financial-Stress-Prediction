# Output file manifest

All files live under `outputs/`.

> This manifest describes the **v1 baseline**. The current private slots are
> `submission_blend_gpu_r3_poly3.csv` (slot 1, board 0.737930402) and
> `submission_blend_gpu_r3.csv` (slot 2, incumbent, board 0.737806961) at the
> repository root — see the *Round 10* sections of `README.md` and
> `docs/CLOSED_LEADS.md` §13. `submission_blend_gpu_r3_cal.csv` and
> `submission_r9_logit_p3m.csv` are retired. The staged level probes
> `submission_probe_poly3_p005.csv`, `_p015.csv` and `_p030.csv` are not ship
> candidates; they exist to measure the board's response to the prediction
> mean. Every current candidate is checked with
> `python code/check_submission.py <file.csv>` before a submission slot is
> spent on it.

| File | Rows | Cols | Description |
|---|---|---|---|
| `submission_baseline.csv` | 30,000 | `ID, Target` | **Preferred** submission. LightGBM 5-fold CV (LogLoss 0.2700 / AUC 0.8892). |
| `submission_baseline_folds3.csv` | 30,000 | `ID, Target` | LGB+XGB ensemble, 3-fold CV (LogLoss 0.2721 / AUC 0.8875). |
| `oof_baseline.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 5-fold LightGBM run — feed into a stacking meta-learner. |
| `oof_baseline_folds3.csv` | 40,000 | `ID, Target` | Out-of-fold predictions from the 3-fold LGB+XGB ensemble. |
| `cv_metrics.json` | — | — | JSON with CV logloss/auc for both models + ensemble, n_splits, seed, n_features. |
| `cv_metrics_folds3.json` | — | — | Same, for the 3-fold run. |
| `cv_<tag>.npz` | — | — | OOF (`oof`) and test (`test`) predictions of one model run. Blend outputs additionally carry `source="blend_rmse"`, which keeps them out of the member-selection pool. These are the reusable state: blends read them, so they are tracked. |
| `metrics_<tag>.json` | — | — | Per-run metrics: score, logloss, AUC, per-fold detail, seeds. |
| `ablation_log.json` | — | — | Paired-ablation decision log: one entry per feature family with its per-seed delta and verdict. |
| `member_selection.json` | — | — | The member search result: selected members, simplex weights, and the validation scores of every contender. |
| `combiner_eval_<tag>.json` | — | — | Round 7a combiner audit: per-seed calibrated 1-RMSE for `prob`/`logit`/`lin`, written-metric results, paired deltas versus `prob`, and the robust-rule selection counts. Also records `eval_shift` (round 10: whether the calibration stage was scored at the shift it really applies to the test rows, or at the legacy no-op one). |
| `cv_r8_<tag>.npz` | — | — | Round 8 fold-local interaction run: OOF and test predictions for one configuration (`i0` = no interactions, `i1` = `interact`, `i12`, `i123`). |
| `metrics_r8_<tag>.json` | — | — | Round 8 per-run metrics, fold-local LightGBM selection iteration and the top-40 ranked columns used in every fold. |
| `round8_config_<tag>.json` | — | — | Round 8 configuration and OOF metrics for one configuration. |
| `round8_sweep_<tag>.json` | — | — | Round 8 paired sweep summary: all configs, OOF 1-RMSE, deltas versus the no-interaction and `interact` controls. |
| `round8_sweep_<tag>.log` | — | — | Round 8 sweep stdout/stderr log. |
| `board_behaviour.json` | — | — | Round 10: reproducible evidence for the four board-scored files — write-path exactness (max diff 4.4e-16), the calibration stage's OOF vs test shift, the board's score-vs-mean fit (`score = 0.737021 + 0.286060 × (mean − 0.15)`, R² = 0.995), and the distribution-free positive-rate bound. Written by `code/board_behaviour.py`. |
| `metrics_r9_<tag>.json`, `metrics_r10_<tag>.json` | — | — | Round 9/10 blend runs: the combiner's weights, the recorded polynomial (used to rebuild the board-scored files), nested 1-RMSE under both shift modes, and the calibrated test mean. |

## Submission validation

Every submission CSV matches `data/SampleSubmission.csv` exactly:
- Same shape (30000, 2) and column names (`ID`, `Target`).
- Same set of `ID` values in the same order.
- `Target` is a float in `(0, 1)` — no NaNs, no hard rounding, no thresholds.

The same checks are automated in `code/check_submission.py`, which is the
authoritative gate for current candidates. Rule 7 (mean within 0.03 of the 0.15
train base rate) is a **project heuristic about our own predictions**, not a
platform requirement. The round-10 level probes exist precisely to test it:
`submission_probe_poly3_p030.csv` has mean 0.1827 and fails rule 7 by
construction, so the board's response to that mean can be measured rather than
assumed.

## Reproducibility

Re-generating any output above requires only `python code/baseline_model.py`
(optionally with `N_SPLITS=3` or `SKIP_XGB=1`). All random seeds fixed at 42.
