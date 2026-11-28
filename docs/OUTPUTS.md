# Output file manifest

All files live under `outputs/`.

> This manifest inventories the **v1 baseline and later committed evidence
> artifacts**. The current private slots are
> `submission_r11_structural_alone.csv` (slot 1, board `D8NBR4Zw`,
> `0.744623096`; original committed reading `KRXU3enZ`, same score) and
> `submission_external_O1.csv` (slot 2, board `YVgAtjSJ`, `0.744792747`) at the
> repository root — see the *Round 12 external batch* section of `README.md`,
> `docs/EXTERNAL_BATCH_R12.md`, and `docs/CLOSED_LEADS.md` §24. The older
> `submission_blend_gpu_r3.csv`, `submission_blend_gpu_r3_cal.csv`, and
> `submission_r9_logit_p3m.csv` are retired. The staged level probes
> `submission_probe_poly3_p005.csv`, `_p015.csv`, and `_p030.csv` are not ship
> candidates; they exist to measure the board's response to the prediction
> mean. Every current candidate is checked with
> `python code/check_submission.py <file.csv>` before a submission slot is
> spent on it.

| File | Rows | Cols | Description |
|---|---|---|---|
| `submission_baseline.csv` | 30,000 | `ID, Target` | v1 baseline. LightGBM 5-fold CV (LogLoss 0.2700 / AUC 0.8892). Legacy two-column schema — regenerate with `code/pipeline.py`'s `write_submission` before uploading. |
| `submission_baseline_folds3.csv` | 30,000 | `ID, Target` | v1 baseline, LGB+XGB ensemble, 3-fold CV (LogLoss 0.2721 / AUC 0.8875). Legacy two-column schema. |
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
| `board_behaviour.json` | — | — | Round 11: reproducible evidence for the seven board-scored files — write-path exactness (max diff < 4e-13), the calibration stage's OOF vs test shift, the board's response to a level shift (the log-loss response, with the **implied Log Loss normalisation denominator 0.576–0.638, median 0.5953**), the distribution-free positive-rate bound, and the normalised score under both denominator hints. Written by `code/board_behaviour.py`. |
| `metrics_r9_<tag>.json`, `metrics_r10_<tag>.json` | — | — | Round 9/10 blend runs: the combiner's weights, the recorded polynomial (used to rebuild the board-scored files), nested 1-RMSE under both shift modes, and the calibrated test mean. |
| `v6_ablation.json`, `v6_ablation.log` | — | — | Round 11 part 3: the v6 window-expansion ablation — one record per variant (`base`, `base+interact+interact3`, `target+<part>`, `all+interact+interact3`) with its per-seed comp/logloss/AUC in the **final feature context**. Written incrementally by `code/v6_ablation.py`; the admission decision is derived from it by `code/v6_decision.py` (single source of truth). Result: **no part set clears the every-seed rule**, so the validated part list is empty. |
| `cv_struct_lgb_lopo_s42.npz`, `metrics_struct_lgb_lopo_s42.json` | — | — | Round 11 part 3: the structural prior + LightGBM residual correction, leave-one-period-out. OOF comp 0.166960 / logloss 0.226745 / AUC 0.922717. Written by `code/structural_lgb.py`. |
| `ship_gate_r11_structural.json` | — | — | The exact ship gate: nested calibrated blend, 7 fixed + 30 fresh seeds, normalised score under both denominator assumptions. The structural candidate gains ≥ +0.0038 on every seed (required: +0.001) with no written-metric regression. |
| `select_r11_structural.json`, `select_r11_structural_exact_gate.json` | — | — | The member selection that produced the gated structural blend: simplex weights, per-seed scores, and the exact-gate verdict. |
| `cv_r11_structural_gated.npz`, `metrics_r11_structural_gated.json` | — | — | The gated blend's OOF/test predictions and metrics (the candidate written to `submission_r11_structural_gated.csv`). |
| `structural_search.json` | — | — | Round 11 part 4: the generator's definition-space search (`code/structural_search.py`) — alternative window splits, smoothing constants, cap quantiles, clipping, volatility/inactivity definitions, robust scaling, and a greedy search over twelve candidate extra factors, each scored leave-one-period-out under the board metric. Result: **nothing beats the published seven factors**, and no extra factor is admitted. |
| `structural_calibration.json` | — | — | Round 11 part 5: the prior's calibration probe (`code/structural_calibration.py`) — σ sweep, three alternative link functions (Platt, cubic logistic, isotonic) under leave-one-period-out, the noise-free threshold rule, the decile calibration curve and the prevalence price curve. Result: **σ = 0.35 is the exact optimum and the probit beats every alternative link** — the prior is the Bayes ceiling. |
| `structural_period_check.json` | — | — | Round 11 part 5: the transfer check (`code/structural_period_check.py`) — the structural score's distribution in each of the seven periods and the rank agreement with the retained incumbent on the test rows. Result: **no distribution shift** (max test-vs-train score-mean shift 0.000000) and Spearman 0.9894 against the incumbent. |
| `paired_noise.json` | — | — | Round 11 part 5: how noisy the board's verdict is (`code/paired_noise.py`) — the paired per-row log-loss difference between candidate and incumbent, its standard error on a 6,000 / 10,000 / 30,000-row split, and the per-period gains. Result: the structural member beats poly3 by **2.7σ** on the public split and **6.0σ** on the private one, and wins in every period. |
| `cv_struct_lgb_pub_s20.npz`, `metrics_struct_lgb_pub_s20.json` | — | — | Round 11 part 4: the structural member rebuilt faithfully — label-free prior (the generator's published weights), five LightGBM configurations averaged over twenty seeds, leave-one-period-out. OOF comp **0.166873** / logloss 0.226639 / AUC 0.922776 (the published September numbers are 0.226641 / 0.922772). |
| `ship_gate_r11_struct_pub_only.json`, `ship_gate_r11_struct_pub_blend.json`, `ship_gate_r11_struct_pub_both.json`, `ship_gate_r11_struct_pub_blend_denoms.json` | — | — | The exact ship gate for the rebuilt structural member: alone, in the blend, with both structural members, and with the Log Loss normalisation denominator swept from 0.40 to 1.00. All PASS; the minimum normalised gain is +0.00266 over the whole denominator range (required: +0.001). |
| `platform_metric_sibling_edition.json` | — | — | Round 12: the platform's scoring rule, measured on the 50 ranked submissions of the closed AI4EAC sibling: `board = 0.6*(1 − LL/D) + 0.4*AUC` with **D = 0.595061 on both splits** (spread 2.7e-09, formula reproduced to 8e-10), plus the public-to-private shift (−0.005163 ± 0.001807 over the 50). Written by `code/platform_metric_probe.py`. The constant belongs to the *sibling's* multi-target rubric; October's own denominator stays unpublished. |
| `board_score_predictions.json` | — | — | Round 12: the invertible board model (`code/board_score.py`) — the OOF-to-public mapping fitted on the three non-recenter-stage readings (leave-one-out band ±0.000741), the inverse solver (what OOF log loss a target public score needs), and the predicted public/private score of every candidate. |
| `board_readings_r11.json` | — | — | Round 12, 27 Nov: the two board readings and everything derived from them (`code/board_readings.py`) — the format control's **exact** 0.737930402, the structural member's **0.744623096** (rank 8), the deltas, the +0.002082 mapping residual, and the mapping refitted with the structural point included (the offsets are candidate-family dependent: `c_ll` −0.001692 → −0.002138, `c_auc` +0.000671 → +0.000848, band widening to 0.002082). |
| `rank_calibration.json` | — | — | Round 12, 27 Nov: the last label-free calibration idea, priced leave-one-period-out (`code/rank_calibration.py`) — the test-vs-OOF quantile alignment (max \|Δ\| 0.0028) and the held-out log loss under a rank/quantile mapping (0.226639 → 0.226765, **+0.000125**, worse), with an identity control at −4.2e-07. Result: **closed** — the member's test predictions are already distribution-aligned. |
| `structural_sigma.json`, `structural_sigma_grid.json` | — | — | Round 12: the row-level noise hypothesis (`code/structural_sigma.py`) — `sigma_i = sigma0 * exp(gamma * u_i)` fitted per fold over nine scale covariates. Fold-fitted `gamma` ∈ [−0.016, +0.023], below the measured null sampling error (±0.035); best out-of-fold gain **−0.000004 comp**, best in-sample gain −0.000012, response surface a V with its minimum at `gamma = 0`. Result: **the generator's noise scale is homoscedastic**. |
| `cv_struct_lgb_pub_s50.npz`, `metrics_struct_lgb_pub_s50.json` | — | — | Round 12: the structural member at the published September recipe's exact 50-seed list — comp 0.166875 / logloss 0.226641 / AUC 0.922775, i.e. **+0.000002** from the 20-seed member (comp 0.166873): seed count buys nothing, so the staged 20-seed file is already at the recipe ceiling. |
| `external_candidates_izzytech254_a8c5a35.json` | — | — | Round 12: **canonical** provenance manifest for the four externally sourced candidates (SHA-256 `90b2604f168940342ed4307bda4c41c296cf9a793a459007c6e90307502ff163`). It pins the repository commit, four source-vector hashes, four evidence-report hashes, the competition-data hashes, staged-file hashes, raw/staged statistics, clip counts, recomputed OOF deltas, and the durable slot-2 policy binding. Similarity Pearson diagnostics are rounded to 12 decimals so the manifest bytes are reproducible across Python/BLAS environments. |
| `external_slot2_policy_a8c5a35.json` | — | — | Round 12: the **durable, hash-pinned slot-2 decision policy** (SHA-256 `0a9b3745a0ef14fe78c63b9f9a10fa66bbdbc5a379afdf041735a25992e664b5`). Generated by `code/ship_gate.py --external-policy-out`, pinned independently in `code/external_candidate_evidence.py`. It binds the candidate order, the board submission order, the selection order (`O1, B, drop_m5, drop_m5_all`), the `0.000050` O1-over-B transfer cutoff, the decision function, and the clean-external / last-resort-local fallback tiers. It was finalized **after** the board readings and discloses that limitation: `registration.pre_reading_durable_receipt_committed` is `false`. |
| `external_izzytech254_a8c5a35_raw.npz` | — | — | Round 12: hash-pinned raw archive of the four pre-staging-clip prediction vectors from the pinned source commit (archive SHA-256 `1325076bda1fd5403ea18fa6663c38a7b03e9fdd229e6712de1b7948460135d2`). The reproduction gate also matches it exactly to the pinned source CSV. |
| `external_raw/izzytech254_a8c5a35/` | — | — | Cached, hash-verified source vectors, README, and decision-relevant evidence reports from `Izzytech254/Financial-Stress-Prediction@a8c5a355c947aab777a029be303b7192a44541f3`. |
| `board_readings_external_a8c5a35.json` | — | — | Round 12: **canonical** external board artefact (SHA-256 `2df4b232aa2c7c97b76d4e4149e01a964994635b4fee8556f8f323a127526676`). It binds the canonical manifest through `source_manifest` and `source_manifest_sha256`, the round-11 slot-1 evidence through `baseline_evidence`, and the durable policy through `decision_policy`; each confirmed reading is bound to its staged filename, SHA-256, and unique board ID. Submitted/confirmed counts and the pending transcription list are derived from the registered candidate set, not hard-coded. Values are manual operator transcriptions, not platform API receipts, and the artefact records that evidence basis explicitly. The gate rejects noncanonical or differently bound artefacts, and `code/board_readings_external.py` regenerates it only when its payload digest matches the independently pinned value. |
| `ship_gate_external_slot2.json` | — | — | Round 12: the exact private-slot-2 decision. It selects O1, records the 0.000100482 B margin and 0.000050 transfer-haircut threshold, labels normalized OOF gains versus slot 1 as diagnostics only, records the canonical manifest and board paths/digests, binds the `drop_m5`-only local reproduction artifact together with its pinned NPZ and metrics inputs, loads and verifies the durable policy artefact (digest `0a9b3745…`) rather than quoting only the code constant, exposes the clean-external (`B`) and last-resort-local fallback tiers, states that the O1-versus-B evidence is external-reported rather than locally reproduced, and always reports whether the last-resort fallback was selected (`selected_candidate_reproduced_locally: false`). The freshly evaluated report must equal the complete committed report before it may be replaced. |
| `cv_struct_lgb_external_dropm5_s50.npz`, `metrics_struct_lgb_external_dropm5_s50.json` | — | — | Round 12: local reproduction of the pinned external `drop_m5` recipe (50 published seeds, exact four-column removal, external seed semantics, early stopping). Their SHA-256 values (`02e0c06b…48e76`, `d6606cf6…cde5`) are pinned in `code/external_candidate_evidence.py` and re-verified on every gate run. |
| `reproduction_struct_lgb_external_dropm5_s50.json` | — | — | Round 12: strict **`drop_m5`-only** reproduction evidence (SHA-256 `57a10be3bc52801ed3cab77c7adc848ad7ba2e44d1e97a6f4edb76710fd2d953`). The raw archive is matched against the pinned source CSV; the canonical manifest is verified against its pinned digest; OOF Log Loss/AUC are recomputed from the local NPZ; the test vector must pass MAD and maximum-absolute-difference tolerances of `1e-12`; and the report authenticates its own local NPZ and metrics inputs. It does not reproduce O1's blend construction. A failed or noncanonical default-path run is written to a sibling `.diagnostic` file instead of replacing this artefact, and a mistyped `--out` aimed at another pinned artefact is rejected. |

## Submission validation

Every submission CSV matches `data/SampleSubmission.csv` exactly:
- The current competition schema is **`ID, Target`** — one probability column.
  The bundled `Data/SampleSubmission.csv` *is* that template and is the source
  of the canonical ID order. Never write `ID,TargetLogLoss,Target RAUC`: that is
  the sibling edition's multi-target rubric and this board rejects it
  ("Submission is missing the following columns: Target").
- Same set of `ID` values in the same order.
- The target values are floats in `(0, 1)` — no NaNs, no hard rounding, no
  thresholds.

The same checks are automated in `code/check_submission.py`, which is the
authoritative gate for current candidates. Rule 7 (mean within 0.03 of the 0.15
train base rate) is a **project heuristic about our own predictions**, not a
platform requirement. The round-10 level probes exist precisely to test it:
`submission_probe_poly3_p030.csv` has mean 0.1827 and fails rule 7 by
construction, so the board's response to that mean can be measured rather than
assumed.

## Reproducibility

The v1 baseline files are regenerated by `python code/baseline_model.py`
(optionally with `N_SPLITS=3` or `SKIP_XGB=1`).  Later artifacts require the
scripts named in their table rows.  The external chain is
`ship_gate.py --external-policy-out` → `stage_external_candidates.py` →
`board_readings_external.py` → `ship_gate.py`; the reproduction chain is
`structural_lgb.py` → `check_external_reproduction.py`.  All random seeds are
fixed in their runner's pinned recipe.  Every canonical artefact in the chain
carries an independently pinned SHA-256 in `code/external_candidate_evidence.py`
and is only replaced by a payload that reproduces that pin.
