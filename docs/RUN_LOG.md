# Cross-validation run log

This file captures the exact stdout/stderr of the two pipeline runs whose
outputs ship in `outputs/`. Re-running `baseline_model.py` with the same seeds
should reproduce these numbers.

---

## Run 1 — LightGBM, 5-fold (preferred)

Command: `SKIP_XGB=1 python code/baseline_model.py`

```
[1] Loading data ...
   train shape: (40000, 184)  test shape: (30000, 183)  sub shape: (30000, 2)
   target rate (train): 0.1500

[2] Feature engineering ...
   engineering train features ...
   engineering test features ...
   feature columns: 713

[3] Preparing feature matrix ...
   total feature count: 707

[4] Training models with stratified 5-fold CV ...
   [SKIP_XGB=1] XGBoost will be skipped; LightGBM-only baseline.

   --- Fold 1/5 ---
   LGB fold:  logloss=0.2647  auc=0.8928  (best_iter=429)

   --- Fold 2/5 ---
   LGB fold:  logloss=0.2692  auc=0.8917  (best_iter=352)

   --- Fold 3/5 ---
   LGB fold:  logloss=0.2724  auc=0.8888  (best_iter=305)

   --- Fold 4/5 ---
   LGB fold:  logloss=0.2690  auc=0.8905  (best_iter=356)

   --- Fold 5/5 ---
   LGB fold:  logloss=0.2746  auc=0.8823  (best_iter=345)

[5] CV performance summary
   LightGBM OOF              logloss=0.2700   auc=0.8892
   XGBoost  OOF              logloss=0.2700   auc=0.8892
   Ensemble 50/50 OOF        logloss=0.2700   auc=0.8892
   best ensemble weight (lgb) = 0.50  ->  logloss=0.2700
   Ensemble (best-w) OOF     logloss=0.2700   auc=0.8892

[6] Writing submission file ...
   -> outputs/submission_baseline.csv  (30000 rows)
   -> outputs/oof_baseline.csv
   -> outputs/cv_metrics.json

[Done] baseline complete.
```

---

## Run 2 — LGB + XGB ensemble, 3-fold

Command: `N_SPLITS=3 python code/baseline_model.py`

```
[1] Loading data ...
   train shape: (40000, 184)  test shape: (30000, 183)  sub shape: (30000, 2)
   target rate (train): 0.1500

[2] Feature engineering ...
   feature columns: 713

[3] Preparing feature matrix ...
   total feature count: 707

[4] Training models with stratified 5-fold CV ...

   --- Fold 1/3 ---
   LGB fold:  logloss=0.2701  auc=0.8900  (best_iter=465)
   XGB fold:  logloss=0.2749  auc=0.8845  (best_iter=372)

   --- Fold 2/3 ---
   LGB fold:  logloss=0.2752  auc=0.8840  (best_iter=268)
   XGB fold:  logloss=0.2784  auc=0.8820  (best_iter=350)

   --- Fold 3/3 ---
   LGB fold:  logloss=0.2736  auc=0.8849  (best_iter=405)
   XGB fold:  logloss=0.2779  auc=0.8808  (best_iter=421)

[5] CV performance summary
   LightGBM OOF              logloss=0.2730   auc=0.8861
   XGBoost  OOF              logloss=0.2771   auc=0.8823
   Ensemble 50/50 OOF        logloss=0.2725   auc=0.8872
   best ensemble weight (lgb) = 0.70  ->  logloss=0.2721
   Ensemble (best-w) OOF     logloss=0.2721   auc=0.8875

[6] Writing submission file ...
   -> outputs/submission_baseline_folds3.csv  (30000 rows)
   -> outputs/oof_baseline_folds3.csv
   -> outputs/cv_metrics_folds3.json

[Done] baseline complete.
```

---

## Run 3 — final board readings, 20 Dec 2026

Command: `python code/final_board_readings.py && python code/final_board_readings.py --check`

```
{
  "artefact": "outputs/final_board_readings_2026-12-20.json",
  "private_rank": 12,
  "certificate_available": true,
  "public_rank": 3,
  "top_12_public_private_spearman": -0.1888111888111888,
  "sha256": "fdbf8122604236c9a971062dae61708e643a3b34543ca10b0224a06f66f4c735"
}
final board artefact verified: outputs/final_board_readings_2026-12-20.json
```

The public certificate copy is `outputs/final_certificate_kish-00_redacted.png`
(SHA-256 `80c510a950908871148c75ea39749c0c2b6f43eadd41bc7a5e86cf49ba42ca0e`):
the avatar and QR code are solid-filled, a verification watermark is added and
metadata is stripped; the raw image (SHA-256
`5b25abbd177f00e48f1a81b8aa62b7a845b85dc3978991e6b25a9b04dd1e1c91`) stays local.
It prints 12/204, "Ranked top 10%", 29 November 2026.  Contract tests:
`python -m pytest code/test_*.py -q` → `72 passed`.

---

## Environment

```
Python      : 3.x
lightgbm    : 4.5.0
xgboost     : 2.1.3
scikit-learn: 1.5.2
pandas      : 2.x
numpy       : 1.x / 2.x
SEED        : 42
OS          : Linux
```
