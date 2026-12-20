# Worklog

---
Task ID: 1
Agent: main
Task: Zindi Financial Stress Prediction — explore data + build baseline

Work Log:
- Explored /home/z/my-project/upload: Train.csv (40000x184, target=liquidity_stress_next_30d, 15% positive), Test.csv (30000x183), no nulls, no ID overlap, no timestamps (M1=recent..M6=oldest monthly aggregates).
- Built scripts/baseline_model.py: FE (707 features) + StratifiedKFold CV + LGB/XGB ensemble.
- Ran LightGBM 5-fold baseline: CV LogLoss 0.2700, AUC 0.8892.
- Ran LGB+XGB 3-fold ensemble: LogLoss 0.2721, AUC 0.8875.
- Packaged deliverables into download/zindi_financial_stress_baseline.tar.gz.

Stage Summary:
- Deliverables: download/submission_baseline.csv (preferred), submission_baseline_folds3.csv, oof_*.csv, cv_metrics*.json.
- Key decision: no scale_pos_weight (logloss calibration-sensitive); stratified K-fold since no per-row time column.

---
Task ID: 2
Agent: main
Task: Score improvement iteration (adversarial validation, tuning, ensemble v2)

Work Log:
- Installed optuna 5.0.0 into active venv.
- scripts/fe.py: extracted shared feature engineering (707 features) as importable module.
- scripts/adv_validation.py: adversarial AUC = 0.5057 (train/test aligned, CV trustworthy). Feature audit: 32 zero-gain, 161 tiny-gain (<0.01%) features; top signal = balance/net-flow block (bal_recent_minus_old_pct, m2-m5 daily_avg_bal, inflow/net flow values).
- scripts/tune_lgb.py: optuna 3-fold on 70% subsample, 9 trials in 500s budget. Best completed: lr=0.0488, leaves=25, min_data=138, ff=0.69, bf=0.88, l1=0.057, l2=0.039, mgs=0.055.
- scripts/cv_model.py: generic CV runner (lgb/xgb/cat), saves per-model OOF+test preds npz.
  - lgb_tuned 5-fold: OOF 0.2686 / AUC 0.8905 (vs 0.2700 baseline)
  - cat_f3 3-fold:    OOF 0.2723 / AUC 0.8867 (lr=0.07, rsm=0.5, 1100 iters)
  - xgb_f3 3-fold:    OOF 0.2771 / AUC 0.8823
  - lgb_base 5-fold:  OOF 0.2700 / AUC 0.8892 (reproduced exactly)
- scripts/blend_v2.py: compared prob-blend (0.26665), logit-blend (0.26647), nested-CV logistic stacking on logits (0.26337 WINNER). Fixed logit-clip bug in search objective.
- submission_v2.csv: stacked test preds, reordered to match SampleSubmission row order; mean 0.1548 vs base rate 0.15 (well calibrated).

Stage Summary:
- OOF logloss improved 0.2700 -> 0.26337 (-2.4%); AUC 0.8892 -> 0.8931.
- Final method: logistic stacking in logit space over 4 model OOFs (nested 5-fold honest estimate).
- Deliverable: download/submission_v2.csv. Supporting: cv_*.npz, blend_metrics.json, lgb_best_params.json, feature_importance.csv, adv_val_metrics.json.
- XGBoost gets ~zero/negative stack weight (weakest, correlated) - dropped from future iterations.

---
Task ID: 3
Agent: main
Task: Final board post-mortem (20 Dec 2026) — certificate and closed leaderboard

Work Log:
- Operator supplied three screenshots of the closed Zindi leaderboard (ranks 1-20) and reported receiving a certificate.
- Cross-checked the screenshots against the unauthenticated Zindi participation API: 15 of 20 display names resolve; all 15 match on private rank, score, submission count and the final public column.
- Corrected the final standing from the provisional 29 Nov snapshot: private rank 14 -> 12 of 214, certificate_available false -> true; public rank 3 and both scores unchanged. The operator's certificate image prints 12/204 "Ranked top 10%" dated 29 Nov 2026; its raw copy (SHA-256 5b25abbd177f00e48f1a81b8aa62b7a845b85dc3978991e6b25a9b04dd1e1c91) stays local. A public copy masks the avatar (someone else's name placard) and QR code with solid fill, adds a "kish-00 - verification copy" watermark and strips metadata: outputs/final_certificate_kish-00_redacted.png (SHA-256 80c510a950908871148c75ea39749c0c2b6f43eadd41bc7a5e86cf49ba42ca0e).
- Established that the final board's public column is the public score of the private-scoring submission, not the live max-over-all-submissions (clearout 0.744433191 vs 0.745411435).
- Quantified the reorder: same-file private split is harder by −0.009076 board across 7 teams; public/private rank Spearman +0.586 (top 20) but −0.189 (top 12) and −0.285 (top 10); gap to the top-10 cutoff only 0.000068; ceiling +0.000165 implies about rank 8, never the podium.
- Added code/final_board_readings.py (pinned payload digest, --check mode) and code/test_final_board_readings.py; wrote outputs/final_board_readings_2026-12-20.json; recorded docs/CLOSED_LEADS.md §28.8 and docs/RUN_LOG.md Run 3; indexed the artefact in docs/OUTPUTS.md.
- Ran the full local suite: 72 passed.

Stage Summary:
- Deliverables: outputs/final_board_readings_2026-12-20.json (SHA-256 fdbf8122604236c9a971062dae61708e643a3b34543ca10b0224a06f66f4c735), outputs/final_certificate_kish-00_redacted.png, docs/CLOSED_LEADS.md §28.8.
- Key decision: no competition action remains; the competition is closed, the selection is not reopened, and the private board (rank 12, certificate) is the final verdict.
