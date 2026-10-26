"""
Step 1+2 of improvement roadmap:
  (A) Adversarial validation: can we distinguish train vs test? If AUC ~0.5,
      distributions align and stratified CV is a trustworthy proxy.
  (B) Feature importance audit: LightGBM gain importance over 5 folds;
      report top features and dead features (zero gain) as pruning candidates.
Saves: download/adv_val_metrics.json, download/feature_importance.csv
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, log_loss

sys.path.insert(0, "/home/z/my-project/scripts")
from fe import load_fe  # noqa: E402

warnings.filterwarnings("ignore")
OUT = "/home/z/my-project/download"
SEED = 42

t0 = time.time()

# ----------------------------------------------------------------------
# (A) Adversarial validation
# ----------------------------------------------------------------------
print("[A] Adversarial validation: train vs test ...")
X, X_test, y, train_ids, test_ids = load_fe()
print(f"    X: {X.shape}   X_test: {X_test.shape}   load+FE: {time.time()-t0:.1f}s")

adv_X = pd.concat([X, X_test], axis=0, ignore_index=True)
adv_y = np.r_[np.zeros(len(X)), np.ones(len(X_test))].astype(int)

skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
adv_oof = np.zeros(len(adv_X))
adv_params = {
    "objective": "binary", "metric": "auc", "learning_rate": 0.1,
    "num_leaves": 63, "min_data_in_leaf": 50, "feature_fraction": 0.7,
    "bagging_fraction": 0.7, "bagging_freq": 1, "lambda_l2": 1.0,
    "verbosity": -1, "seed": SEED,
}
for fold, (tr, va) in enumerate(skf.split(adv_X, adv_y), 1):
    dtr = lgb.Dataset(adv_X.iloc[tr], label=adv_y[tr])
    dva = lgb.Dataset(adv_X.iloc[va], label=adv_y[va])
    m = lgb.train(adv_params, dtr, num_boost_round=300,
                  valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False),
                                               lgb.log_evaluation(0)])
    adv_oof[va] = m.predict(adv_X.iloc[va], num_iteration=m.best_iteration)
    print(f"    fold {fold}: auc={roc_auc_score(adv_y[va], adv_oof[va]):.4f}")

adv_auc = roc_auc_score(adv_y, adv_oof)
print(f"==> Adversarial AUC = {adv_auc:.4f}  "
      f"({'OK - aligned' if adv_auc < 0.60 else 'WARNING - drift detected'})")

# Top drift features (from a fresh full model on adversarial task)
adv_full = lgb.train(adv_params, lgb.Dataset(adv_X, label=adv_y),
                     num_boost_round=300, callbacks=[lgb.log_evaluation(0)])
imp_adv = pd.Series(adv_full.feature_importance("gain"), index=adv_X.columns)
imp_adv = imp_adv.sort_values(ascending=False)
drift_feats = imp_adv.head(15)
print("\nTop-15 features distinguishing train vs test (potential drift):")
for k, v in drift_feats.items():
    print(f"    {k:<45s} gain={v:,.0f}")

# ----------------------------------------------------------------------
# (B) Feature importance audit on the real task
# ----------------------------------------------------------------------
print("\n[B] Feature importance audit (target task, 5-fold) ...")
skf5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
gain = np.zeros(X.shape[1])
params = {
    "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
    "num_leaves": 31, "min_data_in_leaf": 30, "feature_fraction": 0.8,
    "bagging_fraction": 0.8, "bagging_freq": 5, "lambda_l2": 1.0,
    "verbosity": -1, "seed": SEED,
}
for fold, (tr, va) in enumerate(skf5.split(X, y), 1):
    dtr = lgb.Dataset(X.iloc[tr], label=y[tr])
    dva = lgb.Dataset(X.iloc[va], label=y[va])
    m = lgb.train(params, dtr, num_boost_round=1500,
                  valid_sets=[dva], callbacks=[lgb.early_stopping(60, verbose=False),
                                               lgb.log_evaluation(0)])
    gain += m.feature_importance("gain")
    va_pred = m.predict(X.iloc[va], num_iteration=m.best_iteration)
    fold_ll = log_loss(y[va], np.clip(va_pred, 1e-7, 1 - 1e-7))
    print(f"    fold {fold}: logloss={fold_ll:.4f} (iter={m.best_iteration})")

gain = gain / skf5.n_splits
imp = pd.DataFrame({"feature": X.columns, "gain": gain}).sort_values("gain", ascending=False)
imp["gain_pct"] = 100 * imp["gain"] / imp["gain"].sum()
imp["cum_gain_pct"] = imp["gain_pct"].cumsum()

zero_feats = imp.loc[imp["gain"] == 0, "feature"].tolist()
tiny_feats = imp.loc[imp["gain_pct"] < 0.01, "feature"].tolist()
print(f"\n    features with ZERO gain : {len(zero_feats)}")
print(f"    features with <0.01% gain: {len(tiny_feats)}")
print(f"    features covering 95% of gain: {(imp['cum_gain_pct'] <= 95).sum() + 1}")

print("\nTop-30 features by gain:")
for i, row in imp.head(30).reset_index(drop=True).iterrows():
    print(f"    {i+1:>3d}. {row['feature']:<45s} {row['gain_pct']:5.2f}%  (cum {row['cum_gain_pct']:5.1f}%)")

imp.to_csv(f"{OUT}/feature_importance.csv", index=False)
with open(f"{OUT}/adv_val_metrics.json", "w") as f:
    json.dump({"adversarial_auc": float(adv_auc),
               "zero_gain_features": len(zero_feats),
               "tiny_gain_features": len(tiny_feats),
               "features_to_95pct_gain": int((imp["cum_gain_pct"] <= 95).sum() + 1),
               "top30": imp.head(30)[["feature", "gain_pct"]].to_dict("records")}, f, indent=2)

print(f"\n[Done] adversarial + importance audit in {time.time()-t0:.1f}s")
