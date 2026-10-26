"""
Zindi Financial Stress Prediction Challenge - Baseline model
============================================================
Builds a LightGBM + XGBoost ensemble with stratified 5-fold CV,
predicts liquidity_stress_next_30d probabilities on Test.csv,
and writes a submission file matching SampleSubmission.csv format.

Reproducible: all seeds fixed (SEED=42).
"""
from __future__ import annotations

import os
import gc
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

import lightgbm as lgb
import xgboost as xgb

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------
SEED = 42
DATA_DIR = Path("/home/kish/Documents/projects/Zindi/Financial Stress Prediction Challenge (October Edition)/Data")
OUT_DIR  = Path("/home/kish/Documents/projects/Zindi/Financial Stress Prediction Challenge (October Edition)/zindi_financial_stress_baseline/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "liquidity_stress_next_30d"
# Allow override via env (smaller N for faster runs)
N_SPLITS = int(os.environ.get("N_SPLITS", "5"))


def seed_everything(seed: int = SEED) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


seed_everything(SEED)

# ----------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------
print("[1] Loading data ...")
train = pd.read_csv(DATA_DIR / "Train.csv")
test  = pd.read_csv(DATA_DIR / "Test.csv")
sub   = pd.read_csv(DATA_DIR / "SampleSubmission.csv")

print(f"   train shape: {train.shape}  test shape: {test.shape}  sub shape: {sub.shape}")
print(f"   target rate (train): {train[TARGET].mean():.4f}")

# Cache target & ID
y = train[TARGET].astype(int).values
train_ids = train["ID"].values
test_ids  = test["ID"].values

# Drop target from train before feature engineering
train = train.drop(columns=[TARGET])

# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
print("\n[2] Feature engineering ...")

# 6 month suffixes M1..M6, ordered most-recent -> oldest
MONTHS = [f"m{i}" for i in range(1, 7)]

# 7 transaction categories, each with 4 metrics over 6 months
CATEGORIES = [
    "paybill",            # metrics: volume, total_value, highest_amount, companies
    "merchantpay",        # metrics: volume, total_value, highest_amount, merchants
    "transfer_from_bank", # metrics: volume, total_value, highest_amount, banks
    "mm_send",            # metrics: volume, total_value, highest_amount, recipients
    "received",           # metrics: volume, total_value, highest_amount, senders
    "deposit",            # metrics: volume, total_value, highest_amount, agents
    "withdraw",           # metrics: volume, total_value, highest_amount, agents
]
# generic metric names per category (counter part differs by name)
def metric_set(cat: str) -> list[str]:
    base = ["volume", "total_value", "highest_amount"]
    # the "uniqueness" counter column (companies/merchants/banks/recipients/senders/agents)
    if   cat == "paybill":            base.append("companies")
    elif cat == "merchantpay":        base.append("merchants")
    elif cat == "transfer_from_bank": base.append("banks")
    elif cat == "mm_send":            base.append("recipients")
    elif cat == "received":           base.append("senders")
    elif cat in ("deposit","withdraw"):base.append("agents")
    return base

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ----- 2.1 Categorical encodings -----
    cat_cols = ["gender", "region", "smartphone", "segment", "earning_pattern"]
    for c in cat_cols:
        df[c] = df[c].astype("category")
        # store codes for tree models that prefer ints
        df[c + "_code"] = df[c].cat.codes.astype(np.int32)

    # ----- 2.2 Per-category, per-metric summary across M1..M6 -----
    for cat in CATEGORIES:
        metrics = metric_set(cat)
        for m in metrics:
            cols = [f"{mn}_{cat}_{m}" for mn in MONTHS]

            # sum across the 6-month window
            df[f"{cat}_{m}_sum6"]  = df[cols].sum(axis=1)
            # mean across months
            df[f"{cat}_{m}_mean6"] = df[cols].mean(axis=1)
            # std across months (variability)
            df[f"{cat}_{m}_std6"]  = df[cols].std(axis=1).fillna(0)
            # max month value
            df[f"{cat}_{m}_max6"]  = df[cols].max(axis=1)
            # recent-month (M1) value
            df[f"{cat}_{m}_m1"]    = df[cols[0]]
            # oldest-month (M6) value
            df[f"{cat}_{m}_m6"]    = df[cols[-1]]
            # recency weight: more weight on recent months
            weights = np.array([6, 5, 4, 3, 2, 1], dtype=float)
            weights = weights / weights.sum()
            df[f"{cat}_{m}_wma"]   = df[cols].values @ weights
            # trend: linear slope of (M1-M6) vs (M2-M5) -> (recent - older) decile
            df[f"{cat}_{m}_recent_minus_old"] = df[cols[0]] - df[cols[-1]]
            # ratio recent/total (avoid div-by-zero)
            denom = df[f"{cat}_{m}_sum6"].replace(0, np.nan)
            df[f"{cat}_{m}_m1_share"] = (df[cols[0]] / denom).fillna(0)
            # zero-month count (months with no activity in this category)
            df[f"{cat}_{m}_zero_months"] = (df[cols] == 0).sum(axis=1)

    # ----- 2.3 Balance trends (M1..M6 daily avg balance) -----
    bal_cols = [f"m{i}_daily_avg_bal" for i in range(1, 7)]
    df["bal_mean6"]      = df[bal_cols].mean(axis=1)
    df["bal_std6"]       = df[bal_cols].std(axis=1).fillna(0)
    df["bal_min6"]       = df[bal_cols].min(axis=1)
    df["bal_max6"]       = df[bal_cols].max(axis=1)
    df["bal_recent_minus_old"] = df[bal_cols[0]] - df[bal_cols[-1]]
    df["bal_recent_minus_old_pct"] = (
        (df[bal_cols[0]] - df[bal_cols[-1]]) / df[bal_cols[-1]].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0)

    # ----- 2.4 Aggregate cross-category features -----
    # total volume across all categories per month
    for mn in MONTHS:
        vol_cols = [f"{mn}_{cat}_volume" for cat in CATEGORIES]
        df[f"{mn}_total_volume"]  = df[vol_cols].sum(axis=1)
        df[f"{mn}_total_value"]    = df[[f"{mn}_{cat}_total_value" for cat in CATEGORIES]].sum(axis=1)
    # overall 6-month totals
    df["total_volume_6m"] = df[[f"{mn}_total_volume" for mn in MONTHS]].sum(axis=1)
    df["total_value_6m"]  = df[[f"{mn}_total_value"  for mn in MONTHS]].sum(axis=1)
    # inflow vs outflow proxy (received + deposit + transfer_from_bank = inflow;
    # mm_send + withdraw + paybill + merchantpay = outflow)
    inflow_cats  = ["received", "deposit", "transfer_from_bank"]
    outflow_cats = ["mm_send", "withdraw", "paybill", "merchantpay"]
    for mn in MONTHS:
        df[f"{mn}_inflow_value"]  = df[[f"{mn}_{c}_total_value" for c in inflow_cats]].sum(axis=1)
        df[f"{mn}_outflow_value"] = df[[f"{mn}_{c}_total_value" for c in outflow_cats]].sum(axis=1)
        df[f"{mn}_net_flow_value"] = df[f"{mn}_inflow_value"] - df[f"{mn}_outflow_value"]

    df["inflow_value_6m"]  = df[[f"{mn}_inflow_value"  for mn in MONTHS]].sum(axis=1)
    df["outflow_value_6m"] = df[[f"{mn}_outflow_value" for mn in MONTHS]].sum(axis=1)
    df["net_flow_6m"]      = df["inflow_value_6m"] - df["outflow_value_6m"]

    # ----- 2.5 Log-transforms for heavy-tailed monetary features -----
    # (avoid log(0) with log1p)
    log_value_cols = [c for c in df.columns
                      if c.endswith("_total_value") or c.endswith("_highest_amount")
                      or c.endswith("_wma") or c.endswith("_sum6")
                      or c.endswith("_mean6") or c.endswith("_max6")]
    for c in log_value_cols:
        # only transform if column is numeric
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].ge(0).all():
            df[c + "_log1p"] = np.log1p(df[c].clip(lower=0))

    return df


print("   engineering train features ...")
train_fe = add_features(train)
print("   engineering test features ...")
test_fe  = add_features(test)
print(f"   feature columns: {train_fe.shape[1]}")

# Align train/test column order
assert list(train_fe.columns) == list(test_fe.columns), "Train/test column mismatch!"

# ----------------------------------------------------------------------
# Build final feature matrix
# ----------------------------------------------------------------------
print("\n[3] Preparing feature matrix ...")
# Drop raw categorical string columns (we use _code versions instead)
cat_str_cols = ["gender", "region", "smartphone", "segment", "earning_pattern"]
feature_cols = [c for c in train_fe.columns if c not in cat_str_cols + ["ID"]]
print(f"   total feature count: {len(feature_cols)}")

X      = train_fe[feature_cols].copy()
X_test = test_fe[feature_cols].copy()

# Cast categorical codes back to int (already are) and ensure all numeric
for c in X.columns:
    if X[c].dtype.name == "category":
        X[c] = X[c].cat.codes.astype(np.int32)
        X_test[c] = X_test[c].cat.codes.astype(np.int32)

# Replace any inf with NaN then 0 (defensive)
X      = X.replace([np.inf, -np.inf], np.nan).fillna(0)
X_test = X_test.replace([np.inf, -np.inf], np.nan).fillna(0)

# ----------------------------------------------------------------------
# Cross-validation: LightGBM + XGBoost
# ----------------------------------------------------------------------
print("\n[4] Training models with stratified 5-fold CV ...")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

oof_lgb = np.zeros(len(X))
oof_xgb = np.zeros(len(X))
pred_lgb = np.zeros(len(X_test))
pred_xgb = np.zeros(len(X_test))

# LightGBM params - no scale_pos_weight (logloss is calibration-sensitive; let model self-calibrate)
lgb_params = {
    "objective": "binary",
    "metric": "binary_logloss",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "min_data_in_leaf": 30,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 5,
    "lambda_l2": 1.0,
    "verbosity": -1,
    "seed": SEED,
}

xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 5,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "reg_lambda": 1.0,
    "tree_method": "hist",
    "seed": SEED,
    "n_jobs": -1,
    "verbosity": 0,
}

lgb_rounds = 1500
xgb_rounds = 600
lgb_es = 60
xgb_es  = 40

# Switch: skip XGBoost if SKIP_XGB env var is set (for faster iteration)
SKIP_XGB = os.environ.get("SKIP_XGB", "0") == "1"
if SKIP_XGB:
    print("   [SKIP_XGB=1] XGBoost will be skipped; LightGBM-only baseline.")

for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    print(f"\n   --- Fold {fold}/{N_SPLITS} ---")
    X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
    y_tr, y_va = y[tr_idx],       y[va_idx]

    # --- LightGBM ---
    dtr = lgb.Dataset(X_tr, label=y_tr)
    dva = lgb.Dataset(X_va, label=y_va, reference=dtr)
    model_lgb = lgb.train(
        lgb_params,
        dtr,
        num_boost_round=lgb_rounds,
        valid_sets=[dtr, dva],
        valid_names=["train", "valid"],
        callbacks=[lgb.early_stopping(lgb_es, verbose=False), lgb.log_evaluation(0)],
    )
    oof_lgb[va_idx] = model_lgb.predict(X_va, num_iteration=model_lgb.best_iteration)
    pred_lgb += model_lgb.predict(X_test, num_iteration=model_lgb.best_iteration) / N_SPLITS

    # Per-fold LGB metrics
    fold_ll_lgb = log_loss(y_va, np.clip(oof_lgb[va_idx], 1e-7, 1 - 1e-7))
    fold_auc_lgb = roc_auc_score(y_va, oof_lgb[va_idx])
    print(f"   LGB fold:  logloss={fold_ll_lgb:.4f}  auc={fold_auc_lgb:.4f}  (best_iter={model_lgb.best_iteration})")

    # --- XGBoost ---
    if not SKIP_XGB:
        dtr_x = xgb.DMatrix(X_tr, label=y_tr)
        dva_x = xgb.DMatrix(X_va, label=y_va)
        dte_x = xgb.DMatrix(X_test)
        model_xgb = xgb.train(
            xgb_params,
            dtr_x,
            num_boost_round=xgb_rounds,
            evals=[(dtr_x, "train"), (dva_x, "valid")],
            early_stopping_rounds=xgb_es,
            verbose_eval=False,
        )
        oof_xgb[va_idx] = model_xgb.predict(dva_x, iteration_range=(0, model_xgb.best_iteration + 1))
        pred_xgb += model_xgb.predict(dte_x, iteration_range=(0, model_xgb.best_iteration + 1)) / N_SPLITS
        fold_ll_xgb = log_loss(y_va, np.clip(oof_xgb[va_idx], 1e-7, 1 - 1e-7))
        fold_auc_xgb = roc_auc_score(y_va, oof_xgb[va_idx])
        print(f"   XGB fold:  logloss={fold_ll_xgb:.4f}  auc={fold_auc_xgb:.4f}  (best_iter={model_xgb.best_iteration})")
        # cleanup
        del model_xgb, dtr_x, dva_x, dte_x
    else:
        # Mirror LightGBM predictions so downstream ensemble logic still works
        oof_xgb[va_idx] = oof_lgb[va_idx]
        # add this fold's LGB test-prediction contribution (1/N_SPLITS of full pred_lgb is already accumulated,
        # so recompute marginal contribution manually)
        pred_xgb += model_lgb.predict(X_test, num_iteration=model_lgb.best_iteration) / N_SPLITS

    # cleanup
    del model_lgb, dtr, dva
    gc.collect()

# ----------------------------------------------------------------------
# Overall CV metrics
# ----------------------------------------------------------------------
print("\n[5] CV performance summary")
def report(name, oof):
    ll  = log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7))
    auc = roc_auc_score(y, oof)
    print(f"   {name:<25s} logloss={ll:.4f}   auc={auc:.4f}")
    return ll, auc

ll_lgb, auc_lgb = report("LightGBM OOF", oof_lgb)
ll_xgb, auc_xgb = report("XGBoost  OOF", oof_xgb)

# Simple ensemble (50/50 average)
oof_ens  = 0.5 * oof_lgb  + 0.5 * oof_xgb
pred_ens = 0.5 * pred_lgb + 0.5 * pred_xgb
ll_e, auc_e = report("Ensemble 50/50 OOF", oof_ens)

# Pick best ensemble weighting by OOF logloss (grid 0..1 in 0.05 steps)
best_w, best_ll = 0.5, ll_e
for w in np.linspace(0, 1, 21):
    cand = w * oof_lgb + (1 - w) * oof_xgb
    ll = log_loss(y, np.clip(cand, 1e-7, 1 - 1e-7))
    if ll < best_ll:
        best_ll, best_w = ll, w
print(f"   best ensemble weight (lgb) = {best_w:.2f}  ->  logloss={best_ll:.4f}")
pred_final = best_w * pred_lgb + (1 - best_w) * pred_xgb
oof_final  = best_w * oof_lgb  + (1 - best_w) * oof_xgb
report("Ensemble (best-w) OOF", oof_final)

# ----------------------------------------------------------------------
# Write submission
# ----------------------------------------------------------------------
print("\n[6] Writing submission file ...")
submission = pd.DataFrame({"ID": test_ids, "Target": pred_final})
submission["Target"] = submission["Target"].clip(lower=1e-6, upper=1 - 1e-6)
# Use a different filename when running with non-default folds so we don't
# overwrite the canonical 5-fold baseline.
suffix = "" if N_SPLITS == 5 else f"_folds{N_SPLITS}"
sub_path = OUT_DIR / f"submission_baseline{suffix}.csv"
submission.to_csv(sub_path, index=False)
print(f"   -> {sub_path}  ({len(submission)} rows)")
print(submission.head())

# Save OOF predictions for later stacking
oof_df = pd.DataFrame({"ID": train_ids, "Target": oof_final})
oof_path = OUT_DIR / f"oof_baseline{suffix}.csv"
oof_df.to_csv(oof_path, index=False)
print(f"   -> {oof_path}")

# Save CV metrics
metrics = {
    "lightgbm":  {"logloss": float(ll_lgb), "auc": float(auc_lgb)},
    "xgboost":   {"logloss": float(ll_xgb), "auc": float(auc_xgb)},
    "ensemble":  {"logloss": float(best_ll),
                  "auc": float(roc_auc_score(y, oof_final)),
                  "lgb_weight": float(best_w)},
    "n_splits":  N_SPLITS,
    "seed":      SEED,
    "n_features": len(feature_cols),
}
with open(OUT_DIR / f"cv_metrics{suffix}.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\n   metrics -> {OUT_DIR / f'cv_metrics{suffix}.json'}")
print("\n[Done] baseline complete.")
