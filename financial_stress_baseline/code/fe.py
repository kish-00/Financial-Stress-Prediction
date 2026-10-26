"""
Shared feature engineering for the Zindi Financial Stress Prediction challenge.
Extracted from baseline_model.py so multiple experiment scripts reuse identical FE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MONTHS = [f"m{i}" for i in range(1, 7)]

CATEGORIES = [
    "paybill", "merchantpay", "transfer_from_bank", "mm_send",
    "received", "deposit", "withdraw",
]

INFLOW_CATS  = ["received", "deposit", "transfer_from_bank"]
OUTFLOW_CATS = ["mm_send", "withdraw", "paybill", "merchantpay"]

CAT_STR_COLS = ["gender", "region", "smartphone", "segment", "earning_pattern"]


def metric_set(cat: str) -> list[str]:
    base = ["volume", "total_value", "highest_amount"]
    if   cat == "paybill":             base.append("companies")
    elif cat == "merchantpay":         base.append("merchants")
    elif cat == "transfer_from_bank":  base.append("banks")
    elif cat == "mm_send":             base.append("recipients")
    elif cat == "received":            base.append("senders")
    elif cat in ("deposit", "withdraw"): base.append("agents")
    return base


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # ----- Categorical encodings -----
    for c in CAT_STR_COLS:
        df[c] = df[c].astype("category")
        df[c + "_code"] = df[c].cat.codes.astype(np.int32)

    # ----- Per-category, per-metric summary across M1..M6 -----
    weights = np.array([6, 5, 4, 3, 2, 1], dtype=float)
    weights = weights / weights.sum()
    for cat in CATEGORIES:
        for m in metric_set(cat):
            cols = [f"{mn}_{cat}_{m}" for mn in MONTHS]
            df[f"{cat}_{m}_sum6"]  = df[cols].sum(axis=1)
            df[f"{cat}_{m}_mean6"] = df[cols].mean(axis=1)
            df[f"{cat}_{m}_std6"]  = df[cols].std(axis=1).fillna(0)
            df[f"{cat}_{m}_max6"]  = df[cols].max(axis=1)
            df[f"{cat}_{m}_m1"]    = df[cols[0]]
            df[f"{cat}_{m}_m6"]    = df[cols[-1]]
            df[f"{cat}_{m}_wma"]   = df[cols].values @ weights
            df[f"{cat}_{m}_recent_minus_old"] = df[cols[0]] - df[cols[-1]]
            denom = df[f"{cat}_{m}_sum6"].replace(0, np.nan)
            df[f"{cat}_{m}_m1_share"] = (df[cols[0]] / denom).fillna(0)
            df[f"{cat}_{m}_zero_months"] = (df[cols] == 0).sum(axis=1)

    # ----- Balance trends -----
    bal_cols = [f"m{i}_daily_avg_bal" for i in range(1, 7)]
    df["bal_mean6"]  = df[bal_cols].mean(axis=1)
    df["bal_std6"]   = df[bal_cols].std(axis=1).fillna(0)
    df["bal_min6"]   = df[bal_cols].min(axis=1)
    df["bal_max6"]   = df[bal_cols].max(axis=1)
    df["bal_recent_minus_old"] = df[bal_cols[0]] - df[bal_cols[-1]]
    df["bal_recent_minus_old_pct"] = (
        (df[bal_cols[0]] - df[bal_cols[-1]]) / df[bal_cols[-1]].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0)

    # ----- Cross-category aggregates -----
    for mn in MONTHS:
        df[f"{mn}_total_volume"] = df[[f"{mn}_{c}_volume" for c in CATEGORIES]].sum(axis=1)
        df[f"{mn}_total_value"]  = df[[f"{mn}_{c}_total_value" for c in CATEGORIES]].sum(axis=1)
    df["total_volume_6m"] = df[[f"{mn}_total_volume" for mn in MONTHS]].sum(axis=1)
    df["total_value_6m"]  = df[[f"{mn}_total_value"  for mn in MONTHS]].sum(axis=1)

    for mn in MONTHS:
        df[f"{mn}_inflow_value"]   = df[[f"{mn}_{c}_total_value" for c in INFLOW_CATS]].sum(axis=1)
        df[f"{mn}_outflow_value"]  = df[[f"{mn}_{c}_total_value" for c in OUTFLOW_CATS]].sum(axis=1)
        df[f"{mn}_net_flow_value"] = df[f"{mn}_inflow_value"] - df[f"{mn}_outflow_value"]
    df["inflow_value_6m"]  = df[[f"{mn}_inflow_value"  for mn in MONTHS]].sum(axis=1)
    df["outflow_value_6m"] = df[[f"{mn}_outflow_value" for mn in MONTHS]].sum(axis=1)
    df["net_flow_6m"]      = df["inflow_value_6m"] - df["outflow_value_6m"]

    # ----- Log transforms on heavy-tailed monetary features -----
    log_value_cols = [c for c in df.columns
                      if c.endswith("_total_value") or c.endswith("_highest_amount")
                      or c.endswith("_wma") or c.endswith("_sum6")
                      or c.endswith("_mean6") or c.endswith("_max6")]
    for c in log_value_cols:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].ge(0).all():
            df[c + "_log1p"] = np.log1p(df[c].clip(lower=0))

    return df


def load_fe(data_dir: str = "/home/z/my-project/upload") -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load train/test, apply FE, return (X, X_test, y, train_ids, test_ids)."""
    train = pd.read_csv(f"{data_dir}/Train.csv")
    test  = pd.read_csv(f"{data_dir}/Test.csv")

    target = "liquidity_stress_next_30d"
    y = train[target].astype(int).values
    train_ids = train["ID"].values
    test_ids  = test["ID"].values

    train = train.drop(columns=[target])
    X      = add_features(train)
    X_test = add_features(test)
    assert list(X.columns) == list(X_test.columns)

    feature_cols = [c for c in X.columns if c not in CAT_STR_COLS + ["ID"]]
    X      = X[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    X_test = X_test[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    return X, X_test, y, train_ids, test_ids
