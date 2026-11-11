"""
Customer-normalised features.

The data is a panel: 10,000 customers x (4 train + 3 test) rows, with the
profile columns constant inside a customer.  Rows are independent draws (no
overlapping months, labels independent within customer), so there is no
cross-row label leak.  What *is* legitimate is that the same customer's rows
appear in both train and test, so a customer-level statistic computed from
features alone (no labels) is available for every row at prediction time.

This experiment asks whether "how unusual is this row **for this customer**"
adds signal on top of the absolute levels: for a set of key series we compute
the customer mean over all 7 rows and append (level - mean) and
(level - mean) / std.

    python code/exp_cust.py --folds 5 --tag hgb_cust
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import models as M
import pipeline as P

PROFILE = ["arpu", "age", "gender", "region", "smartphone", "segment",
           "earning_pattern", "x_90_d_activity_rate"]


def customer_key(df: pd.DataFrame) -> np.ndarray:
    return pd.factorize(pd.util.hash_pandas_object(df[PROFILE], index=False).to_numpy())[0]


def add_customer_norm(X: pd.DataFrame, Xt: pd.DataFrame, tr_raw: pd.DataFrame,
                      te_raw: pd.DataFrame) -> pd.DataFrame:
    """Append within-customer z-scores for the main balance / flow series."""
    key_tr = customer_key(tr_raw)
    key_te = customer_key(te_raw)

    def series_of(df: pd.DataFrame) -> pd.DataFrame:
        s = {}
        for m in range(1, 7):
            s[f"bal_m{m}"] = df[f"m{m}_daily_avg_bal"].to_numpy(float)
        for name, cats in (("inflow", P.INFLOW_CATS), ("outflow", P.OUTFLOW_CATS)):
            for m in range(1, 7):
                s[f"{name}_m{m}"] = df[[f"m{m}_{c}_total_value" for c in cats]].sum(axis=1).to_numpy(float)
        return pd.DataFrame(s)

    both = pd.concat([series_of(tr_raw), series_of(te_raw)], axis=0, ignore_index=True)
    keys = np.r_[key_tr, key_te]

    # r3 / o3 contrasts, per customer
    def contrast(df):
        out = {}
        for base in ("bal", "inflow", "outflow"):
            cols = [f"{base}_m{m}" for m in range(1, 7)]
            r3 = df[cols[:3]].mean(axis=1)
            o3 = df[cols[3:]].mean(axis=1)
            out[f"{base}_r3"] = r3.to_numpy()
            out[f"{base}_ratio"] = np.log((r3 + 1) / (o3 + 1)).to_numpy()
            out[f"{base}_loglvl"] = np.log1p(r3).to_numpy()
        return pd.DataFrame(out)

    C = contrast(both)
    C["key"] = keys
    grp = C.groupby("key")
    new = {}
    for c in C.columns:
        if c == "key":
            continue
        mu = C[c].groupby(C["key"]).transform("mean")
        sd = C[c].groupby(C["key"]).transform("std").replace(0, np.nan)
        new[f"cz_{c}"] = ((C[c] - mu) / sd).fillna(0.0).to_numpy()
        new[f"cd_{c}"] = (C[c] - mu).to_numpy()

    extra = pd.DataFrame(new)
    n_tr = len(tr_raw)
    out = X.copy()
    for c in extra.columns:
        out[c] = extra[c].iloc[:n_tr].to_numpy()
    outt = Xt.copy()
    for c in extra.columns:
        outt[c] = extra[c].iloc[n_tr:].to_numpy()
    print(f"added {len(extra.columns)} customer-normalised features")
    return out, outt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--model", default="hgb", choices=["hgb", "lgb", "cat"])
    ap.add_argument("--tag", default="cust")
    args = ap.parse_args()

    X, Xt, y, _, _, meta = P.build_features(level=args.level)
    tr_raw, te_raw, _ = P.load_raw()
    X, Xt = add_customer_norm(X, Xt, tr_raw, te_raw)
    cat_cols = meta["cat_cols"]
    print(f"features: {X.shape[1]}", flush=True)

    X = P.as_numeric(X, cat_cols)
    Xt = P.as_numeric(Xt, cat_cols)
    fp = M.hgb_fp({}, cat_cols=cat_cols, seed=P.SEED) if args.model == "hgb" else M.lgb_fp({})
    P.run_cv(args.tag, fp, X, y, Xt, n_splits=args.folds)


if __name__ == "__main__":
    main()
