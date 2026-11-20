"""
Do the six monthly columns of a row carry ORDER information?

Why this matters
----------------
Every "temporal" feature in the project assumes m1 is the most recent month
and m6 the oldest: the WMA weights (6,5,4,3,2,1), the r3-vs-o3 splits, the
2-vs-4 splits, the slopes, the month-over-month differences.  The panel
contiguity check (`code/panel_contiguity.py`) showed that a customer's
consecutive rows do NOT form a continuous timeline - the boundary jump between
row p's last month and row p+1's first month is indistinguishable from a
random jump.  If the six months inside a row are equally unordered, then the
whole temporal apparatus is fitting noise, and the only real signal is in the
*distribution* of the six values (and in the cross-series structure).

This script answers it with a permutation null: scramble the six months
within every row (one random permutation per row, applied coherently to all
29 series, so cross-series structure is preserved and only the ORDER is
destroyed), rebuild the features and re-measure.

    original   v3 features on the raw months
    scrambled  v3 features on the same values in a random order

If the two score the same, order carries no signal and the temporal feature
families (v2 dynamics, v3 window splits, the v6 mom/splits parts) are noise.
If the scrambled one is much worse, recency is real and worth more effort.

Protocol: LightGBM proxy, the SAME folds for both variants, the board metric
(comp = 0.6*LogLoss + 0.4*(1-AUC)), two seeds.

Usage:
    python code/month_order_probe.py --folds 2 --seeds 42 1337
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import models as M
import pipeline as P

LGB_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=5,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    max_bin=255,
    n_estimators=1500,
)

MONTH_COLS = None


def monthly_series(df: pd.DataFrame) -> list[str]:
    """The 29 monthly series prefixes, e.g. 'paybill_volume'."""
    out = []
    for c in df.columns:
        if c.startswith("m") and "_" in c:
            parts = c.split("_", 1)
            if parts[0][1:].isdigit():
                out.append(parts[1])
    return sorted(set(out))


def scramble_months(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Randomly permute the six months of every row, coherently across series."""
    rng = np.random.default_rng(seed)
    n = len(df)
    perm = np.argsort(rng.random((n, 6)), axis=1)   # perm[row, i] = old month index
    out = df.copy()
    for series in monthly_series(df):
        cols = [f"m{i+1}_{series}" for i in range(6)]
        arr = df[cols].to_numpy(dtype=float)          # (n, 6)
        new = np.take_along_axis(arr, perm, axis=1)   # new[row, i] = arr[row, perm[row, i]]
        for i in range(6):
            out[f"m{i+1}_{series}"] = new[:, i]
    return out


def month_marginals(df: pd.DataFrame) -> dict:
    """Per-month marginals and customer-level correlation structure."""
    out = {}
    for series in ["daily_avg_bal", "paybill_volume", "withdraw_volume"]:
        cols = [f"m{i}_{series}" for i in range(1, 7)]
        if not all(c in df.columns for c in cols):
            continue
        arr = df[cols].to_numpy(dtype=float)
        means = [float(np.nanmean(arr[:, i])) for i in range(6)]
        cor = np.corrcoef(arr.T)
        out[series] = {
            "means": means,
            "corr_m1_m2": float(cor[0, 1]),
            "corr_m1_m6": float(cor[0, 5]),
            "corr_m1_m4": float(cor[0, 3]),
        }
    return out


def build_and_score(df_raw: pd.DataFrame, y: np.ndarray, level: int,
                    seeds: list[int], folds: int) -> dict:
    both = df_raw.copy()
    fn = {1: P.add_features_v1, 2: P.add_features_v2, 3: P.add_features_v3}[level]
    both = fn(both)
    cat_cols = [c for c in both.columns if str(both[c].dtype) == "category"]
    feat_cols = [c for c in both.columns if c != "ID" and not c.endswith("_code")]
    both = both[feat_cols].replace([np.inf, -np.inf], np.nan)
    num_cols = [c for c in feat_cols if c not in cat_cols]
    both[num_cols] = both[num_cols].fillna(0).astype(np.float32)
    n_tr = len(y)
    X = P.as_numeric(both.iloc[:n_tr].reset_index(drop=True), cat_cols)
    Xt = P.as_numeric(both.iloc[n_tr:].reset_index(drop=True), cat_cols)

    runs = []
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        oof = np.zeros(n_tr)
        for fold, (tr, va) in enumerate(skf.split(X, y)):
            fp = M.lgb_fp(LGB_PARAMS, cat_cols=None, seed=seed)
            p_va, _, _ = fp(X.iloc[tr], y[tr], X.iloc[va], y[va], Xt, fold)
            oof[va] = p_va
        comp, ll, auc = P.comp_metric(y, oof)
        runs.append({"seed": seed, "comp": comp, "logloss": ll, "auc": auc})
        print(f"    seed {seed}: comp={comp:.6f} ll={ll:.6f} auc={auc:.6f}",
              flush=True)
    return {"n_features": X.shape[1], "runs": runs,
            "mean_comp": float(np.mean([r["comp"] for r in runs]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--levels", nargs="+", type=int, default=[3])
    ap.add_argument("--out", default="outputs/month_order_probe.json")
    args = ap.parse_args()

    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train = train.drop(columns=[P.TARGET])
    both = pd.concat([train, test], axis=0, ignore_index=True)

    results = {"marginals": month_marginals(both), "variants": []}
    print("=== per-month marginals ===")
    for series, m in results["marginals"].items():
        print(f"  {series:18s} means={[round(x, 2) for x in m['means']]} "
              f"corr(m1,m2)={m['corr_m1_m2']:.3f} corr(m1,m6)={m['corr_m1_m6']:.3f}")

    for level in args.levels:
        for variant in ("original", "scrambled"):
            t0 = time.time()
            raw = both if variant == "original" else scramble_months(both, seed=1234)
            print(f"\n=== level {level} {variant} ===", flush=True)
            r = build_and_score(raw, y, level, args.seeds, args.folds)
            r.update({"level": level, "variant": variant,
                      "seconds": round(time.time() - t0, 1)})
            results["variants"].append(r)
            print(f"  level {level} {variant:9s} n={r['n_features']:5d} "
                  f"mean comp={r['mean_comp']:.6f} ({r['seconds']:.0f}s)", flush=True)

    print("\n=== month-order probe (lower comp is better) ===")
    for level in args.levels:
        orig = next((v for v in results["variants"]
                     if v["level"] == level and v["variant"] == "original"), None)
        scr = next((v for v in results["variants"]
                    if v["level"] == level and v["variant"] == "scrambled"), None)
        if orig and scr:
            delta = scr["mean_comp"] - orig["mean_comp"]
            print(f"  level {level}: original={orig['mean_comp']:.6f} "
                  f"scrambled={scr['mean_comp']:.6f} delta={delta:+.6f} "
                  f"({'ORDER CARRIES SIGNAL' if delta > 0.0005 else 'order is noise'})")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
