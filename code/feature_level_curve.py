"""
How much does the feature LEVEL matter, and where does the signal live?

The re-scored member table says a level-1 LightGBM scores comp ~0.216 while
the shipped level-3 GPU members score ~0.171.  That is a 0.045 gap - seven
times the gap to the leaderboard leader - and if it is really the feature set
(and not the model family), then feature engineering is by far the biggest
lever available, and the round-8 families that looked dead under 1-RMSE
deserve a second look under the board metric.

This script measures the feature-level curve with ONE model, ONE set of
params and ONE split, so only the feature set changes:

    v1        707 columns  (raw monthly aggregates + per-category summaries)
    v2        + behavioural dynamics (per-transaction size, burstiness,
               volatility, trends, recent3-vs-old3 splits)
    v3        + systematic 3-vs-3 window features (level, diff, ratio,
               relative change per monthly series)
    v3+interact   v3 plus the round-8 interaction family (shipped setting)
    v3+interact3  v3 plus the deeper interaction family
    v3+interact+custagg  all three

Usage:
    python code/feature_level_curve.py --folds 2 --model lgb
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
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

VARIANTS = [
    ("v1", None, []),
    ("v2", None, []),
    ("v3", None, []),
    ("v3+interact", None, ["interact"]),
    ("v3+interact3", None, ["interact3"]),
    ("v3+interact+interact3", None, ["interact", "interact3"]),
    ("v3+interact+custagg", None, ["interact", "custagg"]),
    ("v3+interact+interact3+custagg", None,
     ["interact", "interact3", "custagg"]),
]


def build(level, families):
    if families:
        import fev4
        X, Xt, y, _, _, meta = fev4.build_features_v4(families, level=level)
    else:
        X, Xt, y, _, _, meta = P.build_features(level=level)
    cat_cols = meta["cat_cols"]
    return P.as_numeric(X, cat_cols), P.as_numeric(Xt, cat_cols), y, cat_cols


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="lgb", choices=["lgb", "hgb"])
    ap.add_argument("--only", nargs="*", default=None,
                    help="subset of variant names")
    ap.add_argument("--out", default="outputs/feature_level_curve.json")
    args = ap.parse_args()

    _, _, y, _, _, _ = P.build_features(level=1)
    y = np.asarray(y).astype(int)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                          random_state=args.seed)
    folds = list(skf.split(np.zeros(len(y)), y))

    results = {}
    variants = [v for v in VARIANTS if args.only is None or v[0] in args.only]
    for name, level, families in variants:
        lvl = level if level is not None else int(name.split("+")[0][1:])
        t0 = time.time()
        X, Xt, yy, _ = build(lvl, families)
        oof = np.zeros(len(y))
        for fold, (tr, va) in enumerate(folds):
            if args.model == "lgb":
                fp = M.lgb_fp(LGB_PARAMS, cat_cols=None, seed=args.seed)
            else:
                fp = M.hgb_fp({}, cat_cols=None, seed=args.seed)
            p_va, _, info = fp(X.iloc[tr], yy[tr], X.iloc[va], yy[va], Xt, fold)
            oof[va] = p_va
        comp, ll, auc = P.comp_metric(y, oof)
        results[name] = {"n_features": int(X.shape[1]), "comp": comp,
                         "logloss": ll, "auc": auc,
                         "legacy_1rmse": P.lb_metric(y, oof),
                         "seconds": round(time.time() - t0, 1)}
        print(f"{name:32s} n={X.shape[1]:5d} comp={comp:.6f} ll={ll:.6f} "
              f"auc={auc:.6f} 1rmse={results[name]['legacy_1rmse']:.6f} "
              f"({results[name]['seconds']:.0f}s)", flush=True)

    print("\n=== feature-level curve (lower comp is better) ===")
    base = results.get("v1", {}).get("comp")
    for name, r in results.items():
        delta = "" if base is None else f"  ({r['comp'] - base:+.6f} vs v1)"
        print(f"  {name:32s} comp={r['comp']:.6f} n={r['n_features']:5d}{delta}")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
