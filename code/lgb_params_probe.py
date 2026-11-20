"""
Controlled test: are the round-1 Optuna (RMSE-tuned) LightGBM params bad
under the board metric?

Evidence that started this: re-scoring every recorded member under the board
metric puts `lgb_tuned` (Optuna, tuned on 1-RMSE) at comp 0.20498 while
`lgb_v3` (hand-set defaults) sits at 0.17497 - a 0.03 gap, five times the
gap to the leaderboard leader.  If that is a property of the *params* rather
than of the feature level or the fold count, then every round-4..10 tuning
run inherited the same defect, and re-tuning under the board metric is the
biggest available lever.

This script removes every confound: same features, same rows, same split,
same early-stopping rule, only the parameter dict differs.

  baseline  hand-set defaults (lr 0.05, 31 leaves, early stop at ~250 iters)
  tuned     outputs/best_params_lgb_v3.json (Optuna on 1-RMSE, lr 0.0164,
            16 leaves, 66 min_child_samples, 3000 trees)

Usage:
    python code/lgb_params_probe.py --folds 2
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

BASELINE = dict(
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--tuned", default="best_params_lgb_v3.json")
    args = ap.parse_args()

    X, Xt, y, _, _, meta = P.build_features(level=args.level)
    cat_cols = meta["cat_cols"] if isinstance(meta, dict) else []
    X = P.as_numeric(X, cat_cols)
    Xt = P.as_numeric(Xt, cat_cols)
    y = np.asarray(y).astype(int)

    tuned = json.loads((P.OUT_DIR / args.tuned).read_text())
    tuned.setdefault("n_estimators", 3000)
    variants = {"baseline": dict(BASELINE), "tuned(rmse-optuna)": tuned}

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                          random_state=args.seed)
    folds = list(skf.split(X, y))
    out = {}
    for name, params in variants.items():
        oof = np.zeros(len(y))
        for fold, (tr, va) in enumerate(folds):
            t0 = time.time()
            fp = M.lgb_fp(params, cat_cols=None, seed=args.seed)
            p_va, _, info = fp(X.iloc[tr], y[tr], X.iloc[va], y[va], Xt, fold)
            oof[va] = p_va
            comp, ll, auc = P.comp_metric(y[va], p_va)
            print(f"  [{name}] fold {fold}: comp={comp:.6f} ll={ll:.6f} "
                  f"auc={auc:.6f} 1rmse={P.lb_metric(y[va], p_va):.6f} "
                  f"{info} ({time.time() - t0:.0f}s)", flush=True)
        comp, ll, auc = P.comp_metric(y, oof)
        out[name] = {"comp": comp, "logloss": ll, "auc": auc,
                     "legacy_1rmse": P.lb_metric(y, oof)}
        print(f"[{name}] pooled over {len(folds)} folds: comp={comp:.6f} "
              f"ll={ll:.6f} auc={auc:.6f} 1rmse={out[name]['legacy_1rmse']:.6f}",
              flush=True)

    print("\n=== summary (lower comp is better) ===")
    for k, v in out.items():
        print(f"  {k:22s} comp={v['comp']:.6f} ll={v['logloss']:.6f} "
              f"auc={v['auc']:.6f}")
    d = out["tuned(rmse-optuna)"]["comp"] - out["baseline"]["comp"]
    print(f"  tuned - baseline = {d:+.6f} comp")
    (P.OUT_DIR / "lgb_params_probe.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
