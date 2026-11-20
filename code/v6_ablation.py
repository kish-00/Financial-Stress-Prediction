"""
Ablation of the v6 window parts (code/fev6.py) against the v3 baseline.

Protocol: LightGBM proxy, the SAME folds for every variant, the board metric
(comp = 0.6*LogLoss + 0.4*(1-AUC)) as the score.  Two seeds, because a
feature change that only wins on one seed is noise.

    base      v3 features only
    +months  individual middle months per series
    +splits   the remaining window splits (1-vs-5, 4-vs-2, 5-vs-1)
    +mom      month-over-month differences per series
    +vol      dispersion / extremes per series
    +all      all four parts together
    +all+interact   all four parts plus the round-8 interaction family

Usage:
    python code/v5_ablation.py --folds 2 --seeds 42 1337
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

import fev6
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
    ("base", [], []),
    ("months", ["months"], []),
    ("splits", ["splits"], []),
    ("mom", ["mom"], []),
    ("vol", ["vol"], []),
    ("all", fev6.PARTS, []),
    ("all+interact", fev6.PARTS, ["interact"]),
]


def run_variant(name, parts, families, y, seeds, folds):
    scores = []
    n_features = 0
    for seed in seeds:
        X, Xt, yy, _, _, meta = fev6.build_features_v6(parts, level=3,
                                                        families=families)
        n_features = X.shape[1]
        X = P.as_numeric(X, meta["cat_cols"])
        Xt = P.as_numeric(Xt, meta["cat_cols"])
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for fold, (tr, va) in enumerate(skf.split(X, y)):
            fp = M.lgb_fp(LGB_PARAMS, cat_cols=None, seed=seed)
            p_va, _, _ = fp(X.iloc[tr], yy[tr], X.iloc[va], yy[va], Xt, fold)
            oof[va] = p_va
        comp, ll, auc = P.comp_metric(y, oof)
        scores.append({"seed": seed, "comp": comp, "logloss": ll, "auc": auc,
                       "legacy_1rmse": P.lb_metric(y, oof)})
        print(f"  {name:16s} seed {seed}: comp={comp:.6f} ll={ll:.6f} "
              f"auc={auc:.6f}", flush=True)
    return {"name": name, "parts": parts, "families": families,
            "n_features": n_features, "runs": scores,
            "mean_comp": float(np.mean([s["comp"] for s in scores]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", default="outputs/v6_ablation.json")
    args = ap.parse_args()

    _, _, y, _, _, _ = P.build_features(level=1)
    y = np.asarray(y).astype(int)

    results = []
    for name, parts, families in VARIANTS:
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        r = run_variant(name, parts, families, y, args.seeds, args.folds)
        r["seconds"] = round(time.time() - t0, 1)
        results.append(r)
        print(f"{name:16s} n={r['n_features']:5d} mean comp={r['mean_comp']:.6f} "
              f"({r['seconds']:.0f}s)\n", flush=True)

    base = next((r for r in results if r["name"] == "base"), None)
    print("\n=== v6 ablation (lower comp is better) ===")
    for r in sorted(results, key=lambda r: r["mean_comp"]):
        delta = "" if base is None else f"  {r['mean_comp'] - base['mean_comp']:+.6f}"
        print(f"  {r['name']:16s} n={r['n_features']:5d} "
              f"comp={r['mean_comp']:.6f}{delta}")
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
