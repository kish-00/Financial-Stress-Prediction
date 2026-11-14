"""
Feature-pruning ablation: does the model need all 1211 v3+interact features?

Builds the level-3 feature set + interact family, keeps only the top-N
features by LightGBM gain (outputs/top_feats.json), and scores CatBoost
(tuned round-1 params, iterations=800) with paired stratified CV.

Screen: N in {100, 200, 400, 800}, 5 folds, seed 42.
Confirm: best N at 10 folds, seeds 42/1337.

Purpose: (a) see whether score holds on a small feature set (new bias),
         (b) measure fold time vs feature count (decides if a CPU refine
         search becomes affordable).

Usage:
    python code/prune_ablate.py          # screen
    python code/prune_ablate.py --confirm 100 10
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev4
import models as M
import pipeline as P

TOP_FEATS = Path(P.OUT_DIR) / "top_feats.json"
TUNED_CAT = Path(P.OUT_DIR) / "best_params_cat_v3_interact_gpu.json"

SEEDS = [42, 1337]
N_SPLITS_SCREEN = 5
N_SPLITS_CONFIRM = 10
SCREEN_NS = [100, 200, 400, 800]


def build(families, level):
    X, Xt, y, _, _, meta = fev4.build_features_v4(families, level=level)
    cat_cols = set(meta["cat_cols"])
    return P.as_strings(X, cat_cols), P.as_strings(Xt, cat_cols), y, cat_cols


def load_top_features():
    d = json.loads(TOP_FEATS.read_text())
    # rank every feature by gain (descending); ties broken by name for stability
    return [f for f, _ in sorted(d["gain"].items(),
                                 key=lambda kv: (-kv[1], kv[0]))]


def score_n(X, Xt, y, cat_cols, top, n, seed, n_splits):
    feats = top[:n]
    missing = [f for f in feats if f not in X.columns]
    if missing:
        raise SystemExit(f"top features missing from frame: {missing[:5]}")
    Xs = X[feats]
    params = json.loads(TUNED_CAT.read_text())
    params["iterations"] = 800
    t0 = time.time()
    res = P.run_cv(
        f"prune_n{n}_s{seed}",
        M.cat_fp(params, cat_cols=[c for c in Xs.columns if c in cat_cols],
                 seed=seed),
        Xs, y, Xt[[c for c in feats if c in Xt.columns]],
        n_splits=n_splits, seed=seed, save=False,
    )
    per_fold = time.time() - t0
    return res["lb"], per_fold / n_splits


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", nargs=2, type=int, metavar=("N", "SEEDS"),
                    help="confirm N over N_SPLITS_CONFIRM folds for the listed seeds")
    args = ap.parse_args()

    X, Xt, y, cat_cols = build(["interact"], level=3)
    print(f"full frame: {X.shape[1]} features, {len(y)} rows, "
          f"{len(cat_cols)} categorical")
    top = load_top_features()
    print(f"top-features file has {len(top)} ranked entries")

    if args.confirm:
        n, nseed = args.confirm
        seeds = SEEDS[:nseed]
        results = []
        for seed in seeds:
            lb, _ = score_n(X, Xt, y, cat_cols, top, n, seed, N_SPLITS_CONFIRM)
            results.append(lb)
            print(f"confirm N={n} seed={seed}: 1-rmse={lb:.5f}")
        print(f"confirm N={n}: mean={float(np.mean(results)):.5f} "
              f"(per-seed: {[round(r, 5) for r in results]})")
        return 0

    print(f"\nscreen: N in {SCREEN_NS}, {N_SPLITS_SCREEN} folds, seed 42")
    results = []
    for n in SCREEN_NS:
        lb, spf = score_n(X, Xt, y, cat_cols, top, n, 42, N_SPLITS_SCREEN)
        results.append((n, lb, spf))
        print(f"N={n:4d}: 1-rmse={lb:.5f}  {spf:.1f}s/fold")
    best = min(results, key=lambda r: r[1])
    print(f"\nbest screen N={best[0]} (1-rmse={best[1]:.5f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
