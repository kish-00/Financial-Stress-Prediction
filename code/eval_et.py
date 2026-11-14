"""
E2 — new model family probe: ExtraTreesRegressor / RandomForestRegressor
with squared-error (RMSE) objective, matching the leaderboard metric.

Same 1211 v3+interact feature set as the blend members, but a genuinely
different bias (bagged trees, no boosting). Screened at 5 folds seed 42;
promising members confirmed at 10 folds x seeds 42/1337.

Usage:
    python code/eval_et.py
    python code/eval_et.py --confirm
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev4
import models as M
import pipeline as P

SEEDS = [42, 1337]
N_SPLITS_SCREEN = 5
N_SPLITS_CONFIRM = 10


def et_regressor_fp(n_estimators: int = 1000, max_features=0.5,
                    min_samples_leaf: int = 20, seed: int = 42):
    from sklearn.ensemble import ExtraTreesRegressor

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = ExtraTreesRegressor(
            n_estimators=n_estimators, max_features=max_features,
            min_samples_leaf=min_samples_leaf, n_jobs=4, random_state=seed,
        )
        model.fit(X_tr, y_tr)
        p_va = np.clip(model.predict(X_va), 0.0, 1.0)
        p_te = np.clip(model.predict(X_te), 0.0, 1.0)
        return p_va, p_te, {"n_estimators": n_estimators}

    return fp


def rf_regressor_fp(n_estimators: int = 1000, max_features=0.5,
                    min_samples_leaf: int = 20, seed: int = 42):
    from sklearn.ensemble import RandomForestRegressor

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = RandomForestRegressor(
            n_estimators=n_estimators, max_features=max_features,
            min_samples_leaf=min_samples_leaf, n_jobs=4, random_state=seed,
        )
        model.fit(X_tr, y_tr)
        p_va = np.clip(model.predict(X_va), 0.0, 1.0)
        p_te = np.clip(model.predict(X_te), 0.0, 1.0)
        return p_va, p_te, {"n_estimators": n_estimators}

    return fp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm", action="store_true",
                    help="confirm screen winners at 10 folds x seeds 42/1337")
    args = ap.parse_args()

    X, Xt, y, _, _, meta = fev4.build_features_v4(["interact"], level=3)
    cat_cols = meta["cat_cols"]
    X = P.as_numeric(X, cat_cols)
    Xt = P.as_numeric(Xt, cat_cols)
    print(f"ET/RF screen: {X.shape[1]} numeric features, {len(y)} rows")

    variants = [
        ("et", et_regressor_fp(300, 0.5, 20)),
        ("et-leaf10", et_regressor_fp(300, 0.5, 10)),
        ("et-maxfeat0.7", et_regressor_fp(300, 0.7, 20)),
        ("rf", rf_regressor_fp(300, 0.5, 20)),
    ]

    results = []
    for name, fp in variants:
        t0 = time.time()
        res = P.run_cv(f"et_{name}_s42", fp, X, y, Xt,
                       n_splits=N_SPLITS_SCREEN, seed=42, save=False)
        results.append((name, res["lb"], time.time() - t0))
        print(f"{name:14s}: 1-rmse={res['lb']:.5f}  ({time.time()-t0:.0f}s)")

    results.sort(key=lambda r: -r[1])
    print(f"\nscreen winner: {results[0][0]} ({results[0][1]:.5f})")

    if args.confirm:
        name = results[0][0]
        fp = dict((n, f) for n, f in variants)[name]
        for seed in SEEDS:
            res = P.run_cv(f"et_{name}_confirm_s{seed}", fp, X, y, Xt,
                           n_splits=N_SPLITS_CONFIRM, seed=seed, save=False)
            print(f"confirm {name} seed={seed}: 1-rmse={res['lb']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
