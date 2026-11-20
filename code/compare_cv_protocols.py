"""
Is the temporal (leave-one-period-out) split genuinely harder than a random
split of the same size?

Round 11 finding: a single CatBoost member scores comp 0.171 under random
stratified CV but ~0.202 under leave-one-period-out.  That is a 0.03 gap -
five times the gap to the leaderboard leader - and it decides whether the
whole evaluation protocol (rounds 1-10) was measuring the right thing.

This script runs the SAME model under three protocols with the SAME number
of training rows, so the only thing that changes is *which* rows are held
out:

  random    stratified k-fold over all rows (what rounds 1-10 used)
  within    stratified k-fold *inside each period* (also mixes periods, but
            never holds out a whole period)
  lopo      hold out one whole period, train on the other three

Usage
-----
    python code/compare_cv_protocols.py --model lgb --folds 4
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

PARAM_FILES = {
    "cat": "best_params_cat_v3.json",
    "lgb": "best_params_lgb_v3.json",
    "hgb": "best_params_hgb_v3.json",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgb",
                    choices=["cat", "lgb", "hgb"])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--params", default=None)
    ap.add_argument("--iterations", type=int, default=None)
    args = ap.parse_args()

    params_path = args.params or str(P.OUT_DIR / PARAM_FILES[args.model])
    params = json.loads(Path(params_path).read_text())
    if args.iterations:
        params["iterations"] = args.iterations
        params["n_estimators"] = args.iterations

    X, Xt, y, _, _, meta = P.build_features(level=1)
    cat_cols = meta["cat_cols"] if isinstance(meta, dict) else []
    if args.model == "cat":
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
    print(f"model={args.model} features={X.shape[1]} params={params_path}",
          flush=True)

    per = P.period_index(len(y))

    def fit_predict_for(seed):
        if args.model == "cat":
            return M.cat_fp(params, cat_cols=cat_cols, seed=seed)
        if args.model == "lgb":
            return M.lgb_fp(params, cat_cols=None, seed=seed)
        return M.hgb_fp(params, cat_cols=cat_cols, seed=seed)

    results = {}

    # ------------------------------------------------------------ random
    t0 = time.time()
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                          random_state=args.seed)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        fp = fit_predict_for(args.seed + fold)
        p_va, _, info = fp(X.iloc[tr], y[tr], X.iloc[va], y[va], Xt, fold)
        oof[va] = p_va
        sc, ll, auc = P.comp_metric(y[va], p_va)
        print(f"  random fold {fold}: score={sc:.5f} logloss={ll:.5f} "
              f"auc={auc:.5f} {info} ({time.time() - t0:.0f}s)", flush=True)
    sc, ll, auc = P.comp_metric(y, oof)
    results["random"] = {"score": sc, "logloss": ll, "auc": auc, "oof": oof}
    print(f"[random] score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}", flush=True)

    # ----------------------------------------------------------- within
    # stratified k-fold inside each period: same periods in train and
    # validation, same training-set size as the random split
    t0 = time.time()
    oof = np.zeros(len(y))
    for k in range(P.N_PERIODS):
        idx = np.where(per == k)[0]
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                              random_state=args.seed + k)
        for fold, (tr, va) in enumerate(skf.split(idx, y[idx])):
            tr, va = idx[tr], idx[va]
            fp = fit_predict_for(args.seed + fold)
            p_va, _, info = fp(X.iloc[tr], y[tr], X.iloc[va], y[va], Xt, fold)
            oof[va] = p_va
        sc, ll, auc = P.comp_metric(y[idx], oof[idx])
        print(f"  within period {k + 1}: score={sc:.5f} logloss={ll:.5f} "
              f"auc={auc:.5f} ({time.time() - t0:.0f}s)", flush=True)
    sc, ll, auc = P.comp_metric(y, oof)
    results["within"] = {"score": sc, "logloss": ll, "auc": auc, "oof": oof}
    print(f"[within] score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}", flush=True)

    # ------------------------------------------------------------- lopo
    t0 = time.time()
    oof = np.zeros(len(y))
    for k in range(P.N_PERIODS):
        va = np.where(per == k)[0]
        tr = np.where(per != k)[0]
        fp = fit_predict_for(args.seed + k)
        p_va, _, info = fp(X.iloc[tr], y[tr], X.iloc[va], y[va], Xt, k)
        oof[va] = p_va
        sc, ll, auc = P.comp_metric(y[va], p_va)
        print(f"  lopo period {k + 1}: score={sc:.5f} logloss={ll:.5f} "
              f"auc={auc:.5f} {info} ({time.time() - t0:.0f}s)", flush=True)
    sc, ll, auc = P.comp_metric(y, oof)
    results["lopo"] = {"score": sc, "logloss": ll, "auc": auc, "oof": oof}
    print(f"[lopo] score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}", flush=True)

    print("\n=== summary (lower comp is better) ===")
    for k, v in results.items():
        print(f"  {k:8s} comp={v['score']:.6f} logloss={v['logloss']:.6f} "
              f"auc={v['auc']:.6f}")
    print(f"  lopo - random = {results['lopo']['score'] - results['random']['score']:+.6f}")
    print(f"  lopo - within = {results['lopo']['score'] - results['within']['score']:+.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
