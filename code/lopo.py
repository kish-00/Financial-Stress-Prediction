"""
Leave-one-period-out training for a single member.

Why
---
Train.csv is customer-major: 10,000 customers x 4 consecutive rows, one row
per period (`arpu` is constant inside each block of 4, and every period holds
exactly 10,000 rows and 1,500 positives).  Test.csv is the same 10,000
customers x 3 *future* rows, in the same customer order.

So the board's task is "train on the periods before P, predict period P".
Random StratifiedKFold - what every run in rounds 1-10 used - trains on a mix
of all four periods and predicts held-out rows of the same periods, so it
rewards period-specific structure that the board will not reward.  This
script trains the same model under leave-one-period-out and reports the board
metric per period, because the per-period spread of the shipped pipeline
(~0.0071) is larger than the whole gap to the leaderboard leader.

What it is not
--------------
The LOPO test prediction (the average of four fold models, each trained on
three periods) is a *different estimator* from the random-CV one, so it is a
candidate pipeline that has to be gated like any other, not a free upgrade.

Usage
-----
    python code/lopo.py --model cat --tag cat_tuned_f10_lopo \
        --params outputs/best_params_cat_v3.json --iterations 3000

    python code/lopo.py --model lgb --tag lgb_v3_lopo \
        --params outputs/best_params_lgb_v3.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import models as M
import pipeline as P

# the params files the shipped members were trained with
PARAM_FILES = {
    "cat": "best_params_cat_v3.json",
    "cat_gpu": "best_params_cat_v3_interact_gpu.json",
    "lgb": "best_params_lgb_v3.json",
    "xgb": "best_params_xgb_v3_interact_gpu.json",
    "hgb": "best_params_hgb_v3.json",
}


def make_fp(model: str, params: dict, cat_cols: list[str], seed: int):
    if model == "cat":
        return M.cat_fp(params, cat_cols=cat_cols, seed=seed)
    if model == "cat_gpu":
        return M.cat_gpu_fp(params, cat_cols=cat_cols, seed=seed)
    if model == "lgb":
        return M.lgb_fp(params, cat_cols=None, seed=seed)
    if model == "xgb":
        return M.xgb_fp(params, seed=seed)
    if model == "hgb":
        return M.hgb_fp(params, cat_cols=cat_cols, seed=seed)
    raise ValueError(f"unknown model {model}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cat",
                    choices=["cat", "cat_gpu", "lgb", "xgb", "hgb"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--params", default=None,
                    help="params json (default: the shipped member's file)")
    ap.add_argument("--iterations", type=int, default=None,
                    help="override the iterations / n_estimators")
    ap.add_argument("--families", nargs="*", default=[],
                    help="v4 feature families to include (default: v3)")
    ap.add_argument("--level", type=int, default=1)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--no-save", action="store_true")
    args = ap.parse_args()

    params_path = args.params or str(P.OUT_DIR / PARAM_FILES[args.model])
    params = json.loads(Path(params_path).read_text())
    if args.iterations:
        params["iterations"] = args.iterations
        params["n_estimators"] = args.iterations

    if args.families:
        import fev4
        X, Xt, y, _, _, meta = fev4.build_features_v4(args.families,
                                                       level=args.level)
        cat_cols = meta["cat_cols"]
    else:
        X, Xt, y, _, _, meta = P.build_features(level=args.level)
        cat_cols = meta["cat_cols"] if isinstance(meta, dict) else []
    print(f"model={args.model} families={args.families or 'v3'} "
          f"features={X.shape[1]} params={params_path}", flush=True)

    if args.model in ("cat", "cat_gpu"):
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)

    fp = make_fp(args.model, params, cat_cols, args.seed)
    t0 = time.time()
    res = P.run_lopo_cv(args.tag, fp, X, y, Xt, seed=args.seed,
                        save=not args.no_save)
    print(f"\n[{args.tag}] LOPO board score (comp) = {res['score']:.6f} "
          f"(logloss {res['logloss']:.6f}, auc {res['auc']:.6f}, "
          f"per-period spread {res['period_spread']:.6f}) "
          f"in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
