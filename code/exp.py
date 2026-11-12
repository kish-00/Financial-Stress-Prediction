"""
Generic experiment runner.

Examples
--------
    python code/exp.py --model lgb --level 1 --folds 5 --tag lgb_v1
    python code/exp.py --model lgb --level 2 --folds 5 --tag lgb_v2
    python code/exp.py --model cat --level 2 --folds 3 --tag cat_v2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import fev4
import models as M
import pipeline as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgb",
                    choices=["lgb", "cat", "xgb", "hgb", "logreg",
                             "lgbreg", "catreg", "hgbreg", "mlp", "gam", "mlpgpu", "xgbgpu", "catgpu"])
    ap.add_argument("--level", type=int, default=3, choices=[1, 2, 3])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--params", default=None, help="JSON file or inline JSON of model params")
    ap.add_argument("--families", nargs="*", default=[],
                    help="v4 feature families to include (e.g. interact)")
    ap.add_argument("--no-native-cats", action="store_true",
                    help="encode categoricals as integer codes instead of native splits")
    args = ap.parse_args()

    params = {}
    if args.params:
        p = Path(args.params)
        if p.exists():
            params = json.loads(p.read_text())
        else:
            params = json.loads(args.params)

    tag = args.tag or f"{args.model}_v{args.level}_f{args.folds}_s{args.seed}"
    print(f"=== {tag} ===", flush=True)

    if args.families:
        X, Xt, y, ids, tids, meta = fev4.build_features_v4(args.families, level=args.level)
    else:
        X, Xt, y, ids, tids, meta = P.build_features(level=args.level)
    print(f"features: {meta['n_features']} (num {len(meta['num_cols'])}, cat {len(meta['cat_cols'])})",
          flush=True)
    cat_cols = meta["cat_cols"]

    if args.model == "lgb":
        if args.no_native_cats:
            X = P.as_numeric(X, cat_cols)
            Xt = P.as_numeric(Xt, cat_cols)
            fp = M.lgb_fp(params, cat_cols=None, seed=args.seed)
        else:
            fp = M.lgb_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "cat":
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
        fp = M.cat_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "xgb":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.xgb_fp(params, seed=args.seed)
    elif args.model == "hgb":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.hgb_fp(params, cat_cols=None if args.no_native_cats else cat_cols,
                      seed=args.seed)
    elif args.model == "lgbreg":
        if args.no_native_cats:
            X = P.as_numeric(X, cat_cols)
            Xt = P.as_numeric(Xt, cat_cols)
            fp = M.lgb_reg_fp(params, cat_cols=None, seed=args.seed)
        else:
            fp = M.lgb_reg_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "catreg":
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
        fp = M.cat_reg_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "hgbreg":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.hgb_reg_fp(params, cat_cols=None if args.no_native_cats else cat_cols,
                          seed=args.seed)
    elif args.model == "mlpgpu":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.mlp_gpu_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "xgbgpu":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.xgb_fp(params, seed=args.seed, gpu=True)
    elif args.model == "catgpu":
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
        fp = M.cat_gpu_fp(params, cat_cols=cat_cols, seed=args.seed)
    elif args.model == "gam":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.gam_fp(params, seed=args.seed)
    elif args.model == "mlp":
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.mlp_fp(params, seed=args.seed)
    else:
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)
        fp = M.logreg_fp(seed=args.seed)

    res = P.run_cv(tag, fp, X, y, Xt, n_splits=args.folds, seed=args.seed)
    print(f"[{tag}] score={res['score']:.5f} logloss={res['logloss']:.5f} "
          f"auc={res['auc']:.5f} 1-rmse={res['lb']:.5f}")


if __name__ == "__main__":
    main()
