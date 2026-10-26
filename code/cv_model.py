"""
Generic per-model CV runner producing honest OOF + test predictions.

Usage:
  python3 cv_model.py --model lgb --folds 5 --tag tuned
  python3 cv_model.py --model xgb --folds 3 --tag x3
  python3 cv_model.py --model cat --folds 5 --tag cat

Saves npz under /home/z/my-project/download/:
  cv_<tag>.npz  with keys: oof, pred_test, y, train_ids, test_ids
  cv_<tag>_params.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, "/home/z/my-project/scripts")
from fe import load_fe  # noqa: E402

warnings.filterwarnings("ignore")
SEED = 42
OUT = "/home/z/my-project/download"

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=["lgb", "xgb", "cat"])
parser.add_argument("--folds", type=int, default=5)
parser.add_argument("--tag", default=None)
parser.add_argument("--params", default=None, help="path to params json (lgb)")
args = parser.parse_args()

tag = args.tag or f"{args.model}_f{args.folds}"
t0 = time.time()

X, X_test, y, train_ids, test_ids = load_fe()
skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=SEED)

oof = np.zeros(len(X))
pred_test = np.zeros(len(X_test))
best_iters = []

if args.model == "lgb":
    import lightgbm as lgb
    params = {
        "objective": "binary", "metric": "binary_logloss", "verbosity": -1, "seed": SEED,
        "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 30,
        "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 5,
        "lambda_l2": 1.0,
    }
    if args.params:
        with open(args.params) as f:
            tuned = json.load(f)["params"]
        params.update(tuned)
    print(f"[lgb] params: {json.dumps(params)}")
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        dtr = lgb.Dataset(X.iloc[tr], label=y[tr])
        dva = lgb.Dataset(X.iloc[va], label=y[va])
        m = lgb.train(params, dtr, num_boost_round=2500, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(60, verbose=False), lgb.log_evaluation(0)])
        oof[va] = m.predict(X.iloc[va], num_iteration=m.best_iteration)
        pred_test += m.predict(X_test, num_iteration=m.best_iteration) / args.folds
        best_iters.append(m.best_iteration)
        ll = log_loss(y[va], np.clip(oof[va], 1e-7, 1 - 1e-7))
        print(f"  fold {fold}: ll={ll:.4f} auc={roc_auc_score(y[va], oof[va]):.4f} iter={m.best_iteration}")

elif args.model == "xgb":
    import xgboost as xgb
    params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 5,
        "subsample": 0.8, "colsample_bytree": 0.7, "reg_lambda": 1.0,
        "tree_method": "hist", "seed": SEED, "n_jobs": -1, "verbosity": 0,
    }
    print(f"[xgb] params: {json.dumps(params)}")
    dtest = xgb.DMatrix(X_test)
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        dtr = xgb.DMatrix(X.iloc[tr], label=y[tr])
        dva = xgb.DMatrix(X.iloc[va], label=y[va])
        m = xgb.train(params, dtr, num_boost_round=1200,
                      evals=[(dva, "valid")], early_stopping_rounds=40, verbose_eval=False)
        oof[va] = m.predict(dva, iteration_range=(0, m.best_iteration + 1))
        pred_test += m.predict(dtest, iteration_range=(0, m.best_iteration + 1)) / args.folds
        best_iters.append(m.best_iteration)
        ll = log_loss(y[va], np.clip(oof[va], 1e-7, 1 - 1e-7))
        print(f"  fold {fold}: ll={ll:.4f} auc={roc_auc_score(y[va], oof[va]):.4f} iter={m.best_iteration}")

elif args.model == "cat":
    from catboost import CatBoostClassifier, Pool
    params = dict(
        iterations=1100, learning_rate=0.07, depth=6, l2_leaf_reg=3.0,
        rsm=0.5,
        loss_function="Logloss", eval_metric="Logloss", random_seed=SEED,
        verbose=0, thread_count=2, bootstrap_type="Bernoulli", subsample=0.8,
        early_stopping_rounds=50, allow_writing_files=False,
    )
    print(f"[cat] params: {json.dumps(params)}")
    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        ptr = Pool(X.iloc[tr], label=y[tr])
        pva = Pool(X.iloc[va], label=y[va])
        m = CatBoostClassifier(**params)
        m.fit(ptr, eval_set=pva, use_best_model=True)
        oof[va] = m.predict_proba(pva)[:, 1]
        pred_test += m.predict_proba(X_test)[:, 1] / args.folds
        best_iters.append(m.get_best_iteration())
        ll = log_loss(y[va], np.clip(oof[va], 1e-7, 1 - 1e-7))
        print(f"  fold {fold}: ll={ll:.4f} auc={roc_auc_score(y[va], oof[va]):.4f} iter={m.get_best_iteration()}")

ll = log_loss(y, np.clip(oof, 1e-7, 1 - 1e-7))
auc = roc_auc_score(y, oof)
print(f"\n==> {tag} OOF: logloss={ll:.4f}  auc={auc:.4f}  ({time.time()-t0:.0f}s)")

np.savez_compressed(f"{OUT}/cv_{tag}.npz", oof=oof, pred_test=pred_test, y=y,
                    train_ids=train_ids.astype(str), test_ids=test_ids.astype(str))
with open(f"{OUT}/cv_{tag}_params.json", "w") as f:
    json.dump({"model": args.model, "folds": args.folds, "params_file": args.params,
               "oof_logloss": float(ll), "oof_auc": float(auc),
               "best_iters": best_iters}, f, indent=2)
print(f"Saved -> download/cv_{tag}.npz")
