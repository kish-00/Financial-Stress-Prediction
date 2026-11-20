"""
Optuna hyper-parameter search on the level-3 feature set.

Tunes on a stratified subsample (default 60%) with 3 folds and early stopping to
keep each trial cheap, then reports the best config.  The winning params are
evaluated on the full 5-fold CV by `exp.py`.

    python code/tune.py --model lgb --trials 20 --budget 2400
    python code/tune.py --model cat --trials 12 --budget 3600
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, train_test_split

import fev4
import models as M
import pipeline as P

optuna.logging.set_verbosity(optuna.logging.WARNING)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat", "hgb", "xgb"])
    ap.add_argument("--trials", type=int, default=15)
    ap.add_argument("--budget", type=int, default=2400, help="seconds")
    ap.add_argument("--subsample", type=float, default=0.6)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--metric", default="comp", choices=["rmse", "comp"],
                    help="selection objective: 'comp' = the board metric "
                         "0.6*LogLoss + 0.4*(1-AUC) (default, lower is "
                         "better); 'rmse' = the legacy 1-RMSE objective "
                         "rounds 4-10 tuned on, kept only to reproduce those "
                         "runs")
    ap.add_argument("--gpu", action="store_true",
                    help="use GPU model variants (XGBoost device=cuda, CatBoost GPU)")
    ap.add_argument("--space", choices=["baseline", "refine"], default="baseline",
                    help="search space: baseline = round-1 bounds, refine = extended bounds past where round 1 stopped")
    ap.add_argument("--families", nargs="*", default=[],
                    help="v4 feature families to include")
    args = ap.parse_args()

    if args.families:
        X, Xt, y, _, _, meta = fev4.build_features_v4(args.families, level=args.level)
    else:
        X, Xt, y, _, _, meta = P.build_features(level=args.level)
    cat_cols = meta["cat_cols"]
    if args.model == "cat":
        X = P.as_strings(X, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)

    if args.subsample < 1.0:
        Xs, _, ys, _ = train_test_split(
            X, y, train_size=args.subsample, stratify=y, random_state=P.SEED
        )
    else:
        Xs, ys = X, y
    X_dummy = Xs.iloc[:5]  # same feature space as Xs (test preds unused while tuning)
    print(f"tuning on {len(ys)} rows, {X.shape[1]} features", flush=True)

    t0 = time.time()
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=P.SEED)

    def objective(trial):
        if args.model == "lgb":
            params = dict(
                learning_rate=trial.suggest_float("learning_rate", 0.01, 0.06, log=True),
                num_leaves=trial.suggest_int("num_leaves", 16, 128, log=True),
                min_child_samples=trial.suggest_int("min_child_samples", 20, 200),
                subsample=trial.suggest_float("subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
                max_bin=trial.suggest_categorical("max_bin", [127, 255]),
                n_estimators=3000,
            )
        elif args.model == "xgb":
            if args.space == "refine":
                lr = trial.suggest_float("learning_rate", 0.005, 0.03, log=True)
                grow_policy = trial.suggest_categorical("grow_policy",
                                                        ["depthwise", "lossguide"])
                if grow_policy == "lossguide":
                    # leaf-wise trees: max_depth ignored, cap leaves instead
                    max_depth, max_leaves = 0, trial.suggest_int("max_leaves", 8, 48)
                else:
                    max_depth, max_leaves = trial.suggest_int("max_depth", 2, 4), None
                params = dict(
                    learning_rate=lr,
                    max_depth=max_depth,
                    min_child_weight=trial.suggest_int("min_child_weight", 3, 50, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 0.9),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.15, 0.5),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.01, 30.0, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                    grow_policy=grow_policy,
                    n_estimators=int(min(max(6000 * 0.0191 / lr, 1500), 6000)),
                    early_stopping_rounds=100,
                )
                if max_leaves is not None:
                    params["max_leaves"] = max_leaves
            else:
                params = dict(
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
                    max_depth=trial.suggest_int("max_depth", 3, 7),
                    min_child_weight=trial.suggest_int("min_child_weight", 5, 100, log=True),
                    subsample=trial.suggest_float("subsample", 0.6, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.01, 30.0, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
                    n_estimators=6000,
                    early_stopping_rounds=100,
                )
        elif args.model == "hgb":
            params = dict(
                learning_rate=trial.suggest_float("learning_rate", 0.008, 0.08, log=True),
                max_leaf_nodes=trial.suggest_int("max_leaf_nodes", 8, 63, log=True),
                min_samples_leaf=trial.suggest_int("min_samples_leaf", 20, 400),
                l2_regularization=trial.suggest_float("l2_regularization", 1e-3, 100.0, log=True),
                max_bins=trial.suggest_categorical("max_bins", [63, 127, 255]),
                max_features=trial.suggest_float("max_features", 0.3, 1.0),
                max_iter=1500,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=20,
            )
        else:  # catboost
            if args.space == "refine":
                lr = trial.suggest_float("learning_rate", 0.012, 0.04, log=True)
                params = dict(
                    learning_rate=lr,
                    depth=trial.suggest_int("depth", 3, 7),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 30.0, log=True),
                    random_strength=trial.suggest_float("random_strength", 2.0, 8.0),
                    bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
                    border_count=trial.suggest_categorical("border_count",
                                                           [128, 254]),
                    rsm=trial.suggest_float("rsm", 0.4, 0.8),
                    one_hot_max_size=trial.suggest_categorical("one_hot_max_size",
                                                               [16, 64, 255]),
                    boosting_type=trial.suggest_categorical("boosting_type",
                                                            ["Plain"]),
                    iterations=int(min(max(3000 * 0.0256 / lr, 2000), 5000)),
                )
            else:
                params = dict(
                    learning_rate=trial.suggest_float("learning_rate", 0.01, 0.07, log=True),
                    depth=trial.suggest_int("depth", 4, 10),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 30.0, log=True),
                    random_strength=trial.suggest_float("random_strength", 0.0, 5.0),
                    bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 2.0),
                    border_count=trial.suggest_categorical("border_count", [64, 128, 254]),
                    rsm=trial.suggest_float("rsm", 0.3, 1.0),
                    one_hot_max_size=trial.suggest_categorical("one_hot_max_size", [2, 16, 64]),
                    boosting_type=trial.suggest_categorical("boosting_type", ["Ordered", "Plain"]),
                    iterations=3000,
                )

        scores = []
        for tr, va in skf.split(Xs, ys):
            if args.model == "lgb":
                fp = M.lgb_fp(params, cat_cols=cat_cols, seed=P.SEED)
            elif args.model == "hgb":
                fp = M.hgb_fp(params, cat_cols=cat_cols, seed=P.SEED)
            elif args.model == "xgb":
                fp = M.xgb_fp(params, seed=P.SEED, gpu=args.gpu)
            elif args.gpu:
                fp = M.cat_gpu_fp(params, cat_cols=cat_cols, seed=P.SEED)
            else:
                fp = M.cat_fp(params, cat_cols=cat_cols, seed=P.SEED)
            p_va, _, _ = fp(Xs.iloc[tr], ys[tr], Xs.iloc[va], ys[va], X_dummy, 0)
            if args.metric == "rmse":
                # legacy objective, kept for reproducing the round-4/5 tuning
                # runs; the board metric is the default
                sc = 1.0 - P.lb_metric(ys[va], p_va)
            else:
                sc, _, _ = P.comp_metric(ys[va], p_va)
            scores.append(sc)
            if time.time() - t0 > args.budget:
                break
        return float(np.mean(scores))

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=args.trials, timeout=args.budget)

    n_complete = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    if n_complete == 0:
        raise SystemExit(f"no trials completed within {args.budget}s budget - "
                         f"check stderr above for per-trial errors")
    print(f"\nbest value: {study.best_value:.5f} ({n_complete}/{len(study.trials)} trials complete)")
    print(f"best params: {json.dumps(study.best_params, indent=2)}")

    # rebuild the full effective parameter set: best_params only holds the
    # suggested values; add back the fixed tree-count params the objective
    # applied on top (recomputed from the best learning_rate with the same
    # formulas used during the search)
    best = dict(study.best_params)
    lr = best["learning_rate"]
    if args.model == "xgb":
        if args.space == "refine":
            best["n_estimators"] = int(min(max(6000 * 0.0191 / lr, 1500), 6000))
        else:
            best["n_estimators"] = 6000
        best["early_stopping_rounds"] = 100
    else:  # catboost
        if args.space == "refine":
            best["iterations"] = int(min(max(3000 * 0.0256 / lr, 2000), 5000))
        else:
            best["iterations"] = 3000
    print(f"best effective params: {json.dumps(best, indent=2)}")
    suffix = ("_" + "_".join(args.families)) if args.families else ""
    suffix += "_gpu" if (args.gpu and args.model in ("xgb", "cat")) else ""
    if args.space == "refine":
        suffix += "_refine"
    out = P.OUT_DIR / f"best_params_{args.model}_v{args.level}{suffix}.json"
    out.write_text(json.dumps(best, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
