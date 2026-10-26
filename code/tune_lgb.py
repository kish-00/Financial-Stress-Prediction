"""
Step 3: Time-boxed Optuna tuning of LightGBM hyperparameters.
- 3-fold stratified CV on a 70% subsample for speed
- Median pruner kills bad trials after fold 1/2
- Hard wall-clock budget (default 500s)
Saves: download/lgb_best_params.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import numpy as np
import optuna
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss

sys.path.insert(0, "/home/z/my-project/scripts")
from fe import load_fe  # noqa: E402

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
BUDGET_S = float(__import__("os").environ.get("TUNE_BUDGET_S", "500"))
N_FOLDS = 3
SUBSAMPLE_FRAC = 0.7

t0 = time.time()
X, X_test, y, _, _ = load_fe()

# Subsample for speed (stratified)
rng = np.random.RandomState(SEED)
idx_pos = rng.choice(np.where(y == 1)[0], size=int(SUBSAMPLE_FRAC * (y == 1).sum()), replace=False)
idx_neg = rng.choice(np.where(y == 0)[0], size=int(SUBSAMPLE_FRAC * (y == 0).sum()), replace=False)
sub_idx = np.sort(np.r_[idx_pos, idx_neg])
Xs, ys = X.iloc[sub_idx].reset_index(drop=True), y[sub_idx]
print(f"Subsample: {Xs.shape[0]} rows ({SUBSAMPLE_FRAC:.0%}), {X.shape[1]} features")

skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
splits = list(skf.split(Xs, ys))

base_ll = None  # baseline reference for pruning context


def objective(trial: optuna.Trial) -> float:
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 128, log=True),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 200, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "bagging_freq": 5,
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-3, 10.0, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 10.0, log=True),
        "min_gain_to_split": trial.suggest_float("min_gain_to_split", 0.0, 0.3),
        "verbosity": -1,
        "seed": SEED,
    }
    fold_lls = []
    for fold, (tr, va) in enumerate(splits, 1):
        if time.time() - t0 > BUDGET_S:
            raise optuna.TrialPruned()
        dtr = lgb.Dataset(Xs.iloc[tr], label=ys[tr])
        dva = lgb.Dataset(Xs.iloc[va], label=ys[va])
        m = lgb.train(params, dtr, num_boost_round=1500,
                      valid_sets=[dva],
                      callbacks=[lgb.early_stopping(50, verbose=False),
                                 lgb.log_evaluation(0)])
        pred = m.predict(Xs.iloc[va], num_iteration=m.best_iteration)
        ll = log_loss(ys[va], np.clip(pred, 1e-7, 1 - 1e-7))
        fold_lls.append(ll)
        trial.report(np.mean(fold_lls), fold)
        if trial.should_prune():
            raise optuna.TrialPruned()
    return float(np.mean(fold_lls))


study = optuna.create_study(direction="minimize",
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=3,
                                                               n_warmup_steps=1))
try:
    study.optimize(objective, timeout=BUDGET_S, show_progress_bar=False)
except KeyboardInterrupt:
    pass

print(f"\nFinished {len(study.trials)} trials in {time.time()-t0:.0f}s")
completed = [t for t in study.trials if t.value is not None]
print("Top-5 trials:")
for t in sorted(completed, key=lambda t: t.value)[:5]:
    pr = {k: round(v, 5) for k, v in t.params.items()}
    print(f"    ll={t.value:.4f}  {pr}")

best = study.best_trial
best_params = {
    "objective": "binary", "metric": "binary_logloss",
    "verbosity": -1, "seed": SEED,
    **best.params,
}
print(f"\nBest logloss (3-fold, 70% subsample): {best.value:.4f}")
print("Best params:", json.dumps(best.params, indent=2))

with open("/home/z/my-project/download/lgb_best_params.json", "w") as f:
    json.dump({"cv_logloss_sub": best.value,
               "params": best.params,
               "n_trials": len(study.trials),
               "budget_s": BUDGET_S}, f, indent=2)
print("Saved -> download/lgb_best_params.json")
