"""
Model wrappers: each returns a `fit_predict` callable compatible with
`pipeline.run_cv`.

Signature required by run_cv:
    fit_predict(X_tr, y_tr, X_va, y_va, X_te, fold) -> (p_va, p_te, info)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# LightGBM
# --------------------------------------------------------------------------- #
DEFAULT_LGB = dict(
    objective="binary",
    n_estimators=3000,
    learning_rate=0.03,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.7,
    reg_alpha=0.05,
    reg_lambda=1.0,
    max_bin=255,
    n_jobs=4,
    verbose=-1,
    random_state=42,
)


def lgb_fp(params: dict | None = None, cat_cols: list[str] | None = None,
           early_stopping: int = 100, seed: int = 42):
    import lightgbm as lgb

    p = dict(DEFAULT_LGB)
    p.update(params or {})
    p["random_state"] = seed

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = lgb.LGBMClassifier(**p)
        fit_kw = {}
        if cat_cols:
            fit_kw["categorical_feature"] = cat_cols
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            eval_metric="binary_logloss",
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
            **fit_kw,
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {"best_iter": int(model.best_iteration_)}

    return fp


# --------------------------------------------------------------------------- #
# CatBoost
# --------------------------------------------------------------------------- #
DEFAULT_CAT = dict(
    iterations=2000,
    learning_rate=0.05,
    depth=6,
    l2_leaf_reg=3.0,
    random_strength=1.0,
    bagging_temperature=1.0,
    border_count=128,
    loss_function="Logloss",
    eval_metric="Logloss",
    thread_count=4,
    verbose=False,
    allow_writing_files=False,
)


def cat_fp(params: dict | None = None, cat_cols: list[str] | None = None,
           early_stopping: int = 100, seed: int = 42):
    from catboost import CatBoostClassifier

    p = dict(DEFAULT_CAT)
    p.update(params or {})
    p["random_seed"] = seed

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = CatBoostClassifier(**p)
        model.fit(
            X_tr, y_tr,
            cat_features=cat_cols or [],
            eval_set=(X_va, y_va),
            early_stopping_rounds=early_stopping,
            verbose=False,
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {"best_iter": int(model.get_best_iteration())}

    return fp


# --------------------------------------------------------------------------- #
# XGBoost (CPU)
# --------------------------------------------------------------------------- #
DEFAULT_XGB = dict(
    objective="binary:logistic",
    n_estimators=1500,
    learning_rate=0.03,
    max_depth=6,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.7,
    reg_lambda=1.0,
    reg_alpha=0.05,
    tree_method="hist",
    early_stopping_rounds=100,
    n_jobs=4,
    random_state=42,
)


def xgb_fp(params: dict | None = None, early_stopping: int = 100, seed: int = 42):
    import xgboost as xgb

    p = dict(DEFAULT_XGB)
    p.update(params or {})
    p["random_state"] = seed

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = xgb.XGBClassifier(**p)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {}

    return fp


# --------------------------------------------------------------------------- #
# sklearn HistGradientBoosting (fast, different inductive bias)
# --------------------------------------------------------------------------- #
def hgb_fp(params: dict | None = None, cat_cols: list[str] | None = None,
           seed: int = 42):
    from sklearn.ensemble import HistGradientBoostingClassifier

    p = dict(
        max_iter=500,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    p.update(params or {})
    if cat_cols:
        # native categorical partitions instead of treating the codes as ordinal
        p["categorical_features"] = [str(c) for c in cat_cols]

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = HistGradientBoostingClassifier(**p)
        model.fit(X_tr, y_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {"n_iter": int(model.n_iter_)}

    return fp


# --------------------------------------------------------------------------- #
# Squared-error variants — the leaderboard metric is 1 - RMSE, so these
# optimise the scoring rule directly instead of logloss.
# --------------------------------------------------------------------------- #
def lgb_reg_fp(params: dict | None = None, cat_cols: list[str] | None = None,
               early_stopping: int = 100, seed: int = 42):
    import lightgbm as lgb

    p = dict(DEFAULT_LGB)
    p.update(objective="regression", metric="rmse")
    p.update(params or {})
    p["random_state"] = seed

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = lgb.LGBMRegressor(**p)
        fit_kw = {}
        if cat_cols:
            fit_kw["categorical_feature"] = cat_cols
        model.fit(
            X_tr, y_tr.astype(float),
            eval_set=[(X_va, y_va.astype(float))],
            callbacks=[lgb.early_stopping(early_stopping, verbose=False)],
            **fit_kw,
        )
        p_va = np.clip(model.predict(X_va), 0.0, 1.0)
        p_te = np.clip(model.predict(X_te), 0.0, 1.0)
        return p_va, p_te, {"best_iter": int(model.best_iteration_)}

    return fp


def cat_reg_fp(params: dict | None = None, cat_cols: list[str] | None = None,
               early_stopping: int = 100, seed: int = 42):
    from catboost import CatBoostRegressor

    p = dict(DEFAULT_CAT)
    p.update(loss_function="RMSE", eval_metric="RMSE")
    p.update(params or {})
    p["random_seed"] = seed

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = CatBoostRegressor(**p)
        model.fit(
            X_tr, y_tr.astype(float),
            cat_features=cat_cols or [],
            eval_set=(X_va, y_va.astype(float)),
            early_stopping_rounds=early_stopping,
            verbose=False,
        )
        p_va = np.clip(model.predict(X_va), 0.0, 1.0)
        p_te = np.clip(model.predict(X_te), 0.0, 1.0)
        return p_va, p_te, {"best_iter": int(model.get_best_iteration())}

    return fp


def hgb_reg_fp(params: dict | None = None, cat_cols: list[str] | None = None,
               seed: int = 42):
    from sklearn.ensemble import HistGradientBoostingRegressor

    p = dict(
        loss="squared_error",
        max_iter=500,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=40,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    p.update(params or {})
    if cat_cols:
        p["categorical_features"] = [str(c) for c in cat_cols]

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = HistGradientBoostingRegressor(**p)
        model.fit(X_tr, y_tr.astype(float))
        p_va = np.clip(model.predict(X_va), 0.0, 1.0)
        p_te = np.clip(model.predict(X_te), 0.0, 1.0)
        return p_va, p_te, {"n_iter": int(model.n_iter_)}

    return fp


# --------------------------------------------------------------------------- #
# MLP (neural net) — diversity source, needs scaled inputs
# --------------------------------------------------------------------------- #
def mlp_fp(params: dict | None = None, seed: int = 42):
    from sklearn.compose import TransformedTargetRegressor  # noqa: F401
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import QuantileTransformer

    p = dict(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        alpha=1e-3,
        batch_size=512,
        learning_rate_init=1e-3,
        max_iter=120,
        early_stopping=True,
        n_iter_no_change=10,
        validation_fraction=0.1,
        random_state=seed,
    )
    p.update(params or {})

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = make_pipeline(
            QuantileTransformer(n_quantiles=1000, output_distribution="normal",
                                subsample=50_000, random_state=seed),
            MLPClassifier(**p),
        )
        model.fit(X_tr, y_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {}

    return fp


# --------------------------------------------------------------------------- #
# Logistic regression on standardised features (calibrated diversity)
# --------------------------------------------------------------------------- #
def logreg_fp(C: float = 0.1, seed: int = 42):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, max_iter=2000, solver="lbfgs", random_state=seed),
        )
        model.fit(X_tr, y_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {}

    return fp
