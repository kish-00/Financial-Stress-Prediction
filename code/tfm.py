"""
Tabular foundation models and modern tabular DL, packaged as blend members.

Why these families
------------------
Every member in the current pool is a gradient-boosted tree variant, so their
residuals correlate at 0.986-0.995 and no re-blend of them can clear the ship
gate.  The research read-up (docs/TFM_MEMBERS.md) identified three model
families with a *different inductive bias*:

  tabicl   TabICLv2  (Inria, ICML 2026) - in-context learning over a
           pre-trained tabular transformer.  Pre-trained on 300-48K samples
           and 2-100 columns, which brackets this dataset (40K rows), and it
           needs no hyper-parameter search at all.
  tabpfn   TabPFN-3.5 (Prior Labs) - the same idea, no column limit
           (up to 20K features / 1M rows), with a regressor whose conditional
           mean is exactly what the 1-RMSE metric rewards.
  tabm     TabM (Yandex, ICLR 2025) - a parameter-efficient ensemble of MLPs.
           The previous MLP member scored 0.7167, but that was a plain
           PyTorch MLP; TabM/RealMLP are the recipes that actually match
           gradient boosting on tabular data.

All three expose the `fit_predict` signature required by `pipeline.run_cv`:

    fit_predict(X_tr, y_tr, X_va, y_va, X_te, fold) -> (p_va, p_te, info)

Rules note (verified against the challenge rules):
  * "The solution must use publicly-available, open-source packages only."
    -> tabicl / tabpfn / pytabkit are pip-installable and open source.
  * "You may use pretrained models as long as they are openly available to
    everyone."  -> the TabICL and TabPFN checkpoints are downloaded publicly
    from Hugging Face; this clause is what makes the two TFM members legal.
  * "You may use only the datasets provided for this challenge."  -> only
    Train.csv / Test.csv are used; no synthetic pretraining data is touched.
  * "Automated machine learning tools such as automl are not permitted."
    -> every model here is fitted explicitly; no AutoML framework is used.
  * local inference only: the hosted TabPFN API is not used.

Feature selection
-----------------
TabICLv2 is pre-trained on 2-100 columns and degrades beyond that, so the
members take the top-K columns by gain importance.  The ranking is fitted on
the *training fold only* (never on the validation or test rows), so the
reported CV numbers stay honest.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def stratified_subsample(y, n: int, seed: int) -> np.ndarray:
    """Indices of a class-balanced subsample of `y` (at most n rows)."""
    y = np.asarray(y)
    if n <= 0 or len(y) <= n:
        return np.arange(len(y))
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    n_pos = min(len(pos), int(round(n * len(pos) / len(y))))
    n_neg = min(len(neg), n - n_pos)
    n_pos = min(len(pos), n - n_neg)
    idx = np.concatenate([
        rng.choice(pos, size=n_pos, replace=False),
        rng.choice(neg, size=n_neg, replace=False),
    ])
    rng.shuffle(idx)
    return np.sort(idx)


def rank_features(X_tr: pd.DataFrame, y_tr: np.ndarray,
                  cat_cols: list[str] | None = None,
                  n_estimators: int = 400, seed: int = 42) -> list[str]:
    """Column names ordered by LightGBM gain importance.

    Fitted on the training fold only - the validation and test rows never
    influence the ranking, so a member that uses this ranking is still
    honestly out-of-fold.
    """
    import lightgbm as lgb

    cat_cols = [c for c in (cat_cols or []) if c in X_tr.columns]
    Xn = X_tr.copy()
    for c in cat_cols:
        Xn[c] = Xn[c].cat.codes.astype(np.int32)

    params = dict(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=40,
        colsample_bytree=0.8,
        subsample=0.8,
        subsample_freq=1,
        reg_lambda=1.0,
        n_jobs=4,
        verbose=-1,
        random_state=seed,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(Xn, y_tr, categorical_feature=cat_cols or None)
    gain = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(gain, kind="stable")[::-1]
    return [Xn.columns[i] for i in order]


def select_columns(X: pd.DataFrame, cols: list[str] | None) -> pd.DataFrame:
    """Slice a frame to `cols` (all columns when `cols` is None)."""
    if cols is None:
        return X
    return X.loc[:, [c for c in cols if c in X.columns]]


def _cat_positions(X: pd.DataFrame) -> list[int]:
    """Positional indices of the categorical columns of a frame."""
    return [i for i, c in enumerate(X.columns) if str(X[c].dtype) == "category"]


# --------------------------------------------------------------------------- #
# TabICLv2
# --------------------------------------------------------------------------- #
def tabicl_fp(n_features: int = 100, n_estimators: int = 8,
              task: str = "classify", seed: int = 42, device: str | None = None,
              max_context: int = 0, softmax_temperature: float = 0.9,
              outlier_threshold: float = 4.0,
              feat_shuffle_method: str = "latin",
              class_shuffle_method: str = "shift",
              cat_cols: list[str] | None = None,
              n_ranker_trees: int = 400):
    """TabICLv2 as a blend member.

    n_features   keep the top-K columns by fold-local gain (0 = keep all)
    task         "classify" (probabilities) or "regress" (conditional mean)
    max_context  subsample the in-context rows per fold (0 = use all); a
                 smaller context is also a cheap diversity lever
    """
    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        from tabicl import TabICLClassifier, TabICLRegressor

        cols = None
        if n_features and n_features > 0:
            cols = rank_features(X_tr, y_tr, cat_cols, n_ranker_trees,
                                 seed + fold)[:n_features]
            X_tr, X_va, X_te = (select_columns(d, cols) for d in (X_tr, X_va, X_te))

        if max_context and len(X_tr) > max_context:
            idx = stratified_subsample(y_tr, max_context, seed + fold)
            X_tr = X_tr.iloc[idx]
            y_tr = np.asarray(y_tr)[idx]

        common = dict(
            n_estimators=n_estimators,
            device=device,
            random_state=seed + fold,
            batch_size=min(n_estimators, 8),
        )

        if task == "regress":
            model = TabICLRegressor(
                feat_shuffle_method=feat_shuffle_method,
                outlier_threshold=outlier_threshold,
                **common,
            )
            model.fit(X_tr, np.asarray(y_tr, dtype=float))
            p_va = np.clip(np.asarray(model.predict(X_va), dtype=float), 0.0, 1.0)
            p_te = np.clip(np.asarray(model.predict(X_te), dtype=float), 0.0, 1.0)
        else:
            model = TabICLClassifier(
                feat_shuffle_method=feat_shuffle_method,
                class_shuffle_method=class_shuffle_method,
                outlier_threshold=outlier_threshold,
                softmax_temperature=softmax_temperature,
                **common,
            )
            model.fit(X_tr, np.asarray(y_tr))
            p_va = model.predict_proba(X_va)[:, 1]
            p_te = model.predict_proba(X_te)[:, 1]

        return (np.asarray(p_va, dtype=float),
                np.asarray(p_te, dtype=float),
                {"model": "tabicl", "task": task, "n_features": len(X_tr.columns),
                 "n_context": int(len(X_tr)), "n_estimators": n_estimators})

    return fp


# --------------------------------------------------------------------------- #
# TabPFN
# --------------------------------------------------------------------------- #
TABPFN_VERSIONS = ("V2", "V2_5", "V2_6", "V3", "V3_5", "V3_5_FAST")

# On CPU the 3.x checkpoints refuse more than 5000 samples; on a GPU they take
# up to 1M rows x 20K features.  The dev box has no GPU, so this is a real
# constraint for local smoke tests and a non-issue on Colab.
TABPFN_CPU_MAX_ROWS = 5000

# TabPFN 10.x gates the weights behind a one-time licence acceptance: the
# download needs a Prior Labs account and a `TABPFN_TOKEN` API key.  The
# challenge rules say "You may only use tools available to everyone i.e. no
# paid services or free trials that require a credit card", and the hosted
# TabPFN API is the same gate in a different place.  So the TabPFN member is
# NOT used for this competition; the wrapper stays here because the
# investigation is worth keeping, but it refuses to run without a token.
TABPFN_TOKEN_ENV = "TABPFN_TOKEN"


def tabpfn_available() -> bool:
    """True when the TabPFN weights can actually be fetched."""
    import os
    return bool(os.environ.get(TABPFN_TOKEN_ENV))


def tabpfn_fp(n_features: int = 500, n_estimators: int = 4,
              version: str = "V3_5_FAST", task: str = "classify",
              seed: int = 42, device: str | None = None, max_context: int = 0,
              fit_mode: str = "fit_with_cache",
              ignore_pretraining_limits: bool = False,
              cat_cols: list[str] | None = None,
              n_ranker_trees: int = 400):
    """TabPFN as a blend member.

    version  one of V2 / V2_5 / V2_6 / V3 / V3_5 / V3_5_FAST
             (V3_5_FAST is the cheap default; V3_5 is the strongest)
    task     "classify" or "regress" - the regressor estimates the conditional
             mean directly, which is the quantity 1 - RMSE scores
    """
    if version not in TABPFN_VERSIONS:
        raise ValueError(f"unknown TabPFN version {version!r}; "
                         f"expected one of {TABPFN_VERSIONS}")
    if not tabpfn_available():
        raise RuntimeError(
            "TabPFN is not used in this competition: its weights are behind a "
            "one-time licence acceptance that needs a Prior Labs account and a "
            f"{TABPFN_TOKEN_ENV} API key, and the challenge rules allow only "
            "tools that are available to everyone (no account-gated or paid "
            "services).  Use the TabICLv2 member instead - it is fully "
            "open source and its checkpoint downloads without a gate."
        )

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.constants import ModelVersion

        cols = None
        if n_features and n_features > 0:
            cols = rank_features(X_tr, y_tr, cat_cols, n_ranker_trees,
                                 seed + fold)[:n_features]
            X_tr, X_va, X_te = (select_columns(d, cols) for d in (X_tr, X_va, X_te))

        if max_context and len(X_tr) > max_context:
            idx = stratified_subsample(y_tr, max_context, seed + fold)
            X_tr = X_tr.iloc[idx]
            y_tr = np.asarray(y_tr)[idx]

        dev = device
        if dev is None:
            import torch
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        if dev == "cpu" and len(X_tr) > TABPFN_CPU_MAX_ROWS and \
                version in ("V3", "V3_5", "V3_5_FAST"):
            raise RuntimeError(
                f"TabPFN-{version} on CPU supports at most "
                f"{TABPFN_CPU_MAX_ROWS} context rows, got {len(X_tr)}. "
                f"Run this member on a GPU runtime (Colab) or lower --max-context.")

        ver = getattr(ModelVersion, version)
        if task == "regress":
            model = TabPFNRegressor.create_default_for_version(ver)
        else:
            model = TabPFNClassifier.create_default_for_version(ver)
        model.set_params(
            n_estimators=n_estimators,
            device=dev,
            random_state=seed + fold,
            fit_mode=fit_mode,
            ignore_pretraining_limits=ignore_pretraining_limits,
        )

        cat_idx = _cat_positions(X_tr)
        if cat_idx:
            model.set_params(categorical_features_indices=cat_idx)

        if task == "regress":
            model.fit(X_tr, np.asarray(y_tr, dtype=float))
            p_va = np.clip(np.asarray(model.predict(X_va), dtype=float), 0.0, 1.0)
            p_te = np.clip(np.asarray(model.predict(X_te), dtype=float), 0.0, 1.0)
        else:
            model.fit(X_tr, np.asarray(y_tr))
            p_va = model.predict_proba(X_va)[:, 1]
            p_te = model.predict_proba(X_te)[:, 1]

        return (np.asarray(p_va, dtype=float),
                np.asarray(p_te, dtype=float),
                {"model": "tabpfn", "task": task, "version": version,
                 "n_features": len(X_tr.columns), "n_context": int(len(X_tr)),
                 "n_estimators": n_estimators, "device": dev})

    return fp


# --------------------------------------------------------------------------- #
# TabM / RealMLP (pytabkit)
# --------------------------------------------------------------------------- #
def tabm_fp(params: dict | None = None, cat_cols: list[str] | None = None,
            seed: int = 42, device: str | None = None, task: str = "classify",
            arch: str = "tabm", n_threads: int = 4,
            n_features: int = 0, n_ranker_trees: int = 400):
    """TabM / RealMLP as a blend member.

    Unlike the foundation models this one is *trained* on the data, so it
    follows the fold structure of `run_cv` exactly.  The regressor variant
    minimises squared error, i.e. it optimises the leaderboard metric
    directly.

    arch   "tabm" (parameter-efficient ensemble of MLPs) or "realmlp"
    """
    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        if arch == "tabm":
            from pytabkit import TabM_D_Classifier, TabM_D_Regressor
            cls = TabM_D_Regressor if task == "regress" else TabM_D_Classifier
        elif arch == "realmlp":
            from pytabkit import RealMLP_TD_Classifier, RealMLP_TD_Regressor
            cls = RealMLP_TD_Regressor if task == "regress" else RealMLP_TD_Classifier
        else:
            raise ValueError(f"unknown arch {arch!r}")

        cols = None
        if n_features and n_features > 0:
            cols = rank_features(X_tr, y_tr, cat_cols, n_ranker_trees,
                                 seed + fold)[:n_features]
            X_tr, X_va, X_te = (select_columns(d, cols) for d in (X_tr, X_va, X_te))

        p = dict(params or {})
        p.setdefault("n_threads", n_threads)
        model = cls(device=device, random_state=seed + fold, **p)

        if task == "regress":
            model.fit(X_tr, np.asarray(y_tr, dtype=float))
            p_va = np.clip(np.asarray(model.predict(X_va), dtype=float), 0.0, 1.0)
            p_te = np.clip(np.asarray(model.predict(X_te), dtype=float), 0.0, 1.0)
        else:
            model.fit(X_tr, np.asarray(y_tr))
            p_va = model.predict_proba(X_va)[:, 1]
            p_te = model.predict_proba(X_te)[:, 1]

        return (np.asarray(p_va, dtype=float),
                np.asarray(p_te, dtype=float),
                {"model": arch, "task": task, "n_features": len(X_tr.columns)})

    return fp


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #
def make_fp(model: str, task: str = "classify", seed: int = 42,
            cat_cols: list[str] | None = None, **kwargs):
    """Build a fit_predict for one of the new member families."""
    model = model.lower()
    if model == "tabicl":
        return tabicl_fp(task=task, seed=seed, cat_cols=cat_cols, **kwargs)
    if model == "tabpfn":
        return tabpfn_fp(task=task, seed=seed, cat_cols=cat_cols, **kwargs)
    if model == "tabm":
        return tabm_fp(task=task, seed=seed, cat_cols=cat_cols, **kwargs)
    if model == "realmlp":
        return tabm_fp(task=task, seed=seed, cat_cols=cat_cols, arch="realmlp",
                       **kwargs)
    raise ValueError(f"unknown model {model!r}; expected tabicl/tabpfn/tabm/realmlp")
