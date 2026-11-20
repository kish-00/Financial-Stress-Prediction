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
    n_estimators=4000,
    learning_rate=0.02,
    max_depth=4,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_lambda=5.0,
    reg_alpha=0.1,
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
# GPU variants — only used from the Colab notebook (the dev box has no GPU).
# The scale kwargs do not change the model family, only the budget, so a
# CPU-only fallback runtime still finishes the job.
# --------------------------------------------------------------------------- #
def xgb_fp(params: dict | None = None, early_stopping: int = 100, seed: int = 42,
           gpu: bool = False, iterations_scale: float = 1.0):
    import xgboost as xgb

    p = dict(DEFAULT_XGB)
    p.update(params or {})
    p["random_state"] = seed
    p["n_estimators"] = max(200, int(p["n_estimators"] * iterations_scale))
    if gpu:
        p.update(device="cuda", tree_method="hist")

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        model = xgb.XGBClassifier(**p)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False,
        )
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        return p_va, p_te, {"best_ntree": model.best_iteration + 1,
                            "device": p.get("device"),
                            "tree_method": p.get("tree_method"),
                            "n_estimators": p.get("n_estimators")}

    return fp


def cat_gpu_fp(params: dict | None = None, cat_cols: list[str] | None = None,
               early_stopping: int = 100, seed: int = 42):
    """CatBoost on GPU.

    GPU restrictions that matter here: `rsm` is not supported for the RMSE
    objective on some builds and Ordered boosting is capped by dataset size, so
    the wrapper falls back to Plain / rsm=1.0 rather than failing the run.

    If the runtime has no usable CUDA device, every GPU attempt fails with a
    cuda_manager error, so the last candidate runs on CPU.  The notebook
    promises a CPU fallback, and without this the job runner dies on the
    first CatBoost job.
    """
    from catboost import CatBoostClassifier

    p = dict(DEFAULT_CAT)
    p.update(params or {})
    p["random_seed"] = seed
    p["task_type"] = "GPU"

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        cand = []
        if len(X_tr) <= 50_000:
            cand.append({})
        cand.append({"boosting_type": "Plain", "rsm": 1.0})
        if len(X_tr) > 50_000:
            cand.insert(0, {})
        # last resort: this runtime has no GPU (or it is unusable)
        cand.append({"task_type": "CPU", "rsm": 1.0})
        last_err = None
        for override in cand:
            q = dict(p)
            q.update(override)
            try:
                model = CatBoostClassifier(**q)
                model.fit(
                    X_tr, y_tr,
                    cat_features=cat_cols or [],
                    eval_set=(X_va, y_va),
                    early_stopping_rounds=early_stopping,
                    verbose=False,
                )
                p_va = model.predict_proba(X_va)[:, 1]
                p_te = model.predict_proba(X_te)[:, 1]
                return p_va, p_te, {"best_iter": int(model.get_best_iteration()),
                                    "fallback": str(override),
                                    "task_type": q["task_type"],
                                    "boosting_type": q.get("boosting_type"),
                                    "rsm": q.get("rsm")}
            except Exception as exc:  # pragma: no cover - defensive
                last_err = exc
                continue
        raise last_err

    return fp


def mlp_gpu_fp(params: dict | None = None, cat_cols: list[str] | None = None,
               seed: int = 42, device: str | None = None):
    """PyTorch MLP with categorical embeddings.

    Legacy member family: it was trained to minimise squared error on the
    predicted probability because rounds 4-10 believed the leaderboard metric
    was ``1 - RMSE``.  Round 11 showed the board is Log Loss 60% + ROC-AUC
    40%, so this objective no longer matches the competition and the family
    is not part of the current search.
    """
    import torch
    import torch.nn as nn

    p = dict(hidden=(512, 256, 128), dropout=0.15, lr=2e-3, weight_decay=1e-5,
             batch_size=4096, epochs=60, patience=8, emb_dim=8)
    p.update(params or {})
    cat_cols = list(cat_cols or [])
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)

    class Net(nn.Module):
        def __init__(self, n_num, cats):
            super().__init__()
            self.embs = nn.ModuleList([
                nn.Embedding(max(2, int(c)), p["emb_dim"]) for c in cats
            ])
            self.cat_sizes = cats
            d = n_num + p["emb_dim"] * len(cats)
            layers = []
            for h in p["hidden"]:
                layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(),
                           nn.Dropout(p["dropout"])]
                d = h
            layers += [nn.Linear(d, 1)]
            self.net = nn.Sequential(*layers)

        def forward(self, num, tab_cats):
            e = [emb(t) for emb, t in zip(self.embs, tab_cats)]
            x = torch.cat([num] + e, dim=1) if e else num
            return torch.sigmoid(self.net(x)).squeeze(-1)

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        num_cols = [c for c in X_tr.columns if c not in cat_cols]
        A = X_tr[num_cols].to_numpy(dtype=np.float32)
        B = X_va[num_cols].to_numpy(dtype=np.float32)
        C = X_te[num_cols].to_numpy(dtype=np.float32)
        A, B, C = (np.nan_to_num(v) for v in (A, B, C))
        mu, sd = A.mean(0), A.std(0) + 1e-6
        A, B, C = ((v - mu) / sd for v in (A, B, C))

        sizes = [int(X_tr[c].nunique()) + 1 for c in cat_cols]
        def tab(df):
            return [torch.from_numpy(df[c].to_numpy(dtype=np.int64)) for c in cat_cols]
        tA = [torch.from_numpy(A)] + tab(X_tr)
        m = [torch.from_numpy(B)] + tab(X_va)
        tC = [torch.from_numpy(C)] + tab(X_te)

        model = Net(A.shape[1], sizes).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=p["lr"],
                                weight_decay=p["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=p["epochs"])
        loss_fn = nn.MSELoss()
        yt = torch.from_numpy(y_tr.astype(np.float32)).to(dev)
        yv = torch.from_numpy(y_va.astype(np.float32)).to(dev)

        best_state, best_rmse, bad = None, np.inf, 0
        n = len(X_tr)
        for ep in range(p["epochs"]):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, p["batch_size"]):
                idx = perm[i: i + p["batch_size"]]
                xb = [t[idx].to(dev) for t in tA]
                opt.zero_grad()
                out = model(xb[0], xb[1:])
                loss = loss_fn(out, yt[idx])
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(m[0].to(dev), [c.to(dev) for c in m[1:]])
                r = float(torch.sqrt(((pv.cpu() - yv.cpu()) ** 2).mean()))
            if r < best_rmse - 1e-5:
                best_rmse, bad = r, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            sched.step()
            if bad >= p["patience"]:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            p_va = model(m[0].to(dev), [c.to(dev) for c in m[1:]]).cpu().numpy()
            p_te = model(tC[0].to(dev), [c.to(dev) for c in tC[1:]]).cpu().numpy()
        return (np.clip(p_va, 0, 1).astype(np.float64),
                np.clip(p_te, 0, 1).astype(np.float64),
                {"val_rmse": best_rmse, "epochs": ep + 1})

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
# Spline GAM on log-ratios — a smooth, additive model with a different bias
# from the tree ensembles.
# --------------------------------------------------------------------------- #
GAM_FEATURES = [
    "bal_r3_over_o3_log", "bal_r3_pct_change", "bal_r3_minus_o3", "bal_cv",
    "bal_min_r3_over_o3", "bal_slope", "bal_rel_slope", "bal_std6", "bal_min_mean_ratio",
    "inflow_r3_over_o3", "inflow_r3_pct_change", "outflow_r3_over_o3",
    "outflow_r3_pct_change", "inflow_r3_over_outflow_r3", "net_r3_over_o3",
    "net_r3_over_bal_r3", "net_r3_minus_o3", "runway_months_r3", "runway_change",
    "funds_cover_r3", "dep_r3_over_wd_r3", "dep_r3_over_o3", "wd_r3_over_o3",
    "inflow_value_6m_log1p", "outflow_value_6m_log1p", "net_flow_6m_log1p",
    "total_value_6m_log1p", "total_volume_6m_log1p", "bal_arpu_ratio",
    "net_flow_over_arpu", "arpu_over_total_value", "arpu_per_age",
    "inflow_outflow_ratio", "net_flow_over_bal", "monthly_volume_trend_ratio",
    "bal_outflow_cover", "x_90_d_activity_rate", "arpu", "age",
]


def gam_fp(params: dict | None = None, cat_cols: list[str] | None = None,
           seed: int = 42):
    """Generalized additive model: spline basis on log-ratios + logistic link."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer, StandardScaler

    p = dict(n_knots=5, degree=2, C=0.05, max_iter=3000, n_features=60)
    p.update(params or {})

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        cols = [c for c in GAM_FEATURES if c in X_tr.columns]
        if len(cols) < 5:
            raise ValueError("no GAM features available")
        cols = cols[: p["n_features"]]
        A = X_tr[cols].to_numpy(dtype=np.float64)
        B = X_va[cols].to_numpy(dtype=np.float64)
        C = X_te[cols].to_numpy(dtype=np.float64)
        # log-like transform keeps the spline basis stable on monetary features
        A, B, C = (np.arcsinh(np.nan_to_num(v)) for v in (A, B, C))
        model = make_pipeline(
            SplineTransformer(n_knots=p["n_knots"], degree=p["degree"],
                              extrapolation="linear", include_bias=False),
            StandardScaler(),
            LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=seed),
        )
        model.fit(A, y_tr)
        p_va = model.predict_proba(B)[:, 1]
        p_te = model.predict_proba(C)[:, 1]
        return p_va, p_te, {"n_gam_feats": len(cols)}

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
