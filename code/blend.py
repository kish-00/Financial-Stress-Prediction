"""
Blend / stack the saved CV runs.

Usage
-----
    python code/blend.py --runs lgb_v3 cat_v3 --tag v4
    python code/blend.py --runs lgb_v3 cat_v3 hgb_v3 --method stack --tag v5

Methods
-------
prob    convex blend of probabilities (weights on a simplex, optimised for the
        competition metric 0.6*logloss + 0.4*(1-auc))
logit   convex blend in logit space
stack   logistic regression on the model logits, evaluated with an outer CV so
        the reported score is an honest out-of-sample estimate
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit as sp_logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import pipeline as P

OUT = P.OUT_DIR


def load_runs(names: list[str]):
    oofs, tests = [], []
    for n in names:
        f = OUT / f"cv_{n}.npz"
        if not f.exists():
            raise FileNotFoundError(f)
        z = np.load(f)
        oofs.append(z["oof"])
        tests.append(z["test"])
    return np.array(oofs), np.array(tests)


def to_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def blend_probs(mats: np.ndarray, w: np.ndarray) -> np.ndarray:
    return (mats * w[:, None]).sum(axis=0)


def blend_logits(mats: np.ndarray, w: np.ndarray) -> np.ndarray:
    return expit((to_logit(mats) * w[:, None]).sum(axis=0))


def search_weights(mats: np.ndarray, y: np.ndarray, mode: str = "logit",
                   n_restarts: int = 6, seed: int = P.SEED):
    """Optimise simplex weights for the competition metric."""
    k = mats.shape[0]
    fn = blend_logits if mode == "logit" else blend_probs

    def objective(w):
        w = np.abs(w)
        s = w.sum()
        if s == 0:
            return 9.9
        w = w / s
        sc, _, _ = P.comp_metric(y, fn(mats, w))
        return sc

    rng = np.random.default_rng(seed)
    best = (9.9, None)
    starts = [np.ones(k) / k] + [rng.dirichlet(np.ones(k)) for _ in range(n_restarts - 1)]
    for s0 in starts:
        res = minimize(objective, s0, method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-7})
        w = np.abs(res.x)
        if w.sum() > 0:
            w = w / w.sum()
            val = objective(w)
            if val < best[0]:
                best = (val, w)
    return best[1], best[0]


def nested_stack(oofs: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = P.SEED):
    """Logistic stack on logits with an outer CV -> honest score + test preds."""
    Z = to_logit(oofs).T  # (n_samples, n_models)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    coefs = []
    for tr, va in skf.split(Z, y):
        m = LogisticRegression(C=1.0, max_iter=2000)
        m.fit(Z[tr], y[tr])
        oof[va] = m.predict_proba(Z[va])[:, 1]
        coefs.append((m.coef_[0], m.intercept_[0]))
    return oof, coefs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--method", default="auto", choices=["auto", "prob", "logit", "stack"])
    ap.add_argument("--tag", default="blend")
    ap.add_argument("--write", action="store_true", help="write submission csv")
    args = ap.parse_args()

    oofs, tests = load_runs(args.runs)
    _, _, y, _, _, _ = P.build_features(level=1)
    print(f"loaded {len(args.runs)} runs: {args.runs}\n")

    results = {}
    for i, name in enumerate(args.runs):
        sc, ll, auc = P.comp_metric(y, oofs[i])
        results[name] = {"score": sc, "logloss": ll, "auc": auc}
        print(f"  {name:16s} score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}")

    # --- single-model best -------------------------------------------------- #
    best_single = min(results, key=lambda k: results[k]["score"])
    print(f"\nbest single model: {best_single} ({results[best_single]['score']:.5f})")

    # --- pairwise blends ---------------------------------------------------- #
    if len(args.runs) > 1:
        print("\npairwise logit blends (weight on first model):")
        for a, b in itertools.combinations(args.runs, 2):
            ia, ib = args.runs.index(a), args.runs.index(b)
            mats = oofs[[ia, ib]]
            w, val = search_weights(mats, y, "logit")
            print(f"  {a:14s} + {b:14s} w={w[0]:.3f}/{w[1]:.3f} score={val:.5f}")

    method = args.method
    if method == "auto":
        method = "stack" if len(args.runs) > 1 else "logit"

    if method == "stack":
        oof_stack, coefs = nested_stack(oofs, y)
        sc, ll, auc = P.comp_metric(y, oof_stack)
        print(f"\nnested logistic stack: score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}")
        for name, (c, b) in zip(args.runs, coefs):
            print(f"    {name:16s} coef={np.round(c, 4)} intercept={b:.4f}")
        # full-data stack for the test predictions
        Z = to_logit(oofs).T
        Zt = to_logit(tests).T
        m = LogisticRegression(C=1.0, max_iter=2000)
        m.fit(Z, y)
        test_pred = m.predict_proba(Zt)[:, 1]
        oof_pred = oof_stack
    else:
        w, val = search_weights(oofs, y, method)
        fn = blend_logits if method == "logit" else blend_probs
        oof_pred = fn(oofs, w)
        test_pred = fn(tests, w)
        sc, ll, auc = P.comp_metric(y, oof_pred)
        print(f"\n{method} blend weights={np.round(w, 4)} score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}")

    np.savez_compressed(OUT / f"cv_{args.tag}.npz", oof=oof_pred, test=test_pred)
    with open(OUT / f"metrics_{args.tag}.json", "w") as fh:
        json.dump({"tag": args.tag, "method": method, "runs": args.runs,
                   "score": sc, "logloss": ll, "auc": auc,
                   "components": results}, fh, indent=2)

    if args.write:
        _, _, sample = P.load_raw()
        P.write_submission(sample["ID"].to_numpy(), test_pred, P.ROOT / f"submission_{args.tag}.csv",
                           sample_ids=sample["ID"].to_numpy())


if __name__ == "__main__":
    main()
