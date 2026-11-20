"""
Prototype: optimise the blend for the BOARD objective, not for log loss alone.

The board is 60% log loss + 40% ROC-AUC.  Every blend so far has been fitted
by least squares (the legacy 1-RMSE objective) or by log loss alone, so the
40% AUC term has never been optimised at all - and AUC is the component that
*rewards ranking*, which least squares actively destroys (it pushes the mean
toward the base rate and shrinks the spread).

This prototype fits simplex weights directly on

    comp(w) = 0.6 * LogLoss(y, P w) + 0.4 * (1 - ROC-AUC(y, P w))

with a derivative-free optimiser (the AUC term is a step function of w, so
gradients do not exist; the objective is cheap enough to evaluate exactly -
an AUC on 40k rows is a few milliseconds).

It also tries a rank-average ensemble (average the members' percentile ranks),
the classic AUC-robust combination, to see how much of the AUC headroom is
reachable without touching the weights.

Every number is nested: the weights are fitted on the training fold only and
scored on the held-out fold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import pipeline as P

MEMBERS = ["xgb_tuned_gpu_multi_s1337", "cat_tuned_f10",
           "cat_tuned_gpu_r3_c6000_s42", "xgb_tuned_gpu_multi_s2024"]


def board_obj(y, p, w_auc=0.4):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll = float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))
    auc = roc_auc_score(y, p)
    return 0.6 * ll + w_auc * (1 - auc)


def fit_board_simplex(Pm, y, w_auc=0.4, seed=0):
    """Simplex weights minimising the board objective (derivative-free)."""
    k = Pm.shape[1]
    y = np.asarray(y, dtype=float)

    def obj(w):
        w = np.clip(w, 0, None)
        s = w.sum()
        if s <= 0:
            return 10.0
        w = w / s
        return board_obj(y, Pm @ w, w_auc)

    rng = np.random.default_rng(seed)
    best = None
    for start in [np.ones(k) / k] + [rng.dirichlet(np.ones(k)) for _ in range(4)]:
        res = minimize(obj, start, method="Powell",
                       options={"maxiter": 20000, "xtol": 1e-4, "ftol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def fit_auc_simplex(Pm, y, seed=0):
    k = Pm.shape[1]
    y = np.asarray(y, dtype=float)

    def obj(w):
        w = np.clip(w, 0, None)
        s = w.sum()
        if s <= 0:
            return 10.0
        return 1.0 - roc_auc_score(y, Pm @ (w / s))

    rng = np.random.default_rng(seed)
    best = None
    for start in [np.ones(k) / k] + [rng.dirichlet(np.ones(k)) for _ in range(4)]:
        res = minimize(obj, start, method="Powell",
                       options={"maxiter": 20000, "xtol": 1e-4, "ftol": 1e-9})
        if best is None or res.fun < best.fun:
            best = res
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def main():
    _, _, y, _, _, _ = P.build_features(level=1)
    y = np.asarray(y).astype(int)
    oofs = [np.load(f"outputs/cv_{t}.npz")["oof"] for t in MEMBERS]
    Pm = np.array(oofs).T

    print("=== in-sample ceilings ===")
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "expcal", Path(__file__).with_name("exp_calibration.py"))
    expcal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(expcal)

    w_ls = BR.fit_prob(Pm, y)
    w_ll = expcal.fit_simplex_ll(Pm, y)
    w_bd = fit_board_simplex(Pm, y)
    w_auc = fit_auc_simplex(Pm, y)
    for name, w in [("least squares (shipped)", w_ls), ("log loss", w_ll),
                    ("board (LL+AUC)", w_bd), ("AUC only", w_auc)]:
        p = BR.safe_clip(Pm @ w)
        comp, ll, auc = P.comp_metric(y, p)
        print(f"  {name:22s} comp={comp:.6f} ll={ll:.6f} auc={auc:.6f} "
              f"w={np.round(w, 4)}")

    print("\n=== nested OOF (5 folds, weights fitted per fold) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    variants = {
        "least squares (shipped)": lambda tr: BR.fit_prob(Pm[tr], y[tr]),
        "log loss": lambda tr: expcal.fit_simplex_ll(Pm[tr], y[tr]),
        "board (LL+AUC)": lambda tr: fit_board_simplex(Pm[tr], y[tr]),
        "AUC only": lambda tr: fit_auc_simplex(Pm[tr], y[tr]),
    }
    for name, fit in variants.items():
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            w = fit(tr)
            oof[va] = BR.safe_clip(Pm[va] @ w)
        comp, ll, auc = P.comp_metric(y, oof)
        print(f"  {name:22s} comp={comp:.6f} ll={ll:.6f} auc={auc:.6f}")

    # rank-average ensemble (percentile ranks per fold, then average)
    oof = np.zeros(len(y))
    for tr, va in skf.split(Pm, y):
        parts = []
        for j in range(Pm.shape[1]):
            r = np.empty(len(tr))
            r[np.argsort(Pm[tr, j])] = np.arange(len(tr))
            r = (r + 0.5) / len(tr)
            # map the validation rows through the training distribution
            lo = np.searchsorted(np.sort(Pm[tr, j]), Pm[va, j], side="left")
            hi = np.searchsorted(np.sort(Pm[tr, j]), Pm[va, j], side="right")
            rv = (lo + hi) / 2.0 / len(tr)
            parts.append(rv)
        rank_mean = np.mean(parts, axis=0)
        # calibrate the rank mean back to probability scale (fit on train)
        base_tr = np.mean([np.searchsorted(np.sort(Pm[tr, j]), Pm[tr, j],
                                          side="left") / len(tr)
                           for j in range(Pm.shape[1])], axis=0)
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(max_iter=1000).fit(
            base_tr.reshape(-1, 1), y[tr])
        oof[va] = lr.predict_proba(rank_mean.reshape(-1, 1))[:, 1]
    comp, ll, auc = P.comp_metric(y, oof)
    print(f"  {'rank average + Platt':22s} comp={comp:.6f} ll={ll:.6f} auc={auc:.6f}")


if __name__ == "__main__":
    main()
