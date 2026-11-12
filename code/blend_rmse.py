"""
Blend models by directly minimising the leaderboard metric (1 - RMSE).

The public board is reproduced almost exactly by `1 - RMSE` on OOF
predictions, so model combination should minimise squared error too.  The
existing `blend.py` fits a *logistic* stack, which optimises logloss and is
therefore mis-specified here.

Three combiners are compared, each scored with an outer 5-fold split so the
number reported is honest (the weights are never fitted on the row they are
scored on):

  prob   p = sum_i w_i * p_i                       (w on the simplex)
  logit  p = sigmoid(sum_i w_i * logit(p_i) + b)   (geometric mean + bias)
  lin    p = sum_i w_i * p_i + b                   (unconstrained, + bias)

Usage
-----
    python code/blend_rmse.py --runs hgbreg_v3 lgbreg_v3 catreg_v3 --tag rmse
    python code/blend_rmse.py --runs ... --tag final --write
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

import pipeline as P


def safe_clip(p, eps=5e-4):
    """Keep every prediction strictly inside (0, 1).

    Under 1-RMSE the clip is free, and it removes the one failure mode that
    would be catastrophic if the board metric were log-like for any row.
    """
    return np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)


def to_logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def load_runs(tags, out_dir=None):
    out_dir = Path(out_dir) if out_dir else P.OUT_DIR
    oofs, tests = [], []
    for t in tags:
        z = np.load(out_dir / f"cv_{t}.npz")
        oofs.append(z["oof"])
        tests.append(z["test"])
        print(f"  {t:18s} 1-rmse={P.lb_metric(_Y, z['oof']):.5f}")
    return np.array(oofs), np.array(tests)


def _fit_simplex_exact(A: np.ndarray) -> np.ndarray:
    """Exact simplex least squares: min ||A w||^2 s.t. w >= 0, 1'w = 1.

    The optimum of a convex QP over the simplex lies on a face of it, so
    enumerating the faces and keeping the best feasible solution is exact.
    """
    k = A.shape[1]
    G = A.T @ A
    best_w, best_val = None, np.inf
    for size in range(1, k + 1):
        for S in itertools.combinations(range(k), size):
            Gs = G[np.ix_(S, S)]
            kk = len(S)
            K = np.zeros((kk + 1, kk + 1))
            K[:kk, :kk] = Gs
            K[:kk, kk] = 1.0
            K[kk, :kk] = 1.0
            rhs = np.zeros(kk + 1)
            rhs[kk] = 1.0
            try:
                sol = np.linalg.solve(K, rhs)
            except np.linalg.LinAlgError:
                continue
            w_s = sol[:kk]
            if np.any(w_s < -1e-9):
                continue
            w_s = np.clip(w_s, 0.0, None)
            if w_s.sum() <= 0:
                continue
            w_s = w_s / w_s.sum()
            val = float(w_s @ Gs @ w_s)
            if val < best_val:
                best_val = val
                w = np.zeros(k)
                w[list(S)] = w_s
                best_w = w
    return best_w if best_w is not None else np.ones(k) / k


def _fit_simplex_nm(A: np.ndarray) -> np.ndarray:
    """Nelder-Mead fallback for member counts where face enumeration is slow."""
    k = A.shape[1]
    f = lambda w: float(np.mean((A @ w) ** 2))
    r = minimize(f, np.ones(k) / k, method="Nelder-Mead",
                 options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-15})
    w = np.abs(r.x)
    s = w.sum()
    return w / s if s > 0 else np.ones(k) / k


def fit_prob(Pmat, y):
    """Simplex weights in probability space (non-negative, sum to one).

    Solved exactly for the member counts this project uses: Nelder-Mead was
    used before, but it can collapse to all-zero weights - the objective then
    divides by zero and the optimiser dies - and it was slow enough to
    dominate a member search.  The exact solution is also reproducible.
    """
    A = np.asarray(Pmat, dtype=float) - np.asarray(y, dtype=float)[:, None]
    k = A.shape[1]
    if k == 1:
        return np.ones(1)
    if k <= 12:
        return _fit_simplex_exact(A)
    return _fit_simplex_nm(A)


def fit_logit(Z, y):
    """Weights + bias on the logit scale."""
    k = Z.shape[1]
    def f(th):
        w, b = th[:k], th[k]
        return np.mean((expit(Z @ w + b) - y) ** 2)
    r = minimize(f, np.r_[np.ones(k) / k, 0.0], method="Nelder-Mead",
                 options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-14})
    return r.x[:k], r.x[k]


def fit_lin(Pmat, y):
    """Unconstrained weights + bias in probability space (least squares)."""
    A = np.c_[Pmat, np.ones(len(Pmat))]
    th, *_ = np.linalg.lstsq(A, y, rcond=None)
    return th[:-1], th[-1]


def fit_gbm(Z, y, seed: int = 42):
    """Non-linear stack: small HistGB on the base-model logits."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    model = HistGradientBoostingRegressor(
        loss="squared_error", max_iter=300, learning_rate=0.05,
        max_leaf_nodes=8, min_samples_leaf=200, l2_regularization=1.0,
        early_stopping=True, validation_fraction=0.1, random_state=seed,
    )
    model.fit(Z, y.astype(float))
    return model


def choose_combiner(results: dict, margin: float = 0.00015) -> str:
    """Pick the combiner to ship, given its nested OOF scores.

    The board metric is 1-RMSE, so *higher is better*.  The combiners are
    ordered by how robust they are:

        prob  simplex weights in probability space - non-negative, no bias,
              cannot invert a model or push a probability out of range
        logit geometric mean of the members plus a bias
        lin   unconstrained weights plus a bias
        gbm   a second-level HistGB on the member logits - the most flexible,
              and the one most able to fit the meta-level noise

    We prefer the robust end of that list and only move to a more flexible
    combiner when it beats the robust one by more than the paired noise this
    harness can resolve.  The penalty is ``margin`` per complexity step, so
    ``gbm`` (three steps from ``prob``) has to win by more than
    ``3 * margin``.

    The comparison must be a *maximum* of ``score - penalty``: minimising it
    would reward the worst-scoring combiner, because the metric is one where
    higher is better.
    """
    order = ["prob", "logit", "lin", "gbm"]
    return max(order, key=lambda n: results[n] - margin * order.index(n))


def main():
    global _Y
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="blend_rmse")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--margin", type=float, default=0.00015,
                    help="prefer a more robust combiner when it is this close")
    ap.add_argument("--combiner", default="auto",
                    choices=["auto", "prob", "logit", "lin", "gbm"])
    ap.add_argument("--dir", default=str(P.OUT_DIR),
                    help="directory to read cv_<tag>.npz from (e.g. outputs_gpu)")
    args = ap.parse_args()

    _, _, y, _, _, _ = P.build_features(level=1)
    _Y = y
    print(f"loaded {len(args.runs)} runs:")
    oofs, tests = load_runs(args.runs, args.dir)

    Pm, Pt = oofs.T, tests.T          # (n, k)
    Zm, Zt = to_logit(Pm), to_logit(Pt)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=7)
    results = {}
    oof_by = {}

    for name in ["prob", "logit", "lin", "gbm"]:
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            if name == "prob":
                w = fit_prob(Pm[tr], y[tr])
                oof[va] = safe_clip(Pm[va] @ w)
            elif name == "logit":
                w, b = fit_logit(Zm[tr], y[tr])
                oof[va] = expit(Zm[va] @ w + b)
            elif name == "lin":
                w, b = fit_lin(Pm[tr], y[tr])
                oof[va] = safe_clip(Pm[va] @ w + b)
            else:
                m = fit_gbm(Zm[tr], y[tr])
                oof[va] = safe_clip(m.predict(Zm[va]))
        results[name] = P.lb_metric(y, oof)
        oof_by[name] = oof
        print(f"  {name:6s} nested 1-rmse={results[name]:.5f}")

    if args.combiner != "auto":
        best = args.combiner
    else:
        best = choose_combiner(results, args.margin)
    print(f"\nbest combiner: {best} (1-rmse={results[best]:.5f})")

    # refit the winner on all rows for the test prediction
    if best == "prob":
        w = fit_prob(Pm, y)
        test_pred = safe_clip(Pt @ w)
        params = {"weights": w.tolist()}
    elif best == "logit":
        w, b = fit_logit(Zm, y)
        test_pred = expit(Zt @ w + b)
        params = {"weights": w.tolist(), "bias": b}
    elif best == "gbm":
        m = fit_gbm(Zm, y)
        test_pred = safe_clip(m.predict(Zt))
        params = {"stack": "hgb-on-logits"}
    else:
        w, b = fit_lin(Pm, y)
        test_pred = safe_clip(Pt @ w + b)
        params = {"weights": w.tolist(), "bias": b}

    print("  params:", {k: (np.round(v, 4).tolist() if isinstance(v, list)
                        else (round(v, 4) if isinstance(v, (int, float, np.floating))
                              else v)) for k, v in params.items()})
    print(f"  test mean={test_pred.mean():.4f}")

    # save the OOF of the combiner we actually ship - not the last one
    # evaluated, which was previously what landed in the npz and made the
    # artefact disagree with its own metrics file.
    np.savez_compressed(P.OUT_DIR / f"cv_{args.tag}.npz", oof=oof_by[best], test=test_pred)
    (P.OUT_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(
        {"tag": args.tag, "combiner": best, "runs": args.runs,
         "one_minus_rmse": results[best], "all": results,
         "test_mean": float(test_pred.mean())}, indent=2))

    if args.write:
        _, test, sample = P.load_raw()
        # the saved test predictions are in Test.csv order - pass those ids so
        # write_submission can reorder them onto the SampleSubmission order and
        # fail loudly if the two ever disagree.
        out = P.ROOT / f"submission_{args.tag}.csv"
        P.write_submission(test["ID"].to_numpy(), test_pred, out,
                           sample_ids=sample["ID"].to_numpy())
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
