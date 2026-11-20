"""
Prototype: does fitting the blend and its calibration by LOG LOSS beat the
legacy least-squares fits?

Rounds 4-10 fitted everything by least squares:

  * `fit_prob` solves min_w ||Pw - y||^2 over the simplex,
  * `fit_poly_calibrator` is `np.polyfit(base, y, 3)`,

because the objective was 1 - RMSE.  The board is 60% log loss, and the two
losses disagree about what a good fit is: least squares is dominated by the
big errors, log loss by the *confident* errors (a prediction of 0.01 on a
positive row costs 4.6 nats, and squared error barely notices).

This prototype measures, on the incumbent member set:

  * the nested OOF board score of every (combiner, calibrator) pair
  * the IN-SAMPLE ceiling of each stage (fit on all rows, score on all rows)
    -- an upper bound that says whether the stage has headroom at all

The in-sample numbers are optimistic by construction; they are only used to
decide which stage deserves a proper nested implementation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import pipeline as P

MEMBERS = ["xgb_tuned_gpu_multi_s1337", "cat_tuned_f10",
           "cat_tuned_gpu_r3_c6000_s42", "xgb_tuned_gpu_multi_s2024"]


def log_loss(y, p, eps=1e-7):
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def fit_simplex_ll(Pm, y, seed=0):
    """min_w mean LL(y, P w) over the simplex (the board's loss)."""
    k = Pm.shape[1]
    y = np.asarray(y, dtype=float)

    def obj(w):
        return log_loss(y, np.clip(Pm @ w, 1e-7, 1 - 1e-7))

    best = None
    rng = np.random.default_rng(seed)
    for start in [np.ones(k) / k] + [rng.dirichlet(np.ones(k)) for _ in range(3)]:
        res = minimize(obj, start, method="SLSQP",
                       bounds=[(0.0, 1.0)] * k,
                       constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0}],
                       options={"maxiter": 300, "ftol": 1e-12})
        if res.success and (best is None or res.fun < best.fun):
            best = res
    w = np.clip(best.x, 0, None)
    return w / w.sum()


def fit_logit_poly(base, y):
    """p -> expit(c0 + c1 p + c2 p^2 + c3 p^3), fitted by LOG LOSS."""
    y = np.asarray(y, dtype=float)
    b = np.asarray(base, dtype=float)
    V = np.column_stack([np.ones_like(b), b, b ** 2, b ** 3])

    def obj(c):
        return log_loss(y, expit(V @ c))

    res = minimize(obj, [0.0, 0.0, 0.0, 0.0], method="Nelder-Mead",
                   options={"maxiter": 20000, "xatol": 1e-10, "fatol": 1e-14})
    return res.x


def apply_logit_poly(c, base):
    b = np.asarray(base, dtype=float)
    V = np.column_stack([np.ones_like(b), b, b ** 2, b ** 3])
    return expit(V @ c)


def board(y, p):
    return P.board_score(y, p)


def main():
    _, _, y, _, _, _ = P.build_features(level=1)
    y = np.asarray(y).astype(int)
    oofs, tests = [], []
    for t in MEMBERS:
        z = np.load(f"outputs/cv_{t}.npz")
        oofs.append(z["oof"])
        tests.append(z["test"])
    Pm, Pt = np.array(oofs).T, np.array(tests).T

    print("=== in-sample ceilings (optimistic; headroom only) ===")
    # 1. combiner ceiling: LL-fitted simplex weights, scored in-sample
    w_ls = BR.fit_prob(Pm, y)
    w_ll = fit_simplex_ll(Pm, y)
    for name, w in [("prob (least squares)", w_ls), ("prob_ll (log loss)", w_ll)]:
        p = BR.safe_clip(Pm @ w)
        comp, ll, auc = P.comp_metric(y, p)
        print(f"  {name:22s} comp={comp:.6f} ll={ll:.6f} auc={auc:.6f} "
              f"w={np.round(w, 4)}")

    # 2. calibration ceiling: best map on the incumbent blend's OOF base
    base = BR.safe_clip(Pm @ w_ls)
    comp0, ll0, auc0 = P.comp_metric(y, base)
    print(f"  {'raw blend (LS weights)':22s} comp={comp0:.6f} ll={ll0:.6f} "
          f"auc={auc0:.6f}")
    coef_ls = BR.fit_poly_calibrator(base, y)
    p_ls = BR.safe_clip(BR.apply_poly_calibrator(coef_ls, base))
    comp_ls, ll_ls, auc_ls = P.comp_metric(y, p_ls)
    print(f"  {'+ poly3 (least squares)':22s} comp={comp_ls:.6f} ll={ll_ls:.6f} "
          f"auc={auc_ls:.6f}")
    c_ll = fit_logit_poly(base, y)
    p_ll = BR.safe_clip(apply_logit_poly(c_ll, base))
    comp_ll, ll_ll, auc_ll = P.comp_metric(y, p_ll)
    print(f"  {'+ poly3_logit (log loss)':22s} comp={comp_ll:.6f} ll={ll_ll:.6f} "
          f"auc={auc_ll:.6f}")
    # oracle: isotonic on the base (LL-optimal monotone map, approximated by
    # a binned lookup - upper bound for any monotone recalibration)
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(out_of_bounds="clip").fit(base, y)
    p_iso = BR.safe_clip(iso.predict(base))
    comp_iso, ll_iso, auc_iso = P.comp_metric(y, p_iso)
    print(f"  {'+ isotonic (in-sample)':22s} comp={comp_iso:.6f} ll={ll_iso:.6f} "
          f"auc={auc_iso:.6f}")

    print("\n=== nested OOF (honest; the number the gate judges) ===")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    variants = {}
    for name in ["prob", "stack"]:
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            if name == "prob":
                w = BR.fit_prob(Pm[tr], y[tr])
                oof[va] = BR.safe_clip(Pm[va] @ w)
            else:
                m = BR.fit_logit_stack(BR.to_logit(Pm[tr]), y[tr])
                oof[va] = m.predict_proba(BR.to_logit(Pm[va]))[:, 1]
        variants[name] = oof
    for name in ["prob_ll"]:
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            w = fit_simplex_ll(Pm[tr], y[tr])
            oof[va] = BR.safe_clip(Pm[va] @ w)
        variants[name] = oof

    for name, oof in variants.items():
        comp, ll, auc = P.comp_metric(y, oof)
        print(f"  {name:10s} raw          comp={comp:.6f} ll={ll:.6f} auc={auc:.6f}")
        # nested calibration: fit the calibrator on an inner CV of the fold
        for cal in ["ls", "logit"]:
            out = np.zeros(len(y))
            for tr, va in skf.split(Pm, y):
                base_fit = np.zeros(len(tr))
                iskf = StratifiedKFold(n_splits=5, shuffle=True, random_state=8)
                for itr, iva in iskf.split(Pm[tr], y[tr]):
                    if name == "prob":
                        w = BR.fit_prob(Pm[tr][itr], y[tr][itr])
                        base_fit[iva] = BR.safe_clip(Pm[tr][iva] @ w)
                    elif name == "prob_ll":
                        w = fit_simplex_ll(Pm[tr][itr], y[tr][itr])
                        base_fit[iva] = BR.safe_clip(Pm[tr][iva] @ w)
                    else:
                        m = BR.fit_logit_stack(BR.to_logit(Pm[tr][itr]), y[tr][itr])
                        base_fit[iva] = m.predict_proba(
                            BR.to_logit(Pm[tr][iva]))[:, 1]
                # base on the validation rows uses the outer-fold fit
                if name == "prob":
                    w = BR.fit_prob(Pm[tr], y[tr])
                    base_val = BR.safe_clip(Pm[va] @ w)
                elif name == "prob_ll":
                    w = fit_simplex_ll(Pm[tr], y[tr])
                    base_val = BR.safe_clip(Pm[va] @ w)
                else:
                    m = BR.fit_logit_stack(BR.to_logit(Pm[tr]), y[tr])
                    base_val = m.predict_proba(BR.to_logit(Pm[va]))[:, 1]
                if cal == "ls":
                    coef = BR.fit_poly_calibrator(base_fit, y[tr])
                    out[va] = BR.safe_clip(BR.apply_poly_calibrator(coef, base_val))
                else:
                    c = fit_logit_poly(base_fit, y[tr])
                    out[va] = BR.safe_clip(apply_logit_poly(c, base_val))
            comp, ll, auc = P.comp_metric(y, out)
            print(f"  {name:10s} + poly3_{cal:5s} comp={comp:.6f} ll={ll:.6f} "
                  f"auc={auc:.6f}")


if __name__ == "__main__":
    main()
