"""
Blend models by directly minimising the board metric.

The board metric is the competition's multi-metric rule, Log Loss (60%) +
ROC-AUC (40%) (`P.comp_metric`), consumed by the selection code as
`P.board_score` = -comp_metric so that HIGHER is better everywhere.  Rounds
4-10 selected on `1 - RMSE`, which the round-11 level probes falsify -- see
`P.lb_metric` and `code/test_board_metric.py`.

The combiners' *weights* are still fitted by least squares: this module only
changes what it selects on.  A log-loss-fitted logistic stack on the member
logits is the natural next candidate under the board metric and is added as
`fit_logit_stack` (combiner name `stack`) once it has been gated.

Three combiners are compared, each scored with an outer 5-fold split so the
number reported is honest (the weights are never fitted on the row they are
scored on):

  prob   p = sum_i w_i * p_i                       (w on the simplex)
  logit  p = sigmoid(sum_i w_i * logit(p_i) + b)   (geometric mean + bias)
  lin    p = sum_i w_i * p_i + b                   (unconstrained, + bias)

`--calibrate` adds a post-processing stage on top of the winning combiner: a
degree-3 polynomial mapping the blend's prediction to the label, fitted on
the blend's out-of-fold base and applied to the test base.  `poly3_mean` also
shifts the prediction to the training base rate.  The OOF saved in the npz is
the *nested* calibrated one, so a downstream selection scores the calibrated
member with the same procedure the gate used.

Usage
-----
    python code/blend_rmse.py --runs hgbreg_v3 lgbreg_v3 catreg_v3 --tag rmse
    python code/blend_rmse.py --runs ... --tag final --write
    python code/blend_rmse.py --runs ... --tag final \
        --calibrate poly3_mean --write
    python code/blend_rmse.py --runs ... --tag final \
        --calibrate poly3_mean --selection-stage raw --write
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
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

import pipeline as P


def safe_clip(p, eps=5e-4):
    """Keep every prediction strictly inside (0, 1).

    Log loss is unbounded at 0 and 1, so a confident wrong prediction costs
    -log(eps) nats; the clip bounds that worst case.  The default (5e-4) is
    what rounds 4-10 shipped and is what makes the recorded artefacts
    reproducible -- re-tuning it under the board metric is a separate,
    gated change, not a silent edit here.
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
        print(f"  {t:18s} board_score={P.board_score(_Y, z['oof']):.5f}")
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


def fit_logit_stack(Z, y, C: float = 1.0):
    """Log-loss-fitted logistic stack on the member logits.

    The board metric is 60% log loss, so the meta-learner has to be fitted by
    log loss.  The `logit` combiner has the same functional form
    (sigmoid(sum w_i logit(p_i) + b)) but is fitted by *least squares* on the
    probability scale, which is the objective of the falsified legacy metric.
    This one is the correctly specified version of the same model.

    L2-regularised (the members are correlated at 0.99, so an unregularised
    fit is unstable) and fitted on the member logits, which keeps every
    member's contribution monotone in its own prediction.
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
    model.fit(Z, np.asarray(y).astype(int))
    return model


def choose_combiner(results: dict, margin: float = 0.003) -> str:
    """Pick the combiner to ship, given its nested OOF scores.

    Scores are ``P.board_score`` = -comp_metric, so *higher is better*.  The
    combiners are ordered by how robust they are:

        prob  simplex weights in probability space - non-negative, no bias,
              cannot invert a model or push a probability out of range
        stack logistic stack on the member logits, fitted by LOG LOSS - the
              same functional form as `logit`, fitted by the objective the
              board actually uses (added in round 11)
        logit geometric mean of the members plus a bias, fitted by least
              squares (the legacy, mis-specified objective)
        lin   unconstrained weights plus a bias
        gbm   a second-level HistGB on the member logits - the most flexible,
              and the one most able to fit the meta-level noise

    We prefer the robust end of that list and only move to a more flexible
    combiner when it beats the robust one by more than the paired noise this
    harness can resolve.  The penalty is ``margin`` per complexity step, so
    ``gbm`` (three steps from ``prob``) has to win by more than
    ``3 * margin``.

    The default margin was rescaled when the objective was reversed: 0.00015
    was the paired noise of the legacy 1-RMSE score, and board_score reacts
    to the same pipeline differences roughly 20x more strongly (the shipped
    poly3 stage moves 1-RMSE by 1.7e-5 and board_score by 3.7e-4), so 0.003
    is the same *intent* on the new scale.

    The comparison must be a *maximum* of ``score - penalty``: minimising it
    would reward the worst-scoring combiner, because the score is one where
    higher is better.
    """
    order = ["prob", "stack", "logit", "lin", "gbm"]
    available = [name for name in order if name in results]
    if not available:
        raise ValueError("no combiner scores to compare")
    return max(available,
               key=lambda n: results[n] - margin * available.index(n))


def choose_combiner_for_pipeline(calibrate: str, selection_stage: str,
                                 raw_scores: dict[str, float],
                                 calibrated_scores: dict[str, float] | None = None,
                                 combiner: str = "auto",
                                 margin: float = 0.003) -> str:
    """Choose the combiner that should ship for a whole pipeline, not just the base.

    The shipped artefact is *not* the raw blend when a calibration stage is
    selected: the calibrator changes the mapping from the members' predictions
    to the labels, and its effect is combiner-dependent.  Selecting on the raw
    scores can therefore ship the combiner that looked best before the stage
    that is actually part of the model.

    ``raw`` keeps the old behaviour for A/B tests.  ``calibrated`` is the
    production default: choose the winner of the nested, calibrated pipeline.
    """
    if combiner != "auto":
        return combiner
    use_calibrated = calibrate != "none" and selection_stage == "calibrated"
    if use_calibrated:
        if calibrated_scores is None:
            raise ValueError("calibrated selection asked for without scores")
        calibrated_scores = {k: calibrated_scores[k] for k in
                             ["prob", "stack", "logit", "lin", "gbm"]
                             if k in calibrated_scores}
        return choose_combiner(calibrated_scores, margin)
    return choose_combiner(raw_scores, margin)


# --------------------------------------------------------------------------- #
# calibration
#
# The blend is already the best achievable combination of the members, but a
# systematic distortion is left: the conditional mean the blend predicts is
# not quite the probability the board scores.  A degree-3 polynomial fitted
# on the blend's out-of-fold base removes it.
#
# The one thing that must not happen here is fitting the polynomial on the
# rows it is then scored on, so `nested_calibrated_oof` fits it on an *inner*
# CV of the outer training fold only.  Fitting it on the in-sample base looks
# identical and is not: it uses the same rows to decide the shape of the map
# that then scores them.
# --------------------------------------------------------------------------- #

def fit_poly_calibrator(base_oof: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Degree-3 polynomial mapping a blend prediction -> the label."""
    return np.polyfit(np.asarray(base_oof, dtype=float),
                      np.asarray(y, dtype=float), 3)


def apply_poly_calibrator(coef: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Push a blend prediction through the polynomial."""
    return np.polyval(coef, np.asarray(base, dtype=float))


def recenter_to_base_rate(p: np.ndarray, base_rate: float) -> np.ndarray:
    """Shift predictions so their mean matches the training base rate.

    A one-parameter affine stage.  It costs nothing under 1-RMSE and removes
    the mean drift the polynomial cannot see: the polynomial is centred on
    the rows it was fitted on, not on the rows it is applied to.
    """
    return np.asarray(p, dtype=float) + (base_rate - float(np.mean(p)))


def _combiner_base(Pm: np.ndarray, Zm: np.ndarray, y: np.ndarray, rows,
                   combiner: str, Pt: np.ndarray | None = None,
                   Zt: np.ndarray | None = None):
    """Base prediction of one combiner, fitted on `rows` and applied to all.

    The *inner* fold-local base for the calibrator is `[iva]` of a call with
    `rows=itr`, which never trained on those rows - that is what keeps the
    polynomial honest.

    When `Pt`/`Zt` are supplied, the same combiner is also applied to the test
    base and returned alongside.  That is what makes the recentering stage
    measurable: the shift it applies is a function of the *test* population's
    mean, so the OOF rows have to be shifted by the amount the stage will
    really shift the test rows by (see `nested_calibrated_oof`).
    """
    if combiner == "logit":
        w, b = fit_logit(Zm[rows], y[rows])
        val = expit(Zm @ w + b)
        tst = None if Pt is None else expit(Zt @ w + b)
    elif combiner == "stack":
        m = fit_logit_stack(Zm[rows], y[rows])
        val = m.predict_proba(Zm)[:, 1]
        tst = None if Pt is None else m.predict_proba(Zt)[:, 1]
    elif combiner == "gbm":
        m = fit_gbm(Zm[rows], y[rows])
        val = m.predict(Zm)
        tst = None if Pt is None else m.predict(Zt)
    elif combiner == "lin":
        w, b = fit_lin(Pm[rows], y[rows])
        val = Pm @ w + b
        tst = None if Pt is None else Pt @ w + b
    else:
        w = fit_prob(Pm[rows], y[rows])
        val = Pm @ w
        tst = None if Pt is None else Pt @ w
    return val, tst


def nested_calibrated_oof(Pm: np.ndarray, Pt: np.ndarray, y: np.ndarray,
                          seed: int, folds: int = 5, inner_folds: int = 5,
                          recenter: bool = True, combiner: str = "prob",
                          shift_mode: str = "test") -> np.ndarray:
    """Nested OOF of the *calibrated* blend - the number the gate must judge.

    Everything the calibrator sees is fitted inside the outer training fold:

      * the combiner's weights on the outer training rows
      * the polynomial on an inner CV of those rows, so its base is
        out-of-fold with respect to the weights too
      * the base-rate shift

    `shift_mode` decides where the base-rate shift comes from.  This is not a
    detail: it is the whole difference between measuring the stage and
    measuring nothing.

    "oof"   legacy behaviour - the shift is computed on the fold's own
            validation predictions.  On this project that shift is +0.000000,
            because the training rows are already calibrated at 0.15, so the
            stage is a no-op *in the evaluation*.  On the test rows the base
            mean is 0.1533, so the same code shifts them by -0.0033.  The
            gate was therefore scoring a stage that never ran.
    "test"  honest behaviour - the shift is the one the stage will actually
            apply to the test rows, `base_rate - mean(poly(base_test))`, and
            the same shift is applied to the OOF rows before they are scored.
            This is what the board sees.

    Only the base-rate constant comes from every training row, which is a
    scalar, not a fit.
    """
    y = np.asarray(y, dtype=float)
    base_rate = float(y.mean())
    Zm, Zt = to_logit(Pm), to_logit(Pt)
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(Pm, y):
        base_val, base_test = _combiner_base(Pm, Zm, y, tr, combiner, Pt, Zt)
        base_fit = np.zeros(len(tr))
        iskf = StratifiedKFold(n_splits=inner_folds, shuffle=True,
                                random_state=seed + 1)
        for itr, iva in iskf.split(Pm[tr], y[tr]):
            bfit, _ = _combiner_base(Pm[tr], to_logit(Pm[tr]), y[tr],
                                     itr, combiner)
            base_fit[iva] = bfit[iva]
        coef = fit_poly_calibrator(base_fit, y[tr])
        pv_val = apply_poly_calibrator(coef, base_val)[va]
        if recenter:
            if shift_mode == "test":
                shift = base_rate - float(
                    np.mean(apply_poly_calibrator(coef, base_test)))
                pv_val = pv_val + shift
            else:
                pv_val = recenter_to_base_rate(pv_val, base_rate)
        oof[va] = safe_clip(pv_val)
    return oof


def calibrate_pair(base_oof: np.ndarray, base_test: np.ndarray, y: np.ndarray,
                   recenter: bool = True):
    """Calibrate a fitted blend's all-rows base and its test base.

    Returns (coef, cal_test).  The polynomial is fitted on the OOF base and
    applied to the test base - the same "fit on OOF, predict test" rule the
    members themselves follow.  The recenter shift is computed on the
    *unclipped* calibrated test mean and the result is clipped afterwards.
    """
    y = np.asarray(y, dtype=float)
    coef = fit_poly_calibrator(base_oof, y)
    cal_test = apply_poly_calibrator(coef, base_test)
    if recenter:
        cal_test = recenter_to_base_rate(cal_test, float(y.mean()))
    return coef, safe_clip(cal_test)


def main():
    global _Y
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--tag", default="blend_rmse")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--margin", type=float, default=0.003,
                    help="prefer a more robust combiner when it is this close "
                         "(board_score units; the legacy 1-RMSE value was "
                         "0.00015)")
    ap.add_argument("--combiner", default="auto",
                    choices=["auto", "prob", "stack", "logit", "lin", "gbm"])
    ap.add_argument("--dir", default=str(P.OUT_DIR),
                    help="directory to read cv_<tag>.npz from (e.g. outputs_gpu)")
    ap.add_argument("--calibrate", default="none",
                    choices=["none", "poly3", "poly3_mean"],
                    help="post-process the blend's predictions with a degree-3 "
                         "polynomial fitted on its OOF base; poly3_mean also "
                         "recenters to the training base rate")
    ap.add_argument("--selection-stage", choices=["raw", "calibrated"],
                    default="calibrated",
                    help="choose the combiner on the raw pipeline (old "
                         "behaviour) or on the full calibrated pipeline "
                         "(production default)")
    ap.add_argument("--eval-shift", choices=["test", "oof"], default="test",
                    help="where the base-rate shift of the calibration stage "
                         "comes from when it is scored on OOF. 'test' (default) "
                         "uses the shift the stage really applies to the test "
                         "rows, which is the only way the stage is measured at "
                         "all; 'oof' reproduces the legacy numbers, where the "
                         "shift was +0.000000 and the stage was a no-op.")
    args = ap.parse_args()

    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()
    _Y = y
    print(f"loaded {len(args.runs)} runs:")
    oofs, tests = load_runs(args.runs, args.dir)

    Pm, Pt = oofs.T, tests.T          # (n, k)
    Zm, Zt = to_logit(Pm), to_logit(Pt)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=7)
    results = {}
    oof_by = {}

    for name in ["prob", "stack", "logit", "lin", "gbm"]:
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            if name == "prob":
                w = fit_prob(Pm[tr], y[tr])
                oof[va] = safe_clip(Pm[va] @ w)
            elif name == "stack":
                m = fit_logit_stack(Zm[tr], y[tr])
                oof[va] = safe_clip(m.predict_proba(Zm[va])[:, 1])
            elif name == "logit":
                w, b = fit_logit(Zm[tr], y[tr])
                oof[va] = expit(Zm[va] @ w + b)
            elif name == "lin":
                w, b = fit_lin(Pm[tr], y[tr])
                oof[va] = safe_clip(Pm[va] @ w + b)
            else:
                m = fit_gbm(Zm[tr], y[tr])
                oof[va] = safe_clip(m.predict(Zm[va]))
        results[name] = P.board_score(y, oof)
        oof_by[name] = oof
        print(f"  {name:6s} nested board_score={results[name]:.5f}")

    # ---------------------------------------------------------------- choice
    # If a calibration stage will ship, choose the combiner on the calibrated
    # pipeline.  The calibration maps the combiner's base onto the label and
    # changes its effect, so the raw winner is not necessarily the shipped
    # winner.  `--selection-stage raw` keeps the old behaviour for comparison.
    calibrated_scores = None
    if (args.calibrate != "none" and args.selection_stage == "calibrated"
            and args.combiner == "auto"):
        calibrated_scores = {}
        recenter = args.calibrate == "poly3_mean"
        print("\ncalibrated candidate combiners (nested, what ships):")
        for name in ["prob", "stack", "logit", "lin", "gbm"]:
            oof = nested_calibrated_oof(Pm, Pt, y, 7, folds=args.folds,
                                        recenter=recenter, combiner=name,
                                        shift_mode=args.eval_shift)
            calibrated_scores[name] = P.board_score(y, oof)
            print(f"  {name:6s} nested board_score={calibrated_scores[name]:.5f}")

    best = choose_combiner_for_pipeline(
        args.calibrate, args.selection_stage, results, calibrated_scores,
        combiner=args.combiner, margin=args.margin)
    if calibrated_scores is not None:
        print(f"\nbest combiner: {best} "
              f"(raw {results[best]:.5f}, calibrated {calibrated_scores[best]:.5f})")
    else:
        print(f"\nbest combiner: {best} (board_score={results[best]:.5f})")

    # refit the winner on all rows for the test prediction
    if best == "prob":
        w = fit_prob(Pm, y)
        test_pred = safe_clip(Pt @ w)
        params = {"weights": w.tolist()}
    elif best == "stack":
        m = fit_logit_stack(Zm, y)
        test_pred = safe_clip(m.predict_proba(Zt)[:, 1])
        params = {"stack": "logistic-on-logits",
                  "coef": m.coef_[0].tolist(), "intercept": float(m.intercept_[0])}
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

    # ------------------------------------------------------- calibration
    # Applied after the combiner is chosen, to the blend's own predictions:
    # no model changes, the output is merely projected back onto the labels.
    # The model input is the same base the combiner already produced, so only
    # its shape changes with the combiner.
    cal_info = {"mode": args.calibrate}
    ship_oof = oof_by[best]
    if args.calibrate != "none":
        recenter = args.calibrate == "poly3_mean"
        if best == "logit":
            base_oof, base_test = expit(Zm @ w + b), expit(Zt @ w + b)
        elif best == "stack":
            base_oof = m.predict_proba(Zm)[:, 1]
            base_test = m.predict_proba(Zt)[:, 1]
        elif best == "gbm":
            base_oof, base_test = m.predict(Zm), m.predict(Zt)
        elif best == "lin":
            base_oof, base_test = Pm @ w + b, Pt @ w + b
        else:
            base_oof, base_test = Pm @ w, Pt @ w

        coef, test_pred = calibrate_pair(base_oof, base_test, y,
                                         recenter=recenter)
        # the honest OOF for the member: nested, calibrated, same combiner
        ship_oof = nested_calibrated_oof(Pm, Pt, y, 7, folds=args.folds,
                                          recenter=recenter, combiner=best,
                                          shift_mode=args.eval_shift)
        legacy_oof = None
        if args.eval_shift == "test":
            # the legacy evaluation, kept for the record: it scored the stage
            # with a +0.000000 shift, i.e. it measured nothing
            legacy_oof = nested_calibrated_oof(Pm, Pt, y, 7, folds=args.folds,
                                               recenter=recenter,
                                               combiner=best,
                                               shift_mode="oof")
        sc, ll, auc = P.comp_metric(y, ship_oof)
        legacy_sc, legacy_ll, legacy_auc = (None, None, None) if legacy_oof is None \
            else P.comp_metric(y, legacy_oof)
        cal_info.update({
            "poly": [float(c) for c in coef],
            "recenter": recenter,
            "eval_shift": args.eval_shift,
            # primary: the board metric (comp = 0.6*LogLoss + 0.4*(1-AUC), lower is better)
            "board_comp": float(sc),
            "board_logloss": float(ll),
            "board_auc": float(auc),
            "board_score_uncalibrated": results[best],
            # legacy diagnostics from rounds 4-10, kept so the recorded
            # artefacts stay comparable across the objective reversal
            "oof_one_minus_rmse": float(P.lb_metric(y, ship_oof)),
            "legacy_oof_one_minus_rmse": (None if legacy_oof is None
                                          else float(P.lb_metric(y, legacy_oof))),
            "uncalibrated_one_minus_rmse": float(P.lb_metric(y, oof_by[best])),
        })
        print(f"  calibrated ({args.calibrate}): recenter={recenter} "
              f"poly={np.round(coef, 6).tolist()}")
        print(f"  nested calibrated OOF comp={sc:.6f} logloss={ll:.6f} auc={auc:.6f} "
              f"(combiner alone {results[best]:.6f}, shift={args.eval_shift})")
        if legacy_oof is not None:
            print(f"  legacy (shift=oof, no-op shift) comp={legacy_sc:.6f} "
                  f"logloss={legacy_ll:.6f} auc={legacy_auc:.6f}")
        print(f"  calibrated test mean={test_pred.mean():.4f}")

    # save the OOF of the combiner we actually ship - not the last one
    # evaluated, which was previously what landed in the npz and made the
    # artefact disagree with its own metrics file.
    #
    # `source` marks the run as a *blend output*, not a model.  Without it the
    # member-selection pool picks these up as if they were models: they score
    # higher than any single model (they are combinations of them), so the
    # greedy search starts from a blend and the "best single member" it reports
    # is really the blend being selected against itself.
    np.savez_compressed(P.OUT_DIR / f"cv_{args.tag}.npz", oof=ship_oof,
                         test=test_pred, source=np.array("blend_rmse"))
    (P.OUT_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(
        {"tag": args.tag, "combiner": best, "runs": args.runs,
         "board_score": results[best], "all": results,
         "selection_stage": args.selection_stage,
         "calibrated_candidate_scores": calibrated_scores,
         "calibrate": cal_info,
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
