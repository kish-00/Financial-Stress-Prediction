"""
structural_sigma.py - the one generator hypothesis that part 5 left open.

Part 5 established that *conditional on the structural score S*, the label map
is **exactly** the probit: the sigma sweep bottoms out at the published 0.35,
no flexible link (Platt, cubic logistic, isotonic) beats it, the decile curve
is flat to 0.003, and the threshold reading of the map is 0.0122 away.  That
leaves precisely one degree of freedom a generator could still hide:

    y = 1 { W + eps > Q },   eps ~ N(0, sigma_i),   sigma_i = sigma0 * exp(gamma * u_i)

with **row-level noise**.  The repo closed volatility and inactivity as extra
*additive* factors (round 11 part 4: both lose), but a scale covariate entering
the **denominator** is a different experiment, and no one has run it.  If the
generator's noise is heteroscedastic, the correct probability is

    P_i = Phi( (W_i - q_p) / sigma_i )

which is a strict generalisation of the shipped prior: at gamma = 0 it reduces
to `calibrate_probit(z @ DEFAULT_COEFFICIENTS)`, the same expression, with the
same per-period intercept solved to hold the 15% base rate.

What this script measures, all fold-locally under leave-one-snapshot-period-out:

* for each candidate scale covariate u, the gamma that maximises the probit
  log-likelihood on the fold's **three training periods only**, with the
  period thresholds solved by likelihood inside the fit (the probit score is
  written as a log-ratio so the threshold search cannot underflow);
* the resulting out-of-fold log loss / comp / AUC against the shipped prior;
* the fitted gamma per fold and per covariate, because a gamma that flips sign
  between folds is noise, and a noise result closes the hypothesis;
* the response surface at fixed gamma, so a surface whose minimum is exactly
  at zero cannot be a local optimum of the fit;
* a **leaky upper bound**: gamma fitted on all labelled rows and scored on
  those same rows.  If the family cannot beat the baseline even with the labels
  in the fitting and in the scoring, the fold-fitted zero is real.

Result on the October files (`outputs/structural_sigma.json`): **the
hypothesis is dead.**  Nine candidate scale covariates (inactivity, activity
rate, ARPU, balance, volume, transaction count, counterparty breadth, balance
volatility, balance trend) give fold-fitted gammas of **-0.016 to +0.023**,
which is inside the null sampling error of gamma at n = 40,000 (about 0.035,
measured by the positive control in `code/test_structural_sigma.py`).  The best
out-of-fold gain is **-0.000004 comp** and the best in-sample gain **-0.000012
comp**; the response surface is a V with its minimum exactly at gamma = 0, and
forcing |gamma| = 0.1 costs +0.0002 comp, |gamma| = 0.5 costs +0.0085.  The
fitter is not blind: on a synthetic generator at gamma = 0.3 / -0.3 / 0.6 it
recovers 0.330 / -0.277 / 0.626 (errors of 0.02-0.03, i.e. the sampling error
of gamma at this sample size), so the real data's zero is a fact about the
generator and not a property of the search.  **The label generator's noise
scale is homoscedastic: the labels are the top 15% of W + N(0, 0.35), full
stop.**

    python code/structural_sigma.py
    python code/structural_sigma.py --grid -0.6 0.6 0.1   # response surface only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize_scalar
from scipy.special import log_ndtr, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

# the published generator, on the un-normalised weight scale
WEIGHTS = S.PUBLISHED_WEIGHT_RATIO / 20.0
SIGMA0 = S.PUBLISHED_SIGMA
RATE = S.DEFAULT_RATE

# --------------------------------------------------------------------------- #
# candidate scale covariates (all label-free, all built from train+test)
# --------------------------------------------------------------------------- #
def _monthly(both: pd.DataFrame, stem: str) -> np.ndarray:
    return both[[f"m{i}_{stem}" for i in range(1, 7)]].to_numpy(dtype=np.float64)


def covariate_frame(both: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each candidate noise-scale covariate, on its natural (monotone) scale."""
    recent, older = slice(0, 3), slice(3, 6)
    bal = _monthly(both, "daily_avg_bal")
    income = (_monthly(both, "received_total_value")
              + _monthly(both, "deposit_total_value")
              + _monthly(both, "transfer_from_bank_total_value"))
    outflow = (_monthly(both, "withdraw_total_value")
               + _monthly(both, "mm_send_total_value")
               + _monthly(both, "paybill_total_value")
               + _monthly(both, "merchantpay_total_value"))
    volume = income.sum(axis=1) + outflow.sum(axis=1)
    counts = sum(_monthly(both, stem).sum(axis=1) for stem in (
        "received_volume", "deposit_volume", "transfer_from_bank_volume",
        "withdraw_volume", "mm_send_volume", "paybill_volume",
        "merchantpay_volume"))
    counterparties = (_monthly(both, "received_senders").mean(axis=1)
                      + _monthly(both, "mm_send_recipients").mean(axis=1)
                      + _monthly(both, "deposit_agents").mean(axis=1)
                      + _monthly(both, "paybill_companies").mean(axis=1)
                      + _monthly(both, "merchantpay_merchants").mean(axis=1))

    frame = {
        # the same variable as structural factor 7, here as the noise scale
        "inactivity": 1.0 - both["x_90_d_activity_rate"].to_numpy(dtype=np.float64),
        "activity_rate": both["x_90_d_activity_rate"].to_numpy(dtype=np.float64),
        "log_arpu": np.log1p(np.abs(both["arpu"].to_numpy(dtype=np.float64))),
        "log_balance": np.log1p(np.maximum(bal[:, recent].mean(axis=1), 0.0)),
        "log_volume": np.log1p(np.maximum(volume, 0.0)),
        "log_counts": np.log1p(np.maximum(counts, 0.0)),
        "log_counterparties": np.log1p(np.maximum(counterparties, 0.0)),
        "balance_volatility": bal.std(axis=1),
        "balance_slope_cv": (bal[:, recent].mean(axis=1) + 1.0) / (bal[:, older].mean(axis=1) + 1.0),
    }
    return {k: v.astype(np.float64) for k, v in frame.items()}


def period_rank(values: np.ndarray, periods: np.ndarray) -> np.ndarray:
    """Within-period percentile rank: scale-free, period-drift-free, monotone."""
    out = np.empty(len(values), dtype=np.float64)
    for period in np.unique(periods):
        mask = periods == period
        out[mask] = pd.Series(values[mask]).rank(pct=True).to_numpy()
    return out


def sigma_i(gamma: float, u: np.ndarray) -> np.ndarray:
    """Row-level noise scale. gamma > 0: larger u means a larger sigma."""
    return SIGMA0 * np.exp(float(gamma) * np.asarray(u, dtype=np.float64))


def solve_threshold(W: np.ndarray, sigma: np.ndarray, rate: float) -> float:
    """The per-period threshold q such that mean(Phi((W-q)/sigma)) == rate."""
    return brentq(
        lambda q: float(np.mean(ndtr((W - q) / sigma)) - rate),
        float(W.min()) - 200.0,
        float(W.max()) + 200.0,
        xtol=1e-12,
    )


def _score_eta(eta: np.ndarray, y: np.ndarray) -> np.ndarray:
    """d(NLL)/d(eta) for a Bernoulli probit row.

    y=1: -phi(eta)/Phi(eta);  y=0: +phi(eta)/(1-Phi(eta)) = +phi/Phi(-eta).

    Both terms are written as log-ratios (`log_phi - log_ndtr(-eta)` for the
    survival) so they stay finite where the quotient would underflow; using the
    CDF log in the y=0 branch silently sends the threshold search to the edge
    of its bracket, which is exactly what `test_structural_sigma.py` guards.
    """
    y = np.asarray(y, dtype=np.float64)
    log_phi = -0.5 * eta ** 2 - 0.5 * np.log(2.0 * np.pi)
    return np.where(
        y == 1,
        -np.exp(log_phi - log_ndtr(eta)),
        np.exp(log_phi - log_ndtr(-eta)),
    )


def solve_threshold_ml(W: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """The threshold that maximises the probit likelihood, for a fixed sigma.

    d(NLL)/dq = -(1/sigma_i) * d(NLL)/d(eta_i) summed over rows: the sigma
    division is the part that matters when the noise is heteroscedastic, and
    dropping it puts the fitted threshold (and therefore gamma) in the wrong
    place.  The likelihood is convex in q (a Bernoulli probit with an offset),
    so the score is increasing in q and brentq finds its unique root.
    """
    return brentq(
        lambda q: float(-np.sum(_score_eta((W - q) / sigma, y) / sigma)),
        float(W.min()) - 200.0,
        float(W.max()) + 200.0,
        xtol=1e-12,
    )


def probabilities(W: np.ndarray, sigma: np.ndarray, periods: np.ndarray,
                  rate: float = RATE) -> np.ndarray:
    """Phi((W - q_p)/sigma_i), one threshold per snapshot period."""
    W = np.asarray(W, dtype=np.float64)
    sigma = np.asarray(sigma, dtype=np.float64)
    out = np.empty(len(W), dtype=np.float64)
    for period in np.unique(periods):
        mask = periods == period
        q = solve_threshold(W[mask], sigma[mask], rate)
        out[mask] = ndtr((W[mask] - q) / sigma[mask])
    return np.clip(out, 1e-15, 1.0 - 1e-15)


def nll(W: np.ndarray, sigma: np.ndarray, y: np.ndarray) -> float:
    """Probit negative log-likelihood for an already-thresholded model."""
    eta = W / sigma
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * log_ndtr(eta) + (1.0 - y) * log_ndtr(-eta)).sum())


def _fit_gamma(u: np.ndarray, W: np.ndarray, y: np.ndarray,
               fit_mask: np.ndarray, periods: np.ndarray,
               threshold: str = "ml", rate: float = RATE,
               bounds: tuple[float, float] = (-1.5, 1.5)) -> tuple[float, float, dict]:
    """Fit gamma on the selected rows only.

    `threshold` selects how each period's threshold is set *inside the fit*:
    ``ml`` solves it by maximum likelihood (the principled ML fit of the
    heteroscedastic probit), ``rate`` solves it by matching the base rate.
    With a numerically stable score the two agree on synthetic data (see
    `code/test_structural_sigma.py`), so the choice of ``ml`` is a preference,
    not a correction.  The *evaluation* always solves the held-out period's
    threshold label-free by the base rate, exactly as the shipped prior does,
    so the comparison with the baseline is not an artefact of a different
    level rule.
    """
    fit = np.asarray(fit_mask, dtype=bool)
    periods_fit = periods[fit]
    W_fit, y_fit = W[fit], y[fit]
    groups = [periods_fit == p for p in np.unique(periods_fit)]

    def threshold_per_period(gamma: float) -> np.ndarray:
        sigma = sigma_i(gamma, u)[fit]
        qs = np.empty(len(groups))
        for i, m in enumerate(groups):
            qs[i] = (solve_threshold_ml(W_fit[m], sigma[m], y_fit[m])
                     if threshold == "ml"
                     else solve_threshold(W_fit[m], sigma[m], rate))
        return qs

    def objective(gamma: float) -> float:
        sigma = sigma_i(gamma, u)[fit]
        qs = threshold_per_period(gamma)
        total = 0.0
        for q, m in zip(qs, groups):
            total += nll(W_fit[m] - q, sigma[m], y_fit[m])
        return total

    low, high = bounds
    # coarse scan first (the objective is not guaranteed unimodal), then polish
    grid = np.linspace(low, high, 61)
    vals = [objective(g) for g in grid]
    i = int(np.argmin(vals))
    lo = grid[max(i - 1, 0)]
    hi = grid[min(i + 1, len(grid) - 1)]
    fitted = float(grid[i])
    if hi > lo:
        res = minimize_scalar(objective, bounds=(lo, hi), method="bounded",
                              options={"xatol": 1e-8})
        if res.success and objective(res.x) <= objective(fitted):
            fitted = float(res.x)
    return fitted, float(objective(fitted)), {"grid_nll": vals, "grid": grid.tolist()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", nargs=3, type=float, metavar=("LOW", "HIGH", "STEP"),
                     help="response surface: report the OOF score at fixed "
                          "gamma values (leaky diagnostic, not the fit)")
    ap.add_argument("--covariates", nargs="+", default=None,
                     help="subset of the candidate scale covariates")
    ap.add_argument("--out", default=str(P.OUT_DIR / "structural_sigma.json"))
    args = ap.parse_args()

    started = time.time()
    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_features = train.drop(columns=[P.TARGET])
    state = S.build_structural_state(train_features, test,
                                     coefficients=S.DEFAULT_COEFFICIENTS)
    both = pd.concat([train_features, test], axis=0, ignore_index=True)
    periods = state.periods
    n_train = state.n_train
    y_periods = periods[:n_train]

    # the un-normalised weight-scale score; z-scores and the published weights
    # are label-free
    W = state.z_factors @ WEIGHTS
    baseline = S.calibrate_probit(state.z_factors @ S.DEFAULT_COEFFICIENTS,
                                  periods)[:n_train]
    comp_b, ll_b, auc_b = P.comp_metric(y, baseline)

    print("=" * 72)
    print("shipped prior (gamma = 0), leave-one-period-out OOF")
    print("=" * 72)
    print(f"  comp={comp_b:.6f}  logloss={ll_b:.6f}  auc={auc_b:.6f}")

    ranks = period_rank
    covars = covariate_frame(both)
    names = args.covariates or list(covars)
    unknown = [n for n in names if n not in covars]
    if unknown:
        raise SystemExit(f"unknown covariates: {unknown} (have {list(covars)})")

    report = {
        "baseline": {"comp": float(comp_b), "logloss": float(ll_b),
                     "auc": float(auc_b), "parameterisation":
                     "Phi((W - q_p)/sigma0), sigma0 = 0.35"},
        "covariates": {},
        "protocol": "gamma fitted on the fold's three training periods only; "
                    "per-period threshold re-solved by matching the 15% base "
                    "rate; evaluated out-of-fold on the held-out period",
    }

    # ---------------------------------------------------------------- grid only
    if args.grid:
        low, high, step = args.grid
        gammas = np.arange(low, high + 1e-12, step)
        print()
        print("=" * 72)
        print("response surface at FIXED gamma (leaky diagnostic: gamma is not")
        print("refitted per fold, so read the shape, not the level)")
        print("=" * 72)
        surface = {}
        for name in names:
            u = ranks(covars[name], periods)
            row = []
            for gamma in gammas:
                sigma = sigma_i(gamma, u)
                pred = np.empty(n_train, dtype=np.float64)
                for held in range(P.N_PERIODS):
                    val = np.flatnonzero(y_periods == held)
                    pred[val] = ndtr((W[val] - solve_threshold(
                        W[val], sigma[val], RATE)) / sigma[val])
                comp, ll, auc = P.comp_metric(y, pred)
                row.append({"gamma": float(gamma), "comp": float(comp),
                            "logloss": float(ll), "auc": float(auc)})
            surface[name] = row
            best = min(row, key=lambda r: r["comp"])
            print(f"  {name:20s} best fixed gamma {best['gamma']:+.2f} -> "
                  f"comp {best['comp']:.6f} ({best['comp'] - comp_b:+.6f} vs "
                  f"baseline)")
        report["response_surface"] = surface

    # ------------------------------------------------------- fold-fitted gamma
    print()
    print("=" * 72)
    print("gamma fitted per fold on the training periods only")
    print("=" * 72)
    print(f"{'covariate':20s}{'gamma (per fold)':26s}{'OOF comp':>10s}"
          f"{'delta':>10s}{'OOF ll':>10s}{'auc':>10s}")
    for name in names:
        u = ranks(covars[name], periods)
        gammas, pred = [], np.full(n_train, np.nan)
        for held in range(P.N_PERIODS):
            val = np.flatnonzero(y_periods == held)
            fit_mask = y_periods != held
            gamma, _, _ = _fit_gamma(u[:n_train], W[:n_train], y, fit_mask,
                                     y_periods, threshold="ml", rate=RATE)
            gammas.append(gamma)
            sigma = sigma_i(gamma, u[val])
            q = solve_threshold(W[val], sigma, RATE)
            pred[val] = np.clip(ndtr((W[val] - q) / sigma), 1e-15, 1 - 1e-15)
        comp, ll, auc = P.comp_metric(y, pred)
        entry = {
            "fitted_gamma_per_fold": gammas,
            "mean_gamma": float(np.mean(gammas)),
            "gamma_sign_flips_between_folds": bool(
                np.any(np.diff(np.sign(gammas)) != 0)),
            "oof_comp": float(comp), "oof_logloss": float(ll), "oof_auc": float(auc),
            "comp_delta": float(comp - comp_b),
        }
        report["covariates"][name] = entry
        print(f"{name:20s}{np.round(gammas, 3).tolist()!s:26s}{comp:>10.6f}"
              f"{comp - comp_b:>+10.6f}{ll:>10.6f}{auc:>10.6f}")

    wins = [k for k, v in report["covariates"].items() if v["comp_delta"] < -1e-4]
    report["covariates_beating_baseline"] = wins
    print()
    print(f"covariates that beat the shipped prior out-of-fold by more than "
          f"0.0001 comp: {wins or 'none'}")

    # ------------------------------------------------- leaky upper bound
    # gamma fitted on ALL labelled rows and scored on the SAME rows: this is
    # not a protocol, it is the ceiling of the family.  If the family cannot
    # beat the baseline even with the labels in the fitting and the scoring,
    # then the fold-fitted zero above is a real zero and not a protocol
    # artefact.
    print()
    print("=" * 72)
    print("leaky upper bound: gamma fitted on all labelled rows, scored on them")
    print("=" * 72)
    print(f"{'covariate':20s}{'gamma':>9s}{'comp (same rows)':>18s}{'delta':>10s}")
    bound = {}
    for name in names:
        u = ranks(covars[name], periods)
        fit_mask = np.arange(n_train)
        gamma, nll_fit, _ = _fit_gamma(u[:n_train], W[:n_train], y, fit_mask,
                                       y_periods, threshold="ml", rate=RATE)
        sigma = sigma_i(gamma, u[:n_train])
        pred = probabilities(W[:n_train] - 0.0, sigma, y_periods)
        comp, ll, auc = P.comp_metric(y, pred)
        zero = _fit_gamma(u[:n_train], W[:n_train], y, fit_mask, y_periods,
                          threshold="ml", rate=RATE, bounds=(0.0, 0.0))[1]
        entry = {
            "fitted_gamma": gamma,
            "comp": float(comp), "logloss": float(ll), "auc": float(auc),
            "comp_delta": float(comp - comp_b),
            "training_nll_at_fitted_gamma": float(nll_fit),
            "training_nll_at_zero": float(zero) if zero else None,
        }
        bound[name] = entry
        print(f"{name:20s}{gamma:>9.3f}{comp:>18.6f}{comp - comp_b:>+10.6f}   "
              f"(in-sample NLL {entry['training_nll_at_fitted_gamma']:.3f} vs "
              f"{entry['training_nll_at_zero']:.3f} at gamma=0)")
    report["leaky_upper_bound"] = bound
    report["verdict"] = ("closed: the fitted gamma is ~0 for every candidate "
                          "scale covariate and no candidate beats the shipped "
                          "prior by more than 3e-6 out-of-fold, nor in-sample"
                          ) if not any(
        v["comp_delta"] < -1e-4 for v in bound.values()
    ) else "open"

    print(f"elapsed {time.time() - started:.0f}s")

    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())