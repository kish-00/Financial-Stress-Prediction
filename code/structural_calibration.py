"""
Is the structural prior's *calibration* at the Bayes ceiling?

The factor search (`code/structural_search.py`) closed the prior's
*definition* space: the published seven factors with the published weights
are the generator.  What it did not test is the second half of the model -
the map from the structural score `S` to a probability.

The published recipe is

    latent = S + N(0, sigma^2),   label = top 15% of latent per snapshot month
    P(y = 1 | S) = Phi((S - Q) / sigma),   Q = the period's 85th percentile
                                                of the realised latent

and it is implemented as a probit whose per-period intercept is solved so the
*mean prediction* is 15%.  That moment matching is not an approximation of
the Bayes rule - it is the Bayes rule, because

    mean_i Phi((S_i - Q') / sigma) = P(S + epsilon > Q') = 0.15
    <=>  Q' = the 85th percentile of the convolved latent distribution,

which is exactly the threshold the generator uses.  But that argument is
theory; this script measures it.  It asks four questions, all
leave-one-period-out (the protocol that matches the board's task):

1. **Is sigma = 0.35 the right noise scale?**  Sweeping sigma changes the
   *shape* of the conditional probability even though the level is
   re-matched, so it is a real lever: a flatter or sharper probit trades
   log loss against ranking sharpness.
2. **Is the probit the right link?**  Plait (logistic), cubic-polynomial
   logistic and isotonic recalibrations of `S` are fitted on three periods
   and scored on the fourth.  If any of them beats the probit by a
   material margin, the generator's link is not probit and the prior can be
   improved; if none does, the probit is the ceiling.
3. **Does the generator rank by the noisy latent or by `S` itself?**
   The threshold rule `Q = q85(S)` (no noise convolution) is scored against
   the moment-matched rule.
4. **How much does a prevalence error cost?**  The prior is calibrated to a
   15% mean per period using *no labels*.  If the hidden test periods are
   not 15%, the board score pays for it; this measures the price curve, so
   the sensitivity probe is designed with the risk in mind.

Usage:
    python code/structural_calibration.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit, ndtr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

SIGMAS = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60]
RATES = [0.140, 0.145, 0.1475, 0.150, 0.1525, 0.155, 0.160]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _probit_period(linear: np.ndarray, periods: np.ndarray,
                    rate: float) -> np.ndarray:
    """Per-period probit with a feature-only intercept (mean == rate)."""
    return S.calibrate_probit(linear, periods, rate=rate)


def _shift_mean(prob: np.ndarray, target: float) -> np.ndarray:
    """Monotone logit shift so that the mean probability equals `target`."""
    prob = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1 - 1e-12)
    eta = logit(prob)
    t = brentq(lambda v: float(expit(eta + v).mean() - target),
               -40.0, 40.0, xtol=1e-14)
    return expit(eta + t)


def _pool(y: np.ndarray, pred: np.ndarray, periods: np.ndarray,
          n_train: int) -> dict:
    comp, ll, auc = P.comp_metric(y, pred)
    per = P.period_metrics(y, pred)
    return {
        "comp": float(comp),
        "logloss": float(ll),
        "auc": float(auc),
        "period_comp": [round(float(p["comp"]), 6) for p in per],
    }


def _calibration_table(y: np.ndarray, pred: np.ndarray,
                       n_bins: int = 10) -> list[dict]:
    """Observed rate vs mean prediction in equal-count bins."""
    order = np.argsort(pred)
    rows = []
    for chunk in np.array_split(order, n_bins):
        rows.append({
            "n": int(len(chunk)),
            "mean_pred": round(float(pred[chunk].mean()), 6),
            "observed": round(float(y[chunk].mean()), 6),
        })
    return rows


# --------------------------------------------------------------------------- #
# 1. sigma sweep (feature-only, no labels)
# --------------------------------------------------------------------------- #

def sigma_sweep(score: np.ndarray, periods: np.ndarray, y: np.ndarray,
                n_train: int) -> list[dict]:
    rows = []
    for sigma in SIGMAS:
        linear = score / sigma
        prob = _probit_period(linear, periods, S.DEFAULT_RATE)
        row = _pool(y, prob[:n_train], periods, n_train)
        row["sigma"] = sigma
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 2. link-function probes (label-using, leave-one-period-out)
# --------------------------------------------------------------------------- #

def _lopo_link(score_train: np.ndarray, score_all: np.ndarray,
                y: np.ndarray, periods: np.ndarray, n_train: int,
                kind: str) -> np.ndarray:
    """Fit a recalibration of `S` on three periods, predict the fourth."""
    out = np.full(n_train, np.nan)
    for held in range(P.N_PERIODS):
        fit = periods[:n_train] != held
        val = periods[:n_train] == held
        x_fit, x_val = score_train[fit], score_train[val]

        if kind == "platt":
            model = LogisticRegression(C=1e6, max_iter=1000)
            model.fit(x_fit.reshape(-1, 1), y[fit])
            out[val] = model.predict_proba(x_val.reshape(-1, 1))[:, 1]
        elif kind == "poly3":
            def basis(x):
                x = (x - x.mean()) / (x.std() + 1e-12)
                return np.column_stack([x, x ** 2, x ** 3])
            model = LogisticRegression(C=1e6, max_iter=1000)
            model.fit(basis(x_fit), y[fit])
            out[val] = model.predict_proba(basis(x_val))[:, 1]
        elif kind == "isotonic":
            model = IsotonicRegression(out_of_bounds="clip", y_min=0.0,
                                       y_max=1.0)
            model.fit(x_fit, y[fit])
            out[val] = model.predict(x_val)
        else:
            raise ValueError(f"unknown link {kind!r}")
    assert not np.isnan(out).any()
    return out


def link_probes(score: np.ndarray, periods: np.ndarray, y: np.ndarray,
                n_train: int) -> list[dict]:
    rows = []
    # Note: the raw recalibrations are already probability estimates (fitted
    # on three periods, applied to the fourth), so they are compared as they
    # are.  Re-centring them to a 15% mean would be unfair *and* degenerate:
    # isotonic's output is nearly binary, so a logit shift has no stable root.
    for kind in ["platt", "poly3", "isotonic"]:
        pred = _lopo_link(score[:n_train], score, y, periods[:n_train],
                          n_train, kind)
        row = _pool(y, pred, periods, n_train)
        row["link"] = kind
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #
# 3. threshold rule (rank by S, no noise convolution)
# --------------------------------------------------------------------------- #

def threshold_rule(score: np.ndarray, periods: np.ndarray, y: np.ndarray,
                   n_train: int, sigma: float) -> dict:
    prob = np.zeros(len(score))
    for period in np.unique(periods):
        mask = periods == period
        q = np.quantile(score[mask], 1.0 - S.DEFAULT_RATE)
        prob[mask] = ndtr((score[mask] - q) / sigma)
    return _pool(y, prob[:n_train], periods, n_train)


# --------------------------------------------------------------------------- #
# 4. prevalence sensitivity (feature-only level, true labels at 15%)
# --------------------------------------------------------------------------- #

def prevalence_sensitivity(score: np.ndarray, periods: np.ndarray,
                           y: np.ndarray, n_train: int,
                           sigma: float) -> list[dict]:
    rows = []
    for rate in RATES:
        linear = score / sigma
        prob = _probit_period(linear, periods, rate)
        row = _pool(y, prob[:n_train], periods, n_train)
        row["assumed_rate"] = rate
        row["mean_pred"] = round(float(prob[:n_train].mean()), 6)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- #

def main() -> int:
    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    n_train = len(train)
    features = train.drop(columns=[P.TARGET])
    both = pd.concat([features, test], axis=0, ignore_index=True)
    periods = S.snapshot_periods(n_train, len(test))
    factors = S.risk_factors(both)
    _, z = S.cap_and_period_z(factors, periods, cap_quantile=0.99)
    score = z @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)

    results: dict = {}

    # reference ------------------------------------------------------------ #
    reference_prob = _probit_period(score / S.PUBLISHED_SIGMA, periods,
                                    S.DEFAULT_RATE)
    reference = _pool(y, reference_prob[:n_train], periods, n_train)
    reference["calibration_table"] = _calibration_table(y,
                                                        reference_prob[:n_train])
    results["reference"] = reference
    print("=== reference (published factors, weights, sigma=0.35) ===")
    print(f"comp={reference['comp']:.6f} ll={reference['logloss']:.6f} "
          f"auc={reference['auc']:.6f}")
    print(f"per-period comp: {reference['period_comp']}")
    print("calibration table (mean pred -> observed rate):")
    for row in reference["calibration_table"]:
        print(f"  n={row['n']:5d} pred={row['mean_pred']:.4f} "
              f"observed={row['observed']:.4f}")

    # 1. sigma sweep ------------------------------------------------------- #
    print("\n=== sigma sweep (shape lever, level re-matched) ===")
    sigma_rows = sigma_sweep(score, periods, y, n_train)
    results["sigma_sweep"] = sigma_rows
    for row in sigma_rows:
        mark = "  <-- reference" if abs(row["sigma"] - 0.35) < 1e-9 else ""
        print(f"  sigma={row['sigma']:.2f} comp={row['comp']:.6f} "
              f"ll={row['logloss']:.6f} auc={row['auc']:.6f}{mark}")

    # 2. link functions ---------------------------------------------------- #
    print("\n=== link-function probes (leave-one-period-out) ===")
    link_rows = link_probes(score, periods, y, n_train)
    results["link_probes"] = link_rows
    for row in link_rows:
        delta = reference["comp"] - row["comp"]
        print(f"  {row['link']:20s} comp={row['comp']:.6f} "
              f"delta={delta:+.6f} ll={row['logloss']:.6f} "
              f"auc={row['auc']:.6f}")

    # 3. threshold rule ---------------------------------------------------- #
    print("\n=== threshold rule (rank by S itself, no noise convolution) ===")
    threshold = threshold_rule(score, periods, y, n_train, S.PUBLISHED_SIGMA)
    results["threshold_rule"] = threshold
    print(f"  comp={threshold['comp']:.6f} "
          f"delta={reference['comp'] - threshold['comp']:+.6f} "
          f"ll={threshold['logloss']:.6f} auc={threshold['auc']:.6f}")

    # 4. prevalence sensitivity -------------------------------------------- #
    print("\n=== prevalence sensitivity (true rate is 15%) ===")
    prev_rows = prevalence_sensitivity(score, periods, y, n_train,
                                        S.PUBLISHED_SIGMA)
    results["prevalence_sensitivity"] = prev_rows
    for row in prev_rows:
        delta = row["logloss"] - reference["logloss"]
        print(f"  assumed={row['assumed_rate']:.4f} mean_pred={row['mean_pred']:.6f} "
              f"ll={row['logloss']:.6f} ({delta:+.6f}) "
              f"comp={row['comp']:.6f}")

    out = Path("outputs/structural_calibration.json")
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
