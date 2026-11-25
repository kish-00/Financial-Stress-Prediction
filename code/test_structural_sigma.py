"""Contract tests for the heteroscedastic-noise probe.

Run:
    python code/test_structural_sigma.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S
import structural_sigma as G


def main() -> int:
    rng = np.random.default_rng(0)

    # ------------------------------------------------------------- reduction
    # at gamma = 0 the heteroscedastic model must be the shipped prior,
    # expression for expression
    for n_train, n_test in ((400, 300), (800, 600)):
        periods = S.snapshot_periods(n_train, n_test)
        z = rng.normal(size=(n_train + n_test, 7))
        W = z @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)
        u = G.period_rank(rng.normal(size=n_train + n_test), periods)
        mine = G.probabilities(W, G.sigma_i(0.0, u), periods)
        theirs = S.calibrate_probit(z @ S.DEFAULT_COEFFICIENTS, periods)
        assert np.abs(mine - theirs).max() < 1e-12, np.abs(mine - theirs).max()

    # ------------------------------------------------------- rank invariants
    # inside one period the rank of a sorted covariate is strictly increasing
    single = np.zeros(1000, dtype=int)
    u_single = G.period_rank(np.arange(1000.0), single)
    assert len(np.unique(u_single)) == 1000, len(np.unique(u_single))
    assert u_single.min() > 0.0 and u_single.max() == 1.0
    assert np.all(np.diff(np.sort(u_single)) > 0)
    # and the rank is monotone in the covariate it is built from
    v = rng.normal(size=1000)
    r = G.period_rank(v, single)
    from scipy.stats import spearmanr
    assert spearmanr(v, r).statistic > 0.999, spearmanr(v, r).statistic

    # ------------------------------------------------------ positive control
    # the fitter must be able to *find* heteroscedasticity when it exists:
    # simulate the generator at a known gamma and check the fit recovers it
    periods = S.snapshot_periods(40000, 30000)
    train_periods = periods[:40000]
    for true_gamma in (0.3, -0.3, 0.6):
        z = rng.normal(size=(70000, 7))
        W = z @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)
        u = G.period_rank(np.abs(rng.normal(size=70000)), periods)
        sigma = G.sigma_i(true_gamma, u)
        labels = np.empty(len(W))
        for period in np.unique(periods):
            mask = periods == period
            # generate at the generator's own base rate: solve q so the
            # simulated prevalence is 15%, then draw from Phi((W-q)/sigma_i)
            q = G.solve_threshold(W[mask], sigma[mask], 0.15)
            labels[mask] = (rng.random(mask.sum())
                            < ndtr((W[mask] - q) / sigma[mask])).astype(float)
        y = labels[:40000]
        fitted, _, _ = G._fit_gamma(u[:40000], W[:40000], y,
                                    np.ones(40000, dtype=bool),
                                    train_periods, threshold="ml",
                                    bounds=(-1.5, 1.5))
        assert abs(fitted - true_gamma) < 0.03, (true_gamma, fitted)

    # ------------------------------------------------- threshold-rule variants
    # With a numerically stable score BOTH threshold rules recover the known
    # gamma.  (An earlier version of this test asserted that the base-rate rule
    # was biased; that reading was an artefact of the unstable score, not a
    # property of the rule.  We keep the likelihood rule because it is the
    # principled ML fit, and record that the alternative agrees.)
    u_bias = G.period_rank(np.abs(rng.normal(size=70000)), periods)
    z = rng.normal(size=(70000, 7))
    W = z @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)
    sigma = G.sigma_i(0.3, u_bias)
    labels = np.empty(len(W))
    for period in np.unique(periods):
        mask = periods == period
        q = G.solve_threshold(W[mask], sigma[mask], 0.15)
        labels[mask] = (rng.random(mask.sum())
                        < ndtr((W[mask] - q) / sigma[mask])).astype(float)
    fitted_rate, _, _ = G._fit_gamma(u_bias[:40000], W[:40000],
                                     labels[:40000],
                                     np.ones(40000, dtype=bool),
                                     train_periods, threshold="rate")
    assert abs(fitted_rate - 0.3) < 0.05, fitted_rate

    # ------------------------------------------------------------- null control
    # the same generator at gamma = 0 must come back as indistinguishable from
    # zero.  At n = 40,000 the sampling error of the fitted gamma is about
    # 0.035, so |gamma| < 0.06 is noise; the real data's fitted gammas
    # (0.009-0.023, output below) sit comfortably inside it.
    u = G.period_rank(np.abs(rng.normal(size=70000)), periods)
    W = rng.normal(scale=1.2, size=(70000, 7)) @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)
    labels = np.empty(len(W))
    for period in np.unique(periods):
        mask = periods == period
        q = G.solve_threshold(W[mask], np.full(mask.sum(), S.PUBLISHED_SIGMA), 0.15)
        labels[mask] = (rng.random(mask.sum())
                        < ndtr((W[mask] - q) / S.PUBLISHED_SIGMA)).astype(float)
    fitted, _, _ = G._fit_gamma(u[:40000], W[:40000], labels[:40000],
                                np.ones(40000, dtype=bool), train_periods,
                                threshold="ml")
    assert abs(fitted) < 0.06, fitted

    # ------------------------------------------------- the real data's verdict
    import json
    report = json.loads((P.OUT_DIR / "structural_sigma.json").read_text())
    best = min(report["covariates"].values(), key=lambda v: v["oof_comp"])
    assert best["comp_delta"] >= -1e-4, best   # nothing beats the prior
    bound = min(report["leaky_upper_bound"].values(),
                key=lambda v: v["comp_delta"])
    assert bound["comp_delta"] >= -1e-4, bound  # not even in-sample
    assert report["verdict"].startswith("closed"), report["verdict"]

    print("structural_sigma tests: OK "
          f"(reduction exact, gamma recovered at 0.3/-0.3/0.6, "
          f"real-data best delta {best['comp_delta']:+.6f} comp)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())