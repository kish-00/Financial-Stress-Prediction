"""
Contract tests for `code/round15_skill_audit.py`.

The audit decides whether a board slot may be spent on anything, so its
building blocks are pinned here: the generator simulator, the board/composite
algebra, the period-quantile rule, the sharpening identity at a = 1, the
transform helper, and the noise arithmetic.  Synthetic inputs only, so the
suite runs in about a second.

Run: `python code/test_round15_skill_audit.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import round15_skill_audit as A


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def test_composite_matches_the_written_board_form():
    """board = 0.6*(1 - LL/D) + 0.4*AUC is 1 - the normalised composite."""
    ll, auc = 0.2235, 0.9254
    expected = 0.6 * (1.0 - ll / A.DENOMINATOR) + 0.4 * auc
    assert close(A.board(ll, auc), expected)
    # at D = 1 the normalised and un-normalised forms coincide exactly
    assert close(A.board(ll, auc, denominator=1.0), 1.0 - A.comp(ll, auc))


def test_simulate_labels_hits_the_period_rate():
    """Every period must come out at the 15% quantile rule."""
    rng = np.random.default_rng(0)
    n = 4000
    latent = rng.normal(0.0, 1.0, n)
    periods = np.arange(n) % 4
    y = A.simulate_labels(latent, periods, 0.35, rng)
    assert y.mean() == 0.15 or abs(y.mean() - 0.15) < 0.005
    for period in np.unique(periods):
        rate = y[periods == period].mean()
        assert 0.14 <= rate <= 0.16, (period, rate)


def test_simulate_labels_is_monotone_in_the_latent():
    """A larger latent must never lower the label rate."""
    rng = np.random.default_rng(1)
    n = 20_000
    latent = rng.normal(0.0, 1.0, n)
    periods = np.arange(n) % 3
    y = A.simulate_labels(latent, periods, 0.35, rng)
    lo = y[latent <= np.quantile(latent, 0.25)].mean()
    hi = y[latent >= np.quantile(latent, 0.75)].mean()
    assert hi > lo + 0.3


def test_sharpen_at_one_is_the_identity():
    """a = 1 with a re-fitted intercept must return the input probabilities
    when every period already has the target mean."""
    rng = np.random.default_rng(2)
    n = 3000
    periods = np.arange(n) % 4
    p = rng.uniform(0.001, 0.6, n)
    for period in np.unique(periods):
        mask = periods == period
        p[mask] = p[mask] / p[mask].sum() * 0.15 * mask.sum()
    p = np.clip(p, 1e-6, 1 - 1e-6)
    out = A.sharpen(p, 1.0, periods)
    assert np.max(np.abs(out - p)) < 1e-6


def test_sharpen_preserves_the_period_mean():
    rng = np.random.default_rng(3)
    n = 4000
    p = np.clip(rng.beta(1.0, 5.0, n), 1e-6, 1 - 1e-6)
    periods = np.arange(n) % 4
    for a in (0.9, 1.0, 1.1):
        out = A.sharpen(p, a, periods)
        for period in np.unique(periods):
            mask = periods == period
            assert close(out[mask].mean(), 0.15, 1e-9)


def test_sharpen_moves_dispersion_in_the_expected_direction():
    """a < 1 pulls probabilities toward the mean; a > 1 pushes them out."""
    rng = np.random.default_rng(4)
    n = 5000
    p = np.clip(rng.beta(1.0, 5.0, n), 1e-6, 1 - 1e-6)
    periods = np.arange(n) % 4
    sd = p.std()
    assert A.sharpen(p, 0.8, periods).std() < sd
    assert A.sharpen(p, 1.2, periods).std() > sd


def test_paired_skill_is_invariant_to_duplicate_candidates():
    """Two identical candidates must have identical expected scores."""
    rng = np.random.default_rng(5)
    n = 2000
    latent = rng.normal(0.0, 1.0, n)
    periods = np.arange(n) % 3
    p = 1.0 / (1.0 + np.exp(-(latent - 0.5)))
    out = A.paired_skill({"a": p, "b": p.copy()}, latent, periods, reps=5)
    rows = {r["candidate"]: r for r in out["table"]}
    assert close(rows["a"]["E_board"], rows["b"]["E_board"], 1e-12)


def test_paired_skill_orders_a_better_predictor_first():
    """The oracle must beat a constant."""
    rng = np.random.default_rng(6)
    n = 6000
    latent = rng.normal(0.0, 1.0, n)
    periods = np.arange(n) % 3
    oracle = 1.0 / (1.0 + np.exp(-(latent - 0.5)))
    const = np.full(n, 0.15)
    out = A.paired_skill({"oracle": oracle, "const": const}, latent, periods,
                         reps=20)
    assert out["table"][0]["candidate"] == "oracle"
    assert out["table"][0]["E_board"] > out["table"][1]["E_board"]


def test_transform_latent_reproduces_the_structural_helper():
    """The audit's transform must equal the shipped one at its documented settings."""
    import structural as S

    rng = np.random.default_rng(7)
    n = 700
    factors = rng.normal(0.0, 1.0, (n, 7))
    periods = np.arange(n) % 7
    ours = A._transform_latent(factors, periods, 0.99, "global", "period")
    _, theirs = S.cap_and_period_z(factors, periods, cap_quantile=0.99)
    assert np.allclose(ours, theirs)


def test_cap_scope_and_z_scope_change_the_result():
    """The three transform choices must be distinguishable, not cosmetic."""
    rng = np.random.default_rng(8)
    n = 700
    factors = rng.normal(0.0, 1.0, (n, 7))
    periods = np.arange(n) % 7
    base = A._transform_latent(factors, periods, 0.99, "global", "period")
    per_period_cap = A._transform_latent(factors, periods, 0.99, "period", "period")
    global_z = A._transform_latent(factors, periods, 0.99, "global", "global")
    assert not np.allclose(base, per_period_cap)
    assert not np.allclose(base, global_z)


def main() -> int:
    for fn in (
        test_composite_matches_the_written_board_form,
        test_simulate_labels_hits_the_period_rate,
        test_simulate_labels_is_monotone_in_the_latent,
        test_sharpen_at_one_is_the_identity,
        test_sharpen_preserves_the_period_mean,
        test_sharpen_moves_dispersion_in_the_expected_direction,
        test_paired_skill_is_invariant_to_duplicate_candidates,
        test_paired_skill_orders_a_better_predictor_first,
        test_transform_latent_reproduces_the_structural_helper,
        test_cap_scope_and_z_scope_change_the_result,
    ):
        fn()
        print(f"  ok  {fn.__name__}")
    print("round15 skill-audit tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
