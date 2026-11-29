"""
Contract tests for `code/analytic_skill.py`.

The exact estimator decides which files are selected and whether a submission
slot is spent, so its identities are pinned here rather than trusted:

* the board algebra and its relation to the un-normalised composite;
* the label-free posterior: exactly 15% per period, and identical to
  `code/structural.py`'s own calibration;
* the expected Log Loss and expected AUC against closed-form and Monte-Carlo
  references, including the tie-aware midrank identity that `roc_auc_score`
  also uses;
* the split-masking contract - midranks must be computed *inside* a split,
  which is the bug that silently produced an AUC above 1 when the 30,000-row
  table was sliced down to the 9,000 public rows;
* the probe families: a monotone transform preserves the ranking and moves
  only calibration, while additive noise moves both;
* the lottery machinery: the conditioning weights normalise, and greedy
  selection picks the probe that actually maximises the running maximum.

Synthetic inputs only, so the suite runs in a couple of seconds.

Run: `python code/test_analytic_skill.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analytic_skill as A
import pipeline as P
import structural as S


def close(a: float, b: float, tol: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= tol


def test_composite_matches_the_written_board_form():
    ll, auc = 0.2235, 0.9254
    assert close(A.board(ll, auc), 0.6 * (1.0 - ll / A.DENOMINATOR) + 0.4 * auc)
    assert close(A.board(ll, auc, denominator=1.0), 1.0 - A.comp(ll, auc))


def test_expected_log_loss_matches_the_definition():
    """E[-log q] under Bernoulli(p*) is the p*-weighted average."""
    rng = np.random.default_rng(0)
    n = 500
    p = rng.uniform(0.05, 0.95, n)
    q = rng.uniform(0.05, 0.95, n)
    expected = float(-np.mean(p * np.log(np.clip(q, 1e-15, 1 - 1e-15))
                              + (1 - p) * np.log1p(-np.clip(q, 1e-15, 1 - 1e-15))))
    assert close(A.expected_log_loss(q, p), expected, 1e-12)


def test_expected_auc_matches_a_monte_carlo_average():
    """The pairwise expectation must equal the mean realised AUC."""
    rng = np.random.default_rng(1)
    n = 2000
    p = rng.beta(1.0, 4.0, n)
    q = np.clip(p + 0.25 * rng.normal(size=n), 1e-6, 1 - 1e-6)
    exact = A.expected_auc(q, p)
    aucs = []
    for _ in range(300):
        y = (rng.random(n) < p).astype(float)
        aucs.append(roc_auc_score(y, q))
    mean, se = float(np.mean(aucs)), float(np.std(aucs, ddof=1) / np.sqrt(len(aucs)))
    assert abs(exact - mean) < 6 * se, (exact, mean, se)


def test_expected_auc_is_the_tie_aware_pairwise_average():
    """Half credit for a tie: checked against a brute-force double sum."""
    rng = np.random.default_rng(10)
    n = 60
    p = rng.uniform(0.05, 0.95, n)
    q = np.round(rng.uniform(0.05, 0.95, n), 1)     # many exact ties
    n1 = float(p.sum())
    n2 = float((1.0 - p).sum())
    brute = 0.0
    for i in range(n):
        for j in range(n):
            if i == j:
                continue          # a row never ranks against its own label
            if q[i] > q[j]:
                brute += p[i] * (1.0 - p[j])
            elif q[i] == q[j]:
                brute += 0.5 * p[i] * (1.0 - p[j])
    assert close(A.expected_auc(q, p), brute / (n1 * n2), 1e-12)


def test_realised_auc_midranks_match_sklearn():
    """On a realised label vector the midrank identity must equal sklearn."""
    rng = np.random.default_rng(11)
    n = 400
    p = rng.beta(1.0, 4.0, n)
    q = np.clip(p + 0.3 * rng.normal(size=n), 1e-6, 1 - 1e-6)
    y = (rng.random(n) < p).astype(float)
    table = A.ScoreTable(q)
    _, auc = table.realised(y)
    assert close(auc, roc_auc_score(y, q), 1e-12)


def test_realised_board_agrees_between_the_two_entry_points():
    """`ScoreTable.realised` and `matrix_board` must be the same computation."""
    rng = np.random.default_rng(2)
    n = 400
    p = rng.beta(1.0, 4.0, n)
    q = np.clip(p + 0.3 * rng.normal(size=n), 1e-6, 1 - 1e-6)
    y = (rng.random(n) < p).astype(float)
    table = A.ScoreTable(q)
    ll, auc = table.realised(y)
    log_q, log_1mq, avg_rank = A.stack_tables([q])
    vector = A.matrix_board(log_q, log_1mq, avg_rank, y)
    assert close(A.board(ll, auc), float(vector[0]), 1e-12)


def test_masking_must_happen_inside_the_score_table():
    """Midranks are defined on the rows scored, not on the full population.

    Slicing a 30,000-row table's midranks down to a 9,000-row subset yields an
    AUC above 1; building the table on the subset is the only correct order.
    """
    rng = np.random.default_rng(3)
    n = 3000
    p = rng.beta(1.0, 4.0, n)
    q = np.clip(p + 0.3 * rng.normal(size=n), 1e-6, 1 - 1e-6)
    mask = np.zeros(n, dtype=bool)
    mask[:1000] = True
    y = (rng.random(n) < p).astype(float)
    stacked = A.stack_tables([q])
    sliced = float(A.matrix_board(stacked[0][:, mask], stacked[1][:, mask],
                                  stacked[2][:, mask], y[mask])[0])
    inside = float(A.matrix_board(*A.stack_tables([q], mask=mask), y[mask])[0])
    subset = A.ScoreTable(q, mask=mask)
    ll, auc = subset.realised(y[mask])
    assert close(A.board(ll, auc), inside, 1e-12)
    assert abs(sliced - inside) > 1e-3, "the sliced form should be measurably wrong"
    assert 0.0 < auc < 1.0


def test_posterior_rate_and_calibration_identity():
    """p* has exactly 15% per period and equals structural's own calibration."""
    train, test, _ = P.load_raw()
    post = A.posterior(train, test)
    assert close(post.p_star.mean(), 0.15, 1e-9)
    for period in np.unique(post.periods):
        assert close(post.p_star[post.periods == period].mean(), 0.15, 1e-9)
    state = S.build_structural_state(
        train.drop(columns=[P.TARGET]), test, coefficients=S.DEFAULT_COEFFICIENTS)
    assert np.allclose(post.p_star, state.test_probabilities, atol=1e-12)


def test_temperature_probe_preserves_the_ranking():
    """A power transform plus one global rescale is monotone, so the AUC is
    exactly the input's while the Calibration moves."""
    rng = np.random.default_rng(4)
    n = 4000
    periods = np.arange(n) % 3
    p = rng.beta(1.0, 4.0, n)
    base_auc = A.expected_auc(p, p)
    for t in (0.98, 0.95, 0.90, 0.80):
        q = A.temperature_probe(p, t, periods=periods)
        order = np.argsort(p, kind="mergesort")
        assert np.all(np.diff(q[order]) >= -1e-15), "the transform must be monotone"
        assert close(A.expected_auc(q, p), base_auc, 1e-12)
        assert float(np.std(q)) < float(np.std(p))       # a < 1 flattens
        assert A.expected_board(q, p) < A.expected_board(p, p)


def test_noise_probe_moves_both_ranking_and_calibration():
    rng = np.random.default_rng(5)
    n = 4000
    periods = np.arange(n) % 3
    p = rng.beta(1.0, 4.0, n)
    base = A.expected_board(p, p)
    quiet = A.expected_board(A.noise_probe(p, 0.005, 1, periods=periods), p)
    loud = A.expected_board(A.noise_probe(p, 0.050, 1, periods=periods), p)
    assert base > quiet > loud


def test_dedupe_keeps_the_first_of_identical_vectors():
    rng = np.random.default_rng(6)
    q = rng.uniform(0.01, 0.9, 100)
    out = A.dedupe({"first": q, "second": q.copy(), "third": q * 1.0})
    assert list(out) == ["first"]


def test_condition_on_readings_normalises_and_shrinks_ess():
    rng = np.random.default_rng(7)
    reps, k = 500, 3
    draws = rng.normal(0, 1e-4, (reps, k))
    weights, info = A.condition_on_readings(draws, np.zeros(k))
    assert close(weights.sum(), 1.0, 1e-12)
    assert 0 < info["ess"] <= reps
    assert (weights >= 0).all()


def test_greedy_probe_set_picks_the_best_first_probe():
    """With one probe, greedy must pick the candidate with the best expectation."""
    rng = np.random.default_rng(8)
    reps = 400
    scores = rng.normal(0, 1e-4, (reps, 5))
    scores[:, 3] += 5e-4                     # candidate 3 is the clear winner
    weights = np.full(reps, 1.0 / reps)
    chosen = A.greedy_probe_set(scores, 0.7447, 0.7447, weights, list(range(5)), 1)
    assert chosen == [3]


def test_greedy_probe_set_returns_k_probes_without_repeats():
    rng = np.random.default_rng(9)
    reps, n = 200, 12
    scores = rng.normal(0, 1e-4, (reps, n))
    weights = np.full(reps, 1.0 / reps)
    chosen = A.greedy_probe_set(scores, 0.7447, 0.7447, weights, list(range(n)), 8)
    assert len(chosen) == 8
    assert len(set(chosen)) == 8


def test_author_receipts_are_structured_and_separated_by_provenance():
    """Platform receipts and prose receipts must be distinguishable."""
    receipts = A.author_receipts()
    assert len(receipts) >= 20
    for row in receipts:
        assert set(("name", "file", "public_score", "source")) <= set(row)
        assert row["source"].startswith(("platform_json", "final_report_prose"))
    asserted = [r for r in receipts if r["log_loss"] is not None]
    assumed = [r for r in receipts if r.get("mapping_assumed")]
    assert asserted and len(receipts) - len(asserted) >= 0
    # the mapping_assumed ones are prose entries only
    assert all(r["source"].startswith("final_report_prose") for r in assumed)


def main() -> int:
    for fn in (
        test_composite_matches_the_written_board_form,
        test_expected_log_loss_matches_the_definition,
        test_expected_auc_matches_a_monte_carlo_average,
        test_expected_auc_is_the_tie_aware_pairwise_average,
        test_realised_auc_midranks_match_sklearn,
        test_realised_board_agrees_between_the_two_entry_points,
        test_masking_must_happen_inside_the_score_table,
        test_posterior_rate_and_calibration_identity,
        test_temperature_probe_preserves_the_ranking,
        test_noise_probe_moves_both_ranking_and_calibration,
        test_dedupe_keeps_the_first_of_identical_vectors,
        test_condition_on_readings_normalises_and_shrinks_ess,
        test_greedy_probe_set_picks_the_best_first_probe,
        test_greedy_probe_set_returns_k_probes_without_repeats,
        test_author_receipts_are_structured_and_separated_by_provenance,
    ):
        fn()
        print(f"  ok  {fn.__name__}")
    print("analytic-skill tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())