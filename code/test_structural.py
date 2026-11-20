"""Contract tests for the structural probit prior.

Run:
    python code/test_structural.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S


def main() -> int:
    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_features = train.drop(columns=[P.TARGET])

    periods = S.snapshot_periods(len(train), len(test))
    assert periods.shape == (len(train) + len(test),)
    assert np.bincount(periods, minlength=7).tolist() == [10_000] * 7

    state = S.build_structural_state(
        train_features,
        test,
        y=y,
        coefficients=S.DEFAULT_COEFFICIENTS,
    )
    assert state.factors.shape == (len(train) + len(test), 7)
    assert np.isfinite(state.factors).all()
    assert np.isfinite(state.z_factors).all()
    assert np.isfinite(state.probabilities).all()

    # Every period is calibrated to the known 15% rate, without using labels.
    for period in range(7):
        mask = periods == period
        assert abs(float(state.probabilities[mask].mean()) - 0.15) < 1e-10

    # Fold-local probit coefficients recover the published generator closely.
    for held in range(P.N_PERIODS):
        fit_mask = periods[: len(y)] != held
        coef = S.fit_probit_coefficients(
            state.z_factors[: len(y)], y, periods[: len(y)], fit_mask=fit_mask
        )
        assert np.max(np.abs(coef - S.DEFAULT_COEFFICIENTS)) < 0.04, (
            held, coef, S.DEFAULT_COEFFICIENTS
        )

    # The label-free prior is already a strong discriminator on this data.
    comp, ll, auc = P.comp_metric(y, state.train_probabilities)
    assert ll < 0.230, ll
    assert auc > 0.920, auc
    assert comp < 0.168, comp

    print(
        "structural tests: OK "
        f"(fixed prior comp={comp:.6f}, ll={ll:.6f}, auc={auc:.6f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
