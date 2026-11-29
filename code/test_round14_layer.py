"""Contract tests for `code/round14_logistic_layer.py`.

Pins the properties a board probe is allowed to rely on:

1. the leave-one-period-out fold discipline (a period's predictions are invariant
   to that period's own labels - the leakage property);
2. the blend identity at w=0;
3. determinism of the layer fit;
4. the feature block construction (finite, label-free, the expected counts).

Run: `python code/test_round14_layer.py`
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import round14_logistic_layer as R  # noqa: E402


def make_data(n_per_period: int = 400, n_periods: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_per_period * n_periods, 7))
    periods = np.tile(np.arange(n_periods), n_per_period)
    linear = z[:, 0] + 0.35 * z[:, 1] + periods * 0.0 + rng.normal(scale=0.35)
    y = (linear > np.quantile(linear, 0.85)).astype(int)
    member = np.clip(
        0.15 + 0.10 * (linear - linear.min()) / (np.ptp(linear) + 1e-9), 1e-6, 1 - 1e-6
    )
    return z, y, periods, member


def test_lopo_is_blind_to_the_held_periods_labels() -> None:
    z, y, periods, member = make_data()
    ml = np.log(np.clip(member, 1e-9, 1 - 1e-9))
    x, names = R.build_layer_features(ml, z, R.CONFIGS["ix7l"])
    oof_a, _ = R.lopo_layer_predictions(x, y, periods, 1.0, len(np.unique(periods)))

    y_perturbed = y.copy()
    y_perturbed[periods == 0] = 1 - y_perturbed[periods == 0]
    oof_b, _ = R.lopo_layer_predictions(x, y_perturbed, periods, 1.0, len(np.unique(periods)))

    held = oof_a[periods == 0]
    assert np.array_equal(held, oof_b[periods == 0]), (
        "held-out period predictions moved when its own labels changed"
    )
    assert not np.array_equal(oof_a[periods == 2], oof_b[periods == 2]), (
        "training-period labels had no effect - the fold is not actually fitting"
    )


def test_blend_identity_and_monotone_direction() -> None:
    member = np.array([0.1, 0.2, 0.7, 0.9])
    layer = np.array([0.3, 0.05, 0.4, 0.99])
    assert np.array_equal(R.blend(member, layer, 0.0), member)
    assert np.array_equal(R.blend(member, layer, 1.0), layer)
    mid = R.blend(member, layer, 0.5)
    assert np.all(mid >= np.minimum(member, layer) - 1e-12)
    assert np.all(mid <= np.maximum(member, layer) + 1e-12)


def test_layer_fit_is_deterministic() -> None:
    z, y, periods, member = make_data()
    ml = np.log(np.clip(member, 1e-9, 1 - 1e-9))
    x, _ = R.build_layer_features(ml, z, R.CONFIGS["ix7"])
    a, _ = R.lopo_layer_predictions(x, y, periods, 3.0, 4)
    b, _ = R.lopo_layer_predictions(x, y, periods, 3.0, 4)
    assert np.allclose(a, b, atol=0, rtol=0)


def test_feature_blocks_are_finite_and_sized() -> None:
    z, y, periods, member = make_data()
    ml = np.log(np.clip(member, 1e-9, 1 - 1e-9))
    for name, blocks in R.CONFIGS.items():
        x, names = R.build_layer_features(ml, z, blocks)
        expected = 1 + ("z7" in blocks) * 7 + ("ix7" in blocks) * 21 + ("ix7l" in blocks) * 7
        assert x.shape == (len(y), expected), f"{name}: {x.shape} vs {expected}"
        assert names[0] == "member_logit" and len(names) == expected
        assert np.isfinite(x).all(), f"{name}: non-finite features"
    # the interaction budget stays inside the family that transferred onto the
    # board (moderate): 36 columns on 40,000 rows. The high-weight expanded
    # family inverted on the board and is not reproduced here.
    x_widest, _ = R.build_layer_features(ml, z, R.CONFIGS["ix7l"])
    assert x_widest.shape[1] == 36


def main() -> int:
    for fn in (
        test_lopo_is_blind_to_the_held_periods_labels,
        test_blend_identity_and_monotone_direction,
        test_layer_fit_is_deterministic,
        test_feature_blocks_are_finite_and_sized,
    ):
        fn()
        print(f"  ok  {fn.__name__}")
    print("round14 layer tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())