"""Regression tests for the v6 feature builder.

The important contract is composition: when round-8 interaction families are
requested, the v6 window parts must still be appended.  An earlier
``build_features_v6`` implementation returned the v4 matrix early in that
branch, silently turning every `families + parts` experiment into a v4-only
experiment.

Run:
    python code/test_fev6.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

import fev6


def main() -> int:
    X, Xt, y, train_ids, test_ids, meta = fev6.build_features_v6(
        parts=["mom"],
        level=3,
        families=["interact"],
        top_cols=["bal_mean6", "bal_std6"],
    )

    assert "wx_bal_mom1" in X.columns, "v6 window part was dropped"
    assert "wx_paybill_volume_mom1" in X.columns, "v6 window part is incomplete"
    assert "b6_bal_mean6_x_bal_std6" in X.columns, "v4 family was dropped"
    assert meta["v6_parts"] == ["mom"], meta["v6_parts"]
    assert meta["families"] == ["interact"], meta["families"]
    assert len(X) == len(y) == 40_000
    assert len(Xt) == len(test_ids) == 30_000

    # A window difference must equal the corresponding raw month difference.
    expected = (X["m1_daily_avg_bal"].to_numpy(float)
                - X["m2_daily_avg_bal"].to_numpy(float))
    got = X["wx_bal_mom1"].to_numpy(float)
    # The matrix is float32, so near-cancelling large balances can differ by
    # a few 1e-2 from the float64 reference calculation.
    assert np.allclose(got, expected, rtol=1e-6, atol=5e-2)

    print("v6 feature-builder tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
