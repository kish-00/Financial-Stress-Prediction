"""Contract tests for the official October submission schema."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        p = np.linspace(0.001, 0.999, 10)
        ids = np.array([f"ID_{i}" for i in range(10)])
        P.write_submission(ids, p, path)

        df = pd.read_csv(path)
        assert list(df.columns) == ["ID", "TargetLogLoss", "Target RAUC"]
        assert np.array_equal(
            df["TargetLogLoss"].to_numpy(), df["Target RAUC"].to_numpy()
        )
        assert np.array_equal(P.read_submission_targets(path), p)

        # Historical two-column files remain readable for audit purposes.
        legacy = Path(tmp) / "legacy.csv"
        pd.DataFrame({"ID": ids, "Target": p}).to_csv(legacy, index=False)
        assert np.array_equal(P.read_submission_targets(legacy), p)

        # A current file with different target columns is rejected, not
        # silently reduced to one of them.
        bad = Path(tmp) / "bad.csv"
        bad_df = df.copy()
        bad_df.loc[0, "Target RAUC"] += 0.01
        bad_df.to_csv(bad, index=False)
        try:
            P.read_submission_targets(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("mismatched target columns were accepted")

    print("submission-format tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
