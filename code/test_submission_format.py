"""Contract tests for the official October submission schema.

The October board scores a single ``Target`` column; a file written in the
sibling edition's ``ID,TargetLogLoss,Target RAUC`` form is rejected with
"Submission is missing the following columns: Target" (submission IDs
oFKHML84 and rRm9yJfW).  Those tests pin the contract down in both directions:

* the writer emits exactly ``ID,Target``,
* the reader still accepts the sibling form so the 20-23 Nov artefacts stay
  auditable, but
* the reader refuses to silently guess on anything else,
* ``code/check_submission.py`` rejects the sibling form outright, so a board
  slot cannot be spent on it again.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

import check_submission as CS


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "submission.csv"
        p = np.linspace(0.001, 0.999, 10)
        ids = np.array([f"ID_{i}" for i in range(10)])
        P.write_submission(ids, p, path)

        df = pd.read_csv(path)
        assert list(df.columns) == ["ID", "Target"], list(df.columns)
        assert np.array_equal(df["Target"].to_numpy(), p)
        assert np.array_equal(P.read_submission_targets(path), p)

        # The sibling edition's three-column form is readable but not writable.
        sibling = Path(tmp) / "sibling.csv"
        pd.DataFrame({
            "ID": ids,
            "TargetLogLoss": p,
            "Target RAUC": p.copy(),
        }).to_csv(sibling, index=False)
        assert np.array_equal(P.read_submission_targets(sibling), p)

        # The gate rejects both the sibling form and a shuffled column order,
        # so neither can reach the board again.
        assert CS.check(sibling) is False
        reordered = Path(tmp) / "reordered.csv"
        df[["Target", "ID"]].to_csv(reordered, index=False)
        assert CS.check(reordered) is False

        # Unknown column sets are refused, not silently reduced.
        bad = Path(tmp) / "bad.csv"
        pd.DataFrame({"ID": ids, "Pred": p}).to_csv(bad, index=False)
        try:
            P.read_submission_targets(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("an unknown column set was accepted")

    print("submission-format tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())