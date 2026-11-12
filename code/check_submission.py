"""
Validate a submission file before a leaderboard slot is spent on it.

Every failure mode here costs a submission out of the daily budget (10/day),
so the check is deliberately strict and prints one line per rule.  Exit code
is 0 only when every rule passes.

Rules
-----
1. file exists and is readable as CSV
2. exactly two columns, named ``ID`` and ``Target``
3. one row per test customer, no duplicates
4. IDs identical to ``Data/SampleSubmission.csv`` *in the same order*
5. Target is numeric, finite, with no missing values
6. every probability strictly inside (0, 1)  - the board takes probabilities,
   and an exact 0.0/1.0 is never what we meant to write
7. prediction mean close to the training base rate (calibration sanity under
   the 1-RMSE metric, where a shifted mean is punished on every row)
8. no constant / degenerate prediction column

Usage
-----
    python code/check_submission.py submission_v5blend.csv [more.csv ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# the label is positive for ~15% of training rows; a submission whose mean is
# far from this is almost certainly miscalibrated rather than "clever".
BASE_RATE = 0.15
MEAN_TOL = 0.03


def check(path: Path) -> bool:
    print(f"\n=== {path.name} ===")
    ok = True

    def fail(msg: str) -> None:
        nonlocal ok
        ok = False
        print(f"  FAIL  {msg}")

    def passed(msg: str) -> None:
        print(f"  ok    {msg}")

    if not path.exists():
        fail("file does not exist")
        return False

    try:
        sub = pd.read_csv(path)
    except Exception as exc:  # unreadable CSV
        fail(f"cannot read as CSV: {exc}")
        return False

    # 2. columns
    if list(sub.columns) != ["ID", "Target"]:
        fail(f"columns are {list(sub.columns)}, expected ['ID', 'Target']")
        return False
    passed("columns are ID, Target")

    # 3. duplicates
    n_dup = int(sub["ID"].duplicated().sum())
    if n_dup:
        fail(f"{n_dup} duplicated ID(s)")
    else:
        passed(f"{len(sub)} unique IDs")

    # 4. ID order against the sample submission
    _, _, sample = P.load_raw()
    sample_ids = sample["ID"].to_numpy()
    sub_ids = sub["ID"].to_numpy()
    if len(sub_ids) != len(sample_ids):
        fail(f"{len(sub_ids)} rows, expected {len(sample_ids)}")
    elif not np.array_equal(sub_ids, sample_ids):
        if set(sub_ids) == set(sample_ids):
            fail("IDs match but are in a different order than SampleSubmission")
        else:
            fail("IDs do not match SampleSubmission")
    else:
        passed("IDs match SampleSubmission exactly, in order")

    # 5. numeric / finite
    target = pd.to_numeric(sub["Target"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target).all():
        fail(f"{int((~np.isfinite(target)).sum())} non-finite or missing Target value(s)")
    else:
        passed("all Target values are finite numbers")

    # 6. strictly inside (0, 1)
    if target.size:
        lo, hi = float(target.min()), float(target.max())
        if not (lo > 0.0 and hi < 1.0):
            fail(f"probabilities must be strictly inside (0, 1); range is [{lo:.6g}, {hi:.6g}]")
        else:
            passed(f"probabilities strictly inside (0, 1): [{lo:.6g}, {hi:.6g}]")

    # 7. mean vs base rate
    if target.size:
        mean = float(target.mean())
        if abs(mean - BASE_RATE) > MEAN_TOL:
            fail(f"mean {mean:.4f} is {abs(mean - BASE_RATE):.4f} away from the "
                 f"{BASE_RATE:.2f} base rate (tolerance {MEAN_TOL})")
        else:
            passed(f"mean {mean:.4f} is within {MEAN_TOL} of the {BASE_RATE:.2f} base rate")

    # 8. not degenerate
    if target.size and float(np.std(target)) < 1e-6:
        fail("Target column is constant")
    elif target.size:
        passed(f"Target std {float(np.std(target)):.4f}, "
               f"{int((target > 0.5).sum())} predictions above 0.5")

    print(f"  => {'PASS' if ok else 'FAIL'}")
    return ok


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    paths = [Path(a) for a in sys.argv[1:]]
    results = [(p, check(p)) for p in paths]

    print("\n" + "=" * 60)
    for p, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {p.name}")
    bad = [p.name for p, ok in results if not ok]
    if bad:
        print(f"\n{len(bad)} file(s) failed the gate: {', '.join(bad)}")
        return 1
    print("\nall files passed the gate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
