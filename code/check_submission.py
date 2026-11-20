"""
Validate a submission file before a leaderboard slot is spent on it.

Every failure mode here costs a submission out of the daily budget, so the
check is deliberately strict and prints one line per rule.  Exit code is 0
only when every rule passes.

Rules
-----
1. file exists and is readable as CSV
2. exactly three columns, named ``ID``, ``TargetLogLoss``, ``Target RAUC``
3. both target columns contain the same probability vector
4. one row per test customer, no duplicates
5. IDs identical to ``Data/SampleSubmission.csv`` *in the same order*
6. target values are numeric, finite, with no missing values
7. every probability strictly inside (0, 1)
8. prediction mean close to the training base rate (calibration sanity)
9. no constant / degenerate prediction column

The bundled ``Data/SampleSubmission.csv`` still has the obsolete
``ID,Target`` shape, but its ID order remains the canonical order.

Usage
-----
    python code/check_submission.py submission_r11_candidate.csv [more.csv ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# The label is positive for ~15% of training rows; a submission whose mean is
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

    # 2. exact current competition schema
    if list(sub.columns) != P.SUBMISSION_COLUMNS:
        fail(
            f"columns are {list(sub.columns)}, expected "
            f"{P.SUBMISSION_COLUMNS}"
        )
        return False
    passed("columns are ID, TargetLogLoss, Target RAUC")

    # 3. both metric columns must carry the identical probability vector
    ll_raw = pd.to_numeric(sub["TargetLogLoss"], errors="coerce")
    rauc_raw = pd.to_numeric(sub["Target RAUC"], errors="coerce")
    if ll_raw.isna().any() or rauc_raw.isna().any():
        fail("one or both target columns contain non-numeric/missing values")
        target = np.array([], dtype=float)
    else:
        ll = ll_raw.to_numpy(dtype=float)
        rauc = rauc_raw.to_numpy(dtype=float)
        if np.array_equal(ll, rauc):
            passed("TargetLogLoss and Target RAUC are identical on every row")
            target = ll
        else:
            max_diff = float(np.max(np.abs(ll - rauc))) if len(ll) else np.inf
            fail(
                "the two target columns must contain identical probabilities; "
                f"max difference is {max_diff:.12g}"
            )
            target = ll

    # 4. duplicates
    n_dup = int(sub["ID"].duplicated().sum())
    if n_dup:
        fail(f"{n_dup} duplicated ID(s)")
    else:
        passed(f"{len(sub)} unique IDs")

    # 5. ID order against the sample submission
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

    # 6. numeric / finite
    if target.size:
        if not np.isfinite(target).all():
            fail(
                f"{int((~np.isfinite(target)).sum())} non-finite or missing "
                "Target value(s)"
            )
        else:
            passed("all Target values are finite numbers")

        # 7. strictly inside (0, 1)
        lo, hi = float(target.min()), float(target.max())
        if not (lo > 0.0 and hi < 1.0):
            fail(
                "probabilities must be strictly inside (0, 1); "
                f"range is [{lo:.6g}, {hi:.6g}]"
            )
        else:
            passed(
                f"probabilities strictly inside (0, 1): [{lo:.6g}, {hi:.6g}]"
            )

        # 8. mean vs base rate
        mean = float(target.mean())
        if abs(mean - BASE_RATE) > MEAN_TOL:
            fail(
                f"mean {mean:.4f} is {abs(mean - BASE_RATE):.4f} away from the "
                f"{BASE_RATE:.2f} base rate (tolerance {MEAN_TOL})"
            )
        else:
            passed(
                f"mean {mean:.4f} is within {MEAN_TOL} of the "
                f"{BASE_RATE:.2f} base rate"
            )

        # 9. not degenerate
        if float(np.std(target)) < 1e-6:
            fail("Target columns are constant")
        else:
            passed(
                f"Target std {float(np.std(target)):.4f}, "
                f"{int((target > 0.5).sum())} predictions above 0.5"
            )
    else:
        fail("no target values available for numeric/probability checks")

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
