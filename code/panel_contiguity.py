"""
Is the customer panel CONTIGUOUS in time?

Why this matters
----------------
Every feature in the project is computed from ONE row's six monthly columns
(m1..m6).  If a customer's consecutive rows cover *adjacent* six-month
windows (row p = months 6p-5..6p), then the customer's seven rows form a
single 42-month history and the previous row's window is legitimate
history for the next row - for the TEST rows too (the test set has three
consecutive rows per customer).  That would give the model 12, 18, ... months
of context instead of 6, which is a different order of magnitude of
information than anything else that has been tried.

Earlier work concluded "the month windows do not roll forward between a
customer's consecutive rows" and stopped there.  That statement is about
*overlap* (row p+1 does not repeat row p's months).  Contiguity is a
different question: row p's LAST month may be the month immediately before
row p+1's FIRST month.  This script settles it.

Test
----
For a stable series (daily_avg_bal, paybill_volume) compare, across all
customers:

    within  : |m2 - m1| / (m1 + m2) inside one row        (adjacent months)
    across  : |next_row.m1 - this_row.m6| / (...)         (the boundary)
    random  : |next_row.m1 - this_row.m1| / (...)         (6 months apart)

If the panel is contiguous, `across` should look like `within`, not like
`random`.  A median test (customer-level) is reported, plus the share of
customers where the boundary jump is smaller than the within-row jump.

Usage:
    python code/panel_contiguity.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

SERIES = [
    ("bal", "m{i}_daily_avg_bal"),
    ("paybill_volume", "m{i}_paybill_volume"),
    ("withdraw_volume", "m{i}_withdraw_volume"),
    ("paybill_value", "m{i}_paybill_total_value"),
]


def reljump(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Scale-free distance between two monthly observations."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.abs(a) + np.abs(b) + 1.0
    return np.abs(a - b) / denom


def main() -> int:
    train, test, sample = P.load_raw()
    n_tr = len(train)
    both = pd.concat([train, test], axis=0, ignore_index=True)

    # customer-major layout: rows come in blocks of 4 (train) and 3 (test)
    out = {}
    for name, tmpl in SERIES:
        cols = [tmpl.format(i=i) for i in range(1, 7)]
        arr = both[cols].to_numpy(dtype=float)

        rec = {}
        # ---- train block: rows 4c .. 4c+3 -> c = 0..9999 ------------------ #
        blocks = arr[:n_tr].reshape(-1, 4, 6)
        for c in range(blocks.shape[1] - 1):
            p, q = blocks[:, c, :], blocks[:, c + 1, :]
            within = reljump(p[:, 0], p[:, 1])
            across = reljump(p[:, 5], q[:, 0])
            random = reljump(p[:, 0], q[:, 0])
            rec[f"train boundary {c}->{c+1}"] = {
                "within_median": float(np.median(within)),
                "across_median": float(np.median(across)),
                "random_median": float(np.median(random)),
                "share_across_le_within": float((across < within).mean()),
            }
        # ---- test block: 3 consecutive rows per customer ------------------ #
        tblocks = arr[n_tr:].reshape(-1, 3, 6)
        for c in range(tblocks.shape[1] - 1):
            p, q = tblocks[:, c, :], tblocks[:, c + 1, :]
            within = reljump(p[:, 0], p[:, 1])
            across = reljump(p[:, 5], q[:, 0])
            random = reljump(p[:, 0], q[:, 0])
            rec[f"test boundary {c}->{c+1}"] = {
                "within_median": float(np.median(within)),
                "across_median": float(np.median(across)),
                "random_median": float(np.median(random)),
                "share_across_le_within": float((across < within).mean()),
            }
        # ---- train -> test boundary (the one that matters for row 1 of test) #
        tr_last = arr[:n_tr].reshape(-1, 4, 6)[:, 3, :]
        te_first = arr[n_tr:].reshape(-1, 3, 6)[:, 0, :]
        within = reljump(tr_last[:, 0], tr_last[:, 1])
        across = reljump(tr_last[:, 5], te_first[:, 0])
        random = reljump(tr_last[:, 0], te_first[:, 0])
        rec["train->test boundary"] = {
            "within_median": float(np.median(within)),
            "across_median": float(np.median(across)),
            "random_median": float(np.median(random)),
            "share_across_le_within": float((across < within).mean()),
        }
        out[name] = rec
        print(f"\n=== {name} ===")
        for k, v in rec.items():
            print(f"  {k:22s} within={v['within_median']:.4f} "
                  f"across={v['across_median']:.4f} "
                  f"random={v['random_median']:.4f} "
                  f"share(across<within)={v['share_across_le_within']:.3f}")

    verdict = {}
    for name, rec in out.items():
        ratios = [v["across_median"] / max(v["random_median"], 1e-9)
                  for k, v in rec.items() if k != "train->test boundary"]
        verdict[name] = {
            "across_over_random_median": float(np.median(ratios)),
            "contiguous": bool(np.median(ratios) < 0.9),
        }
    print("\n=== verdict ===")
    for name, v in verdict.items():
        print(f"  {name:20s} across/random={v['across_over_random_median']:.3f} "
              f"contiguous={v['contiguous']}")
    Path("outputs/panel_contiguity.json").write_text(
        json.dumps({"details": out, "verdict": verdict}, indent=2))
    print("\nwrote outputs/panel_contiguity.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
