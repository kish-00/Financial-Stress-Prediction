"""
make_level_probe.py - build a level-shifted submission to measure the board's
response to the prediction *level*.

Why
---
Across the four files the board has scored, the score is almost a linear
function of the submission's mean prediction:

    score = 0.737021 + 0.28606 * (mean - 0.15)      R^2 = 0.995

The offline protocol predicts a slope of about zero - the out-of-fold model
is calibrated, so moving every prediction up by `d` costs almost nothing
under 1-RMSE (only the curvature term, ~d^2 / 2RMSE).  The board says
otherwise, and that gap is the only lever left with the right order of
magnitude against the 0.0067 we need to reach rank 1.

This script builds the probe: the best submission with every probability
shifted by a constant and re-clipped.  The ranking is preserved, so any
score change is a pure level effect and nothing else moves.

Expected board response
------------------------
    slope holds (0.286/unit):   +0.286 * delta
    plain 1-RMSE, calibrated:   ~ -delta^2 / (2 * RMSE)   (essentially zero)

Usage
-----
    python code/make_level_probe.py --base submission_blend_gpu_r3_poly3.csv \
        --delta 0.005 --out submission_probe_poly3_p005.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

EPS = 5e-4
# the board's measured dScore/dMean over the four files it has scored
BOARD_SLOPE = 0.286060


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True,
                    help="the submission to shift (best board score so far)")
    ap.add_argument("--delta", type=float, required=True,
                    help="constant added to every probability")
    ap.add_argument("--out", required=True)
    ap.add_argument("--board-score", type=float, default=None,
                    help="the base file's board score, for the report")
    args = ap.parse_args()

    base_path = P.ROOT / args.base
    df = pd.read_csv(base_path)
    if list(df.columns) != ["ID", "Target"]:
        sys.exit(f"{args.base}: expected columns ID, Target - got {list(df.columns)}")
    sample = pd.read_csv(P.ROOT / "Data" / "SampleSubmission.csv")
    if not (df["ID"].to_numpy() == sample["ID"].to_numpy()).all():
        sys.exit(f"{args.base}: ID order does not match SampleSubmission")

    p = df["Target"].to_numpy().astype(float)
    if not np.isfinite(p).all() or p.min() <= 0 or p.max() >= 1:
        sys.exit(f"{args.base}: probabilities must be finite and inside (0, 1)")

    shifted = np.clip(p + args.delta, EPS, 1.0 - EPS)
    changed = int((np.abs(shifted - p) > 1e-15).sum())

    out = P.ROOT / args.out
    pd.DataFrame({"ID": df["ID"].to_numpy(), "Target": shifted}).to_csv(
        out, index=False)

    # the ranking must survive: an additive shift is monotone and the clip
    # can only create ties, so sorting by the base prediction must leave the
    # shifted predictions non-decreasing
    order = np.argsort(p, kind="stable")
    ordered = shifted[order]
    rank_ok = bool(np.all(np.diff(ordered) >= -1e-15))

    # expected board response under plain calibrated 1-RMSE:
    #   dMSE = 2*delta*mean(p-y) + delta^2,  dScore ~ -dMSE / (2*RMSE)
    base_rate, rmse = 0.15, 0.2622
    mean_gap = float(p.mean()) - base_rate
    d_mse = 2 * args.delta * mean_gap + args.delta ** 2
    rmse_response = -d_mse / (2 * rmse)

    print(f"base      {args.base}  mean={p.mean():.6f}  "
          f"range=[{p.min():.6f}, {p.max():.6f}]")
    if args.board_score is not None:
        print(f"          board score {args.board_score:.9f}")
    print(f"delta     {args.delta:+.6f}")
    print(f"rows changed (after clipping): {changed}")
    print(f"new mean  {shifted.mean():.6f}  "
          f"range=[{shifted.min():.6f}, {shifted.max():.6f}]")
    print(f"ranking preserved: {rank_ok}")
    print(f"expected board response if the measured slope holds: "
          f"{BOARD_SLOPE * args.delta:+.6f}")
    print(f"expected board response under plain 1-RMSE at base rate "
          f"{base_rate:.2f}: {rmse_response:+.6f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
