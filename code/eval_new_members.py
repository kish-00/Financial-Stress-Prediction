"""
eval_new_members.py - the pre-committed acceptance test for a new GPU member.

The question it answers: does a *trained* member at MLP-family residual
correlation carry enough strength to earn simplex weight, and does the blend
with it clear the ship gate?  It reports the value map, hands the gate to the
same `nested_prob_score` the gate itself uses, and states the verdict so the
acceptance rule is decided *before* the GPU hours are spent.

The thresholds are **measured on the real 4-member simplex** against the
incumbent blend, not taken from the pairwise relaxation - see
`docs/CLOSED_LEADS.md` §9 for why that distinction is worth ~0.005 of solo:

    rho vs blend | solo for any weight | solo for gain >= +0.001
    0.9734        | 0.7325              | 0.7367
    0.9352        | 0.7253              | 0.7326
    0.9303        | 0.7244              | 0.7320
    0.9160        | 0.7215              | 0.7299
    0.9043        | 0.7193              | 0.7282

Round 6 ran this against TabM and RealMLP regressors: both earned zero weight,
and the reason turned out to be structural (rho is a function of solo,
R^2 = 0.999 over 100 members) rather than incidental.  The script stays as the
standing acceptance test, so a later round can falsify that closure in minutes
instead of by burning a GPU week.

Usage
-----
    python code/eval_new_members.py \
        --incumbent "xgb_tuned_gpu_multi_s1337;cat_tuned_f10;cat_tuned_gpu_r3_c6000_s42" \
        --members tabm_reg_k100_s42 realmlp_reg_k100_s42 --extra-dir outputs_gpu_tfm

The value map uses the *uncalibrated* incumbent blend as its yardstick, to
match the table above.  The gate uses the calibrated pipeline, because that is
what ships.

Round 6, verbatim:

| member | solo | rho | weight | verdict |
|---|---|---|---|---|
| tabm_reg_k100_s42 | 0.73011 | 0.9763 | 0.0000 | BLOCKED |
| realmlp_reg_k100_s42 | 0.72780 | 0.9691 | 0.0000 | BLOCKED |
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.model_selection import StratifiedKFold

import blend_rmse as BR
import pipeline as P
import select_members as SM

# measured on the real simplex; see docs/CLOSED_LEADS.md §9
THRESHOLD_GAIN = 0.001
MIN_SOLO_FOR_GAIN = {  # rho -> solo needed for THRESHOLD_GAIN
    0.9734: 0.7367, 0.9352: 0.7326, 0.9303: 0.7320,
    0.9160: 0.7299, 0.9043: 0.7282,
}


def load_members(incumbent: list[str], candidates: list[str],
                 extra_dirs: list[str]) -> dict[str, np.ndarray]:
    """OOF matrix for the incumbents and each candidate member."""
    pool = SM.load_pool([], exclude_artifacts=False, extra_dirs=extra_dirs)
    out = {}
    for t in [x for x in incumbent if x]:
        if t not in pool:
            raise SystemExit(f"incumbent member {t!r} not found in the pool")
        out[t] = pool[t][0]
    for t in candidates:
        if t not in pool:
            raise SystemExit(f"candidate member {t!r} not found in the pool; "
                             f"available new tags include "
                             f"{[k for k in pool if 'tabicl' in k or 'tabm' in k]}")
        out[t] = pool[t][0]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incumbent", required=True,
                    help="semicolon-separated incumbent member tags")
    ap.add_argument("--members", nargs="*", default=[],
                    help="candidate member tags to evaluate")
    ap.add_argument("--extra-dir", nargs="*", default=None,
                    help="extra directories to pull members from "
                         "(e.g. outputs_gpu_tfm)")
    ap.add_argument("--calibrate", default="poly3_mean",
                    choices=["none", "poly3", "poly3_mean"],
                    help="calibration stage the gate must judge")
    args = ap.parse_args()

    inc = [m for m in args.incumbent.split(";") if m]
    if not args.members:
        raise SystemExit("no candidate members given (--members)")

    _, _, y, _, _, _ = P.build_features(level=1)
    data = load_members(inc, args.members, args.extra_dir or [])
    Pm_inc = np.array([data[t] for t in inc]).T
    w = BR.fit_prob(Pm_inc, y)
    blend = BR.safe_clip(Pm_inc @ w)
    rb = blend - y
    sb = float(np.sqrt(np.mean(rb ** 2)))
    base1 = P.board_score(y, blend)
    print(f"incumbent blend ({' '.join(inc)}): board_score={base1:.6f} "
          f"RMSE={sb:.6f}\n")

    # ------------------------------------------------------- value map
    print(f"{'member':22s} {'solo':>9s} {'rho':>7s} {'bound':>7s} "
          f"{'w_m':>7s} {'gain':>9s} {'verdict':>22s}")
    winners = []
    for t in args.members:
        om = data[t]
        rm = om - y
        sm = float(np.sqrt(np.mean(rm ** 2)))
        rho = float(np.mean(rb * rm) / (sb * sm))
        solo = P.board_score(y, om)
        pred = rho < sb / sm
        M = np.column_stack([Pm_inc, om])
        w4 = BR.fit_prob(M, y)
        gain = P.board_score(y, BR.safe_clip(M @ w4)) - base1
        earns = w4[-1] > 1e-6
        # nearest measured threshold on the rho grid
        near = min(MIN_SOLO_FOR_GAIN, key=lambda r: abs(r - rho))
        need = MIN_SOLO_FOR_GAIN[near]
        if not earns:
            verdict = "BLOCKED (w=0)"
        else:
            winners.append((t, gain, rho, near, need))
            if gain >= THRESHOLD_GAIN:
                verdict = "at the frontier (>= +0.001)"
            elif solo >= need:
                verdict = f"meagre (+{gain:.6f})"
            else:
                verdict = f"meagre: solo {solo:.5f} < {need:.4f} needed"
        print(f"{t:22s} {solo:9.5f} {rho:7.4f} {sb / sm:7.4f} "
              f"{w4[-1]:7.4f} {gain:+9.6f} {verdict:>22s}")

    if not winners:
        print("\nNo candidate earns any simplex weight, so the gate does not "
              "need to run: a zero-weight member adds a lot of noise and no "
              "signal, and the incumbent blend stays the shipped candidate.")
        return 0

    # ------------------------------------------------------------- gate
    # The gate is the arbiter, not the value map: run it for every weight
    # earner, strongest first.  The frontier is context for how good the
    # member would have to be to matter - nothing in the current pool clears
    # it (the best non-incumbent is worth ~+0.00003), so a positive gate
    # margin is news.
    print(f"\nShip gate on {len(inc) + 1}-member blends (calibrated "
          f"{args.calibrate}), seeds {SM.GATE_SEEDS}:")
    # Baseline for "is this worth shipping": the calibrated INCUMBENT on the
    # same seeds.  Clearing the fixed thresholds only proves the blend is
    # better than the round-3 blend, which the calibration already achieved on
    # its own - the question is whether the member adds anything on top.
    base_scores = [SM.nested_prob_score(Pm_inc, y, s, calibrate=args.calibrate)
                   for s in SM.GATE_SEEDS]
    base_mean = float(np.mean(base_scores))
    base_margin = min(sc - SM.GATE_THRESHOLDS[s] for sc, s
                      in zip(base_scores, SM.GATE_SEEDS))
    print(f"  calibrated incumbent alone: mean={base_mean:.6f} "
          f"all7={sum(sc > SM.GATE_THRESHOLDS[s] for sc, s in zip(base_scores, SM.GATE_SEEDS))}/7 "
          f"minmargin={base_margin:+.6f}  <- the bar to beat")
    ok_all = True
    winners.sort(key=lambda r: -r[1])
    for t, gain, _, near, _ in winners[:3]:
        M4 = np.column_stack([Pm_inc, data[t]])
        scores = [SM.nested_prob_score(M4, y, s, calibrate=args.calibrate)
                  for s in SM.GATE_SEEDS]
        beats = [sc > SM.GATE_THRESHOLDS[s]
                 for sc, s in zip(scores, SM.GATE_SEEDS)]
        ok = all(beats)
        ok_all = ok_all and ok
        margins = [sc - SM.GATE_THRESHOLDS[s] for sc, s in zip(scores, SM.GATE_SEEDS)]
        delta = float(np.mean(scores)) - base_mean
        adds = ("ADDS ON TOP" if delta >= THRESHOLD_GAIN
                else "no material gain - keep the incumbent")
        print(f"  {t:22s} single-fit gain {gain:+.6f} | nested mean "
              f"{float(np.mean(scores)):.6f} all7={sum(beats)}/7 "
              f"minmargin={min(margins):+.6f} | vs calibrated incumbent "
              f"{delta:+.6f}  {adds}")
    ships = [(t, d) for t, d, _, _, _ in winners[:3] if d >= THRESHOLD_GAIN]
    if not ships:
        print("\nverdict: DO NOT ship a new member.  The gate clears, but "
              "nothing adds materially on top of the calibrated incumbent - "
              "keep `submission_blend_gpu_r3_cal.csv` as the candidate and "
              "spend the next GPU round on strength, not on more members.")
    else:
        print(f"\nverdict: SHIP {ships[0][0]} (+{ships[0][1]:.6f} over the "
              f"calibrated incumbent).")
    print("  - re-run the full pool search before trusting this: "
          "`code/select_members.py --calibrate poly3_mean`")
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())