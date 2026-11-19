"""
board_behaviour.py - why the four board-scored submissions scored as they did.

The board scored four of our files (all with the same metric, same split):

    submission_blend_gpu_r3.csv        0.737806961   mean 0.152726
    submission_blend_gpu_r3_poly3.csv  0.737930402   mean 0.153199
    submission_blend_gpu_r3_cal.csv    0.737074009   mean 0.150317
    submission_r9_logit_p3m.csv        0.737165114   mean 0.150373

This script reproduces the analysis behind three findings:

1.  The write path is exact.  Every file is rebuilt from the recorded
    pipeline outputs and compared value by value.  Nothing was stale,
    mis-serialised or mis-clipped.

2.  The nested CV never measured the recentering stage.  The stage shifts
    predictions so their mean equals the training base rate, so the shift it
    applies depends on the population it is applied to.  On the training rows
    the polynomial's output already averages 0.1499, so the shift is
    +0.000000 and the stage is a no-op.  On the test rows the base mean is
    0.1533, so the same code shifts them by -0.0033.  The ship gate was
    scoring a stage that never ran - and the board punished the stage that
    did.

3.  The board's score is, across these four files, almost a linear function
    of the submission's *mean* prediction (R^2 = 0.995), a level response
    the offline protocol cannot see because the OOF model is calibrated and
    therefore has a mean-sensitivity of about zero.  The board's absolute
    level still matches 1-RMSE on a train-like population, and a
    distribution-free bound derived from the files themselves says the
    cal-vs-poly3 gap is only possible if the scored rows' positive rate is
    at least 0.208 - which the model's own test predictions (mean 0.1527,
    same spread as training) contradict.  The two facts cannot both hold
    under plain 1-RMSE, so the board's scoring function has a level
    sensitivity that none of the metrics we can compute offline reproduces.

Usage
-----
    python code/board_behaviour.py
    python code/board_behaviour.py --out outputs/board_behaviour.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as B
import pipeline as P

# board scores as read off the leaderboard
BOARD = {
    "inc":   ("submission_blend_gpu_r3.csv",        0.737806961),
    "poly3": ("submission_blend_gpu_r3_poly3.csv",  0.737930402),
    "cal":   ("submission_blend_gpu_r3_cal.csv",    0.737074009),
    "logit": ("submission_r9_logit_p3m.csv",        0.737165114),
}
RUNS = ["xgb_tuned_gpu_multi_s1337", "cat_tuned_f10",
        "cat_tuned_gpu_r3_c6000_s42"]
POLY_PROB = np.array([0.27800658281255614, -0.36903963336722767,
                      1.1286135339780479, -0.0055234571157883805])
POLY_LOGIT = np.array([0.2937150354677443, -0.3726306755063309,
                       1.1143020866375084, -0.005785025009079093])


def load_submission(name):
    df = pd.read_csv(P.ROOT / name)
    return df["Target"].to_numpy(), df["ID"].to_numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P.OUT_DIR / "board_behaviour.json"))
    args = ap.parse_args()

    y = pd.read_csv(P.ROOT / "Data" / "Train.csv")[
        "liquidity_stress_next_30d"].to_numpy().astype(float)
    Pm = np.column_stack([np.load(P.OUT_DIR / f"cv_{t}.npz")["oof"]
                           for t in RUNS])
    Pt = np.column_stack([np.load(P.OUT_DIR / f"cv_{t}.npz")["test"]
                           for t in RUNS])
    report = {}

    # ---------------------------------------------------------------- 1
    print("=" * 72)
    print("1. write path: rebuild every board-scored file from the recorded")
    print("   pipeline outputs and compare value by value")
    print("=" * 72)
    w = B.fit_prob(Pm, y)
    base_oof, base_te = B.safe_clip(Pm @ w), B.safe_clip(Pt @ w)
    p3_oof = B.apply_poly_calibrator(POLY_PROB, base_oof)
    p3_te = B.apply_poly_calibrator(POLY_PROB, base_te)
    wl, bl = B.fit_logit(B.to_logit(Pm), y)
    from scipy.special import expit
    l3_te = B.apply_poly_calibrator(
        POLY_LOGIT, expit(B.to_logit(Pt) @ wl + bl))

    rebuilt = {
        "inc":   base_te,
        "poly3": B.safe_clip(p3_te),
        "cal":   B.safe_clip(p3_te + (0.15 - p3_te.mean())),
        "logit": B.safe_clip(l3_te + (0.15 - l3_te.mean())),
    }
    exact = {}
    for key, (fname, score) in BOARD.items():
        vals, ids = load_submission(fname)
        d = float(np.abs(vals - rebuilt[key]).max())
        exact[key] = d <= 1e-12
        print(f"  {key:6s} {fname:34s} max|diff| = {d:.3e}  "
              f"{'EXACT' if exact[key] else 'MISMATCH'}")
    report["write_path_exact"] = exact

    # ---------------------------------------------------------------- 2
    print()
    print("=" * 72)
    print("2. the recentering stage was a no-op in the evaluation")
    print("=" * 72)
    shifts = {
        "poly3_oof_shift": float(0.15 - p3_oof.mean()),
        "poly3_test_shift": float(0.15 - p3_te.mean()),
        "logit_test_shift": float(0.15 - l3_te.mean()),
    }
    for k, v in shifts.items():
        print(f"  {k:18s} = {v:+.6f}")
    report["shifts"] = shifts
    print(f"  -> the stage moves the OOF rows by {shifts['poly3_oof_shift']:+.6f} "
          f"and the test rows by {shifts['poly3_test_shift']:+.6f}: "
          f"|shift| grows from {abs(shifts['poly3_oof_shift']):.6f} to "
          f"{abs(shifts['poly3_test_shift']):.6f} and reverses sign.")

    # ---------------------------------------------------------------- 3
    print()
    print("=" * 72)
    print("3. the board's score vs the submission's mean prediction")
    print("=" * 72)
    means, scores, names = [], [], []
    for key, (fname, score) in BOARD.items():
        vals, _ = load_submission(fname)
        means.append(float(vals.mean()))
        scores.append(score)
        names.append(key)
    means, scores = np.array(means), np.array(scores)
    A = np.column_stack([np.ones(len(means)), means - 0.15])
    coef, *_ = np.linalg.lstsq(A, scores, rcond=None)
    fit = A @ coef
    r2 = 1 - ((scores - fit) ** 2).sum() / ((scores - scores.mean()) ** 2).sum()
    for n, m, s, f in zip(names, means, scores, fit):
        print(f"  {n:6s} mean={m:.6f}  board={s:.9f}  fitted={f:.9f}  "
              f"resid={s - f:+.7f}")
    print(f"  score = {coef[0]:.9f} + {coef[1]:.6f} * (mean - 0.15)   "
          f"R^2 = {r2:.6f}")
    slope = float(coef[1])
    print(f"  dScore/dMean = {slope:+.4f}   (the offline protocol predicts "
          f"~0: the OOF model is calibrated)")
    report["mean_response"] = {"intercept": float(coef[0]),
                               "slope": slope, "r2": float(r2),
                               "residuals": {n: float(s - f) for n, s, f
                                             in zip(names, scores, fit)}}

    # ---------------------------------------------------------------- 4
    print()
    print("=" * 72)
    print("4. the distribution-free bound on the scored rows' positive rate")
    print("=" * 72)
    cal, _ = load_submission(BOARD["cal"][0])
    poly3, _ = load_submission(BOARD["poly3"][0])
    d = cal - poly3
    mse_cal = (1 - BOARD["cal"][1]) ** 2
    mse_poly3 = (1 - BOARD["poly3"][1]) ** 2
    term1 = float(np.mean(d * (cal + poly3)))
    need = (term1 - (mse_cal - mse_poly3)) / 2.0
    # mean(y*d) >= b * min(d), and d <= 0 everywhere
    b_min = need / d.min() if d.min() < 0 else float("nan")
    print(f"  cal - poly3: d in [{d.min():+.6f}, {d.max():+.6f}]")
    print(f"  board requires mean(y*d) = {need:+.8f}")
    print(f"  with d <= 0 everywhere and min(d) = {d.min():+.6f}, that needs a "
          f"positive rate >= {b_min:.4f}")
    print(f"  the model's own test predictions average "
          f"{means[names.index('inc')]:.4f} with the same spread as training "
          f"(train base rate 0.1500)")
    print("  -> the two cannot both hold under plain 1-RMSE; the board has a "
          "level sensitivity no offline metric reproduces.")
    report["positive_rate_bound"] = {"required_mean_y_d": need,
                                      "min_d": float(d.min()),
                                      "positive_rate_at_least": float(b_min)}

    out = Path(args.out)
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
