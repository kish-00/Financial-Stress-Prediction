"""
Does the board's test period look like the training periods?

The structural prior transfers to the test rows without ever seeing a label,
so the only way it can fail on the board is a *distribution shift*: if the
three hidden test periods had a different liquidity-risk distribution than the
four training periods, the factor score would no longer rank the way it was
fitted, and the per-period 15% calibration would be calibrating the wrong
thing.

This script measures the shift directly, per period:

* the structural score's mean, standard deviation and deciles;
* the per-factor z-score means (each factor is z-scored inside its period, so
  a shift shows up in the *raw* factor means, not here - the script therefore
  also reports the capped raw-factor means);
* the predicted probability level and the fraction of rows above 0.5;
* the rank agreement between the structural member and the retained
  incumbent on the test rows, which says whether the candidate is a
  *sharpening* of the shipped model or a different model.

The numbers are the evidence for shipping the structural candidate at all:
every period - train and test - must look the same.

    python code/structural_period_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S


def main() -> int:
    train, test, _ = P.load_raw()
    n_train = len(train)
    features = train.drop(columns=[P.TARGET])
    both = pd.concat([features, test], axis=0, ignore_index=True)
    periods = S.snapshot_periods(n_train, len(test))

    factors = S.risk_factors(both)
    capped, z = S.cap_and_period_z(factors, periods, cap_quantile=0.99)
    score = z @ (S.PUBLISHED_WEIGHT_RATIO / 20.0)
    prob = S.calibrate_probit(score / S.PUBLISHED_SIGMA, periods,
                              S.DEFAULT_RATE)

    rows = []
    for period in range(P.N_PERIODS + 3):
        mask = periods == period
        s = score[mask]
        raw = capped[mask]
        q10, q50, q90 = np.quantile(s, [0.10, 0.50, 0.90])
        rows.append({
            "period": period + 1,
            "split": "train" if period < P.N_PERIODS else "test",
            "n": int(mask.sum()),
            "score_mean": round(float(s.mean()), 6),
            "score_sd": round(float(s.std()), 6),
            "score_q10": round(float(q10), 6),
            "score_q50": round(float(q50), 6),
            "score_q90": round(float(q90), 6),
            "mean_probability": round(float(prob[mask].mean()), 6),
            "fraction_above_0.5": round(float((prob[mask] > 0.5).mean()), 6),
            "raw_factor_means": {
                name: round(float(raw[:, i].mean()), 6)
                for i, name in enumerate(S.FACTOR_NAMES)
            },
        })

    incumbent_path = Path("submission_blend_gpu_r3_poly3.csv")
    agreement = {}
    if incumbent_path.exists():
        incumbent = P.read_submission_targets(incumbent_path)
        test_prob = prob[n_train:]
        agreement = {
            "spearman": round(float(spearmanr(test_prob, incumbent).statistic),
                              6),
            "pearson": round(float(np.corrcoef(test_prob, incumbent)[0, 1]),
                             6),
            "per_test_period_spearman": {
                str(period + 1): round(float(spearmanr(
                    test_prob[periods[n_train:] == period],
                    incumbent[periods[n_train:] == period]).statistic), 6)
                for period in range(P.N_PERIODS, P.N_PERIODS + 3)
            },
        }

    # the shift measure: how far the test periods sit from the train periods
    train_scores = np.array([r["score_mean"] for r in rows[:P.N_PERIODS]])
    train_sds = np.array([r["score_sd"] for r in rows[:P.N_PERIODS]])
    test_rows = rows[P.N_PERIODS:]
    shift = {
        "max_abs_score_mean_shift": round(float(np.max(np.abs(
            [r["score_mean"] for r in test_rows] - train_scores.mean()))), 6),
        "max_abs_score_sd_shift": round(float(np.max(np.abs(
            [r["score_sd"] for r in test_rows] - train_sds.mean()))), 6),
        "max_abs_q50_shift": round(float(np.max(np.abs(
            [r["score_q50"] for r in test_rows]
            - np.mean([r["score_q50"] for r in rows[:P.N_PERIODS]])))), 6),
    }

    result = {
        "periods": rows,
        "test_vs_train_shift": shift,
        "agreement_with_incumbent": agreement,
    }
    out = Path("outputs/structural_period_check.json")
    out.write_text(json.dumps(result, indent=2))

    print("period split   n   score_mean  score_sd  q50     mean_p  frac>0.5")
    for row in rows:
        print(f"  {row['period']}    {row['split']:5s} {row['n']:5d} "
              f"{row['score_mean']:10.5f} {row['score_sd']:9.5f} "
              f"{row['score_q50']:7.4f} {row['mean_probability']:8.4f} "
              f"{row['fraction_above_0.5']:9.4f}")
    print(f"\nmax |test - train| score mean shift: "
          f"{shift['max_abs_score_mean_shift']:.6f}")
    print(f"max |test - train| score sd shift  : "
          f"{shift['max_abs_score_sd_shift']:.6f}")
    if agreement:
        print(f"rank agreement with the incumbent on the test rows: "
              f"spearman={agreement['spearman']:.4f} "
              f"pearson={agreement['pearson']:.4f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
