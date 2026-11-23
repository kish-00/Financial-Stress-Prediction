"""
How noisy is the board's verdict on a candidate?

The public leaderboard scores a *split* of the test rows, so the score of a
candidate is a noisy estimate of its quality.  A promotion rule ("promote the
candidate when it beats the incumbent on the board") is only as good as the
noise model behind it, and the absolute sampling error of a 6,000-row split
(±0.005) badly overstates it: two submissions are scored on the *same* rows,
so what matters is the paired difference.

This script measures the paired difference directly on the out-of-fold
predictions, per row and per period:

    d_i = logloss_i(candidate) - logloss_i(incumbent)

and turns it into the quantity a decision needs - the standard error of the
mean difference on a split of `n` rows, and the gain expressed in sigmas:

    SE(n) = sd(d) / sqrt(n)

It also reports the per-period means, because a candidate that wins on
average but loses in one period is a different (and worse) proposition from
one that wins everywhere.

    python code/paired_noise.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# (candidate, incumbent) pairs, both committed member artefacts
PAIRS = [
    ("struct_lgb_pub_s20", "blend_gpu_r3_poly3"),
    ("struct_lgb_pub_s20", "r11_structural_gated"),
    ("r11_structural_gated", "blend_gpu_r3_poly3"),
]
SPLIT_SIZES = [6000, 10000, 30000]


def _oof(tag: str) -> np.ndarray:
    path = Path(P.OUT_DIR) / f"cv_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing member artefact: {path}")
    with np.load(path) as data:
        return data["oof"].astype(float)


def _logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def main() -> int:
    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    periods = P.period_index(len(y))

    results = []
    for candidate, incumbent in PAIRS:
        p_cand = _oof(candidate)
        p_inc = _oof(incumbent)
        comp_c, ll_c, auc_c = P.comp_metric(y, p_cand)
        comp_i, ll_i, auc_i = P.comp_metric(y, p_inc)

        diff = _logloss(y, p_cand) - _logloss(y, p_inc)
        sd = float(diff.std())
        row = {
            "candidate": candidate,
            "incumbent": incumbent,
            "candidate_comp": float(comp_c),
            "incumbent_comp": float(comp_i),
            "candidate_logloss": float(ll_c),
            "incumbent_logloss": float(ll_i),
            "candidate_auc": float(auc_c),
            "incumbent_auc": float(auc_i),
            "mean_logloss_gain": float(-diff.mean()),
            "paired_sd": sd,
            "per_period_gain": [
                float(-diff[periods == p].mean()) for p in range(P.N_PERIODS)
            ],
            "splits": {},
        }
        for n in SPLIT_SIZES:
            se = sd / np.sqrt(n)
            row["splits"][str(n)] = {
                "standard_error": float(se),
                "gain_in_sigma": float(-diff.mean() / se) if se else None,
            }
        results.append(row)

        print(f"=== {candidate}  vs  {incumbent} ===")
        print(f"  OOF comp  {comp_i:.6f} -> {comp_c:.6f}   "
              f"ll {ll_i:.6f} -> {ll_c:.6f}   auc {auc_i:.6f} -> {auc_c:.6f}")
        print(f"  paired per-row logloss difference: mean {-diff.mean():+.6f}, "
              f"sd {sd:.4f}")
        print(f"  per-period gain: "
              f"{[round(float(-diff[periods == p].mean()), 6) for p in range(P.N_PERIODS)]}")
        for n in SPLIT_SIZES:
            se = row["splits"][str(n)]["standard_error"]
            print(f"  on {n:5d} rows: SE {se:.6f} -> gain is "
                  f"{-diff.mean() / se:+.1f} sigma")
        print()

    out = Path("outputs/paired_noise.json")
    out.write_text(json.dumps({"pairs": results}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
