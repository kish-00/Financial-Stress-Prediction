"""
Re-score every recorded member under the REAL board metric.

Rounds 4-10 selected models, blend weights and the calibration stage on
`1 - RMSE`, which round 11 falsified.  Every member's OOF predictions are
already recorded in `outputs/cv_<tag>.npz`, so re-scoring them under the
board metric is a pure re-read of existing artefacts -- no retraining.

For each member this reports:
  * board_score = -(0.6*LogLoss + 0.4*(1-AUC))   (higher is better)
  * the three components, so the log-loss / AUC trade-off is visible
  * the per-period board metric (period = row index mod 4), because the
    per-period spread of the shipped pipeline (~0.0071) is larger than the
    whole gap to the leaderboard leader -- a member that wins on the pooled
    number but collapses in one period is a bad bet
  * the worst period and the spread, as robustness columns

Usage:
    python code/rescore_members.py --out outputs/member_scores_r11.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(P.OUT_DIR))
    ap.add_argument("--out", default=None)
    ap.add_argument("--prefix", default="cv_")
    args = ap.parse_args()

    d = Path(args.dir)
    _, _, y, _, _, _ = P.build_features(level=1)
    y = np.asarray(y).astype(int)

    rows = []
    for path in sorted(d.glob(f"{args.prefix}*.npz")):
        tag = path.stem[len(args.prefix):]
        z = np.load(path)
        if "oof" not in z:
            continue
        oof = np.asarray(z["oof"], dtype=float)
        if oof.shape[0] != len(y):
            continue
        comp, ll, auc = P.comp_metric(y, oof)
        per = P.period_metrics(y, oof)
        rows.append({
            "tag": tag,
            "board_score": -comp,
            "comp": comp,
            "logloss": ll,
            "auc": auc,
            "legacy_1rmse": P.lb_metric(y, oof),
            "periods": [r["comp"] for r in per],
            "worst_period_comp": max(r["comp"] for r in per),
            "best_period_comp": min(r["comp"] for r in per),
            "period_spread": max(r["comp"] for r in per)
                            - min(r["comp"] for r in per),
            "mean": float(np.mean(oof)),
        })

    rows.sort(key=lambda r: -r["board_score"])
    out = Path(args.out) if args.out else d / "member_scores_r11.json"
    out.write_text(json.dumps(rows, indent=2))

    print(f"{'tag':42s} {'board':>9s} {'logloss':>8s} {'auc':>7s} "
          f"{'1rmse':>7s} {'worstP':>7s} {'spread':>7s}")
    print("-" * 96)
    for r in rows:
        print(f"{r['tag']:42s} {r['board_score']:9.5f} {r['logloss']:8.5f} "
              f"{r['auc']:7.5f} {r['legacy_1rmse']:7.4f} "
              f"{r['worst_period_comp']:7.5f} {r['period_spread']:7.5f}")
    print(f"\n{len(rows)} members scored; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
