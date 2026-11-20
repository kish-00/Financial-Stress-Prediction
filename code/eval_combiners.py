"""
Round 7a: choose a combiner on the pipeline that actually ships.

The blend artefact is the *calibrated* pipeline, so the combiner has to be
ranked after the calibration stage.  Evaluating only the raw blend can ship
the combiner that looked best before the stage that is part of the final
model, or miss one that becomes the winner after calibration.

This script keeps the comparison honest and cheap:

* every combiner is scored with the same nested procedure `blend_rmse` uses
* the calibration polynomial is fitted inside the outer training fold
* every candidate is compared on identical outer folds, so the paired deltas
  are meaningful
* the robust-combiner margin is reported, not silently discarded

The score is `P.board_score` = -(0.6*LogLoss + 0.4*(1-ROC-AUC)), so HIGHER
is better.  Rounds 4-10 ran this on 1-RMSE, which the round-11 level probes
falsify; the scale is also ~20x more sensitive, so the paired deltas below
are much larger than the ones recorded in rounds 7-10.

Usage
-----
    python code/eval_combiners.py --tag gpu_r3_cal \
        --seeds 13 21 101 202 303 404 505

    # add 20 fresh validation seeds
    python code/eval_combiners.py --tag gpu_r3_cal \
        --seeds 13 21 101 202 303 404 505 --fresh-seeds 20
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import pipeline as P


DEFAULT_MEMBERS = [
    "xgb_tuned_gpu_multi_s1337",
    "cat_tuned_f10",
    "cat_tuned_gpu_r3_c6000_s42",
]
GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
COMBINERS = ["prob", "stack", "logit", "lin"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", default=DEFAULT_MEMBERS,
                    help="member tags to blend")
    ap.add_argument("--dir", default=str(P.OUT_DIR),
                    help="directory containing cv_<tag>.npz files")
    ap.add_argument("--tag", default="round7a",
                    help="output artifact tag")
    ap.add_argument("--calibrate", default="poly3_mean",
                    choices=["none", "poly3", "poly3_mean"],
                    help="calibration stage applied to every candidate")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=5)
    ap.add_argument("--seeds", nargs="*", type=int, default=GATE_SEEDS)
    ap.add_argument("--fresh-seeds", type=int, default=0,
                    help="append this many seeds from 1000, 1001, ...")
    ap.add_argument("--include-gbm", action="store_true",
                    help="also evaluate the flexible GBM combiner")
    ap.add_argument("--margin", type=float, default=BR.choose_combiner.__defaults__[0],
                    help="robust-combiner complexity penalty")
    ap.add_argument("--eval-shift", choices=["test", "oof"], default="test",
                    help="where the calibration stage's base-rate shift comes "
                         "from when the stage is scored on OOF. 'test' (default) "
                         "uses the shift the stage really applies to the test "
                         "rows, which is the only way the stage is measured at "
                         "all; 'oof' reproduces the legacy numbers, where the "
                         "shift was +0.000000 and the stage was a no-op.")
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def load_member_matrix(members: list[str], directory: Path):
    """The members' OOF and test prediction matrices.

    The test matrix is needed to judge the calibration stage honestly: the
    stage's base-rate shift is a function of the population it is applied to,
    so it is a no-op on the training rows (+0.000000) while it moves every
    probability on the test rows.  See ``docs/CLOSED_LEADS.md`` §13.
    """
    oofs, tests = [], []
    for tag in members:
        path = directory / f"cv_{tag}.npz"
        if not path.exists():
            raise FileNotFoundError(f"missing member artefact: {path}")
        z = np.load(path)
        if "oof" not in z:
            raise ValueError(f"{path} has no `oof` array")
        if "test" not in z:
            raise ValueError(f"{path} has no `test` array")
        oofs.append(z["oof"])
        tests.append(z["test"])
    if len({len(o) for o in oofs}) != 1:
        raise ValueError("member OOF arrays have different lengths")
    if len({len(t) for t in tests}) != 1:
        raise ValueError("member test arrays have different lengths")
    return np.array(oofs).T, np.array(tests).T


def main() -> int:
    args = parse_args()
    seeds = list(args.seeds)
    if args.fresh_seeds:
        seeds += list(range(1000, 1000 + args.fresh_seeds))

    _, _, y, _, _, _ = P.build_features(level=1)
    Pm, Pt = load_member_matrix(args.members, Path(args.dir))
    if len(y) != Pm.shape[0]:
        raise ValueError(f"members have {Pm.shape[0]} rows, labels have {len(y)}")

    combiners = COMBINERS + (["gbm"] if args.include_gbm else [])
    recenter = args.calibrate == "poly3_mean"

    print(f"members: {' '.join(args.members)}")
    print(f"seeds  : {' '.join(map(str, seeds))}")
    print(f"stage  : {args.calibrate}")

    rows = []
    for seed in seeds:
        row = {"seed": seed, "scores": {}, "written": {}}
        for name in combiners:
            if args.calibrate == "none":
                # keep the raw pipeline comparable with the calibrated one
                oof = np.zeros(len(y), dtype=float)
                skf = StratifiedKFold(n_splits=args.folds, shuffle=True,
                                      random_state=seed)
                for tr, va in skf.split(Pm, y):
                    base, _ = BR._combiner_base(Pm, BR.to_logit(Pm), y, tr, name)
                    oof[va] = base[va]
            else:
                oof = BR.nested_calibrated_oof(
                    Pm, Pt, y, seed, folds=args.folds, inner_folds=args.inner_folds,
                    recenter=recenter, combiner=name, shift_mode=args.eval_shift)
            row["scores"][name] = P.board_score(y, oof)
            _, ll, auc = P.comp_metric(y, oof)
            row["written"][name] = {"score": 0.6 * ll + 0.4 * (1.0 - auc),
                                    "logloss": ll, "auc": auc}
        row["selected"] = BR.choose_combiner(row["scores"], args.margin)
        rows.append(row)

    # ------------------------------------------------------------- summaries
    means = {name: float(np.mean([r["scores"][name] for r in rows]))
             for name in combiners}
    written_means = {name: float(np.mean([r["written"][name]["score"] for r in rows]))
                     for name in combiners}
    prob_wins = {name: int(sum(r["scores"][name] > r["scores"]["prob"]
                               for r in rows)) for name in combiners if name != "prob"}
    best_delta = {name: (int(sum(r["scores"][name] > r["scores"]["prob"] for r in rows)),
                         float(np.mean([r["scores"][name] - r["scores"]["prob"]
                                        for r in rows])),
                         float(np.min([r["scores"][name] - r["scores"]["prob"]
                                       for r in rows])),
                         float(np.max([r["scores"][name] - r["scores"]["prob"]
                                       for r in rows]))) for name in combiners
                  if name != "prob"}

    print("\nper-seed nested board_score (higher is better):")
    for name in combiners:
        print("  " + f"{name:6s} " + " ".join(f"{r['scores'][name]:.6f}"
                                             for r in rows))
    print("\nmeans:")
    for name in combiners:
        print(f"  {name:6s} board_score={means[name]:.9f} "
              f"comp={written_means[name]:.9f}")
    for name in combiners:
        if name == "prob":
            continue
        wins, mean_delta, min_delta, max_delta = best_delta[name]
        print(f"  {name:4s} vs prob: {wins}/{len(rows)} wins "
              f"mean {mean_delta:+.9f} range [{min_delta:+.9f}, {max_delta:+.9f}]")

    selected_counts = {name: sum(r["selected"] == name for r in rows)
                       for name in combiners}
    print(f"\nselected by the robust-combiner rule (margin={args.margin:g}):")
    for name, count in selected_counts.items():
        print(f"  {name:6s} {count}/{len(rows)}")

    result = {
        "members": args.members,
        "calibrate": args.calibrate,
        "eval_shift": args.eval_shift,
        "folds": args.folds,
        "inner_folds": args.inner_folds,
        "margin": args.margin,
        "combiners": combiners,
        "seeds": seeds,
        "rows": rows,
        "summary": {
            "mean_board_score": means,
            "mean_written_score": written_means,
            "prob_wins": prob_wins,
            "prob_deltas": best_delta,
            "selected_counts": selected_counts,
        },
    }
    out = Path(args.out) if args.out else P.OUT_DIR / f"combiner_eval_{args.tag}.json"
    out.write_text(json.dumps(result, indent=2))
    print(f"\n  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())