"""
Choose which saved models to blend, under the leaderboard metric.

The members are highly correlated (pairwise residual correlation 0.986-0.995),
so *which* members go into the blend matters more than how they are weighted.
Adding a member can hurt: the nested estimate is what decides, not the member's
solo score.

Protocol
--------
1. greedy forward selection on one outer split (seed 7): at every step, add
   the member that most improves the nested CV score of the blend.  Selection
   stays on the plain blend — the calibration stage is 25x the cost and adds
   nothing to *which* members are chosen, only to how good the result is.
2. validate the selected set, the incumbent sets and the best single model on
   *different* outer splits (seeds 13 / 21 / 101).  The selection was made on
   seed 7, so the other seeds give an unbiased read on whether the gain is
   real or an artefact of that split
3. with `--calibrate`, re-read every contender with the recalibration stage
   on top; that ranking is what decides the ship, because it is what ships
4. check the fixed per-seed bar (`GATE_SEEDS` / `GATE_THRESHOLDS`) on the
   winner and exit non-zero if any seed fails: one failing seed means no ship
5. print the recommendation; the actual blend is then run with
   `code/blend_rmse.py --runs <selected> --write`

Usage
-----
    python code/select_members.py
    python code/select_members.py --max-members 8 --min-gain 0.00005
    python code/select_members.py --calibrate poly3_mean \
        --validate-seeds 13 21 101 202 303 404 505 \
        --incumbent "member_a;member_b"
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

# artefacts that are themselves blends (or smoke tests) - excluded by default.
# Most are caught by the "blend"-in-tag rule below; the rest are the round 6-10
# blend outputs, which were named without it and predate the
# `source="blend_rmse"` marker `blend_rmse.py` now writes into the npz.
ARTIFACTS = {
    "final_rmse", "blend_rmse", "blend_rmse_all", "blend_rmse_tmp",
    "blend_v3", "blend_v3_3", "blend_v3_all", "final", "v5blend",
    "cv_blend_v3",
    # round 6-10 blend outputs - they out-score every single model (they are
    # blends of three of them), so one in the pool makes the greedy search
    # start from it and report the blend selected against itself.
    "r9_logit_p3m", "r9_prob_p3m",
    "r10_prob_p3", "r10_prob_p3m", "r10_logit_p3m",
}


def is_artifact(tag: str, source: str | None = None) -> bool:
    """True for runs that are themselves combinations (or smoke tests).

    Blending a blend is allowed but is not what we are looking for here: the
    pool should hold *models*, so the search can say which models to combine.

    `source` is the marker `blend_rmse.py` writes into the npz.  A blend output
    always out-scores every single model, so letting one into the pool makes
    the greedy search start from it and report the blend as the "best single
    member" - the search then selects the blend against itself.  The tag-based
    rules stay for the older artefacts that predate the marker.
    """
    if source == "blend_rmse":
        return True
    return (tag in ARTIFACTS or "blend" in tag or tag.startswith("final")
            or "smoke" in tag)


# The fixed, per-seed bar a shipped blend has to clear.  These are the
# incumbent's own nested scores rounded *up*, so the incumbent fails 3 of the
# 7 - the gate demands a beat, not a tie, and one failing seed means no ship.
GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
GATE_THRESHOLDS = {13: 0.73718, 21: 0.73718, 101: 0.73718, 202: 0.73719,
                   303: 0.73720, 404: 0.73719, 505: 0.73719}


def nested_prob_score(Pm: np.ndarray, y: np.ndarray, seed: int,
                      folds: int = 5, calibrate: str = "none",
                      Pt: np.ndarray | None = None,
                      shift_mode: str = "test") -> float:
    """Nested CV score of the simplex blend: weights are never fitted on the
    rows they are scored on.  Higher is better (the metric is 1 - RMSE).

    ``calibrate`` adds the degree-3 recalibration on top of the simplex blend,
    judged with exactly the leak-free procedure the shipped artefact uses
    (``BR.nested_calibrated_oof``) - one implementation, so the gate cannot
    drift from what ships.

    ``Pt`` is the members' *test* prediction matrix.  It is needed to judge the
    calibration stage honestly: the stage's base-rate shift is a function of
    the population it is applied to, so on the training rows it is a no-op
    (+0.000000) while on the test rows it moves every probability.  Scoring the
    stage with the training-row shift measures nothing.  With ``Pt`` the gate
    is scored with the shift the stage really applies (round 10, see
    ``docs/CLOSED_LEADS.md`` §13).  Without ``Pt`` the honest mode is not
    available and the legacy no-op evaluation is used instead.
    """
    if calibrate == "none":
        oof = np.zeros(len(y))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for tr, va in skf.split(Pm, y):
            w = BR.fit_prob(Pm[tr], y[tr])
            oof[va] = BR.safe_clip(Pm[va] @ w)
        return P.lb_metric(y, oof)
    if Pt is None:
        shift_mode = "oof"
    return float(P.lb_metric(y, BR.nested_calibrated_oof(
        Pm, Pm if Pt is None else Pt, y, seed, folds=folds,
        recenter=(calibrate == "poly3_mean"), shift_mode=shift_mode)))


def load_pool(tags: list[str], exclude_artifacts: bool = True,
              extra_dirs: list[str] | None = None,
              expected_oof_rows: int | None = None):
    """Load member runs.  `extra_dirs` lets the GPU folder (outputs_gpu/)
    join the pool without copying the files into outputs/.

    Members whose OOF length doesn't match `expected_oof_rows` (when given)
    are skipped: smoke tests, partial runs and anything else that would
    silently poison a blend are excluded instead of crashing downstream.
    """
    pool = {}
    for d in [str(P.OUT_DIR)] + list(extra_dirs or []):
        d = Path(d)
        if not d.is_dir():
            continue
        found = sorted(p.stem[3:] for p in d.glob("cv_*.npz"))
        for t in found:
            if exclude_artifacts and is_artifact(t):
                # the tag alone says it is a blend or a smoke test - skip
                # without paying the cost of loading the file
                continue
            if t in pool:
                print(f"  (tag {t} already loaded from {P.OUT_DIR}, skipping {d})")
                continue
            f = d / f"cv_{t}.npz"
            z = np.load(f)
            if "oof" not in z or "test" not in z:
                print(f"  (tag {t} missing oof/test keys, skipping)")
                continue
            oof = z["oof"]
            src = str(z["source"]) if "source" in z else None
            if exclude_artifacts and is_artifact(t, src):
                # the marker catches blend outputs whose tag looks like a model
                continue
            if expected_oof_rows is not None and oof.shape[0] != expected_oof_rows:
                print(f"  (tag {t} has {oof.shape[0]} oof rows, expected "
                      f"{expected_oof_rows}; skipping)")
                continue
            pool[t] = (oof, z["test"])
    return pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-members", type=int, default=7)
    ap.add_argument("--min-gain", type=float, default=0.00005,
                    help="stop when the best addition gains less than this")
    ap.add_argument("--select-seed", type=int, default=7)
    ap.add_argument("--validate-seeds", type=int, nargs="+", default=[13, 21, 101])
    ap.add_argument("--pool", nargs="*", default=None,
                    help="explicit member list; default is every saved run")
    ap.add_argument("--extra-dir", nargs="*", default=None,
                    help="extra directories to pull members from (e.g. outputs_gpu)")
    ap.add_argument("--min-solo", type=float, default=0.005,
                    help="drop members whose solo score is more than this far "
                         "below the pool's best (widen it for decorrelated "
                         "members that are weaker on their own)")
    ap.add_argument("--incumbent", nargs="*", default=None,
                    help="member sets to compare against (semicolon separated)")
    ap.add_argument("--out", default=None, help="write the recommendation as JSON")
    ap.add_argument("--calibrate", default="none",
                    choices=["none", "poly3", "poly3_mean"],
                    help="judge every blend with the degree-3 recalibration "
                         "stage on top (poly3_mean also recenters to the "
                         "training base rate); this is what actually ships")
    ap.add_argument("--eval-shift", choices=["test", "oof"], default="test",
                    help="where the calibration stage's base-rate shift comes "
                         "from when the stage is scored on OOF. 'test' (default) "
                         "uses the shift the stage really applies to the test "
                         "rows, which is the only way the stage is measured at "
                         "all; 'oof' reproduces the legacy numbers, where the "
                         "shift was +0.000000 and the stage was a no-op.")
    args = ap.parse_args()

    _, _, y, _, _, _ = P.build_features(level=1)

    if args.pool:
        pool = load_pool(args.pool, extra_dirs=args.extra_dir,
                         expected_oof_rows=len(y))
    else:
        pool = load_pool([], extra_dirs=args.extra_dir,
                         expected_oof_rows=len(y))

    # Keep the pool to members that are not hopeless on their own.  The
    # default margin (0.005) was tuned when every member was a GBDT and the
    # residuals were correlated at 0.986-0.995; a member that is weaker solo
    # can still earn its place if it is *decorrelated*, which is the case for
    # the new model families.  Widen the margin with --min-solo when a
    # different-bias member is in the pool.
    solos = {t: P.lb_metric(y, o) for t, (o, _) in pool.items()}
    best_solo = max(solos.values())
    pool = {t: v for t, v in pool.items() if solos[t] >= best_solo - args.min_solo}

    print(f"pool: {len(pool)} members (best solo {best_solo:.5f})")
    for t, s in sorted(solos.items(), key=lambda kv: -kv[1]):
        if t in pool:
            print(f"  {s:.5f}  {t}")

    def matrix(tags: list[str]) -> np.ndarray:
        if not tags:
            return np.empty((len(y), 0))
        return np.array([pool[t][0] for t in tags]).T

    def test_matrix(tags: list[str]) -> np.ndarray:
        """The same members' test predictions - needed to judge the
        calibration stage at the shift it really applies (round 10)."""
        if not tags:
            return np.empty((0, 0))
        return np.array([pool[t][1] for t in tags]).T

    # ---------------------------------------------------------------- greedy
    # the bar a blend has to clear is the best single member
    seed_tag = max(solos, key=solos.get)
    chosen: list[str] = [seed_tag]
    current = solos[seed_tag]
    print(f"\ngreedy forward selection (seed {args.select_seed}), "
          f"starting from the best single member {seed_tag} ({current:.5f}):")

    while len(chosen) < args.max_members:
        best_gain, best_tag = 0.0, None
        for t in pool:
            if t in chosen:
                continue
            cand = chosen + [t]
            s = nested_prob_score(matrix(cand), y, args.select_seed)
            gain = s - current
            if gain > best_gain:
                best_gain, best_tag = gain, t
        if best_tag is None:
            print("  no member improves the blend any further")
            break
        current += best_gain
        chosen.append(best_tag)
        print(f"  + {best_tag:22s} nested(seed {args.select_seed}) = {current:.5f} "
              f"(+{best_gain:.5f})")
        if best_gain < args.min_gain:
            print("  (gain below the threshold - stopping)")
            chosen.pop()
            current -= best_gain
            break

    print(f"\nselected: {' '.join(chosen)}")

    # ------------------------------------------------------------ validation
    contenders = {"selected": chosen}
    for spec in (args.incumbent or []):
        members = [m for m in spec.split(";") if m and m in pool]
        if members:
            contenders[spec] = members
    best_single = max(solos, key=solos.get)
    contenders[f"single:{best_single}"] = [best_single]

    def score_set(members: list[str], seed: int,
                  calibrate: str = "none") -> float:
        if len(members) == 1:
            return solos[members[0]]
        return nested_prob_score(matrix(members), y, seed, calibrate=calibrate,
                                 Pt=test_matrix(members),
                                 shift_mode=args.eval_shift)

    print(f"\nvalidation on unseen outer splits {args.validate_seeds}:")
    rows = []
    for name, members in contenders.items():
        scores = [score_set(members, s) for s in args.validate_seeds]
        mean = float(np.mean(scores))
        rows.append((mean, name, members, scores))
        print(f"  {mean:.5f}  {name:38s} " + " ".join(f"{s:.5f}" for s in scores))

    # The calibrated re-read of the same contenders: same members, same folds,
    # the recalibration stage added on top.  This is the score that decides
    # the ship, so it overwrites the ranking the plain blends produced.
    if args.calibrate != "none":
        print(f"\nvalidation with calibration ({args.calibrate}) - what ships:")
        cal_rows = []
        for name, members in contenders.items():
            scores = [score_set(members, s, args.calibrate)
                      for s in args.validate_seeds]
            mean = float(np.mean(scores))
            cal_rows.append((mean, name, members, scores))
            print(f"  {mean:.5f}  {name:38s} " + " ".join(f"{s:.5f}" for s in scores))
        rows = cal_rows

    rows.sort(reverse=True)
    best_mean, best_name, best_members, best_scores = rows[0]
    print(f"\nrecommendation: {best_name}")
    print(f"  members: {' '.join(best_members)}")
    print(f"  mean nested 1-rmse over {args.validate_seeds}: {best_mean:.5f}")

    # the shipped weights, fitted on every row
    Pm = matrix(best_members)
    w = BR.fit_prob(Pm, y)
    print(f"  full-data simplex weights: "
          + "  ".join(f"{t}={wi:.4f}" for t, wi in zip(best_members, w)))

    # ---------------------------------------------------------------- gate
    # The fixed, per-seed bar.  Only meaningful once the recalibration stage
    # is part of the score, because that is the blend that would ship.
    gate = None
    if args.calibrate != "none":
        print(f"\nship gate on {GATE_SEEDS} "
              f"(thresholds = incumbent scores rounded up):")
        gate_scores = [score_set(best_members, s, args.calibrate)
                       for s in GATE_SEEDS]
        gate_ok = True
        for s, sc in zip(GATE_SEEDS, gate_scores):
            thr = GATE_THRESHOLDS[s]
            ok = bool(sc > thr)
            gate_ok = gate_ok and ok
            print(f"  seed {s:3d}: {sc:.6f} vs {thr:.5f}  "
                  f"margin {sc - thr:+.6f}  {'PASS' if ok else 'FAIL'}")
        print(f"  gate: {'CLEARED' if gate_ok else 'NOT cleared'}"
              + ("" if gate_ok else " - no ship"))
        gate = {"mode": args.calibrate, "seeds": GATE_SEEDS,
                "scores": gate_scores,
                "thresholds": [GATE_THRESHOLDS[s] for s in GATE_SEEDS],
                "cleared": gate_ok}

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"members": best_members, "weights": w.tolist(),
             "validation_scores": best_scores, "mean_score": best_mean,
             "calibrate": args.calibrate,
             "ship_gate": gate,
             "contenders": {n: {"members": m, "scores": s, "mean": float(np.mean(s))}
                            for _, n, m, s in rows}}, indent=2))
        print(f"  -> {args.out}")
    return 0 if gate is None or gate["cleared"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
