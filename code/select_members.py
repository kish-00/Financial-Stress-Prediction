"""
Choose which saved models to blend, under the board metric.

The score is `P.board_score` = -(0.6*LogLoss + 0.4*(1-ROC-AUC)), so HIGHER is
better.  Rounds 4-10 selected on 1-RMSE, which the round-11 level probes
falsified; the scale is also different (a real pipeline change that moves
1-RMSE by 1.7e-5 moves board_score by ~3.7e-4), so the thresholds and the
`--min-gain` / `--min-solo` defaults were re-derived for the new metric.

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
5. report the per-period breakdown of the winner: a gain that only holds on
   the pooled rows does not necessarily transfer to the three *future* test
   periods, and the per-period spread of the shipped pipeline (~0.0071) is
   larger than the whole gap to the leaderboard leader
6. print the recommendation; the actual blend is then run with
   `code/blend_rmse.py --runs <selected> --write`

Usage
-----
    python code/select_members.py
    python code/select_members.py --max-members 8 --min-gain 0.00002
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
import pandas as pd
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import pipeline as P
import ship_gate as SG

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
# incumbent's own nested board_score values (3 members, --calibrate poly3,
# --eval-shift test) rounded *up* to 5 decimals, so the incumbent fails every
# seed - the gate demands a beat, not a tie, and one failing seed means no
# ship.
#
# Re-derive with:
#   nested_prob_score(Pm, y, seed, calibrate="poly3", Pt=Pt, shift_mode="test")
# for seed in GATE_SEEDS on the incumbent member set, then
# ceil(score * 1e5) / 1e5.  Units changed with the objective reversal
# (round 11): these are board_score = -comp_metric, not 1-RMSE.
#
# Scale note: one board_score unit is roughly one unit of OOF log loss on the
# board (the level probes give dScore/dLogLoss ~ -1), so a threshold rounded
# to 5 decimals is ~0.00001 of log loss -- a tight bar, which is the point.
GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
GATE_THRESHOLDS = {13: -0.16964, 21: -0.16974, 101: -0.16967, 202: -0.16966,
                   303: -0.16965, 404: -0.16968, 505: -0.16969}


def nested_prob_score(Pm: np.ndarray, y: np.ndarray, seed: int,
                      folds: int = 5, calibrate: str = "none",
                      Pt: np.ndarray | None = None,
                      shift_mode: str = "test") -> float:
    """Nested CV score of the simplex blend: weights are never fitted on the
    rows they are scored on.  Higher is better (`P.board_score`).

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
        return P.board_score(y, oof)
    if Pt is None:
        shift_mode = "oof"
    return float(P.board_score(y, BR.nested_calibrated_oof(
        Pm, Pm if Pt is None else Pt, y, seed, folds=folds,
        recenter=(calibrate == "poly3_mean"), shift_mode=shift_mode)))


def nested_blend_oof(Pm: np.ndarray, y: np.ndarray, seed: int,
                     folds: int = 5) -> np.ndarray:
    """The plain nested simplex blend's OOF - the OOF twin of
    `nested_prob_score(calibrate="none")`, so a per-period report scores
    exactly what the gate scores."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(Pm, y):
        w = BR.fit_prob(Pm[tr], y[tr])
        oof[va] = BR.safe_clip(Pm[va] @ w)
    return oof


def load_pool(tags: list[str], exclude_artifacts: bool = True,
              extra_dirs: list[str] | None = None,
              expected_oof_rows: int | None = None):
    """Load member runs.  `extra_dirs` lets the GPU folder (outputs_gpu/)
    join the pool without copying the files into outputs/.

    Members whose OOF length doesn't match `expected_oof_rows` (when given)
    are skipped: smoke tests, partial runs and anything else that would
    silently poison a blend are excluded instead of crashing downstream.

    When `tags` is non-empty only those members are loaded; the empty list
    means "every member found".  A requested tag that is missing is an error
    rather than a silently smaller pool.
    """
    pool = {}
    wanted = set(tags or [])
    for d in [str(P.OUT_DIR)] + list(extra_dirs or []):
        d = Path(d)
        if not d.is_dir():
            continue
        found = sorted(p.stem[3:] for p in d.glob("cv_*.npz"))
        for t in found:
            if wanted and t not in wanted:
                continue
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
    missing = sorted(wanted - set(pool))
    if missing:
        raise FileNotFoundError(f"requested member(s) not found: {missing}")
    return pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-members", type=int, default=7)
    ap.add_argument("--min-gain", type=float, default=0.00002,
                    help="stop when the best addition gains less than this "
                         "(board_score units).  Kept deliberately small: the "
                         "greedy path is cheap compared with the per-seed "
                         "gate, and an early stop can drop a member the "
                         "incumbent has - under the board metric the third "
                         "member is worth +0.00004, well under the old "
                         "0.0002 default, and stopping there lost ~0.0001 "
                         "against the incumbent")
    ap.add_argument("--select-seed", type=int, default=7)
    ap.add_argument("--validate-seeds", type=int, nargs="+", default=[13, 21, 101])
    ap.add_argument("--pool", nargs="*", default=None,
                    help="explicit member list; default is every saved run")
    ap.add_argument("--extra-dir", nargs="*", default=None,
                    help="extra directories to pull members from (e.g. outputs_gpu)")
    ap.add_argument("--min-solo", type=float, default=0.01,
                    help="drop members whose solo score is more than this far "
                         "below the pool's best (widen it for decorrelated "
                         "members that are weaker on their own). board_score "
                         "units; was 0.005 in the legacy 1-RMSE units")
    ap.add_argument("--incumbent", nargs="*", default=None,
                    help="member sets to compare against (semicolon separated)")
    ap.add_argument("--exact-gate-incumbent", nargs="+", default=None,
                    help="member tags of the calibrated incumbent for the exact "
                         "round-11 ship gate")
    ap.add_argument("--exact-gate-candidate", nargs="+", default=None,
                    help="member tags to test with the exact ship gate; defaults "
                         "to the selected set")
    ap.add_argument("--exact-gate-fresh-seeds", type=int, default=30,
                    help="number of fresh seeds in the exact gate (>= 20)")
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

    # The target is all this needs from the data; building the level-1
    # feature matrix here was pure overhead (and it printed a wall of pandas
    # fragmentation warnings on every run).
    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()

    if args.pool:
        pool = load_pool(args.pool, extra_dirs=args.extra_dir,
                         expected_oof_rows=len(y))
    else:
        pool = load_pool([], extra_dirs=args.extra_dir,
                         expected_oof_rows=len(y))

    if args.exact_gate_incumbent:
        required = list(args.exact_gate_incumbent)
        if args.exact_gate_candidate:
            required += list(args.exact_gate_candidate)
        missing = [t for t in dict.fromkeys(required) if t not in pool]
        if missing:
            raise ValueError(f"exact-gate member(s) not found in pool: {missing}")
    if args.exact_gate_candidate and not args.exact_gate_incumbent:
        raise ValueError("--exact-gate-candidate requires --exact-gate-incumbent")

    # Keep the pool to members that are not hopeless on their own.  The
    # default margin (0.005) was tuned when every member was a GBDT and the
    # residuals were correlated at 0.986-0.995; a member that is weaker solo
    # can still earn its place if it is *decorrelated*, which is the case for
    # the new model families.  Widen the margin with --min-solo when a
    # different-bias member is in the pool.
    solos = {t: P.board_score(y, o) for t, (o, _) in pool.items()}
    best_solo = max(solos.values())
    keep = {t for t, v in pool.items() if solos[t] >= best_solo - args.min_solo}
    if args.exact_gate_incumbent:
        # The exact-gate members are never filtered out by the solo-score
        # margin: the gate is the decision, so its participants must survive
        # to the gate.
        required = list(args.exact_gate_incumbent)
        if args.exact_gate_candidate:
            required += list(args.exact_gate_candidate)
        keep |= {t for t in dict.fromkeys(required) if t in pool}
    pool = {t: v for t, v in pool.items() if t in keep}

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
    print(f"  mean nested board_score over {args.validate_seeds}: {best_mean:.5f}")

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

    # ------------------------------------------------- exact round-11 gate
    # The legacy per-seed thresholds above are diagnostics only: they were
    # rounded incumbent values, not a material +0.001 ship margin.  The exact
    # gate compares a calibrated candidate with the calibrated incumbent on
    # seven fixed seeds and at least twenty fresh seeds, under both plausible
    # platform Log Loss normalisation constants.
    exact_gate = None
    if args.exact_gate_incumbent:
        if args.calibrate != "poly3":
            raise ValueError(
                "the exact ship gate is defined for --calibrate poly3 only "
                f"(got {args.calibrate!r})"
            )
        candidate_tags = list(args.exact_gate_candidate or best_members)
        n_fresh = int(args.exact_gate_fresh_seeds)
        if n_fresh < 20:
            raise ValueError("the exact ship gate requires at least 20 fresh seeds")
        fresh_seeds = list(SG.DEFAULT_FRESH_SEEDS[:n_fresh])
        if n_fresh > len(fresh_seeds):
            fresh_seeds.extend(
                4000 + i for i in range(n_fresh - len(fresh_seeds))
            )

        print(f"\nexact ship gate: {candidate_tags} vs "
              f"{args.exact_gate_incumbent}")
        exact_gate = SG.evaluate_gate(
            matrix(args.exact_gate_incumbent),
            test_matrix(args.exact_gate_incumbent),
            matrix(candidate_tags),
            test_matrix(candidate_tags),
            y,
            list(args.exact_gate_incumbent),
            candidate_tags,
            gate_seeds=SG.DEFAULT_GATE_SEEDS,
            fresh_seeds=fresh_seeds,
            calibrate=args.calibrate,
            min_gain=0.001,
            normalization_denominators=SG.DEFAULT_NORMALIZATION_DENOMINATORS,
        )
        print(f"  result: {'PASSED' if exact_gate['passed'] else 'NOT PASSED'}")
        print(f"  new-member weight: {exact_gate['new_member_weight']:.6f}")
        print(f"  normalized gain: gate mean={exact_gate['mean_gate_gain']:+.6f}, "
              f"min={exact_gate['minimum_gate_gain']:+.6f}")
        print(f"  normalized gain: fresh mean={exact_gate['mean_fresh_gain']:+.6f}, "
              f"min={exact_gate['minimum_fresh_gain']:+.6f}")
        print(f"  written metrics non-regression: "
              f"{exact_gate['written_metrics_non_regression']}")

    # ------------------------------------------------- per-period breakdown
    # A pooled gain can hide a period that got worse.  The three test periods
    # are *future* rows, so a candidate that loses a training period is a
    # candidate that can lose on the board.
    Pm_best, Pt_best = matrix(best_members), test_matrix(best_members)
    oofs = []
    for s in GATE_SEEDS:
        if args.calibrate and args.calibrate != "none":
            oofs.append(BR.nested_calibrated_oof(
                Pm_best, Pt_best, y, s,
                recenter=(args.calibrate == "poly3_mean"),
                shift_mode=args.eval_shift))
        else:
            oofs.append(nested_blend_oof(Pm_best, y, s))
    oof_avg = np.mean(oofs, axis=0)
    periods = P.period_metrics(y, oof_avg)
    print(f"\nper-period breakdown of the winner "
          f"(OOF averaged over {GATE_SEEDS}):")
    for row in periods:
        print(f"  period {row['period']}: comp={row['comp']:.6f} "
              f"logloss={row['logloss']:.6f} auc={row['auc']:.6f} "
              f"(n={row['n']})")
    worst = max(periods, key=lambda r: r["comp"])
    print(f"  worst period {worst['period']}: comp={worst['comp']:.6f} "
          f"(pooled {P.comp_metric(y, oof_avg)[0]:.6f})")

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"members": best_members, "weights": w.tolist(),
             "validation_scores": best_scores, "mean_score": best_mean,
             "calibrate": args.calibrate,
             "legacy_ship_gate": gate,
             "exact_ship_gate": exact_gate,
             "periods": periods,
             "contenders": {n: {"members": m, "scores": s, "mean": float(np.mean(s))}
                            for _, n, m, s in rows}}, indent=2))
        print(f"  -> {args.out}")
        if exact_gate is not None:
            exact_path = Path(args.out).with_name(
                Path(args.out).stem + "_exact_gate.json"
            )
            exact_path.write_text(json.dumps(exact_gate, indent=2))
            print(f"  -> {exact_path}")
    legacy_ok = gate is None or gate["cleared"]
    exact_ok = exact_gate is None or exact_gate["passed"]
    # When the exact gate runs it is the authoritative decision; the legacy
    # per-seed gate is a diagnostic built from rounded incumbent values.
    if exact_gate is not None:
        return 0 if exact_ok else 1
    return 0 if legacy_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
