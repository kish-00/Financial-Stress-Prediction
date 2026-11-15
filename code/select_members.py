"""
Choose which saved models to blend, under the leaderboard metric.

The members are highly correlated (pairwise residual correlation 0.986-0.995),
so *which* members go into the blend matters more than how they are weighted.
Adding a member can hurt: the nested estimate is what decides, not the member's
solo score.

Protocol
--------
1. greedy forward selection on one outer split (seed 7): at every step, add
   the member that most improves the nested CV score of the blend
2. validate the selected set, the incumbent sets and the best single model on
   *different* outer splits (seeds 13 / 21 / 101).  The selection was made on
   seed 7, so the other seeds give an unbiased read on whether the gain is
   real or an artefact of that split
3. print the recommendation; the actual blend is then run with
   `code/blend_rmse.py --runs <selected> --write`

Usage
-----
    python code/select_members.py
    python code/select_members.py --max-members 8 --min-gain 0.00005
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

# artefacts that are themselves blends (or smoke tests) - excluded by default
ARTIFACTS = {"final_rmse", "blend_rmse", "blend_rmse_all", "blend_rmse_tmp",
             "blend_v3", "blend_v3_3", "blend_v3_all", "final", "v5blend",
             "blend_v3_3", "cv_blend_v3"}


def is_artifact(tag: str) -> bool:
    """True for runs that are themselves combinations (or smoke tests).

    Blending a blend is allowed but is not what we are looking for here: the
    pool should hold *models*, so the search can say which models to combine.
    """
    return (tag in ARTIFACTS or "blend" in tag or tag.startswith("final")
            or "smoke" in tag)


def nested_prob_score(Pm: np.ndarray, y: np.ndarray, seed: int,
                      folds: int = 5) -> float:
    """Nested CV score of the simplex blend: weights are never fitted on the
    rows they are scored on.  Higher is better (the metric is 1 - RMSE)."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for tr, va in skf.split(Pm, y):
        w = BR.fit_prob(Pm[tr], y[tr])
        oof[va] = BR.safe_clip(Pm[va] @ w)
    return P.lb_metric(y, oof)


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

    def score_set(members: list[str], seed: int) -> float:
        if len(members) == 1:
            return solos[members[0]]
        return nested_prob_score(matrix(members), y, seed)

    print(f"\nvalidation on unseen outer splits {args.validate_seeds}:")
    rows = []
    for name, members in contenders.items():
        scores = [score_set(members, s) for s in args.validate_seeds]
        mean = float(np.mean(scores))
        rows.append((mean, name, members, scores))
        print(f"  {mean:.5f}  {name:38s} " + " ".join(f"{s:.5f}" for s in scores))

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

    if args.out:
        Path(args.out).write_text(json.dumps(
            {"members": best_members, "weights": w.tolist(),
             "validation_scores": best_scores, "mean_score": best_mean,
             "contenders": {n: {"members": m, "scores": s, "mean": float(np.mean(s))}
                            for _, n, m, s in rows}}, indent=2))
        print(f"  -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
