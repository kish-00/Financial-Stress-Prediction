"""
Ablation of the v6 window parts (code/fev6.py) against the v3 baseline.

Protocol: LightGBM proxy, the SAME folds for every variant, the board
objective proxy (comp = 0.6*LogLoss + 0.4*(1-AUC), lower is better) as the
score.  Two seeds, because a feature change that only wins on one seed is
noise.

The comparison that decides what the final model uses is made in the *final*
feature context (v3 + interact + interact3), not in the bare v3 context:

    base+interact+interact3       the reference context
    target+months                 one v6 part added to that context
    target+splits
    target+mom
    target+vol
    all+interact+interact3        all four parts added to that context

A v6 part is admitted only when it improves the comp proxy on *every* seed
(paired by seed and fold assignment).  Parts are then added in the order of
their measured gain, and the union is re-checked against the reference on
every seed.

The bare-v3 context variants (months/splits/mom/vol/all/all+interact) are
exploratory and are only run with ``--full``.

Results are written incrementally after every variant, and ``--resume``
reuses completed variants from an earlier output file, so a long run can be
stopped and restarted without losing work.

Usage
-----
    python code/v6_ablation.py --folds 3 --seeds 42 1337 \
        --out outputs/v6_ablation.json
    python code/v6_ablation.py --folds 3 --seeds 42 1337 --resume \
        --out outputs/v6_ablation.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev6
import models as M
import pipeline as P
import v6_decision as VD

LGB_PARAMS = dict(
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=30,
    subsample=0.8,
    subsample_freq=5,
    colsample_bytree=0.8,
    reg_alpha=0.0,
    reg_lambda=1.0,
    max_bin=255,
    n_estimators=1500,
)

TARGET_FAMILIES = ["interact", "interact3"]

# The decision-relevant set: every comparison is made in the final feature
# context so that the admitted parts are the ones the final model would use.
VARIANTS = [
    ("base", [], []),
    ("base+interact+interact3", [], TARGET_FAMILIES),
    ("target+months", ["months"], TARGET_FAMILIES),
    ("target+splits", ["splits"], TARGET_FAMILIES),
    ("target+mom", ["mom"], TARGET_FAMILIES),
    ("target+vol", ["vol"], TARGET_FAMILIES),
    ("all+interact+interact3", fev6.PARTS, TARGET_FAMILIES),
]

# Exploratory bare-v3 context (run with --full).
EXTRA_VARIANTS = [
    ("months", ["months"], []),
    ("splits", ["splits"], []),
    ("mom", ["mom"], []),
    ("vol", ["vol"], []),
    ("all", fev6.PARTS, []),
    ("all+interact", fev6.PARTS, ["interact"]),
]


def run_variant(name, parts, families, y, seeds, folds):
    scores = []
    # Build the feature matrix once per variant.  Rebuilding it for every seed
    # doubled the runtime and made the paired comparison unnecessarily heavy.
    X, Xt, yy, _, _, meta = fev6.build_features_v6(parts, level=3,
                                                    families=families)
    n_features = X.shape[1]
    X = P.as_numeric(X, meta["cat_cols"])
    Xt = P.as_numeric(Xt, meta["cat_cols"])
    for seed in seeds:
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for fold, (tr, va) in enumerate(skf.split(X, y)):
            fp = M.lgb_fp(LGB_PARAMS, cat_cols=None, seed=seed)
            p_va, _, _ = fp(X.iloc[tr], yy[tr], X.iloc[va], yy[va], Xt, fold)
            oof[va] = p_va
        comp, ll, auc = P.comp_metric(y, oof)
        scores.append({"seed": seed, "comp": comp, "logloss": ll, "auc": auc,
                       "legacy_1rmse": P.lb_metric(y, oof)})
        print(f"  {name:24s} seed {seed}: comp={comp:.6f} ll={ll:.6f} "
              f"auc={auc:.6f}", flush=True)
    return {"name": name, "parts": list(parts), "families": list(families),
            "n_features": n_features, "runs": scores,
            "mean_comp": float(np.mean([s["comp"] for s in scores]))}


def _is_complete(row, seeds) -> bool:
    if not row or row.get("name") is None:
        return False
    have = {int(r["seed"]) for r in row.get("runs", [])}
    return set(int(s) for s in seeds) <= have


def _load_previous(path: Path):
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        print(f"  (ignoring unreadable {path})")
        return []
    if isinstance(data, dict):
        data = data.get("results", [])
    return [r for r in data if isinstance(r, dict)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--full", action="store_true",
                    help="also run the exploratory bare-v3 context variants")
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed variants already in --out")
    ap.add_argument("--out", default="outputs/v6_ablation.json")
    args = ap.parse_args()

    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()

    variants = list(VARIANTS)
    if args.full:
        variants += list(EXTRA_VARIANTS)
    if args.only:
        wanted = set(args.only)
        variants = [v for v in variants if v[0] in wanted]

    out_path = Path(args.out)
    previous = _load_previous(out_path) if args.resume else []
    completed = {r["name"]: r for r in previous if _is_complete(r, args.seeds)}
    if completed:
        print(f"resuming: {len(completed)} variant(s) already complete: "
              f"{sorted(completed)}")

    results = []
    for name, parts, families in variants:
        if name in completed:
            results.append(completed[name])
            print(f"  {name:24s} reused from {out_path}", flush=True)
            continue
        t0 = time.time()
        r = run_variant(name, parts, families, y, args.seeds, args.folds)
        r["seconds"] = round(time.time() - t0, 1)
        r["metric"] = "comp"
        r["folds"] = int(args.folds)
        r["seeds"] = [int(s) for s in args.seeds]
        results.append(r)
        print(f"{name:24s} n={r['n_features']:5d} mean comp={r['mean_comp']:.6f} "
              f"({r['seconds']:.0f}s)\n", flush=True)
        # Write after every variant: a killed run still leaves usable results.
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))

    _print_summary(results, args.folds, args.seeds)

    # The union of the individually admitted parts has to be measured too: a
    # set is never admitted on the strength of its members' deltas alone.
    if not args.only:
        decision = VD.decide(results)
        admitted = decision["individually_admitted_parts"]
        already = {r["name"] for r in results}
        needs_union = (
            bool(admitted)
            and list(admitted) != list(fev6.PARTS)
            and VD.SELECTED_VARIANT not in already
            and decision["source_variant"] != VD.FULL_VARIANT
        )
        if needs_union:
            print(f"\nmeasuring the admitted union: {admitted}", flush=True)
            t0 = time.time()
            r = run_variant(
                VD.SELECTED_VARIANT, admitted, TARGET_FAMILIES, y,
                args.seeds, args.folds,
            )
            r["seconds"] = round(time.time() - t0, 1)
            r["metric"] = "comp"
            r["folds"] = int(args.folds)
            r["seeds"] = [int(s) for s in args.seeds]
            results.append(r)
            out_path.write_text(json.dumps(results, indent=2))
            print(f"{VD.SELECTED_VARIANT:24s} n={r['n_features']:5d} "
                  f"mean comp={r['mean_comp']:.6f} ({r['seconds']:.0f}s)\n",
                  flush=True)
        decision = VD.decide(results)
        print(f"\nvalidated parts: {decision['validated_parts']}")
        print(f"reason: {decision['reason']}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_path}")
    return 0


def _print_summary(results, folds, seeds) -> None:
    by_name = {r["name"]: r for r in results}
    reference = by_name.get("base+interact+interact3")
    print("\n=== v6 ablation (lower comp is better) ===")
    for r in sorted(results, key=lambda r: r["mean_comp"]):
        delta = ""
        if reference is not None and r["name"] != reference["name"]:
            delta = f"  vs target-base {r['mean_comp'] - reference['mean_comp']:+.6f}"
        print(f"  {r['name']:24s} n={r['n_features']:5d} "
              f"comp={r['mean_comp']:.6f}{delta}")

    if reference is None:
        return

    print("\n=== paired per-seed deltas vs the final-context reference ===")
    ref_runs = {int(r["seed"]): r for r in reference["runs"]}
    admissible = []
    for part in fev6.PARTS:
        row = by_name.get(f"target+{part}")
        if row is None:
            continue
        runs = {int(r["seed"]): r for r in row["runs"]}
        deltas = {
            seed: float(ref_runs[seed]["comp"] - runs[seed]["comp"])
            for seed in sorted(ref_runs)
            if seed in runs
        }
        wins = all(d > 0 for d in deltas.values())
        print(f"  {part:8s} delta={deltas} "
              f"{'ADMIT' if wins else 'reject'}")
        if wins:
            admissible.append((part, float(np.mean(list(deltas.values())))))

    union = by_name.get("all+interact+interact3")
    if union is not None:
        runs = {int(r["seed"]): r for r in union["runs"]}
        deltas = {
            seed: float(ref_runs[seed]["comp"] - runs[seed]["comp"])
            for seed in sorted(ref_runs)
            if seed in runs
        }
        print(f"  {'all':8s} delta={deltas} "
              f"{'ADMIT' if all(d > 0 for d in deltas.values()) else 'reject'}")

    print("\n=== suggested validated parts ===")
    decision = VD.decide(results)
    print(f"  individual parts admitted on every seed: "
          f"{decision['individually_admitted_parts']}")
    print(f"  -> validated parts: {decision['validated_parts']}")
    print(f"  -> measured by: {decision['source_variant']}")
    print(f"  -> {decision['reason']}")


if __name__ == "__main__":
    raise SystemExit(main())
