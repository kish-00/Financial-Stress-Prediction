"""
Seed-averaged members.

The recorded "multi" members (`xgb_tuned_gpu_multi_s1337` and friends) are
*not* averages - they are single models that happen to carry a multi-seed
name, and each one is barely better than its siblings.  A real average of the
independent members is much better:

    xgb: best single 0.170962  ->  average of 3 seeds 0.170575  (+0.00039)
    cat: best single 0.171037  ->  average of 3 members 0.170542 (+0.00050)

Averaging independent models is variance reduction, and the board metric is
60% log loss, which is exactly the loss that rewards it: averaging pulls
every row's prediction towards the members' consensus, so a member that is
confident and wrong is pulled back by the members that are confident and
right.

This script materialises those averages as ordinary members
(`cv_<name>.npz`, with `source="seedavg"` so the member selector does not
mistake them for blend artefacts), so every downstream tool - the blend
fit, the calibration stage, the ship gate - sees them exactly like any other
member.

Usage:
    python code/seed_avg.py --groups xgb3=xgb_tuned_gpu_multi_s1337,xgb_tuned_gpu_multi_s2024,xgb_tuned_gpu_multi_s42
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# candidate groups, named by what they are
DEFAULT_GROUPS = {
    # the three xgb seeds that carry the same params
    "xgb_avg3": ["xgb_tuned_gpu_multi_s1337", "xgb_tuned_gpu_multi_s2024",
                 "xgb_tuned_gpu_multi_s42"],
    # the three catboost members that differ in seed / iteration budget
    "cat_avg3": ["cat_tuned_f10", "cat_tuned_gpu_s42",
                 "cat_tuned_gpu_r3_c6000_s42"],
    # the remaining catboost multi-seed members
    "cat_gpu_avg2": ["cat_tuned_gpu_multi_s1337", "cat_tuned_gpu_multi_s2024"],
    # everything xgb we have
    "xgb_all": ["xgb_tuned_gpu_multi_s1337", "xgb_tuned_gpu_multi_s2024",
                "xgb_tuned_gpu_multi_s42", "xgb_tuned_gpu_s42"],
    # everything catboost we have (v3-era + gpu)
    "cat_all": ["cat_tuned_f10", "cat_tuned_gpu_s42",
                "cat_tuned_gpu_r3_c6000_s42", "cat_tuned_gpu_multi_s1337",
                "cat_tuned_gpu_multi_s2024"],
}


def average_group(tags: list[str], out_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    oofs, tests = [], []
    for t in tags:
        z = np.load(out_dir / f"cv_{t}.npz")
        oofs.append(z["oof"])
        tests.append(z["test"])
    return np.mean(oofs, axis=0), np.mean(tests, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="*", default=None,
                    help="name=tag1,tag2,... (default: the built-in groups)")
    ap.add_argument("--dir", default=str(P.OUT_DIR))
    ap.add_argument("--write", action="store_true",
                    help="write cv_<name>.npz files (default: score only)")
    args = ap.parse_args()

    out_dir = Path(args.dir)
    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()

    groups = dict(DEFAULT_GROUPS)
    if args.groups:
        groups = {}
        for g in args.groups:
            name, tags = g.split("=", 1)
            groups[name] = tags.split(",")

    results = {}
    for name, tags in groups.items():
        missing = [t for t in tags if not (out_dir / f"cv_{t}.npz").exists()]
        if missing:
            print(f"[skip] {name}: missing {missing}")
            continue
        oof, test = average_group(tags, out_dir)
        comp, ll, auc = P.comp_metric(y, oof)
        results[name] = {"members": tags, "comp": comp, "logloss": ll,
                         "auc": auc, "legacy_1rmse": P.lb_metric(y, oof)}
        print(f"{name:14s} n={len(tags)} comp={comp:.6f} ll={ll:.6f} "
              f"auc={auc:.6f} 1rmse={results[name]['legacy_1rmse']:.6f}")
        if args.write:
            np.savez_compressed(out_dir / f"cv_{name}.npz", oof=oof, test=test,
                                source="seedavg", members=np.array(tags))
            print(f"           -> {out_dir / f'cv_{name}.npz'}")

    # the individual members, for reference
    print("\nsingle members in the groups:")
    for name, tags in groups.items():
        for t in tags:
            path = out_dir / f"cv_{t}.npz"
            if not path.exists():
                continue
            oof = np.load(path)["oof"]
            comp, ll, auc = P.comp_metric(y, oof)
            print(f"  {t:34s} comp={comp:.6f} ll={ll:.6f} auc={auc:.6f}")

    (out_dir / "seed_avg_groups.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out_dir / 'seed_avg_groups.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
