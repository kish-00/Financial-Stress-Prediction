"""
Round 8 paired interaction sweep.

Runs the interaction configurations with identical CV folds, model parameters,
top-k and fold-local feature-selection seeds.  The paired OOF deltas are then
reported against the `interact` control.

Metric note (round 11)
----------------------
Round 8's *decision* was made on 1-RMSE, which the round-11 level probes
falsify as the board metric.  The board is 0.6*LogLoss + 0.4*(1-ROC-AUC).
This script now records BOTH and ranks on the board metric by default
(`--metric comp`); `--metric 1rmse` reproduces the round-8 decision exactly.
The round-8 lead is therefore re-openable under the true objective.

Usage
-----
    python code/round8_sweep.py --folds 5 --seed 42

Configurations:
    interact
    interact,interact2
    interact,interact2,interact3
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import pipeline as P  # noqa: E402


CONFIGS = [
    [],
    ["interact"],
    ["interact", "interact2"],
    ["interact", "interact2", "interact3"],
]


def slug(families: list[str]) -> str:
    if not families:
        return "i0"
    return "i" + "".join(str(i + 1) for i, f in enumerate(
        ["interact", "interact2", "interact3"]) if f in families)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--model", default="cat", choices=["cat", "lgb"])
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", default=str(P.OUT_DIR))
    ap.add_argument("--log", default=None)
    ap.add_argument("--metric", default="comp", choices=["comp", "1rmse"],
                    help="which metric the paired deltas are ranked on: "
                         "'comp' = the board metric 0.6*LogLoss + 0.4*(1-AUC), "
                         "lower is better (default); '1rmse' = the legacy "
                         "round-8 objective, 1-RMSE, higher is better")
    args = ap.parse_args()

    base_tag = args.tag or f"r8_{args.model}_f{args.folds}_s{args.seed}"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log) if args.log else (
        out_dir / f"round8_sweep_{base_tag}.log"
    )
    log = log_path.open("w")

    _, _, y, _, _, _ = P.build_features(level=1)
    results: dict[str, dict] = {}
    t0 = time.time()

    for families in CONFIGS:
        tag = f"{base_tag}_{slug(families)}"
        cmd = [
            sys.executable, "-W", "ignore", str(ROOT / "code" / "round8_interactions.py"),
            "--families", ",".join(families),
            "--model", args.model,
            "--folds", str(args.folds),
            "--seed", str(args.seed),
            "--top-k", str(args.top_k),
            "--tag", tag,
            "--out", str(out_dir),
        ]
        print(f"\n=== {tag} ===", file=log, flush=True)
        print(" ".join(cmd), file=log, flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, stdout=log,
                              stderr=subprocess.STDOUT, check=False)
        if proc.returncode != 0:
            print(f"  FAILED with returncode {proc.returncode}", file=log, flush=True)
            return proc.returncode

        z = np.load(out_dir / f"cv_{tag}.npz")
        oof = z["oof"]
        metrics = json.loads((out_dir / f"metrics_{tag}.json").read_text())
        comp, ll, auc = P.comp_metric(y, oof)
        results[tag] = {
            "families": families,
            "oof_board_comp": float(comp),
            "oof_board_logloss": float(ll),
            "oof_board_auc": float(auc),
            "oof_1rmse": float(P.lb_metric(y, oof)),
            "oof_logloss": float(metrics["logloss"]),
            "oof_auc": float(metrics["auc"]),
            "n_splits": metrics["n_splits"],
            "seed": metrics["seed"],
        }
        print(f"  {tag}: comp={results[tag]['oof_board_comp']:.6f} "
              f"1-rmse={results[tag]['oof_1rmse']:.6f}",
              file=log, flush=True)

    # The ranked key.  `comp` is the board metric and LOWER is better, so its
    # deltas are "negative = better"; `1rmse` is HIGHER-is-better, so its
    # deltas are "positive = better".  Both are printed with the sign that
    # means "better" so the two are comparable at a glance.
    key = "oof_board_comp" if args.metric == "comp" else "oof_1rmse"
    sign = 1.0 if args.metric == "comp" else -1.0
    baseline_tag = f"{base_tag}_{slug(CONFIGS[0])}"
    interact_tag = f"{base_tag}_{slug(CONFIGS[1])}"
    baseline = results[baseline_tag][key]
    interact = results[interact_tag][key]
    for tag, rec in results.items():
        rec["delta_vs_baseline"] = sign * (rec[key] - baseline)
        rec["delta_vs_interact"] = sign * (rec[key] - interact)
        rec["ranked_metric"] = key
        rec["delta_sign"] = "negative_is_better" if sign > 0 else "positive_is_better"

    summary = {
        "base_tag": base_tag,
        "model": args.model,
        "folds": args.folds,
        "seed": args.seed,
        "top_k": args.top_k,
        "ranked_metric": key,
        "configs": {tag: rec for tag, rec in results.items()},
        "seconds": round(time.time() - t0, 1),
        "selection": "fold_local_lightgbm_gain",
        "delta_definitions": {
            "delta_vs_baseline": "paired OOF minus the no-interaction control "
                                 "(sign chosen so POSITIVE means better)",
            "delta_vs_interact": "paired OOF minus the `interact` control "
                                 "(sign chosen so POSITIVE means better)",
        },
    }
    summary_path = out_dir / f"round8_sweep_{base_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print("\n=== paired summary ===", file=log, flush=True)
    for tag, rec in results.items():
        print(f"{tag:32s} comp={rec['oof_board_comp']:.6f} "
              f"1-rmse={rec['oof_1rmse']:.6f} "
              f"vs_i0={rec['delta_vs_baseline']:+.6f} "
              f"vs_i1={rec['delta_vs_interact']:+.6f}",
              file=log, flush=True)
    print(f"  -> {summary_path}", file=log, flush=True)
    log.close()
    print(summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())