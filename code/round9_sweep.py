"""
Round 9 paired feature sweep.

Runs every feature family with identical folds, model params and seed, then
reports the paired OOF delta against the v3 baseline.  Because only the feature
block changes between runs, the delta is attributable to the family rather than
to fold luck.

Usage
-----
    # screening sweep (LightGBM, 5 folds, seed 42)
    python code/round9_sweep.py --model lgb --folds 5 --seed 42

    # add a combination config
    python code/round9_sweep.py --model lgb --folds 5 --seed 42 \
        --extra peerz,shape

    # resume: skip configs whose metrics file already exists
    python code/round9_sweep.py --model lgb --skip-existing

Screening rule (weaker than the ship gate, applied per seed)
-----------------------------------------------------------
    advance  <=>  delta_auc >= +0.0008  AND  delta_1rmse >= +0.0005

A family must also reproduce on a second seed before it is promoted to the
CatBoost screen; it must pass *both* model families before it is promoted to
GPU.  The board metric itself is `1 - RMSE`, so `delta_1rmse` is the score
delta of interest and `delta_auc` is the guard against a gain that is only a
recalibration.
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
from round9_peer import slug  # noqa: E402

CONFIGS = [
    ("", "i0"),          # v3 baseline
    ("peerz", "pz"),
    ("reversal", "rev"),
    ("momdiff", "mom"),
    ("shape", "shp"),
]

ADVANCE_AUC = 0.0008
ADVANCE_LB = 0.0005


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--extra", nargs="*", default=[],
                    help="additional family specs, e.g. peerz,shape")
    ap.add_argument("--only", nargs="*", default=None,
                    help="restrict the sweep to these family specs")
    ap.add_argument("--out", default=str(P.OUT_DIR))
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="smoke test: subsample training rows (passed through)")
    ap.add_argument("--max-test-rows", type=int, default=None,
                    help="smoke test: subsample test rows (passed through)")
    return ap.parse_args()


def configs_for(args) -> list[tuple[str, str]]:
    configs = list(CONFIGS)
    for spec in args.extra:
        configs.append((spec, slug([f for f in spec.split(",") if f])))
    if args.only is not None:
        keep = set(args.only)
        configs = [(spec, name) for spec, name in configs if spec in keep]
    return configs


def run_config(spec: str, args) -> dict:
    tag = f"r9_{slug([f for f in spec.split(',') if f])}_{args.model}_f{args.folds}_s{args.seed}"
    metrics_path = Path(args.out) / f"metrics_{tag}.json"
    if args.skip_existing and metrics_path.exists():
        return json.loads(metrics_path.read_text())

    cmd = [
        sys.executable, str(ROOT / "code" / "round9_peer.py"),
        "--families", spec, "--model", args.model,
        "--folds", str(args.folds), "--seed", str(args.seed),
        "--level", str(args.level), "--out", args.out,
    ]
    if args.max_rows is not None:
        cmd += ["--max-rows", str(args.max_rows)]
    if args.max_test_rows is not None:
        cmd += ["--max-test-rows", str(args.max_test_rows)]
    print(f"=== {tag} ===", flush=True)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    return json.loads(metrics_path.read_text())


def main() -> int:
    args = parse_args()
    configs = configs_for(args)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    results = {}
    for spec, name in configs:
        results[name] = run_config(spec, args)

    base = results.get("i0")
    if base is None:
        print("no baseline config in this sweep; cannot compute paired deltas")
        return 1

    print(f"\n--- Round 9 paired comparison ({args.model}, "
          f"{args.folds} folds, seed {args.seed}) ---")
    print(f"baseline 1-rmse={base['lb']:.5f} auc={base['auc']:.5f} "
          f"logloss={base['logloss']:.5f}\n")
    print(f"{'config':22s} {'1-rmse':>9s} {'d_lb':>9s} {'auc':>9s} {'d_auc':>9s} "
          f"{'logloss':>9s} {'verdict':>8s}")
    summary = {}
    for spec, name in configs:
        r = results[name]
        d_lb = r["lb"] - base["lb"]
        d_auc = r["auc"] - base["auc"]
        if name == "i0":
            verdict = "-"
        else:
            ok = (d_auc >= ADVANCE_AUC) and (d_lb >= ADVANCE_LB)
            verdict = "ADVANCE" if ok else "drop"
        print(f"{name:22s} {r['lb']:9.5f} {d_lb:+9.5f} {r['auc']:9.5f} "
              f"{d_auc:+9.5f} {r['logloss']:9.5f} {verdict:>8s}")
        summary[name] = {
            "spec": spec,
            "lb": r["lb"], "auc": r["auc"], "logloss": r["logloss"],
            "d_lb": d_lb, "d_auc": d_auc,
            "n_features": r.get("n_features"),
            "verdict": verdict,
        }

    stamp = f"r9_sweep_{args.model}_f{args.folds}_s{args.seed}"
    payload = {
        "model": args.model, "folds": args.folds, "seed": args.seed,
        "advance_auc": ADVANCE_AUC, "advance_lb": ADVANCE_LB,
        "baseline": base["lb"], "configs": summary,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / f"{stamp}.json").write_text(json.dumps(payload, indent=2))
    print(f"\n-> {out_dir / f'{stamp}.json'}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
