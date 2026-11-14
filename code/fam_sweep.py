"""
fam_sweep.py — test whether interact2 / interact3 stack on interact.

Measured independently (paired ablation, HGB, 5-fold):
  interact   +0.00096 / +0.00079   KEEP
  interact2  +0.00064 / +0.00004   DROP
  interact3  +0.00047 / +0.00030   DROP
Whether they STACK is untested.  This script runs one config at a time,
writing cv_<tag>.npz + metrics_<tag>.json to both the clone and a Drive out
dir, so a session death keeps completed configs.

Usage (from the repo root):
    python code/fam_sweep.py --families interact --model cat --seed 42 --folds 5 --out /content/drive/MyDrive/zindi-financial-stress/out
    python code/fam_sweep.py --families interact,interact2,interact3 --model cat --seed 42 --folds 5 --out <drive-out>
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import fev4
import models as M
import pipeline as P

WORK_DIR = Path(__file__).resolve().parents[1]
OUT_REPO = WORK_DIR / "outputs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", required=True,
                    help="comma-separated feature families, e.g. interact,interact2")
    ap.add_argument("--model", default="cat", choices=["cat", "xgb"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--out", required=True, help="Drive out dir (persistent)")
    ap.add_argument("--iters", type=int, default=3000)
    args = ap.parse_args()

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tag = "fam_" + "+".join(families)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    X, Xt, y, _, _, meta = fev4.build_features_v4(families, level=3)
    cat_cols = meta["cat_cols"]
    print(f"[{tag}] features={meta['n_features']} "
          f"(numeric {len(meta['num_cols'])}, categorical {len(cat_cols)})",
          flush=True)

    Xf = P.as_strings(X.copy(), cat_cols)
    Xtf = P.as_strings(Xt.copy(), cat_cols)

    # tuned params if available, else defaults
    params = {}
    tuned = OUT_REPO / f"best_params_cat_v3_interact_gpu.json"
    if tuned.exists():
        params = json.loads(tuned.read_text())
    params = dict(params, iterations=args.iters)

    fp = M.cat_gpu_fp(params, cat_cols=cat_cols, seed=args.seed)
    res = P.run_cv(tag, fp, Xf, y, Xtf, n_splits=args.folds, seed=args.seed)

    # GPU assertion (mirrors the notebook's _assert_gpu)
    for info in res["folds"]:
        tt = info.get("task_type")
        dev = info.get("device")
        if tt is not None and tt != "GPU":
            raise RuntimeError(
                f"{tag}: expected GPU but fold ran CPU (task_type={tt})")
        if dev is not None and dev != "cuda":
            raise RuntimeError(
                f"{tag}: expected GPU but device={dev}")

    dest = out / f"cv_{tag}.npz"
    np.savez_compressed(dest, oof=res["oof"], test=res["test"])
    np.savez_compressed(OUT_REPO / f"cv_{tag}.npz",
                        oof=res["oof"], test=res["test"])
    msrc = OUT_REPO / f"metrics_{tag}.json"
    if msrc.exists():
        shutil.copy(msrc, out / f"metrics_{tag}.json")
    print(f"[{tag}] 1-rmse={res['lb']:.5f} auc={res['auc']:.5f} "
          f"({time.time()-t0:.0f}s) -> {dest}", flush=True)

    # accumulate summary so a restart keeps completed configs
    summary_path = out / "fam_sweep_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    summary[tag] = {
        "lb": round(float(res["lb"]), 6),
        "auc": round(float(res["auc"]), 6),
        "seconds": round(time.time() - t0),
        "families": families,
        "seed": args.seed,
        "folds": args.folds,
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"[{tag}] summary appended -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
