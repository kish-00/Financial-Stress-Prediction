"""
Feature-family ablation harness (Stage A/B of the v4 plan).

Runs the same model on the v3 feature set and on v3 + one feature family, with
identical folds (same seed), so the comparison is paired: the difference in
1-RMSE is attributable to the family, not to fold luck.

    python code/ablate.py --families runway --seeds 42 1337 --folds 5
    python code/ablate.py --families runway shock --baseline

A family is kept only if the paired delta is positive on *every* seed
(gate: +0.0005 on both seeds).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import fev4
import models as M
import pipeline as P

BASE_FILE = P.OUT_DIR / "ablation_baseline.json"
LOG_FILE = P.OUT_DIR / "ablation_log.json"


def load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def save_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2))


def make_fp(model: str, params: dict, cat_cols: list[str], seed: int):
    if model == "hgb":
        return M.hgb_fp(params, cat_cols=None, seed=seed)
    if model == "lgbreg":
        return M.lgb_reg_fp(params, cat_cols=None, seed=seed)
    if model == "lgb":
        return M.lgb_fp(params, cat_cols=None, seed=seed)
    if model == "cat":
        return M.cat_fp(params, cat_cols=cat_cols, seed=seed)
    raise ValueError(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=[])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--model", default="hgb", choices=["hgb", "lgbreg", "lgb", "cat"])
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--baseline", action="store_true",
                    help="run the v3 baseline instead of the families")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    params = {}
    if args.model == "hgb":
        params = json.loads((P.OUT_DIR / "best_params_hgb_v3.json").read_text())
    elif args.model == "lgb":
        params = json.loads((P.OUT_DIR / "best_params_lgb_v3.json").read_text())

    families = [] if args.baseline else args.families
    key = f"{args.model}_f{args.folds}"
    print(f"=== families={families or 'BASELINE(v3)'} model={args.model} "
          f"folds={args.folds} seeds={args.seeds} ===", flush=True)

    X, Xt, y, _, _, meta = fev4.build_features_v4(families, level=args.level)
    cat_cols = meta["cat_cols"]
    print(f"features: {meta['n_features']}", flush=True)

    if args.model == "cat":
        X = P.as_strings(X, cat_cols)
        Xt = P.as_strings(Xt, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)
        Xt = P.as_numeric(Xt, cat_cols)

    results = {}
    for seed in args.seeds:
        tag = args.tag or (f"abl_{'_'.join(families)}" if families else "abl_base")
        tag = f"{tag}_s{seed}"
        fp = make_fp(args.model, params, cat_cols, seed)
        res = P.run_cv(tag, fp, X, y, Xt, n_splits=args.folds, seed=seed)
        results[str(seed)] = res["lb"]
        print(f"[{tag}] 1-rmse={res['lb']:.5f}", flush=True)

    baseline = load_json(BASE_FILE, {}).get(key, {})
    print("\n--- paired comparison vs v3 baseline ---")
    deltas = []
    for seed, score in results.items():
        b = baseline.get(seed)
        if b is None:
            print(f"  seed {seed}: 1-rmse={score:.5f} (no baseline yet)")
            continue
        d = score - b
        deltas.append(d)
        print(f"  seed {seed}: {b:.5f} -> {score:.5f}   delta={d:+.5f}")

    verdict = ""
    if deltas:
        mean_d = float(np.mean(deltas))
        verdict = "KEEP" if (all(d > 0 for d in deltas) and mean_d >= 0.0005) else "DROP"
        print(f"  mean delta={mean_d:+.5f}  -> {verdict}")

    log = load_json(LOG_FILE, {})
    log.setdefault(key, {})
    log[key][",".join(families) or "BASE"] = {
        "scores": results, "baseline": baseline, "deltas": deltas,
        "verdict": verdict, "model": args.model, "folds": args.folds,
        "n_features": meta["n_features"],
    }
    save_json(LOG_FILE, log)

    if args.baseline:
        baseline[key] = results
        save_json(BASE_FILE, baseline)
        print(f"baseline saved for {key}")


if __name__ == "__main__":
    main()
