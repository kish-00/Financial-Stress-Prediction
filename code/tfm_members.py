"""
tfm_members.py - train the new (non-GBDT) member families and write them in
the standard artefact format.

The output of every member is a `cv_<tag>.npz` (oof + test) and a
`metrics_<tag>.json`, exactly like `pipeline.run_cv` writes, so
`select_members.py` and `blend_rmse.py` pick the new members up with no
change at all.

Usage
-----
    # a fast CPU smoke test (small subsample, 2 folds)
    python code/tfm_members.py --model tabicl --task classify --top-k 50 \
        --rows 2000 --folds 2 --tag smoke_tabicl

    # the real thing (Colab GPU, 10 folds, full data)
    python code/tfm_members.py --model tabicl --task classify --top-k 100 \
        --folds 10 --seed 42 --out /content/drive/MyDrive/zindi-financial-stress/out
    python code/tfm_members.py --model tabpfn --task regress --top-k 500 \
        --folds 10 --seed 42 --out /content/drive/MyDrive/zindi-financial-stress/out
    python code/tfm_members.py --model tabm --task classify \
        --folds 10 --seed 42 --out /content/drive/MyDrive/zindi-financial-stress/out

    # TabM / RealMLP with the epoch count capped: their default (n_epochs=1e9
    # for TabM, patience-16 early stopping) is unbounded in practice and a
    # single member can eat a whole GPU quota. Cap it for the run.
    python code/tfm_members.py --model realmlp --task regress --top-k 100 \
        --params-json '{"n_epochs": 8}' --folds 2 --rows 2000 --tag smoke_rm

Feature set: v3 + the `interact` family, i.e. the same matrix the GPU pool
was trained on, so the new members are comparable with the existing ones.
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
import pipeline as P
import tfm as TFM

WORK_DIR = Path(__file__).resolve().parents[1]
OUT_REPO = WORK_DIR / "outputs"

# the packages that carry the pretrained weights, recorded in the metrics file
# so the code review can reproduce the exact checkpoints
PKG_VERSIONS = ("tabicl", "tabpfn", "pytabkit", "torch", "numpy", "pandas",
                "scikit-learn")


def package_versions() -> dict:
    import importlib.metadata as md
    out = {}
    for name in PKG_VERSIONS:
        try:
            out[name] = md.version(name)
        except Exception:
            out[name] = "not-installed"
    return out


def checkpoint_versions() -> dict:
    """The exact pretrained checkpoints, when the package is installed."""
    out = {}
    try:
        from tabicl import TabICLClassifier, TabICLRegressor
        import inspect
        for cls in (TabICLClassifier, TabICLRegressor):
            sig = inspect.signature(cls.__init__)
            if "checkpoint_version" in sig.parameters:
                out[cls.__name__] = sig.parameters["checkpoint_version"].default
    except Exception as exc:
        out["tabicl"] = f"unavailable ({exc})"
    try:
        from tabpfn.constants import ModelVersion
        out["tabpfn_versions"] = ",".join(TFM.TABPFN_VERSIONS)
    except Exception as exc:
        out["tabpfn"] = f"unavailable ({exc})"
    return out


def auto_tag(model: str, task: str, top_k: int, seed: int) -> str:
    suffix = "_k" + str(top_k) if top_k else ""
    return f"{model}_{'clf' if task == 'classify' else 'reg'}{suffix}_s{seed}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["tabicl", "tabpfn", "tabm", "realmlp"])
    ap.add_argument("--task", default="classify", choices=["classify", "regress"])
    ap.add_argument("--top-k", type=int, default=100,
                    help="keep the top-K columns by fold-local gain; 0 = all")
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--families", default="interact",
                    help="comma-separated v4 feature families")
    ap.add_argument("--out", default=None,
                    help="extra directory for the artefacts (e.g. the Colab "
                         "Drive folder); outputs/ is always written as well")
    ap.add_argument("--tag", default=None, help="explicit artefact tag")
    ap.add_argument("--rows", type=int, default=0,
                    help="subsample this many rows (smoke test only)")
    ap.add_argument("--device", default=None, help="cuda / cpu / None (auto)")
    ap.add_argument("--max-context", type=int, default=0,
                    help="subsample the in-context rows per fold (0 = all)")
    ap.add_argument("--n-estimators", type=int, default=None,
                    help="ensemble size inside the model")
    ap.add_argument("--params-json", default=None,
                    help="JSON dict of extra constructor kwargs for the model, "
                         "e.g. '{\"n_epochs\": 32}'. Only valid for the "
                         "trained families (tabm / realmlp) - tabicl and "
                         "tabpfn are pretrained and take no such argument. "
                         "Use it to CAP TabM: its default is n_epochs=1e9 "
                         "with patience-16 early stopping, which is unbounded "
                         "in practice and can eat a whole GPU quota on a "
                         "single member.")
    ap.add_argument("--skip-existing", action="store_true",
                    help="do not retrain a member whose artefact already exists")
    args = ap.parse_args()

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tag = args.tag or auto_tag(args.model, args.task, args.top_k, args.seed)
    out_dir = Path(args.out) if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    dest = OUT_REPO / f"cv_{tag}.npz"
    if args.skip_existing and dest.exists():
        print(f"[skip]    {tag:26s} already in {dest}")
        return 0

    t0 = time.time()
    X, Xt, y, train_ids, test_ids, meta = fev4.build_features_v4(families, level=3)
    cat_cols = meta["cat_cols"]
    print(f"[{tag}] features={meta['n_features']} "
          f"(numeric {len(meta['num_cols'])}, categorical {len(cat_cols)})",
          flush=True)

    if args.rows and args.rows < len(y):
        idx = TFM.stratified_subsample(y, args.rows, args.seed)
        X = X.iloc[idx].reset_index(drop=True)
        y = np.asarray(y)[idx]
        print(f"[{tag}] SUBSAMPLE: {len(y)} rows (smoke test, not a real CV)",
              flush=True)

    kwargs = {}
    if args.top_k:
        kwargs["n_features"] = args.top_k
    if args.device:
        kwargs["device"] = args.device
    if args.max_context:
        kwargs["max_context"] = args.max_context
    if args.n_estimators:
        # the ensemble size is a TabICL / TabPFN concept; TabM has its own
        # parameter-efficient ensemble and takes no such argument
        if args.model not in ("tabicl", "tabpfn"):
            print(f"[{tag}] --n-estimators ignored for {args.model}")
        else:
            kwargs["n_estimators"] = args.n_estimators
    if args.model == "tabpfn" and "n_estimators" not in kwargs:
        kwargs["n_estimators"] = 4

    if args.params_json:
        if args.model not in ("tabm", "realmlp"):
            raise SystemExit(
                f"--params-json is for the trained families (tabm / realmlp) "
                f"only: {args.model!r} is pretrained and its constructor "
                f"takes no such argument.")
        try:
            params = json.loads(args.params_json)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--params-json is not valid JSON: {exc}") from None
        if not isinstance(params, dict):
            raise SystemExit("--params-json must be a JSON object, e.g. "
                             f"'{{\"n_epochs\": 32}}' (got {type(params).__name__})")
        kwargs["params"] = params
        print(f"[{tag}] params={params}")

    fp = TFM.make_fp(args.model, task=args.task, seed=args.seed,
                     cat_cols=cat_cols, **kwargs)
    res = P.run_cv(tag, fp, X, y, Xt, n_splits=args.folds, seed=args.seed)

    np.savez_compressed(dest, oof=res["oof"], test=res["test"])
    msrc = OUT_REPO / f"metrics_{tag}.json"
    if msrc.exists():
        payload = json.loads(msrc.read_text())
        payload["member"] = {
            "family": args.model,
            "task": args.task,
            "top_k": args.top_k,
            "folds": args.folds,
            "seed": args.seed,
            "families": families,
            "feature_level": 3,
            "n_features": meta["n_features"],
            "packages": package_versions(),
            "checkpoints": checkpoint_versions(),
        }
        msrc.write_text(json.dumps(payload, indent=2))
        if out_dir:
            shutil.copy(msrc, out_dir / msrc.name)
    if out_dir:
        shutil.copy(dest, out_dir / dest.name)

    print(f"[{tag}] 1-rmse={res['lb']:.5f} auc={res['auc']:.5f} "
          f"logloss={res['logloss']:.5f} ({time.time()-t0:.0f}s) -> {dest}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
