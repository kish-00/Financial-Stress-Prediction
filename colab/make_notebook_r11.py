"""
Generate colab/run_colab_r11.ipynb - the round-11 GPU notebook.

Round 11 reversed the objective to the real board metric (Log Loss 60% +
ROC-AUC 40%) and re-measured everything.  The offline evidence says:

  * every post-hoc lever on the existing members is exhausted (<= +0.00005);
  * the seed-averaged members are better than any single member
    (xgb 0.170575 vs 0.170962, cat 0.170542 vs 0.171037) - but the recorded
    "multi" members are NOT averages, so the averaging has to be done;
  * the feature-level curve is the only thing that still moves: v3+interact
    0.1760 -> v3+interact+interact3 0.1752 on the LightGBM proxy;
  * the board's task is temporal (train on the past, predict the future
    periods) and no member has ever been trained that way.

So this notebook trains, on the GPU:

  cat_v6_s{42,1337,2024}   CatBoost, 10 folds, v3 + interact + interact3
  xgb_v6_s{42,1337,2024}   XGBoost, 10 folds, v3 + interact + interact3
  cat_lopo_v6              CatBoost, leave-one-period-out (temporal probe)
  xgb_lopo_v6              XGBoost, leave-one-period-out (temporal probe)

The first six are seed-averaged offline (`code/seed_avg.py`) - which is where
the measured +0.0004..+0.0005 comes from.  The last two are the temporal
probe: the only structural hypothesis left that has never been tested against
the board.

Nothing else is asked of the user: open the notebook, set the runtime to GPU,
run all, then copy `MyDrive/zindi-financial-stress/out/` back into the repo
as `outputs_gpu/` and run the local gate:

    .venv/bin/python code/select_members.py --extra-dir outputs_gpu \\
        --validate-seeds 13 21 101 202 303 404 505 --out outputs/select_r11_gpu.json
    .venv/bin/python code/blend_rmse.py --runs <selected> --tag r11_gpu --write
    .venv/bin/python code/check_submission.py submission_r11_gpu.csv

    python colab/make_notebook_r11.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_notebook import cell_code, cell_md, verify_cells  # noqa: E402

BUILD = "2026-11-20.1"

MARKDOWN_HEAD = """# Financial Stress Prediction - round 11 GPU runner

Round 11 reversed the optimisation objective: the board is **Log Loss 60% +
ROC-AUC 40%**, not `1 - RMSE` (the round-11 level probes falsified the RMSE
reading three ways - see `docs/METRIC_AND_PANEL.md`).  With the objective
finally correct, the offline measurements say:

| lever | measured effect on the board metric |
|---|---|
| refitting the blend weights | -0.000015 |
| greedy member selection | -0.000020 |
| best calibration variant | -0.000044 |
| log-loss-fitted blend weights | 0.000000 |
| board-objective blend weights | 0.000000 |
| **seed-averaged members** | **+0.00039 (xgb) / +0.00050 (cat)** |
| **v3 + interact + interact3 features** | **+0.00074 (LightGBM proxy)** |

So this notebook trains two things that have never been trained:

1. **Seed-averaged members on the best feature set.**  The recorded
   `*_multi_*` members are single models with a misleading name; a real
   average of three independent seeds is worth +0.0004..+0.0005 on a member.
   Three seeds are trained per model family here so the average can be built
   offline by `code/seed_avg.py`.
2. **Leave-one-period-out members (the temporal probe).**  Train.csv is
   customer-major with four periods and Test.csv is the same customers' three
   *future* periods, so the board's task is "train on the past, predict the
   future".  Every model in this project has been trained with random
   StratifiedKFold, which never holds out a whole period.  `cat_lopo_v6` and
   `xgb_lopo_v6` are the first models trained the way the board asks.

**Nothing else is asked of you.**  Open the notebook, set the runtime to GPU,
run all, then copy `MyDrive/zindi-financial-stress/out/` into the repository
as `outputs_gpu/` and run the local gate (the commands are in the last cell).

Results land in `MyDrive/zindi-financial-stress/out/`.  Every job writes its
own file as it finishes, so if the session dies only the job in flight is
lost and a re-run picks up where it stopped.
"""

SETTINGS = '''# ------------------------------------------------------------------ settings
REPO = "kish-00/Financial-Stress-Prediction"
BRANCH = "v3"
BUILD = "2026-11-20.1"

WORK_DIR = "/content/zindi"
OUT_DIR = "/content/drive/MyDrive/zindi-financial-stress/out"
SCRATCH = "/content"

# feature families: `interact` is what the shipped pipeline already carries;
# `interact3` (interactions of centered log-ratios) adds +0.00074 on the
# LightGBM proxy under the board metric.
FAMILIES = ["interact", "interact3"]

FOLDS = 10
SEEDS = [42, 1337, 2024]

# job order matters: a session has a wall-clock budget, so the members that
# feed the ship candidate come first and the temporal probe last.
JOBS = ["cat_v6", "xgb_v6", "cat_lopo", "xgb_lopo"]

CAT_ITERS = 3000
XGB_ITERS = 6000

print(f"build     : {BUILD}")
print(f"repo      : {REPO}@{BRANCH}")
print(f"work dir  : {WORK_DIR}")
print(f"out dir   : {OUT_DIR}")
print(f"families  : {FAMILIES}")
print(f"jobs      : {JOBS}")
'''

CLONE = '''# ------------------------------------------------------------------ repository
# Private repository, cloned over HTTPS with a read-only, repo-scoped token
# stored as a Colab secret named GH_TOKEN (Contents: read on THIS repo).

import pathlib, sys, subprocess

if pathlib.Path(OUT_DIR).exists() is False and "drive" not in sys.path:
    from google.colab import drive
    drive.mount("/content/drive")

from google.colab import userdata
TOKEN = userdata.get("GH_TOKEN")
assert TOKEN, ("add a Colab secret named GH_TOKEN (fine-grained, "
               "Contents: read on this repo)")

subprocess.run(["rm", "-rf", WORK_DIR], check=False)

# keep the token out of the clone URL where it would show in error messages.
GITHUB_USER = REPO.split("/")[0]
with open("/root/.git-credentials", "w") as fh:
    fh.write(f"https://{GITHUB_USER}:" + TOKEN + "@github.com\\n")
os.chmod("/root/.git-credentials", 0o600)
subprocess.run(["git", "config", "--global", "credential.helper", "store"],
               check=False)

cmd = f"git clone --depth 1 -b {BRANCH} https://github.com/{REPO}.git {WORK_DIR}"
res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(res.stdout[-2000:] or res.stderr[-2000:])
assert pathlib.Path(f"{WORK_DIR}/code").is_dir(), f"clone failed: {res.stderr[-500:]}"

# build-stamp guard: refuses to run with the cell content of an old browser tab
stamped = BUILD
committed = pathlib.Path(f"{WORK_DIR}/colab/notebook_build_r11.txt").read_text().strip()
if stamped != committed:
    raise RuntimeError(
        f"these notebook cells are out of date (build {stamped!r}, "
        f"expected {committed!r}). Open the notebook from GitHub in a new "
        f"browser tab rather than reusing an old one.")
print(f"repository cloned: {WORK_DIR} (build {committed})")
print(f"data     : {'present' if pathlib.Path(f'{WORK_DIR}/Data/Train.csv').exists() else 'MISSING'}")
'''

DEPS = '''# ------------------------------------------------------------------ dependencies
!pip install -q -U lightgbm catboost xgboost optuna scikit-learn 2>&1 | tail -5

import lightgbm, catboost, xgboost, optuna, sklearn
print(f"lightgbm  {lightgbm.__version__}")
print(f"catboost  {catboost.__version__}")
print(f"xgboost   {xgboost.__version__}")
print(f"sklearn   {sklearn.__version__}")
'''

DATA = '''# ------------------------------------------------------------------ data
import numpy as np
import pandas as pd

for f in ("Train.csv", "Test.csv", "SampleSubmission.csv"):
    p = f"{WORK_DIR}/Data/{f}"
    assert pathlib.Path(p).exists(), f"missing {p}"

tr = pd.read_csv(f"{WORK_DIR}/Data/Train.csv")
te = pd.read_csv(f"{WORK_DIR}/Data/Test.csv")
ss = pd.read_csv(f"{WORK_DIR}/Data/SampleSubmission.csv")
print(f"train  : {tr.shape}  stress rate {tr['liquidity_stress_next_30d'].mean():.4f}")
print(f"test   : {te.shape}")
print(f"submit : {ss.shape}")
'''

FEATURES = '''# ------------------------------------------------------------------ features
# v3 (1211 columns) + the two interaction families that are positive under the
# board metric.  The feature cache lands on the platform scratch disk.

sys.path.insert(0, f"{WORK_DIR}/code")

import fev4
import pipeline as P

X, Xt, y, _, _, meta = fev4.build_features_v4(FAMILIES, level=3)
cat_cols = meta["cat_cols"]
print(f"features   : {meta['n_features']} (numeric {len(meta['num_cols'])}, "
      f"categorical {len(cat_cols)})")
print(f"families   : {FAMILIES}")

FEATURE_CACHE = f"{SCRATCH}/features_r11.parquet"
X.assign(TARGET=y).to_parquet(FEATURE_CACHE)
Xt.to_parquet(f"{SCRATCH}/features_r11_test.parquet")
print(f"cached features -> {FEATURE_CACHE}")
'''

RUNNER = '''# ------------------------------------------------------------------ job runner
# Every job writes one file into OUT_DIR as it finishes.  Re-running the cell
# skips jobs whose file already exists, so a session death costs at most the
# job in flight.

import json, shutil, time
from pathlib import Path

import blend_rmse as BR
import models as M
import pipeline as P

OUT = Path(OUT_DIR)
OUT.mkdir(parents=True, exist_ok=True)

# --- GPU preflight: refuse to burn a session on CPU-labelled "GPU" jobs ---
import numpy as np
try:
    from catboost import CatBoostClassifier
    import xgboost as xgb
    _tr = (np.arange(26).reshape(-1, 1) + np.arange(4)).astype(float)
    _y = np.array([0, 1] * 13)
    CatBoostClassifier(iterations=10, task_type="GPU", verbose=False).fit(_tr, _y)
    xgb.XGBClassifier(n_estimators=10, device="cuda", tree_method="hist",
                      verbosity=0).fit(_tr, _y)
    print("GPU preflight passed: CatBoost task_type=GPU, XGBoost device=cuda")
    ON_GPU = True
except Exception as exc:
    raise RuntimeError(
        f"GPU preflight failed ({exc}): no usable GPU - switch the Colab "
        f"runtime to GPU and restart.  A CPU run would silently produce "
        f"different (much weaker) members.")

MANIFEST = OUT / "run_manifest_r11.json"
done = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
done["_runtime"] = {"on_gpu": ON_GPU, "cat_iters": CAT_ITERS,
                    "xgb_iters": XGB_ITERS, "families": FAMILIES}
MANIFEST.write_text(json.dumps(done, indent=2))


def record(tag: str, score: float, seconds: float, extra: dict | None = None):
    """Record a job's score in the manifest.

    `score` is the board metric comp = 0.6*LogLoss + 0.4*(1-ROC-AUC), LOWER
    is better (round 11 reversed the objective; see `P.lb_metric` for the
    legacy diagnostic).
    """
    done[tag] = {"board_comp": round(score, 6), "seconds": round(seconds),
                 **(extra or {})}
    MANIFEST.write_text(json.dumps(done, indent=2))


def _assert_gpu(tag: str, fold_infos: list[dict]) -> None:
    """Fail fast if a GPU-labelled job actually trained on CPU."""
    for info in fold_infos:
        tt = info.get("task_type")
        dev = info.get("device")
        if tt is not None and tt != "GPU":
            raise RuntimeError(f"{tag}: expected GPU training but a fold ran "
                               f"on CPU (task_type={tt}, "
                               f"fallback={info.get('fallback')})")
        if dev is not None and dev != "cuda":
            raise RuntimeError(f"{tag}: expected GPU training but device={dev}")


def train_cv(tag: str, make_fp, folds: int, seed: int, prepare=None):
    """Train one member with random stratified CV, save OOF+test."""
    dest = OUT / f"cv_{tag}.npz"
    if dest.exists():
        print(f"[skip]    {tag:24s} already on Drive")
        return
    Xf, Xtf = prepare(X, Xt) if prepare else (X, Xt)
    t0 = time.time()
    fp = make_fp(seed)
    res = P.run_cv(tag, fp, Xf, y, Xtf, n_splits=folds, seed=seed)
    _assert_gpu(tag, res["folds"])
    np.savez_compressed(dest, oof=res["oof"], test=res["test"])
    msrc = Path(f"{WORK_DIR}/outputs/metrics_{tag}.json")
    if msrc.exists():
        shutil.copy(msrc, OUT / f"metrics_{tag}.json")
    record(tag, res["score"], time.time() - t0,
           {"folds": folds, "seed": seed, "cv": "random",
            "legacy_1rmse": round(res["lb"], 6),
            "logloss": round(res["logloss"], 6), "auc": round(res["auc"], 6)})
    print(f"[saved]   {tag:24s} comp={res['score']:.5f} "
          f"logloss={res['logloss']:.5f} auc={res['auc']:.5f} "
          f"({time.time() - t0:.0f}s) -> {dest.name}")


def train_lopo(tag: str, make_fp, seed: int, prepare=None):
    """Train one member with leave-one-period-out CV (the temporal probe).

    The test prediction is the average of the four fold models, each trained
    on three of the four periods - i.e. "train on the past, predict the
    future", which is the board's task.  This is a *different estimator* from
    the random-CV members, so it is a candidate, not a free upgrade.
    """
    dest = OUT / f"cv_{tag}.npz"
    if dest.exists():
        print(f"[skip]    {tag:24s} already on Drive")
        return
    Xf, Xtf = prepare(X, Xt) if prepare else (X, Xt)
    t0 = time.time()
    fp = make_fp(seed)
    res = P.run_lopo_cv(tag, fp, Xf, y, Xtf, seed=seed)
    _assert_gpu(tag, res["folds"])
    np.savez_compressed(dest, oof=res["oof"], test=res["test"])
    msrc = Path(f"{WORK_DIR}/outputs/metrics_{tag}.json")
    if msrc.exists():
        shutil.copy(msrc, OUT / f"metrics_{tag}.json")
    record(tag, res["score"], time.time() - t0,
           {"folds": 4, "seed": seed, "cv": "lopo",
            "period_spread": round(res["period_spread"], 6),
            "legacy_1rmse": round(res["lb"], 6),
            "logloss": round(res["logloss"], 6), "auc": round(res["auc"], 6)})
    print(f"[saved]   {tag:24s} comp={res['score']:.5f} "
          f"logloss={res['logloss']:.5f} auc={res['auc']:.5f} "
          f"per-period spread={res['period_spread']:.5f} "
          f"({time.time() - t0:.0f}s) -> {dest.name}")


def as_cat(Xf, Xtf):
    return P.as_strings(Xf, cat_cols), P.as_strings(Xtf, cat_cols)


def as_num(Xf, Xtf):
    return P.as_numeric(Xf, cat_cols), P.as_numeric(Xtf, cat_cols)


cat_params = json.loads(
    pathlib.Path(f"{WORK_DIR}/outputs/best_params_cat_v3_interact_gpu.json").read_text())
cat_params = dict(cat_params, iterations=CAT_ITERS)

xgb_params = json.loads(
    pathlib.Path(f"{WORK_DIR}/outputs/best_params_xgb_v3_interact_gpu.json").read_text())
xgb_params = dict(n_estimators=XGB_ITERS, early_stopping_rounds=100, **xgb_params)

# ---- members on the best feature set, three seeds each ------------------- #
if "cat_v6" in JOBS:
    for seed in SEEDS:
        train_cv(f"cat_v6_s{seed}",
                 lambda s, pp=dict(cat_params): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
                 FOLDS, seed, prepare=as_cat)
if "xgb_v6" in JOBS:
    for seed in SEEDS:
        train_cv(f"xgb_v6_s{seed}",
                 lambda s, pp=dict(xgb_params): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
                 FOLDS, seed, prepare=as_num)

# ---- the temporal probe: leave-one-period-out --------------------------- #
if "cat_lopo" in JOBS:
    train_lopo("cat_lopo_v6",
               lambda s, pp=dict(cat_params): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
               42, prepare=as_cat)
if "xgb_lopo" in JOBS:
    train_lopo("xgb_lopo_v6",
               lambda s, pp=dict(xgb_params): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
               42, prepare=as_num)

print()
print(f"jobs done: {JOBS}")
'''

COLLECT = """## Collecting the results

Copy `MyDrive/zindi-financial-stress/out/` into the repository as
`outputs_gpu/` (the `cv_*.npz` files and `run_manifest_r11.json`), then run
the local gate:

```
.venv/bin/python code/seed_avg.py --write          # build the seed-averaged members
.venv/bin/python code/rescore_members.py            # re-score every member on the board metric
.venv/bin/python code/select_members.py --extra-dir outputs_gpu \\
    --validate-seeds 13 21 101 202 303 404 505 --out outputs/select_r11_gpu.json
.venv/bin/python code/blend_rmse.py --runs <selected> --tag r11_gpu --write
.venv/bin/python code/check_submission.py submission_r11_gpu.csv
```

The ship gate is unchanged: positive blend weight, **>= +0.001** on all seven
gate seeds (13/21/101/202/303/404/505) plus >= 20 fresh seeds, and no
regression on the written metric (LogLoss / ROC-AUC).  The thresholds are in
board-score units, not `1 - RMSE` units - round 11 rescaled them.

The temporal probe (`cat_lopo_v6`, `xgb_lopo_v6`) is *not* a ship candidate
unless the gate passes it: it is a hypothesis test.  Its board score answers
whether the board's test really behaves like a future period.
"""


def build_cells() -> list[dict]:
    return [
        cell_md(MARKDOWN_HEAD),
        cell_code(SETTINGS),
        cell_code(CLONE),
        cell_code(DEPS),
        cell_code(DATA),
        cell_code(FEATURES),
        cell_code(RUNNER),
        cell_md(COLLECT),
    ]


def main() -> None:
    cells = build_cells()
    verify_cells(cells)
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "colab": {"provenance": []},
        },
        "cells": cells,
    }
    out = (HERE / "run_colab_r11.ipynb").resolve()
    out.write_text(json.dumps(nb, indent=1))
    (HERE / "notebook_build_r11.txt").write_text(BUILD + "\n")
    print(f"-> {out} ({len(cells)} cells)")
    print(f"-> {HERE / 'notebook_build_r11.txt'} (BUILD={BUILD})")


if __name__ == "__main__":
    main()
