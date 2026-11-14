"""
Generate colab/run_colab.ipynb for the Financial Stress Prediction challenge.

The notebook is the interface: it clones this repository (private, read-only
token via a Colab secret), builds the feature set, trains the GPU models that
the 4-core development box cannot, and writes the results to Google Drive.

    python colab/make_notebook.py

Writes `run_colab.ipynb` and `notebook_build.txt`.  Bump BUILD whenever the
cells change; the notebook refuses to run if the browser tab holds a stale
build.
"""
from __future__ import annotations

import json
from pathlib import Path

BUILD = "2026-11-14.2"
HERE = Path(__file__).resolve().parent

MARKDOWN_HEAD = """# Financial Stress Prediction — Colab runner (GPU)

This notebook does the work that the development machine cannot: **CatBoost and
XGBoost are too slow on 4 cores** (a tuned CatBoost 10-fold run takes 3 hours
locally), and a GPU also makes real hyper-parameter search affordable for the
first time.

It trains five things and writes them to Google Drive:

| job | what | why |
|---|---|---|
| `xgb_gpu` | XGBoost, GPU, 10-fold | the first genuinely decorrelated stack member |
| `cat_gpu` | CatBoost GPU, 3 seeds x 10-fold | properly seed-averaged CatBoost |
| `mlp_gpu` | PyTorch MLP with embeddings, 3 seeds x 5-fold | the one model class never properly trained |
| `tune_xgb` | Optuna on XGBoost, GPU | XGBoost has never been tuned here |
| `tune_cat` | Optuna on CatBoost, GPU | re-tune on **full data** — the local tuning used a 60% subsample and over-regularised both HGB and CatBoost |

**Nothing else is asked of you.** Open the notebook, set the runtime to GPU,
run all, then download the output folder from Drive.

Results land in `MyDrive/zindi-financial-stress/out/`. Every job writes its own
file as it finishes, so if the session dies only the job in flight is lost and
a re-run picks up where it stopped.
"""

SETTINGS = '''# ------------------------------------------------------------------ settings
# Everything you might want to change is in this cell.

BUILD = "''' + BUILD + '''"          # stamped into the cells; a stale tab is refused

REPO     = "kish-00/Financial-Stress-Prediction"
BRANCH   = "v3"                       # branch carrying code/, Data/ and the ablation results
WORK_DIR = "/content/zindi"           # local disk (ephemeral)

DRIVE_DIR = "/content/drive/MyDrive/zindi-financial-stress"   # persistent
OUT_DIR   = f"{DRIVE_DIR}/out"        # results land here

FAMILIES = ["interact"]   # v4 feature families that survived the paired ablation
FOLDS    = 10            # 10-fold keeps 90% of the data per model
SEEDS    = [42, 1337, 2024]

JOBS = ["tune2_cat", "tune2_xgb", "best_ref", "best_gpu_multi", "budget_probe", "fam_sweep"]

print(f"notebook build: {BUILD}")
print(f"repository     : {REPO}@{BRANCH}")
print(f"features       : v3 + {FAMILIES}")
print(f"folds/seeds    : {FOLDS} / {SEEDS}")
print(f"results        : {OUT_DIR}")
'''

PROBE = '''# ------------------------------------------------------------------ runtime probe
import os, shutil, subprocess

def run(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception:
        return ""

print(f"python   : {run('python -V')}")

def ram_gb() -> str:
    """Total RAM in GB, read line by line.

    /proc/meminfo lines look like 'MemTotal:       7479332 kB', so splitting
    the whole file on 'MemTotal' and taking the next token yields ':' - parse
    the line instead.
    """
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return f"{int(line.split()[1]) / 1e6:.1f}"
    except Exception:
        pass
    return "?"

print(f"RAM      : {os.cpu_count()} cores, {ram_gb()} GB")
print(f"disk     : {shutil.disk_usage('/content').free/1e9:.0f} GB free")

# Detect GPU robustly: torch reports CUDA availability, and nvidia-smi
# confirms a physical device is actually granted to the session.  On a
# CPU-only runtime both are false; record the decision so the manifest can
# reveal if a run trained at reduced budgets.
ON_GPU = False
try:
    import torch
    ON_GPU = torch.cuda.is_available()
    print(f"torch    : {torch.__version__}  cuda available={ON_GPU}")
    if ON_GPU:
        print(f"gpu      : {torch.cuda.get_device_name(0)}")
        print(f"vram     : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
except Exception as exc:
    print(f"torch    : unavailable ({exc})")

smi = run("nvidia-smi --query-gpu=name --format=csv,noheader")
print(f"nvidia-smi: {smi or 'none'}")
if smi:
    ON_GPU = True

if ON_GPU:
    print()
    print("RUNNING ON GPU")
else:
    print()
    print("RUNNING ON CPU  (no GPU was granted)  <-- CPU FALLBACK")
    print("  Jobs still complete, but at reduced iteration budgets and these are NOT")
    print("  GPU-trained models: do not treat their outputs as GPU submissions.")
    print("  To get real GPU models, restart the session with a GPU runtime granted.")
'''

CLONE = '''# ------------------------------------------------------------------ repository
# Private repository: cloned over HTTPS with a read-only, repo-scoped token
# stored as a Colab secret named GH_TOKEN.  The token must be scoped to THIS
# repository (Contents: read) - a token minted for another project will not
# clone it.

import pathlib, sys, re

if pathlib.Path(DRIVE_DIR).exists() is False and "drive" not in sys.path:
    from google.colab import drive
    drive.mount("/content/drive")

from google.colab import userdata
TOKEN = userdata.get("GH_TOKEN")
assert TOKEN, "add a Colab secret named GH_TOKEN (fine-grained, Contents: read on this repo)"

import subprocess
subprocess.run(["rm", "-rf", WORK_DIR], check=False)

# keep the token out of the clone URL where it would show in error messages.
# The username must be the account that owns the repository: GitHub only
# accepts "oauth2" as the username for classic/OAuth tokens, and a
# fine-grained PAT presented that way is rejected with "Write access to
# repository not granted".
GITHUB_USER = REPO.split("/")[0]
with open("/root/.git-credentials", "w") as fh:
    fh.write(f"https://{GITHUB_USER}:" + TOKEN + "@github.com\\n")
os.chmod("/root/.git-credentials", 0o600)
run("git config --global credential.helper store")

cmd = f"git clone --depth 1 -b {BRANCH} https://github.com/{REPO}.git {WORK_DIR}"
res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(res.stdout[-2000:] or res.stderr[-2000:])
assert pathlib.Path(f"{WORK_DIR}/code").is_dir(), f"clone failed: {res.stderr[-500:]}"

# build-stamp guard: refuses to run with the cell content of an old browser tab
stamped = BUILD
committed = pathlib.Path(f"{WORK_DIR}/colab/notebook_build.txt").read_text().strip()
if stamped != committed:
    raise RuntimeError(
        f"these notebook cells are out of date (build {stamped!r}, "
        f"expected {committed!r}). Open the GitHub link in a new browser tab "
        f"rather than reusing an old one."
    )
print(f"repository cloned: {WORK_DIR} (build {committed})")
print(f"data     : {'present' if pathlib.Path(f'{WORK_DIR}/Data/Train.csv').exists() else 'MISSING'}")
'''

DEPS = '''# ------------------------------------------------------------------ dependencies
# torch ships with the Colab image; the tree libraries do not.

!pip install -q -U lightgbm catboost xgboost optuna scikit-learn 2>&1 | tail -5

import lightgbm, catboost, xgboost, optuna, sklearn
print(f"lightgbm  {lightgbm.__version__}")
print(f"catboost  {catboost.__version__}")
print(f"xgboost   {xgboost.__version__}")
print(f"optuna    {optuna.__version__}")
print(f"sklearn   {sklearn.__version__}")
import torch
print(f"torch     {torch.__version__}")
assert torch.cuda.is_available() or True  # CPU fallback is supported, see the probe cell
'''

DATA = '''# ------------------------------------------------------------------ data
# The CSVs are tracked in the repository, so no Drive copy step is needed.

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
print(f"features per row: {tr.shape[1] - 2}")
'''

FEATURES = '''# ------------------------------------------------------------------ features
# v3 (1211 features) + the family that survived the paired ablation
# (interactions of the top-20 features by gain importance: +0.00088 on 1-RMSE,
# positive on both seeds).  Every other family was flat to 1e-4 and dropped.

sys.path.insert(0, f"{WORK_DIR}/code")

import fev4
import pipeline as P
import models as M

X, Xt, y, _, _, meta = fev4.build_features_v4(FAMILIES, level=3)
cat_cols = meta["cat_cols"]
print(f"features   : {meta['n_features']} (numeric {len(meta['num_cols'])}, categorical {len(cat_cols)})")
print(f"categorical: {cat_cols}")

FEATURE_CACHE = "/content/features_v4.parquet"
X.assign(TARGET=y).to_parquet(FEATURE_CACHE)
Xt.to_parquet("/content/features_v4_test.parquet")
print(f"cached features -> {FEATURE_CACHE}")
'''

RUNNER = '''# ------------------------------------------------------------------ job runner
# Each job writes one file into OUT_DIR as it finishes.  Re-running the cell
# skips jobs whose file already exists, so a session death costs at most the
# job in flight.

import json, shutil, time
from pathlib import Path
from scipy.special import expit

import blend_rmse as BR

OUT = Path(OUT_DIR)
OUT.mkdir(parents=True, exist_ok=True)

# CatBoost / XGBoost budgets: smaller when no GPU was granted, so the CPU
# fallback still finishes inside a session.
CAT_ITERS = 3000 if ON_GPU else 800
XGB_ITERS = 6000 if ON_GPU else 1500

# --- GPU preflight: refuse to burn a session on CPU-labelled "GPU" jobs ---
# Rounds 3-4 silently trained on CPU (172-322 s/fold vs 13-32 s/fold on GPU)
# because no GPU was granted; round 5 must fail fast instead.
import numpy as np
if ON_GPU:
    from catboost import CatBoostClassifier
    import xgboost as xgb
    _tr = np.tile([0.0, 0.0, 0.0, 1.0], (25, 1))   # 25 rows
    _y  = np.array([0, 1] * 12 + [0, 1])            # 25 labels, balanced
    try:
        CatBoostClassifier(iterations=10, task_type="GPU", verbose=False).fit(_tr, _y)
    except Exception as exc:
        raise RuntimeError(f"GPU preflight failed for CatBoost ({exc}): no usable GPU - "
                           f"switch the runtime to GPU and restart.")
    try:
        xgb.XGBClassifier(n_estimators=10, device="cuda", tree_method="hist", verbosity=0).fit(_tr, _y)
    except Exception as exc:
        raise RuntimeError(f"GPU preflight failed for XGBoost ({exc}): no usable GPU - "
                           f"switch the runtime to GPU and restart.")
    print("GPU preflight passed: CatBoost task_type=GPU, XGBoost device=cuda")
else:
    raise RuntimeError(
        "no GPU detected (torch CUDA unavailable and nvidia-smi silent). "
        "Switch the Colab runtime to GPU and restart; tuned jobs must not run on CPU."
    )

# The manifest lives on Drive; it survives a session death.  Load it here
# (before anything writes to it) so the _runtime record always stays current.
MANIFEST = OUT / "run_manifest.json"
done = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
done["_runtime"] = {"on_gpu": bool(ON_GPU), "cat_iters": CAT_ITERS,
                    "xgb_iters": XGB_ITERS}
MANIFEST.write_text(json.dumps(done, indent=2))

cat_params = dict(json.loads(pathlib.Path(f"{WORK_DIR}/outputs/best_params_cat_v3.json").read_text()))
if pathlib.Path(f"{WORK_DIR}/outputs/best_params_cat_v3_interact_gpu.json").exists():
    cat_params = dict(json.loads(
        pathlib.Path(f"{WORK_DIR}/outputs/best_params_cat_v3_interact_gpu.json").read_text()))
cat_params["iterations"] = CAT_ITERS

xgb_params = {}
for cand in (f"{WORK_DIR}/outputs/best_params_xgb_v3_interact_gpu.json",
             f"{WORK_DIR}/outputs/best_params_xgb_v3_interact.json"):
    if pathlib.Path(cand).exists():
        xgb_params = json.loads(pathlib.Path(cand).read_text())
        break
xgb_params = dict(n_estimators=XGB_ITERS, early_stopping_rounds=100, **xgb_params)


def record(tag: str, score: float, seconds: float, extra: dict | None = None):
    done[tag] = {"one_minus_rmse": round(score, 5), "seconds": round(seconds),
                 **(extra or {})}
    MANIFEST.write_text(json.dumps(done, indent=2))


def _assert_gpu(tag: str, fold_infos: list[dict], on_gpu: bool) -> None:
    """Fail fast if a GPU-labelled job actually trained on CPU.

    Round 3 landed CPU-trained models under "GPU" tags because no GPU was
    granted.  Refuse to save a mislabelled artefact so a later blend never
    accidentally mixes CPU fallbacks with real GPU models.
    """
    if not on_gpu:
        return
    for info in fold_infos:
        tt = info.get("task_type")
        dev = info.get("device")
        if tt is not None and tt != "GPU":
            raise RuntimeError(
                f"{tag}: expected GPU training but a fold ran on CPU "
                f"(task_type={tt}, fallback={info.get('fallback')})")
        if dev is not None and dev != "cuda":
            raise RuntimeError(
                f"{tag}: expected GPU training but device={dev}")


def train(tag: str, make_fp, folds: int, seed: int, prepare=None):
    """Train one model, save OOF+test, skip if already on Drive."""
    dest = OUT / f"cv_{tag}.npz"
    if dest.exists():
        print(f"[skip]    {tag:22s} already on Drive")
        return
    Xf, Xtf = prepare(X, Xt) if prepare else (X, Xt)
    t0 = time.time()
    fp = make_fp(seed)
    res = P.run_cv(tag, fp, Xf, y, Xtf, n_splits=folds, seed=seed)
    _assert_gpu(tag, res["folds"], bool(ON_GPU))
    np.savez_compressed(dest, oof=res["oof"], test=res["test"])
    np.savez_compressed(f"{WORK_DIR}/outputs/cv_{tag}.npz",
                        oof=res["oof"], test=res["test"])
    # carry the fold-level metrics (best_iter / best_ntree reveal whether a
    # tree budget was binding) onto Drive before the clone is wiped
    msrc = Path(f"{WORK_DIR}/outputs/metrics_{tag}.json")
    if msrc.exists():
        shutil.copy(msrc, OUT / f"metrics_{tag}.json")
    record(tag, res["lb"], time.time() - t0, {"folds": folds, "seed": seed})
    print(f"[saved]   {tag:22s} 1-rmse={res['lb']:.5f} "
          f"auc={res['auc']:.5f} ({time.time() - t0:.0f}s) -> {dest.name}")


def as_cat(Xf, Xtf):
    return P.as_strings(Xf, cat_cols), P.as_strings(Xtf, cat_cols)


def as_num(Xf, Xtf):
    return P.as_numeric(Xf, cat_cols), P.as_numeric(Xtf, cat_cols)


print(f"jobs: {JOBS}")
print(f"catboost: {len(cat_params)-2} tuned params, iterations={CAT_ITERS}")
print(f"xgboost : {'tuned' if len(xgb_params) > 3 else 'defaults'}, n_estimators={XGB_ITERS}")

print()
print("training done." if JOBS else "nothing to do.")
'''

TUNING = '''# ------------------------------------------------------------------ tuning
# Optuna on GPU.  Both local searches ran on a 60% subsample with 3 folds and
# early stopping on the scored fold, and both over-regularised: the "tuned"
# HistGB params are worse than the defaults on the full 10-fold (0.73446 vs
# 0.73361).  These searches use full data and the RMSE objective.

import subprocess, shutil

def _params_name(model: str, refine: bool = False) -> str:
    """Canonical params filename, kept in sync between tune() and tuned_params().

    Round-5 defect found in audit: tune.py writes
    `best_params_<model>_v3_interact_gpu_refine.json` but the notebook was
    looking for `_interact_gpu_refine`... actually `_interact_refine_gpu`.
    One canonical name prevents refined params from being stranded off-Drive.
    """
    name = f"best_params_{model}_v3_interact_gpu.json"
    if refine:
        name = name.replace(".json", "_refine.json")
    return name


def tune(model: str, trials: int, budget: int, subsample: float = 1.0,
         space: str = "baseline"):
    """Optuna search on GPU.

    The result is copied to Drive as well as to the clone, because the clone
    is wiped on every session start: without the Drive copy, a session that
    dies after the search would throw away up to 45 minutes of tuning.
    """
    name = _params_name(model, refine=(space == "refine"))
    dest = pathlib.Path(f"{WORK_DIR}/outputs/{name}")
    drive_copy = OUT / name
    if drive_copy.exists():
        print(f"[skip] {name} (already on Drive)")
        return
    if dest.exists():
        shutil.copy(dest, drive_copy)
        print(f"[skip] {name} (recovered from the clone)")
        return
    cmd = (f"cd {WORK_DIR} && .venv/bin/python -W ignore code/tune.py --model {model} "
           f"--trials {trials} --budget {budget} --subsample {subsample} "
           f"--folds 3 --metric rmse --gpu --families interact --space {space}") \\
        if pathlib.Path(f"{WORK_DIR}/.venv").exists() else \\
           (f"cd {WORK_DIR} && python -W ignore code/tune.py --model {model} "
            f"--trials {trials} --budget {budget} --subsample {subsample} "
            f"--folds 3 --metric rmse --gpu --families interact --space {space}")
    print(f"[tuning] {model}: {trials} trials, budget {budget}s")
    t0 = time.time()
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print((out.stdout or "")[-2500:])
    if out.returncode != 0:
        done[f"tune_{model}"] = {
            "status": "FAILED",
            "returncode": out.returncode,
            "stderr_tail": out.stderr[-1000:],
        }
        MANIFEST.write_text(json.dumps(done, indent=2))
        print(out.stderr[-2500:])
        raise SystemExit(
            f"tune {model} failed (returncode {out.returncode}); recorded in manifest "
            f"as tune_{model}=FAILED - aborting so downstream jobs never train with "
            f"stale/missing params"
        )
    if not dest.exists():
        done[f"tune_{model}"] = {
            "status": "FAILED",
            "reason": "tune exited 0 but no params file written",
            "expected": str(dest),
        }
        MANIFEST.write_text(json.dumps(done, indent=2))
        raise SystemExit(
            f"tune {model} exited 0 but {dest} was not written - params never reach "
            f"Drive; aborting so downstream jobs never train with stale/missing params"
        )
    shutil.copy(dest, drive_copy)
    print(f"[saved]  {name} -> {drive_copy}")
    done[f"tune_{model}"] = {"status": "OK", "params_file": name,
                             "seconds": round(time.time() - t0)}
    MANIFEST.write_text(json.dumps(done, indent=2))
    print(f"[tuning] {model} finished in {time.time()-t0:.0f}s")


if "tune2_cat" in JOBS:
    tune("cat", trials=60, budget=3600, subsample=1.0, space="refine")

if "tune2_xgb" in JOBS:
    tune("xgb", trials=80, budget=3600, subsample=1.0, space="refine")

# ---- best_gpu: run whatever was just tuned at the full fold count -------- #
def tuned_params(model: str, refine: bool = False) -> dict | None:
    """The tuned params, from Drive first (a session restart wipes the clone)."""
    name = _params_name(model, refine=refine)
    for p in (OUT / name, pathlib.Path(f"{WORK_DIR}/outputs/{name}")):
        if p.exists():
            return json.loads(p.read_text())
    return None

if "best_ref" in JOBS:
    for seed in SEEDS:
        p = tuned_params("cat", refine=True)
        if p:
            p = dict(p, iterations=CAT_ITERS)
            train(f"cat_r5_ref_s{seed}",
                  lambda s, pp=dict(p): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
                  FOLDS, seed, prepare=as_cat)
        else:
            print(f"[skip] cat_ref_s{seed}: no refined cat params yet")
    for seed in SEEDS:
        p = tuned_params("xgb", refine=True)
        if p:
            p = dict(n_estimators=XGB_ITERS, early_stopping_rounds=100, **p)
            train(f"xgb_r5_ref_s{seed}",
                  lambda s, pp=dict(p): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
                  FOLDS, seed, prepare=as_num)
        else:
            print(f"[skip] xgb_ref_s{seed}: no refined xgb params yet")

if "best_gpu_multi" in JOBS:
    # fresh tags so the run is not silently skipped because round-2 wrote the
    # same tags onto Drive earlier
    for seed in SEEDS:
        p = tuned_params("cat")
        if p:
            p = dict(p, iterations=CAT_ITERS)
            train(f"cat_tuned_gpu_r5_s{seed}",
                  lambda s, pp=dict(p): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
                  FOLDS, seed, prepare=as_cat)
        else:
            print(f"[skip] cat_tuned_gpu_r5_s{seed}: no round-1 cat params yet")
    for seed in SEEDS:
        p = tuned_params("xgb")
        if p:
            p = dict(n_estimators=XGB_ITERS, early_stopping_rounds=100, **p)
            train(f"xgb_tuned_gpu_r5_s{seed}",
                  lambda s, pp=dict(p): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
                  FOLDS, seed, prepare=as_num)
        else:
            print(f"[skip] xgb_tuned_gpu_r5_s{seed}: no round-1 xgb params yet")

if "budget_probe" in JOBS:
    # cat and xgb want opposite budgets (round-2: cat 0.73590@800 vs 0.73631@3000,
    # xgb 0.73650@1500 vs 0.73639@6000).  Probe both extremes once on GPU so the
    # final trains use the right count for each model.
    p_cat = tuned_params("cat")
    p_xgb = tuned_params("xgb")
    if p_cat:
        p = dict(p_cat, iterations=6000)
        train("cat_tuned_gpu_r5_c6000_s42",
              lambda s, pp=dict(p): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
              FOLDS, 42, prepare=as_cat)
    if p_xgb:
        p = dict(n_estimators=1500, early_stopping_rounds=100, **p_xgb)
        train("xgb_tuned_gpu_r5_x1500_s42",
              lambda s, pp=dict(p): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
              FOLDS, 42, prepare=as_num)

if "fam_sweep" in JOBS:
    # Stacking test: do interact2 / interact3 add to interact? Measured
    # independently they were flat-to-negative; combined they are untested.
    # Runs CatBoost-GPU paired CV at seed 42, one config at a time with
    # incremental writes so a session death keeps completed configs.
    for cfg in (["interact"], ["interact", "interact2"],
                ["interact", "interact2", "interact3"]):
        tag = "fam_" + "+".join(cfg)
        dest = OUT / f"cv_{tag}.npz"
        if dest.exists():
            print(f"[skip]    {tag:22s} already on Drive")
            continue
        cmd = (f"cd {WORK_DIR} && .venv/bin/python -W ignore code/fam_sweep.py "
               f"--families {','.join(cfg)} --model cat --seed 42 --folds {FOLDS} "
               f"--out {OUT}") \\
            if pathlib.Path(f"{WORK_DIR}/.venv").exists() else \\
           (f"cd {WORK_DIR} && python -W ignore code/fam_sweep.py "
            f"--families {','.join(cfg)} --model cat --seed 42 --folds {FOLDS} "
            f"--out {OUT}")
        print(f"[famsweep] {tag}")
        t0 = time.time()
        outp = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        print((outp.stdout or "")[-2500:])
        if outp.returncode != 0:
            done[f"fam_{'+'.join(cfg)}"] = {
                "status": "FAILED",
                "returncode": outp.returncode,
                "stderr_tail": outp.stderr[-1000:],
            }
            MANIFEST.write_text(json.dumps(done, indent=2))
            print(outp.stderr[-2500:])
            print(f"[famsweep] {tag} FAILED - continuing with remaining configs")
            continue
        done[f"fam_{'+'.join(cfg)}"] = {
            "status": "OK",
            "seconds": round(time.time() - t0),
        }
        MANIFEST.write_text(json.dumps(done, indent=2))
        print(f"[famsweep] {tag} finished in {time.time()-t0:.0f}s")

print()
print("tuning done." if JOBS else "nothing to do.")
'''

BLEND = '''# ------------------------------------------------------------------ blend
# Combine everything trained here (local runs live on the dev box and are
# blended with these files afterwards).  Weights are fitted on out-of-fold
# predictions under an outer CV so the reported score is honest.

import numpy as np
from sklearn.model_selection import StratifiedKFold

_, _, y_full, _, _, _ = P.build_features(level=1)

# cv_gpu_blend.npz is this cell's own output from a previous run - it is a
# blend, not a member, and blending it into itself would corrupt the result.
runs = [f for f in sorted(OUT.glob("cv_*.npz")) if f.stem != "cv_gpu_blend"]
names, oofs, tests = [], [], []
for f in runs:
    z = np.load(f)
    oofs.append(z["oof"])
    tests.append(z["test"])
    names.append(f.stem[3:])
    print(f"  {f.stem[3:]:22s} 1-rmse={P.lb_metric(y_full, z['oof']):.5f}")

# seed-averaged members: strictly stronger solos at zero training cost
import re
_seed_re = re.compile(r"^(.+)_s\d+$")
seed_groups = {}
for n in names:
    m = _seed_re.match(n)
    if m:
        seed_groups.setdefault(m.group(1), []).append(n)
for prefix in sorted(seed_groups):
    members = seed_groups[prefix]
    if len(members) < 2:
        continue
    idx = [names.index(m) for m in members]
    avg_oof = np.mean([oofs[i] for i in idx], axis=0)
    avg_test = np.mean([tests[i] for i in idx], axis=0)
    avg_name = prefix + "_seedavg"
    names.append(avg_name)
    oofs.append(avg_oof)
    tests.append(avg_test)
    print(f"  {avg_name:22s} (seed avg of {', '.join(members)}) "
          f"1-rmse={P.lb_metric(y_full, avg_oof):.5f}")

blend_score, best_name, test_pred = None, None, None
if oofs:
    Pm, Pt = np.array(oofs).T, np.array(tests).T
    Zm, Zt = BR.to_logit(Pm), BR.to_logit(Pt)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)

    scores, blended = {}, {}
    for name in ("prob", "logit", "lin", "gbm"):
        oof = np.zeros(len(y_full))
        for tr, va in skf.split(Pm, y_full):
            if name == "prob":
                w = BR.fit_prob(Pm[tr], y_full[tr]); oof[va] = BR.safe_clip(Pm[va] @ w)
            elif name == "logit":
                w, b = BR.fit_logit(Zm[tr], y_full[tr]); oof[va] = expit(Zm[va] @ w + b)
            elif name == "lin":
                w, b = BR.fit_lin(Pm[tr], y_full[tr]); oof[va] = BR.safe_clip(Pm[va] @ w + b)
            else:
                m = BR.fit_gbm(Zm[tr], y_full[tr]); oof[va] = BR.safe_clip(m.predict(Zm[va]))
        scores[name] = P.lb_metric(y_full, oof)
        blended[name] = oof
    # the same rule the local pipeline uses: prefer the robust combiner
    # (simplex weights) unless a more flexible one wins by more than the
    # margin.  Picking the raw maximum would ship a combiner that only edged
    # ahead by noise.
    best_name = BR.choose_combiner(scores)
    blend_score = scores[best_name]
    print()
    print("  combiner scores: " + "  ".join(f"{k}={v:.5f}" for k, v in scores.items()))
    print(f"  -> best={best_name}  1-rmse={blend_score:.5f}")

    if best_name == "prob":
        w = BR.fit_prob(Pm, y_full); test_pred = BR.safe_clip(Pt @ w)
    elif best_name == "logit":
        w, b = BR.fit_logit(Zm, y_full); test_pred = expit(Zt @ w + b)
    elif best_name == "lin":
        w, b = BR.fit_lin(Pm, y_full); test_pred = BR.safe_clip(Pt @ w + b)
    else:
        m = BR.fit_gbm(Zm, y_full); test_pred = BR.safe_clip(m.predict(Zt))

    np.savez_compressed(OUT / "cv_gpu_blend.npz", oof=blended[best_name], test=test_pred)

    _, _, sample = P.load_raw(f"{WORK_DIR}/Data")
    sub = pd.DataFrame({"ID": sample["ID"].to_numpy(), "Target": test_pred})
    sub.to_csv(OUT / "submission_gpu_blend.csv", index=False)
    print(f"  -> submission_gpu_blend.csv  (mean={test_pred.mean():.4f})")

    # the strongest single model is a useful candidate too (deck of submissions)
    singles = sorted(zip(names, [P.lb_metric(y_full, o) for o in oofs]),
                     key=lambda t: -t[1])
    best_single = singles[0][0]
    i = names.index(best_single)
    best_test = BR.safe_clip(tests[i])
    pd.DataFrame({"ID": sample["ID"].to_numpy(), "Target": best_test}).to_csv(
        OUT / "submission_gpu_single.csv", index=False)
    print(f"  -> submission_gpu_single.csv ({best_single}, 1-rmse={singles[0][1]:.5f})")

summary = {"manifest": done, "blend": {"combiner": best_name,
          "one_minus_rmse": blend_score, "runs": names}}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print()
print(f"results written to {OUT}")
'''

COLLECT = """## Collecting the results

The folder `MyDrive/zindi-financial-stress/out/` now holds:

| file | what it is |
|---|---|
| `cv_<tag>.npz` | OOF + test predictions for each trained model |
| `submission_gpu_blend.csv` | the blend, ready to upload to Zindi |
| `submission_gpu_single.csv` | the strongest single model, a useful second candidate |
| `run_manifest.json` / `summary.json` | 1-RMSE and runtime per job |

Download that folder into the repository as `outputs_gpu/`.  The final blend
then combines it with the 10-fold models already trained locally
(`hgb_v3_f10`, `hgb_inter_f10`, `cat_tuned_f10`, `lgb_seedavg`) and the
candidate submissions are written from there.

If the session stopped early, re-run the notebook: jobs whose `.npz` is already
on Drive are skipped and only the unfinished ones are re-trained.
"""


def cell_code(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {},
            "outputs": [], "source": [line for line in src.splitlines(keepends=True)]}


def cell_md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {},
            "source": [line for line in src.splitlines(keepends=True)]}


def verify_cells(cells: list[dict]) -> None:
    """Compile every code cell before the notebook is written.

    A template escape mishap (e.g. "\\n" written as "\n", which bakes a real
    newline into the generated source) otherwise only surfaces as a
    SyntaxError when the notebook is run on Colab.  IPython-only lines
    ("!" shell calls, "%" magics) are stripped first: they are legal in a
    notebook but not in plain Python.
    """
    broken = []
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line for line in cell["source"]
                      if not line.lstrip().startswith(("!", "%")))
        try:
            compile(src, f"cell{i}", "exec")
        except SyntaxError as e:
            broken.append(f"  cell {i}: line {e.lineno}: {e.msg}")
    if broken:
        raise SystemExit("notebook would not run - broken cells:\n"
                         + "\n".join(broken))


def main() -> None:
    cells = [
        cell_md(MARKDOWN_HEAD),
        cell_code(SETTINGS),
        cell_code(PROBE),
        cell_code(CLONE),
        cell_code(DEPS),
        cell_code(DATA),
        cell_code(FEATURES),
        cell_code(RUNNER),
        cell_code(TUNING),
        cell_code(BLEND),
        cell_md(COLLECT),
    ]
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "colab": {"provenance": []},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }
    verify_cells(cells)
    (HERE / "run_colab.ipynb").write_text(json.dumps(nb, indent=1))
    (HERE / "notebook_build.txt").write_text(BUILD + "\n")
    print(f"-> {HERE / 'run_colab.ipynb'} ({len(cells)} cells)")
    print(f"-> {HERE / 'notebook_build.txt'} (BUILD={BUILD})")


if __name__ == "__main__":
    main()
