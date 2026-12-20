"""
Generate colab/run_colab.ipynb for the Financial Stress Prediction challenge.

The notebook is the interface: it clones this public repository (a GH_TOKEN
Colab secret is optional, for private forks or rate limits), builds the feature
set, trains the GPU models that the 4-core development box cannot, and writes
the results to Google Drive.

    python colab/make_notebook.py

Writes `run_colab.ipynb` and `notebook_build.txt`.  Bump BUILD whenever the
cells change; the notebook refuses to run if the browser tab holds a stale
build.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

BUILD = "2026-12-20.1"
HERE = Path(__file__).resolve().parent

# Platform-specific settings, keyed by --platform.  The heavy cells
# (features, runner, tuning, blend) are shared; only these paths/behaviours
# differ per platform.
#
# `jobs` and `tfm_members` are per platform because a session has a wall-clock
# budget (12 h on both Colab and Kaggle) and the job list is executed in
# order: whatever sits behind six heavy tree/tuning jobs may never run.  The
# TFM job is therefore FIRST on Colab, and on Kaggle only the TFM job runs
# (round 5 is about the new families; the tree jobs already have artefacts).
PLATFORMS = {
    "colab": {
        "label": "Colab",
        "notebook": "run_colab.ipynb",
        "notebook_dir": ".",
        "work_dir": "/content/zindi",
        "out_dir": "/content/drive/MyDrive/zindi-financial-stress/out",
        "scratch": "/content",
        "seed_known_members": False,
        "source": "clone",
        "jobs": ["tfm", "tune2_cat", "tune2_xgb", "best_ref", "best_gpu_multi",
                 "budget_probe", "fam_sweep"],
        "tfm_members": [
            ("tabicl", "classify", 100, 8, "FOLDS", 20000),
            ("tabicl", "regress", 100, 8, "FOLDS", 20000),
            ("tabm", "classify", 0, 0, "FOLDS", 0),
        ],
    },
    "kaggle": {
        "label": "Kaggle",
        "notebook": "run_kaggle.ipynb",
        # `kaggle kernels push -p kaggle` reads the notebook from the
        # directory that holds kernel-metadata.json, so the Kaggle notebook is
        # written there - writing it next to the generator left a stale copy
        # behind, which is exactly how the TFM cell went missing once.
        "notebook_dir": "../kaggle",
        "work_dir": "/kaggle/working/zindi",
        "out_dir": "/kaggle/working/out",
        "scratch": "/kaggle/working",
        "seed_known_members": True,
        "source": "clone",
        "jobs": ["tfm"],
        # Round 6 - the decorrelation lever at MLP-family rho, estimated on
        # the measured 4-member-simplex frontier (docs/CLOSED_LEADS.md §9):
        # at rho ~0.93 a member needs solo >= ~0.7320 for +0.001, which is a
        # much shorter bar than TabICL's 0.7367 at rho 0.9734.
        #
        # BOTH members are REGRESS: 1-RMSE scores the conditional mean, so the
        # regressor is the metric-aligned learner.  Order matters because
        # TFM_LATE_START_S gates only members after index 0 - member 0 always
        # runs and lands, so it carries the member most likely to help.
        #
        # TabM is capped.  Its default is n_epochs=1e9 bounded only by
        # patience-16 early stopping, which is unbounded in practice and can
        # eat the whole weekly quota in one member - and tfm_members.py writes
        # the npz only after every fold, so a kill loses the member entirely.
        # n_epochs=12 + batch_size=1024 bounds the worst case; batch 1024
        # rather than the default 256 buys back most of the speed the cap
        # costs.  RealMLP needs no cap: its n_epochs already defaults to 256.
        "tfm_members": [
            ("tabm", "regress", 100, 0, 5, 0,
             '{"n_epochs": 12, "patience": 6, "batch_size": 1024}'),
            ("realmlp", "regress", 100, 0, 5, 0, None),
        ],
    },
}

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
| `tfm` | TabICLv2 + TabM, 10-fold | **new model families** — every member so far is a GBDT and their residuals correlate at 0.986-0.995, so only a different inductive bias can clear the ship gate |

**Nothing else is asked of you.** Open the notebook, set the runtime to GPU,
run all, then download the output folder from Drive.

Results land in `MyDrive/zindi-financial-stress/out/`. Every job writes its own
file as it finishes, so if the session dies only the job in flight is lost and
a re-run picks up where it stopped.
"""

def settings_cell(pf: dict) -> str:
    """Generate the settings cell for a given platform config."""
    # the member list is per platform (Kaggle runs TabICL only in the first
    # version; Colab also runs TabM) - render it as notebook source.  Each
    # tuple is (model, task, top_k, n_estimators, folds, max_context) with an
    # optional 7th element: a JSON dict of extra constructor kwargs for the
    # trained families (tabm / realmlp) - an epoch cap is the point.
    def _render_spec(spec) -> str:
        parts = [f'"{spec[0]}"', f'"{spec[1]}"'] + [str(x) for x in spec[2:6]]
        if len(spec) > 6 and spec[6]:
            # the 7th element is JSON, which contains double quotes: wrap it in
            # single quotes so it stays one string literal
            parts.append(f"'{spec[6]}'")
        return "    (" + ", ".join(parts) + ")"

    tfm_lines = ",\n".join(_render_spec(spec) for spec in pf["tfm_members"])
    return f'''# ------------------------------------------------------------------ settings
# Everything you might want to change is in this cell.

BUILD = "{BUILD}"          # stamped into the cells; a stale tab is refused

PLATFORM = "{pf['label']}"   # Colab or Kaggle
SOURCE  = "{pf['source']}"   # how the repo+data reach the runtime

{"REPO     = \"kish-00/Financial-Stress-Prediction\"" if pf['source'] == "clone" else "# REPO not used when SOURCE == dataset"}
{"BRANCH   = \"v3\"" if pf['source'] == "clone" else "# BRANCH not used when SOURCE == dataset"}
WORK_DIR = "{pf['work_dir']}"           # local disk (ephemeral)

OUT_DIR   = "{pf['out_dir']}"           # results land here (persistent on Colab Drive, /kaggle/working/out on Kaggle)

FAMILIES = ["interact"]   # v4 feature families that survived the paired ablation
FOLDS    = 10            # 10-fold keeps 90% of the data per model
SEEDS    = [42, 1337, 2024]

JOBS = {pf["jobs"]!r}

# New model families (round 5).  Every member in the pool so far is a GBDT
# and their residuals correlate at 0.986-0.995, so no re-blend of them can
# clear the ship gate - these are different-bias members.
# (model, task, top_k, n_estimators, folds, max_context)
#
# TabPFN is deliberately absent: its weights sit behind an account-gated
# licence (a Prior Labs account + TABPFN_TOKEN API key), and the challenge
# rules allow only tools that are available to everyone.
TFM_MEMBERS = [
{tfm_lines}
]

print(f"notebook build: {{BUILD}}")
{"print(f\"repository     : {{REPO}}@{{BRANCH}}\")" if pf['source'] == "clone" else ""}
print(f"features       : v3 + {{FAMILIES}}")
print(f"folds/seeds    : {{FOLDS}} / {{SEEDS}}")
print(f"results        : {{OUT_DIR}}")
'''

def probe_cell(pf: dict) -> str:
    """Runtime probe cell, parameterised per platform (scratch disk differs)."""
    return f'''# ------------------------------------------------------------------ runtime probe
import os, shutil, subprocess

def run(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True,
                              timeout=60).stdout.strip()
    except Exception:
        return ""

print(f"python   : {{run('python -V')}}")

def ram_gb() -> str:
    """Total RAM in GB, read line by line.

    /proc/meminfo lines look like 'MemTotal:       7479332 kB', so splitting
    the whole file on 'MemTotal' and taking the next token yields ':' - parse
    the line instead.
    """
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal:"):
                return f"{{int(line.split()[1]) / 1e6:.1f}}"
    except Exception:
        pass
    return "?"

print(f"RAM      : {{os.cpu_count()}} cores, {{ram_gb()}} GB")
print(f"disk     : {{shutil.disk_usage('{pf['scratch']}').free/1e9:.0f}} GB free")

# Detect GPU robustly: torch reports CUDA availability, and nvidia-smi
# confirms a physical device is actually granted to the session.  On a
# CPU-only runtime both are false; record the decision so the manifest can
# reveal if a run trained at reduced budgets.
ON_GPU = False
try:
    import torch
    ON_GPU = torch.cuda.is_available()
    print(f"torch    : {{torch.__version__}}  cuda available={{ON_GPU}}")
    if ON_GPU:
        print(f"gpu      : {{torch.cuda.get_device_name(0)}}")
        print(f"vram     : {{torch.cuda.get_device_properties(0).total_memory/1e9:.1f}} GB")
except Exception as exc:
    print(f"torch    : unavailable ({{exc}})")

smi = run("nvidia-smi --query-gpu=name --format=csv,noheader")
print(f"nvidia-smi: {{smi or 'none'}}")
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
# Public repository: cloned anonymously over HTTPS.  A GH_TOKEN Colab secret
# is OPTIONAL (private forks, or to avoid anonymous rate limits); when present
# it is used as a read-only credential, never embedded in the clone URL.

import os, pathlib, sys, re

if pathlib.Path(DRIVE_DIR).exists() is False and "drive" not in sys.path:
    from google.colab import drive
    drive.mount("/content/drive")

import subprocess
try:
    from google.colab import userdata
    TOKEN = userdata.get("GH_TOKEN")
except Exception:
    TOKEN = ""
if not TOKEN:
    TOKEN = os.environ.get("GH_TOKEN", "")

subprocess.run(["rm", "-rf", WORK_DIR], check=False)

if TOKEN:
    # The username must be the account that owns a private fork: GitHub only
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

CLONE_KAGGLE = '''# ------------------------------------------------------------------ repository
# Kaggle: the repo is public and clones anonymously over HTTPS.  A GH_TOKEN
# Kaggle secret (Add-ons -> Secrets) is optional: it only helps with private
# forks or anonymous rate limits.  If the clone is unavailable, fall back to
# the attached zindi-repo dataset; if that is not mounted either, download it
# with the kaggle CLI that ships authenticated in this image.

import os, pathlib, shutil, subprocess, sys, time, zipfile

OUT = pathlib.Path(OUT_DIR)
OUT.mkdir(parents=True, exist_ok=True)

# --- read the token from Kaggle secrets ----------------------------------
# The token is OPTIONAL.  The attached zindi-repo dataset already carries
# code/, Data/ and the prior GPU artefacts, so a missing or unreachable
# secrets service must not kill the run - it only means "use the dataset
# instead of the clone".  (An earlier revision asserted here and took the
# whole kernel down with it.)
TOKEN = ""
try:
    from kaggle_secrets import UserSecretsClient
    TOKEN = UserSecretsClient().get_secret("GH_TOKEN")
except Exception as exc:
    print(f"kaggle_secrets unavailable: {exc}")
if not TOKEN:
    TOKEN = os.environ.get("GH_TOKEN", "")

# --- clone the repo -------------------------------------------------------
WORK = pathlib.Path(WORK_DIR)
if not TOKEN:
    print("no GH_TOKEN - trying an anonymous clone of the public repository")
    subprocess.run(["rm", "-rf", WORK_DIR], check=False)
    res = subprocess.run(
        ["git", "clone", "--depth", "1", "-b", BRANCH,
         f"https://github.com/{REPO}.git", WORK_DIR],
        capture_output=True, text=True)
    print((res.stdout or res.stderr)[-1500:])
else:
    subprocess.run(["rm", "-rf", WORK_DIR], check=False)
    # keep the token out of the clone URL where it would show in error messages.
    GITHUB_USER = REPO.split("/")[0]
    cred = pathlib.Path.home() / ".git-credentials"
    cred.write_text(f"https://{GITHUB_USER}:" + TOKEN + "@github.com\\n")
    os.chmod(cred, 0o600)
    subprocess.run(["git", "config", "--global", "credential.helper", "store"], check=False)

    cmd = f"git clone --depth 1 -b {BRANCH} https://github.com/{REPO}.git {WORK_DIR}"
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    print(res.stdout[-1500:] or res.stderr[-1500:])

    if not (WORK / "code").is_dir():
        print("clone failed - falling back to the attached zindi-repo dataset")
        subprocess.run(["git", "config", "--global", "--unset", "credential.helper"],
                       check=False)
        try:
            cred.unlink()
        except OSError:
            pass

if not (WORK / "code").is_dir():
    # --- dataset fallback --------------------------------------------------
    # The attached dataset is mounted read-only, but pipeline.py writes
    # metrics_*.json next to the code it imports, so the snapshot is copied
    # into WORK_DIR (writable local disk) first.  After this the rest of the
    # notebook cannot tell a clone from a dataset.
    def dataset_has_contents(d):
        return (d / "code").is_dir() and (d / "Data").is_dir()

    src = None
    for d in sorted(pathlib.Path("/kaggle/input").iterdir()):
        if d.is_dir() and dataset_has_contents(d):
            src = d
            break

    if src is None:
        zips = [p for p in pathlib.Path("/kaggle/input").rglob("*.zip")
                if "zindi-repo" in p.name]
        if not zips:
            # Tier 3: no attached dataset.  Fetch the public snapshot with the
            # kaggle CLI that ships authenticated in this image (proven in the
            # working kernel's log).  The clone service is dead and the dataset
            # attach has proven flaky, so a download - not a hard stop - is the
            # last resort; only a failed download raises.
            print("no attached dataset under /kaggle/input - downloading "
                  "kinuthiawachira/zindi-repo")
            downloaded = pathlib.Path(WORK_DIR) / "zindi-repo.zip"
            # A freshly-versioned dataset can 404 on DownloadDataset for a few
            # minutes after the version reports "ready"; the push may beat that
            # propagation.  Retry with backoff so a lag ends in a download, not
            # a hard stop (this download succeeded in rounds 5-6 and only hit a
            # transient 404 in round 7, pushed 23 s after the version).
            dl = None
            for attempt in range(8):
                dl = subprocess.run(
                    ["kaggle", "datasets", "download",
                     "kinuthiawachira/zindi-repo", "-p", WORK_DIR, "--force"],
                    capture_output=True, text=True)
                if dl.returncode == 0 and downloaded.exists():
                    break
                print(f"  download attempt {attempt + 1} failed "
                      f"(rc={dl.returncode}) - retrying after 30 s")
                print((dl.stderr or "")[-400:])
                time.sleep(30)
            print((dl.stdout or "")[-1500:] or (dl.stderr or "")[-1500:])
            if dl.returncode != 0 or not downloaded.exists():
                raise RuntimeError(
                    "no clone, no attached dataset, and the CLI download "
                    f"failed (rc={dl.returncode}) after retries: "
                    f"{(dl.stderr or '')[-300:]}")
            zips = [downloaded]
        print(f"extracting {zips[0].name}")
        WORK.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(WORK)
        kids = [d for d in WORK.iterdir() if d.is_dir()]
        src = kids[0] if (len(kids) == 1 and dataset_has_contents(kids[0])) else WORK
    else:
        print(f"copying dataset {src} -> {WORK_DIR}")
        shutil.copytree(src, WORK_DIR, dirs_exist_ok=True)
        src = pathlib.Path(WORK_DIR)

    WORK = pathlib.Path(src)
    print(f"using dataset at {WORK}")

for d in ("code", "Data", "outputs", "outputs_gpu", "colab"):
    assert (WORK / d).is_dir(), f"missing {d}"

# build-stamp guard: refuses to run with the cell content of an old browser tab
stamped = BUILD
committed = (WORK / "colab" / "notebook_build.txt").read_text().strip()
if stamped != committed:
    raise RuntimeError(
        f"these notebook cells are out of date (build {stamped!r}, "
        f"expected {committed!r}). Open the notebook in a new browser tab "
        f"rather than reusing an old one."
    )
print(f"repository ready: {WORK} (build {committed})")
print(f"data     : {'present' if (WORK / 'Data' / 'Train.csv').exists() else 'MISSING'}")

# seed the output pool with the r2/r3/r4 GPU members so the blend can use them
src_pool = WORK / "outputs_gpu"
seeded = 0
for f in src_pool.glob("cv_*.npz"):
    shutil.copy2(f, OUT / f.name)
    seeded += 1
print(f"seeded output pool with {seeded} cv_*.npz files -> {OUT}")

sys.path.insert(0, str(WORK / "code"))
'''

def deps_cell(pf: dict) -> str:
    """Dependencies cell: pinned tree-library versions on Kaggle (Colab keeps
    the existing unpinned behaviour since its image is stable)."""
    if pf["source"] == "dataset":
        return '''# ------------------------------------------------------------------ dependencies
# Pin the tree libraries to the versions validated locally so Kaggle's image
# does not pull an incompatible numpy/torch combination.  tabicl (the
# pretrained TabICLv2 checkpoint) and pytabkit (TabM) are pinned for the same
# reason and because the pretrained checkpoints they download are part of the
# result.
!pip install -q lightgbm==4.7.0 catboost==1.2.10 xgboost==2.1.4 optuna==5.0.0 scikit-learn==1.9.1 tabicl==2.2.0 pytabkit==1.8.0 2>&1 | tail -5

import lightgbm, catboost, xgboost, optuna, sklearn
print(f"lightgbm  {lightgbm.__version__}")
print(f"catboost  {catboost.__version__}")
print(f"xgboost   {xgboost.__version__}")
print(f"optuna    {optuna.__version__}")
print(f"sklearn   {sklearn.__version__}")
import tabicl, pytabkit
print(f"tabicl    {tabicl.__version__ if hasattr(tabicl, '__version__') else '2.2.0'}")
import torch
print(f"torch     {torch.__version__}")
'''
    return '''# ------------------------------------------------------------------ dependencies
# torch ships with the Colab image; the tree libraries do not.  tabicl (the
# pretrained TabICLv2 checkpoint) and pytabkit (TabM) are pinned so a code
# review reproduces the same weights.
!pip install -q -U lightgbm catboost xgboost optuna scikit-learn tabicl==2.2.0 pytabkit==1.8.0 2>&1 | tail -5

import lightgbm, catboost, xgboost, optuna, sklearn
print(f"lightgbm  {lightgbm.__version__}")
print(f"catboost  {catboost.__version__}")
print(f"xgboost   {xgboost.__version__}")
print(f"optuna    {optuna.__version__}")
print(f"sklearn   {sklearn.__version__}")
import tabicl
print(f"tabicl    {tabicl.__version__ if hasattr(tabicl, '__version__') else '2.2.0'}")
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

def features_cell(pf: dict) -> str:
    """Feature-build cell; feature cache lands on the platform scratch disk."""
    return f'''# ------------------------------------------------------------------ features
# v3 (1211 features) + the family that survived the paired ablation
# (interactions of the top-20 features by gain importance: +0.00088 on 1-RMSE,
# positive on both seeds).  Every other family was flat to 1e-4 and dropped.

sys.path.insert(0, f"{{WORK_DIR}}/code")

import fev4
import pipeline as P
import models as M

X, Xt, y, _, _, meta = fev4.build_features_v4(FAMILIES, level=3)
cat_cols = meta["cat_cols"]
print(f"features   : {{meta['n_features']}} (numeric {{len(meta['num_cols'])}}, categorical {{len(cat_cols)}})")
print(f"categorical: {{cat_cols}}")

FEATURE_CACHE = "{pf['scratch']}/features_v4.parquet"
X.assign(TARGET=y).to_parquet(FEATURE_CACHE)
Xt.to_parquet("{pf['scratch']}/features_v4_test.parquet")
print(f"cached features -> {{FEATURE_CACHE}}")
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
    _tr = (np.arange(26).reshape(-1, 1) + np.arange(4)).astype(float)  # 26 rows x 4 cols, every col varies
    _y  = np.array([0, 1] * 13)  # 26 labels, balanced (np.tile of one row made all features constant)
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
    """Record a job's score in the manifest.

    `score` is the board metric comp = 0.6*LogLoss + 0.4*(1-ROC-AUC), LOWER
    is better (round 11 reversed the objective: the board is not 1-RMSE, see
    `P.lb_metric`).  The legacy 1-RMSE is kept alongside it so the artefacts
    of rounds 4-10 stay comparable.
    """
    done[tag] = {"board_comp": round(score, 6), "seconds": round(seconds),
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
    record(tag, res["score"], time.time() - t0,
           {"folds": folds, "seed": seed,
            "legacy_1rmse": round(res["lb"], 6),
            "logloss": round(res["logloss"], 6), "auc": round(res["auc"], 6)})
    print(f"[saved]   {tag:22s} comp={res['score']:.5f} "
          f"logloss={res['logloss']:.5f} auc={res['auc']:.5f} "
          f"({time.time() - t0:.0f}s) -> {dest.name}")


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

TFM = '''# ------------------------------------------------------------------ new model families
# The pool so far is all gradient-boosted trees, and their residuals correlate
# at 0.986-0.995, so no re-blend of them can clear the ship gate - only a
# genuinely different model class can.  Two families are added:
#
#   tabicl  TabICLv2 (Inria, ICML 2026) - in-context learning over a
#           pre-trained tabular transformer.  Pre-trained on 300-48K samples
#           and 2-100 columns, which brackets this dataset (40K rows), and it
#           needs no hyper-parameter search at all.  The checkpoint downloads
#           openly from Hugging Face, which the challenge rules explicitly
#           allow ("You may use pretrained models as long as they are openly
#           available to everyone").
#   tabm    TabM (Yandex, ICLR 2025) - a parameter-efficient ensemble of
#           MLPs.  The old MLP member scored 0.7167, but that was a plain
#           PyTorch MLP; TabM is the recipe that actually matches boosting.
#
# Each member is trained with the same folds, feature set and artefact format
# as the tree members, so code/select_members.py and code/blend_rmse.py pick
# them up with no change.  The "regress" task minimises squared error, i.e.
# it estimates the conditional mean - exactly what the 1-RMSE metric scores.

import json, subprocess, sys, time

TFM_WORK = f"{WORK_DIR}/code/tfm_members.py"

# A later TFM member is only started if this much of the session still remains;
# the first member (regress) is never gated, so it always runs.  The weekly GPU
# quota is ~1.65 h, so once an hour is gone a second ~30-40 min member is a bet
# the quota cannot honour - skip it and keep whatever has already finished.
TFM_LATE_START_S = 3600

def run_tfm_member(model, task, top_k, n_estimators, folds, seed, max_context=0,
                   params=None):
    tag = (f"{model}_{'clf' if task == 'classify' else 'reg'}"
           + (f"_k{top_k}" if top_k else "") + f"_s{seed}")
    if (OUT / f"cv_{tag}.npz").exists():
        print(f"[skip]    {tag:26s} already on Drive")
        return
    cmd = [sys.executable, "-W", "ignore", TFM_WORK,
           "--model", model, "--task", task, "--top-k", str(top_k),
           "--folds", str(folds), "--seed", str(seed), "--out", str(OUT)]
    if n_estimators:
        cmd += ["--n-estimators", str(n_estimators)]
    if ON_GPU:
        cmd += ["--device", "cuda"]
    if max_context:
        # TabICL is pre-trained on 300-48K rows, so the full 40K context fits,
        # but 20000 in-context rows is well inside that range and far cheaper
        # on a 15.6 GB T4 than the full matrix.
        cmd += ["--max-context", str(max_context)]
    if params:
        # Extra constructor kwargs for the trained families (tabm / realmlp) -
        # an epoch cap is the point: see the tfm_members comment above.
        cmd += ["--params-json", params]
    extra = f" params={params}" if params else ""
    print(f"[tfm]     {tag:26s} {model}/{task} top_k={top_k} "
          f"n_estimators={n_estimators} folds={folds} "
          f"max_context={max_context}{extra}")
    t0 = time.time()
    out = subprocess.run(cmd, capture_output=True, text=True)
    print((out.stdout or "")[-2500:])
    if out.returncode != 0:
        print((out.stderr or "")[-2500:])
        done[tag] = {"status": "FAILED", "returncode": out.returncode,
                     "stderr_tail": (out.stderr or "")[-1000:]}
        MANIFEST.write_text(json.dumps(done, indent=2))
        print(f"[tfm] {tag} FAILED - continuing with the remaining members")
        return
    done[tag] = {"status": "OK", "seconds": round(time.time() - t0),
                 "family": model, "task": task, "top_k": top_k,
                 "n_estimators": n_estimators, "folds": folds, "seed": seed,
                 "max_context": max_context}
    MANIFEST.write_text(json.dumps(done, indent=2))
    print(f"[tfm] {tag} finished in {time.time()-t0:.0f}s")

if "tfm" in JOBS:
    TFM_T0 = time.time()
    for _i, spec in enumerate(TFM_MEMBERS):
        # A member spec is (model, task, top_k, n_estimators, folds,
        # max_context) with an optional 7th element: a JSON dict of extra
        # constructor kwargs for the trained families (an epoch cap).
        model, task, top_k, n_est, folds, ctx = spec[:6]
        params = spec[6] if len(spec) > 6 else None
        # The first member is never gated - it always runs and lands.  A
        # quota-killed kernel still yields partial artefacts via
        # `kaggle kernels output`; the guard just refuses to *start* a later
        # member once the elapsed time leaves too little budget for it.
        if _i > 0 and time.time() - TFM_T0 >= TFM_LATE_START_S:
            print(f"[tfm] {int((time.time() - TFM_T0) / 60)} min elapsed (>= "
                  f"{TFM_LATE_START_S / 60:.0f} min budget) - not starting "
                  f"{model}/{task}; keeping the members already finished")
            break
        run_tfm_member(model, task, top_k, n_est, folds, SEEDS[0], ctx,
                       params)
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
    print(f"  {f.stem[3:]:22s} board_score={P.board_score(y_full, z['oof']):.5f}")

# seed-averaged members: strictly stronger solos at zero training cost
import re
_seed_re = re.compile(r"^(.+)_s\\d+$")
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
          f"board_score={P.board_score(y_full, avg_oof):.5f}")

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
        scores[name] = P.board_score(y_full, oof)
        blended[name] = oof
    # the same rule the local pipeline uses: prefer the robust combiner
    # (simplex weights) unless a more flexible one wins by more than the
    # margin.  Picking the raw maximum would ship a combiner that only edged
    # ahead by noise.
    best_name = BR.choose_combiner(scores)
    blend_score = scores[best_name]
    print()
    print("  combiner scores: " + "  ".join(f"{k}={v:.5f}" for k, v in scores.items()))
    print(f"  -> best={best_name}  board_score={blend_score:.5f}")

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
    singles = sorted(zip(names, [P.board_score(y_full, o) for o in oofs]),
                     key=lambda t: -t[1])
    best_single = singles[0][0]
    i = names.index(best_single)
    best_test = BR.safe_clip(tests[i])
    pd.DataFrame({"ID": sample["ID"].to_numpy(), "Target": best_test}).to_csv(
        OUT / "submission_gpu_single.csv", index=False)
    print(f"  -> submission_gpu_single.csv ({best_single}, "
          f"board_score={singles[0][1]:.5f})")

summary = {"manifest": done, "blend": {"combiner": best_name,
          "board_score": blend_score, "runs": names}}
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
| `run_manifest.json` / `summary.json` | board metric (0.6*LogLoss + 0.4*(1-ROC-AUC)) and runtime per job |

Download that folder into the repository as `outputs_gpu/`.  The final blend
then combines it with the 10-fold models already trained locally
(`hgb_v3_f10`, `hgb_inter_f10`, `cat_tuned_f10`, `lgb_seedavg`) and the
candidate submissions are written from there.

If the session stopped early, re-run the notebook: jobs whose `.npz` is already
on Drive are skipped and only the unfinished ones are re-trained.
"""

COLLECT_KAGGLE = """## Kaggle — collecting the results

The folder `/kaggle/working/out/` now holds:

| file | what it is |
|---|---|
| `cv_<tag>.npz` | OOF + test predictions for each trained model |
| `submission_gpu_blend.csv` | the blend, ready to upload to Zindi |
| `submission_gpu_single.csv` | the strongest single model, a useful second candidate |
| `run_manifest.json` / `summary.json` | board metric (0.6*LogLoss + 0.4*(1-ROC-AUC)) and runtime per job |

Download `out/` (or run `kaggle kernels output <slug> -p out/`) into the
repository as `outputs_gpu/`.  The final blend then combines it with the
10-fold models already trained locally and the candidate submissions are
written from there.

If the session stopped early, re-run the notebook: jobs whose `.npz` is
already present are skipped and only the unfinished ones are re-trained.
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
    notebook but not in plain Python.  A stripped line that ends in a
    backslash continues onto the next line, so the continuation has to go
    with it - otherwise the leftover fragment is compiled as Python and the
    check reports a spurious error.
    """
    broken = []
    for i, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        lines = cell["source"]
        kept, skipping = [], False
        for line in lines:
            if skipping:
                skipping = line.rstrip().endswith("\\")
                continue
            if line.lstrip().startswith(("!", "%")):
                skipping = line.rstrip().endswith("\\")
                continue
            kept.append(line)
        src = "".join(kept)
        try:
            compile(src, f"cell{i}", "exec")
        except SyntaxError as e:
            broken.append(f"  cell {i}: line {e.lineno}: {e.msg}")
    if broken:
        raise SystemExit("notebook would not run - broken cells:\n"
                         + "\n".join(broken))


def build_cells(pf: dict) -> list[dict]:
    """Assemble the notebook cells for a given platform config."""
    if pf["source"] == "clone":
        source_cell = CLONE if pf["label"] == "Colab" else CLONE_KAGGLE
    else:
        source_cell = SOURCE_DATASET
    cells = [
        cell_md(MARKDOWN_HEAD),
        cell_code(settings_cell(pf)),
        cell_code(probe_cell(pf)),
        cell_code(source_cell),
        cell_code(deps_cell(pf)),
        cell_code(DATA),
        cell_code(features_cell(pf)),
        cell_code(RUNNER),
        cell_code(TUNING),
        cell_code(TFM),
        cell_code(BLEND),
    ]
    if pf["label"] == "Kaggle":
        cells.append(cell_code(package_output_cell()))
        cells.append(cell_md(COLLECT_KAGGLE_PACKAGE))
    else:
        cells.append(cell_md(COLLECT))
    return cells


def package_output_cell() -> str:
    """Kaggle: zip the output folder and clean up the extracted repo so
    'Save Version' doesn't ship ~120 MB of cloned repo + caches."""
    return '''# ------------------------------------------------------------------ package output
# Zip the results for download via "Save Version -> Output" or
# `kaggle kernels output <slug> -p out/`.  Also delete the extracted repo
# (it is already tracked in git) so the packaged artifact is small.

import glob, os, shutil, subprocess, zipfile

OUT = pathlib.Path(OUT_DIR)
zip_path = pathlib.Path("/kaggle/working/round5_out.zip")
if zip_path.exists():
    zip_path.unlink()

with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in sorted(OUT.rglob("*")):
        if f.is_file():
            zf.write(f, f.relative_to(OUT))
print(f"packaged -> {zip_path} "
      f"({zip_path.stat().st_size/1e6:.1f} MB)")

# clean up the extracted repo (keeps only outputs/ which the blend reads)
work = pathlib.Path(WORK_DIR)
if work.exists():
    shutil.rmtree(work)
print(f"cleaned up {work}")
'''


COLLECT_KAGGLE_PACKAGE = """## Kaggle — collecting the results

`Save Version` → **Output** tab → download `round5_out.zip`, or run
`kaggle kernels output <your-username>/zindi-round5 -p out/`.

Unzip into the repository as `outputs_gpu/`, then run the standard local
pipeline:

    .venv/bin/python code/select_members.py --extra-dir outputs_gpu \\
        --validate-seeds 13 21 101 202 303 404 505 \\
        --out outputs/member_selection_gpu_r5.json
    .venv/bin/python code/blend_rmse.py --runs <selected> --tag blend_gpu_r5 --write
    .venv/bin/python code/check_submission.py submission_blend_gpu_r5.csv

Ship only if nested 1-RMSE > **0.73719** on all 7 splits (13/21/101/202/303/404/505).
"""


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=list(PLATFORMS), default="colab",
                    help="which platform's notebook to generate")
    ap.add_argument("--user", default=None,
                    help="Kaggle username (used for kernel-metadata.json id slug)")
    ap.add_argument("--slug", default="zindi-round-6-tfm",
                    help="Kaggle kernel slug (the id is <user>/<slug>)")
    args = ap.parse_args()

    pf = PLATFORMS[args.platform]
    cells = build_cells(pf)
    metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"},
    }
    if args.platform == "colab":
        metadata["colab"] = {"provenance": []}
    nb = {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": metadata,
        "cells": cells,
    }
    verify_cells(cells)
    out_ipynb = (HERE / pf["notebook_dir"] / pf["notebook"]).resolve()
    out_ipynb.write_text(json.dumps(nb, indent=1))
    (HERE / "notebook_build.txt").write_text(BUILD + "\n")
    print(f"-> {out_ipynb} ({len(cells)} cells)")
    print(f"-> {HERE / 'notebook_build.txt'} (BUILD={BUILD})")

    if args.platform == "kaggle":
        user = args.user or "kaggle-username"
        # the slug must match the title's slug, or Kaggle rejects the push
        slug = args.slug
        # derive the title from the slug so the two cannot drift apart
        m = re.search(r"round-(\d+)", slug)
        round_no = m.group(1) if m else "6"
        title = (f"Zindi Round {round_no} TFM" if "tfm" in slug
                 else f"Zindi Round {round_no}")
        meta = {
            "id": f"{user}/{slug}",
            "title": title,
            "code_file": pf["notebook"],
            "language": "python",
            "kernel_type": "notebook",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [f"{user}/zindi-repo"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        kaggle_dir = HERE.parent / "kaggle"
        kaggle_dir.mkdir(parents=True, exist_ok=True)
        (kaggle_dir / "kernel-metadata.json").write_text(
            json.dumps(meta, indent=2) + "\n")
        print(f"-> {kaggle_dir / 'kernel-metadata.json'} "
              f"(id={meta['id']}; edit the username if it is not yours)")


if __name__ == "__main__":
    main()
