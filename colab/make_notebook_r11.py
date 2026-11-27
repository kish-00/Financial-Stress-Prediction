"""
Generate colab/run_colab_r11.ipynb - the round-11 GPU runner (part 3).

Round 11 part 3 does five things, in this order:

  1. reads the committed v6 ablation and decides which window-feature parts
     are validated (the decision rule lives in `code/v6_decision.py`, so the
     notebook and the ablation can never disagree);
  2. re-tunes CatBoost and XGBoost on the *board* objective (Log Loss 60% +
     ROC-AUC 40%) over the validated feature set - rounds 4-10 tuned on
     `1 - RMSE`, which the board does not score;
  3. trains the members (three seeds each) plus the leave-one-period-out
     temporal probe, and builds the seed averages;
  4. runs the exact ship gate: nested calibrated blend, seven fixed seeds plus
     thirty fresh seeds, >= +0.001 normalised board gain, positive simplex
     weight for the new member, and no Log Loss / ROC-AUC regression;
  5. builds the final blend with the *same* combiner and calibrator the gate
     judged (`prob` + `poly3`) and writes the four board files in the official
     October schema, `ID,Target` - one probability column (the sibling
     edition's `ID,TargetLogLoss,Target RAUC` form is rejected by this board).

The structural correction (`struct_lgb_pub_s20`) is already committed and
already clears the gate locally.  The notebook re-runs the same gate on the
Colab runtime, so the environment is proven before anything is shipped.

Nothing else is asked of the user: open the notebook, set the runtime to GPU,
run all, then copy `MyDrive/zindi-financial-stress/out/` back into the repo
as `outputs_gpu/`.

    python colab/make_notebook_r11.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from make_notebook import cell_code, cell_md, verify_cells  # noqa: E402

BUILD = "2026-11-27.2"

MARKDOWN_HEAD = """# Financial Stress Prediction - round 11 GPU runner (part 3)

The board metric is **Log Loss 60% + ROC-AUC 40%**.  Zindi normalises the Log
Loss component with an edition-specific denominator that is *not published*
for October, so the offline proxy

    comp = 0.6 * LogLoss + 0.4 * (1 - ROC-AUC)      (lower is better)

is used for selection, and every ship decision is re-checked under both
plausible normalisation denominators (0.569260... and 0.595).

| step | what | why |
|---|---|---|
| 1 | read the committed v6 ablation, decide the validated window-feature parts | a part must earn its place on **every** seed, measured in the final feature context |
| 2 | board-objective GPU tuning for CatBoost and XGBoost | rounds 4-10 tuned on `1 - RMSE`, which the board does not score |
| 3 | train the members (3 seeds each) + the leave-one-period-out temporal probe | seed averaging is the only member-level lever that measured positive |
| 4 | build the seed averages | +0.0004..+0.0005 on a member |
| 5 | exact ship gate: nested calibrated blend, 7 fixed seeds + 30 fresh seeds, >= +0.001 normalised board gain, positive simplex weight, no Log Loss / ROC-AUC regression | the only gate that decides a ship |
| 6 | final blend with the **same** combiner + calibrator the gate judged (`prob` + `poly3`) | a gate that scores a different pipeline than the one that ships is worthless |
| 7 | four board files in the official `ID,Target` schema (one probability column; the sibling edition's `ID,TargetLogLoss,Target RAUC` form is rejected by this board) | format control, structural member alone, gated candidate, spare |

**Nothing else is asked of you.**  Open the notebook, set the runtime to GPU,
run all, then copy `MyDrive/zindi-financial-stress/out/` back into the
repository as `outputs_gpu/`.

The structural correction (`struct_lgb_pub_s20` - a label-free structural
prior supplied to the existing LightGBM family as `init_score`, validated
leave-one-period-out) is already committed and already clears the gate
locally.  The notebook re-runs that same gate on the Colab runtime, so the
environment is proven before anything is shipped.
"""

SETTINGS = '''# ------------------------------------------------------------------ settings
REPO = "kish-00/Financial-Stress-Prediction"
BRANCH = "v3"
BUILD = "2026-11-27.2"

WORK_DIR = "/content/zindi"
OUT_DIR = "/content/drive/MyDrive/zindi-financial-stress/out"
SCRATCH = "/content"

# feature families: `interact` is what the shipped pipeline already carries;
# `interact3` (interactions of centered log-ratios) adds +0.00074 on the
# LightGBM proxy under the board objective.
FAMILIES = ["interact", "interact3"]

FOLDS = 10
SEEDS = [42, 1337, 2024]

# job order matters: a session has a wall-clock budget, so the members that
# feed the ship candidate come first and the temporal probe last.
JOBS = ["cat_v6", "xgb_v6", "cat_lopo", "xgb_lopo"]

# board-objective tuning budget per model
TUNE_TRIALS = 24
TUNE_BUDGET = 3600

# the calibrated incumbent (private slots 1 and 2 live behind these members)
INCUMBENT = ["xgb_tuned_gpu_multi_s1337", "cat_tuned_f10",
             "cat_tuned_gpu_r3_c6000_s42"]

# the structural correction: a label-free structural prior supplied to the
# existing LightGBM family as init_score, validated leave-one-period-out.
# `struct_lgb_pub_s20` is the rebuilt version: the prior keeps the published
# (generator) weights, and the residual averages five LightGBM configurations
# over twenty seeds - the published September recipe.
STRUCT_TAG = "struct_lgb_pub_s20"
STRUCT_SEEDS = [42, 1337, 2024, 7, 99, 123, 555, 909, 11, 22, 33, 44,
                1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]

# the exact ship gate
GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
FRESH_SEEDS = 30
NORMALIZATION_DENOMINATORS = ["0.5692600484645235", "0.595"]
MIN_GAIN = 0.001

# member tags - build specific, so a stale Drive artefact can never be
# mistaken for a member trained on the validated feature set.
CAT_TAG = "cat_r11_gpu"
XGB_TAG = "xgb_r11_gpu"
CAT_AVG = "cat_r11_gpu_avg3"
XGB_AVG = "xgb_r11_gpu_avg3"

# the committed artefacts the notebook copies next to the GPU members
COMMITTED_MEMBERS = [*INCUMBENT, STRUCT_TAG, "blend_gpu_r3_poly3"]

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

import os, pathlib, sys, subprocess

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

# the committed artefacts this notebook depends on
for _tag in COMMITTED_MEMBERS:
    _p = pathlib.Path(f"{WORK_DIR}/outputs/cv_{_tag}.npz")
    assert _p.exists(), f"missing committed member artefact: {_p}"
    print(f"committed member: {_tag}")
assert pathlib.Path(f"{WORK_DIR}/outputs/v6_ablation.json").exists(), \\
    "missing the committed v6 ablation report"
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

PREFLIGHT = '''# ------------------------------------------------------------------ GPU preflight
# Refuse to burn a session on CPU-labelled "GPU" jobs.  The tuning searches
# and the final training both assert the device per fold, so a silent CPU
# fallback cannot reach a member file.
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
'''

V6 = '''# ------------------------------------------------------------------ validated v6 parts
# The ablation is expensive (hours on CPU), so it is not re-run here: the
# committed report `outputs/v6_ablation.json` is the evidence, and the
# decision rule lives in `code/v6_decision.py` so the notebook and the
# ablation can never disagree.
#
# A part set is admitted only if a *measured* variant improves the comp
# proxy on EVERY seed, in the final feature context (v3 + interact +
# interact3).  An empty list is a legitimate outcome: it means the v4
# context is kept.

sys.path.insert(0, f"{WORK_DIR}/code")

import v6_decision as VD

V6_REPORT = pathlib.Path(f"{WORK_DIR}/outputs/v6_ablation.json")
assert V6_REPORT.exists(), "missing the committed v6 ablation report"

v6_rows = VD.load_report(V6_REPORT)
v6_decision = VD.decide(v6_rows)
print(json.dumps(v6_decision, indent=2))

VALIDATED_PARTS = list(v6_decision["validated_parts"])
print(f"validated v6 parts: {VALIDATED_PARTS}")
print(f"source variant   : {v6_decision['source_variant']}")
print(f"reason           : {v6_decision['reason']}")
'''

TUNE = '''# ------------------------------------------------------------------ board-objective tuning
# The parameter files from rounds 4-10 were tuned against `1 - RMSE`, which
# the board does not score.  These searches optimise the board objective
# (0.6*LogLoss + 0.4*(1-AUC), lower is better) over the validated feature
# set, on the GPU.  `tune.py` asserts the device per fold, so a CPU fallback
# aborts the search instead of writing a misleading *_gpu file.

import hashlib, shutil, subprocess


def _sha(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]


def run_tune(model: str) -> pathlib.Path:
    out_name = f"best_params_{model}_r11_gpu"
    clone_file = pathlib.Path(f"{WORK_DIR}/outputs/{out_name}.json")
    drive_file = OUT / f"{out_name}.json"
    if drive_file.exists():
        shutil.copy2(drive_file, clone_file)
        print(f"[skip]    {model}: tuned params already on Drive")
        return drive_file

    cmd = [sys.executable, "-W", "ignore", "code/tune.py",
           "--model", model,
           "--trials", str(TUNE_TRIALS),
           "--budget", str(TUNE_BUDGET),
           "--subsample", "0.6",
           "--folds", "3",
           "--metric", "comp",
           "--gpu",
           "--space", "refine",
           "--families", *FAMILIES,
           "--out-name", out_name]
    if VALIDATED_PARTS:
        cmd += ["--parts", *VALIDATED_PARTS]
    print(f"[tune]    {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=WORK_DIR, check=True)
    assert clone_file.exists(), f"tuning did not write {clone_file}"
    shutil.copy2(clone_file, drive_file)
    return drive_file


CAT_PARAMS_FILE = run_tune("cat")
XGB_PARAMS_FILE = run_tune("xgb")

cat_params = json.loads(CAT_PARAMS_FILE.read_text())
xgb_params = json.loads(XGB_PARAMS_FILE.read_text())
assert "iterations" in cat_params, "the CatBoost file has no effective iteration count"
assert "n_estimators" in xgb_params, "the XGBoost file has no effective tree count"
assert "early_stopping_rounds" in xgb_params

print(f"cat params ({_sha(CAT_PARAMS_FILE)}): {json.dumps(cat_params, indent=2)}")
print(f"xgb params ({_sha(XGB_PARAMS_FILE)}): {json.dumps(xgb_params, indent=2)}")
'''

FEATURES = '''# ------------------------------------------------------------------ features
# v3 base features + the two interaction families + the validated v6 window
# parts, composed in one pass by `fev6.build_features_v6`.

sys.path.insert(0, f"{WORK_DIR}/code")

import fev6
import pipeline as P

X, Xt, y, _, _, meta = fev6.build_features_v6(
    VALIDATED_PARTS, level=3, families=FAMILIES)
assert meta["v6_parts"] == VALIDATED_PARTS
assert meta["families"] == FAMILIES
cat_cols = meta["cat_cols"]
print(f"features   : {meta['n_features']} (numeric {len(meta['num_cols'])}, "
      f"categorical {len(cat_cols)})")
print(f"families   : {FAMILIES}")
print(f"v6 parts   : {VALIDATED_PARTS}")
'''

RUNNER = '''# ------------------------------------------------------------------ member training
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

# the incumbent, the structural correction and the format-control blend are
# committed in the repository: copy them next to the GPU members so every
# later step reads one directory.
for tag in COMMITTED_MEMBERS:
    src = pathlib.Path(f"{WORK_DIR}/outputs/cv_{tag}.npz")
    assert src.exists(), f"missing committed member artefact: {src}"
    shutil.copy2(src, OUT / src.name)

MANIFEST = OUT / "run_manifest_r11.json"
done = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
done["_runtime"] = {"on_gpu": ON_GPU, "families": FAMILIES,
                    "validated_parts": VALIDATED_PARTS, "build": BUILD}
done["v6_decision"] = v6_decision
MANIFEST.write_text(json.dumps(done, indent=2))


def record(tag: str, score: float, seconds: float, extra: dict | None = None):
    """Record a job's score in the manifest.

    `score` is the board objective proxy comp = 0.6*LogLoss +
    0.4*(1-ROC-AUC), LOWER is better (round 11 reversed the objective; see
    `P.lb_metric` for the legacy diagnostic).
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


cat_params = json.loads(CAT_PARAMS_FILE.read_text())
xgb_params = json.loads(XGB_PARAMS_FILE.read_text())

# ---- members on the validated feature set, three seeds each ------------- #
if "cat_v6" in JOBS:
    for seed in SEEDS:
        train_cv(f"{CAT_TAG}_s{seed}",
                 lambda s, pp=dict(cat_params): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
                 FOLDS, seed, prepare=as_cat)
if "xgb_v6" in JOBS:
    for seed in SEEDS:
        train_cv(f"{XGB_TAG}_s{seed}",
                 lambda s, pp=dict(xgb_params): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
                 FOLDS, seed, prepare=as_num)

# ---- the temporal probe: leave-one-period-out --------------------------- #
if "cat_lopo" in JOBS:
    train_lopo("cat_lopo_r11_gpu",
               lambda s, pp=dict(cat_params): M.cat_gpu_fp(pp, cat_cols=cat_cols, seed=s),
               42, prepare=as_cat)
if "xgb_lopo" in JOBS:
    train_lopo("xgb_lopo_r11_gpu",
               lambda s, pp=dict(xgb_params): M.xgb_fp(pp, seed=s, gpu=ON_GPU),
               42, prepare=as_num)

# ---- the structural correction ------------------------------------------ #
# Committed in the repository and already copied above; retrained only if
# the artefact is missing (for example an older clone).  The rebuild keeps the
# prior label-free (the generator's published weights) and averages five
# LightGBM configurations over twenty seeds.
struct_file = OUT / f"cv_{STRUCT_TAG}.npz"
if not struct_file.exists():
    subprocess.run(
        [sys.executable, "code/structural_lgb.py",
         "--prior", "published",
         "--configs", "base", "leaves", "min_data", "lr01", "lr05",
         "--seeds", *[str(s) for s in STRUCT_SEEDS],
         "--tag", STRUCT_TAG, "--write"],
        cwd=WORK_DIR, check=True)
    shutil.copy2(pathlib.Path(f"{WORK_DIR}/outputs/cv_{STRUCT_TAG}.npz"),
                 struct_file)
    sub = pathlib.Path(f"{WORK_DIR}/submission_{STRUCT_TAG}.csv")
    if sub.exists():
        shutil.copy2(sub, OUT / sub.name)

# ---- seed averages ------------------------------------------------------ #
# A real average of three independent seeds is worth +0.0004..+0.0005 on a
# member; the recorded `*_multi_*` members are single models with a
# misleading name, so the averaging has to be done here.
groups = [f"{CAT_AVG}=" + ",".join(f"{CAT_TAG}_s{s}" for s in SEEDS),
          f"{XGB_AVG}=" + ",".join(f"{XGB_TAG}_s{s}" for s in SEEDS)]
subprocess.run([sys.executable, "code/seed_avg.py", "--dir", str(OUT),
                "--groups", *groups, "--write"], cwd=WORK_DIR, check=True)

print()
print(f"jobs done: {JOBS}")
'''

GATE = '''# ------------------------------------------------------------------ the exact ship gate
# Nested calibrated blend on seven fixed seeds and thirty fresh seeds:
#   * >= +0.001 normalised board gain on EVERY seed, under BOTH plausible
#     Log Loss normalisation denominators;
#   * positive simplex weight for the new member(s);
#   * no regression in either written component (Log Loss, ROC-AUC).
#
# The structural candidate is gated first: it is the known-good baseline, so
# a failure here means the runtime is not reproducing the local result and
# nothing else in this notebook should be trusted.

import subprocess


def run_gate(name: str, candidate: list[str]) -> dict:
    out_json = OUT / f"ship_gate_r11_{name}.json"
    cmd = [sys.executable, "code/ship_gate.py",
           "--extra-dir", str(OUT),
           "--incumbent", *INCUMBENT,
           "--candidate", *candidate,
           "--calibrate", "poly3",
           "--gate-seeds", *[str(s) for s in GATE_SEEDS],
           "--min-gain", str(MIN_GAIN),
           "--normalization-denominators", *NORMALIZATION_DENOMINATORS,
           "--out", str(out_json)]
    print(f"[gate]    {name}: {' '.join(candidate)}", flush=True)
    subprocess.run(cmd, cwd=WORK_DIR, check=False)
    return json.loads(out_json.read_text())


CANDIDATES = {
    "structural_alone": [STRUCT_TAG],
    "structural": [*INCUMBENT, STRUCT_TAG],
    "gpu_xgb": [*INCUMBENT, STRUCT_TAG, XGB_AVG],
    "gpu_cat": [*INCUMBENT, STRUCT_TAG, CAT_AVG],
    "gpu_both": [*INCUMBENT, STRUCT_TAG, XGB_AVG, CAT_AVG],
}

reports = {}
for name, candidate in CANDIDATES.items():
    reports[name] = run_gate(name, candidate)

assert reports["structural_alone"]["passed"], (
    "the committed structural member did not clear the gate on this "
    "runtime - the environment does not reproduce the local result, so "
    "nothing downstream can be trusted")
assert reports["structural"]["passed"], (
    "the committed structural blend did not clear the gate on this runtime")

passing = {n: r for n, r in reports.items() if r.get("passed")}
assert passing, "no candidate cleared the exact ship gate"

# every passing candidate clears the fixed gate, so the fresh seeds (which
# were not used to build any member) decide between them.
CHOSEN_NAME = max(passing, key=lambda n: passing[n]["mean_fresh_gain"])
CHOSEN = CANDIDATES[CHOSEN_NAME]
print()
for name, report in reports.items():
    print(f"  {name:10s} passed={report['passed']} "
          f"min_gate={report['minimum_gate_gain']:+.6f} "
          f"min_fresh={report['minimum_fresh_gain']:+.6f} "
          f"mean_fresh={report['mean_fresh_gain']:+.6f}")
print(f"chosen candidate: {CHOSEN_NAME} -> {CHOSEN}")

done = json.loads(MANIFEST.read_text())
done["gate_reports"] = {n: {k: v for k, v in r.items() if k != "gate_rows"
                            and k != "fresh_rows"} for n, r in reports.items()}
done["chosen_candidate"] = {"name": CHOSEN_NAME, "members": CHOSEN}
MANIFEST.write_text(json.dumps(done, indent=2))
'''

BLEND = '''# ------------------------------------------------------------------ final blend
# The gate judged `prob` + `poly3`; the shipped blend has to be produced by
# exactly that pipeline, so the combiner is forced rather than auto-selected.

BLEND_TAG = "r11_gpu_gated"

subprocess.run(
    [sys.executable, "code/blend_rmse.py",
     "--dir", str(OUT),
     "--runs", *CHOSEN,
     "--tag", BLEND_TAG,
     "--combiner", "prob",
     "--calibrate", "poly3",
     "--eval-shift", "test",
     "--write"],
    cwd=WORK_DIR, check=True)

for name in [f"cv_{BLEND_TAG}.npz", f"metrics_{BLEND_TAG}.json",
             f"submission_{BLEND_TAG}.csv"]:
    src = pathlib.Path(f"{WORK_DIR}/outputs/{name}")
    if not src.exists():
        src = pathlib.Path(f"{WORK_DIR}/{name}")
    if src.exists():
        shutil.copy2(src, OUT / name)

# ------------------------------------------------------------------ board files
# Four files, all in the official three-column schema with identical target
# columns:
#   format control     the retained calibrated incumbent, unchanged
#   structural alone   the structural member on its own (best out-of-fold on
#                      both written metrics: log loss 0.226639, AUC 0.922776)
#   gated candidate    the blend the exact gate cleared
#   spare              halfway between the format control and the member

import numpy as np
import pandas as pd

sys.path.insert(0, f"{WORK_DIR}/code")
import pipeline as P


def _test_of(tag: str) -> np.ndarray:
    z = np.load(OUT / f"cv_{tag}.npz")
    return z["test"].astype(float)


ids = ss["ID"].to_numpy()
format_control = _test_of("blend_gpu_r3_poly3")
structural_alone = _test_of(STRUCT_TAG)
gated = _test_of(BLEND_TAG)
spare = 0.5 * (format_control + structural_alone)

# the format control must be the retained private-slot file, bit for bit
ref = P.read_submission_targets(f"{WORK_DIR}/submission_blend_gpu_r3_poly3.csv")
assert np.array_equal(ref, format_control), (
    "the format control does not match the retained private slot")

# Tail clip, applied here and in code/stage_r11_submissions.py and nowhere
# else (the member artefacts stay unclipped: they feed the OOF metrics and the
# blends).  A row at p = 1 - 1e-16 that turns out negative costs 36.7 nats, so
# the clip removes an unbounded liability for 5e-4 nats per touched row.
TAIL_CLIP = 0.0005

for name, pred in [
    ("submission_r11_format_control.csv", format_control),
    ("submission_r11_structural_alone.csv", structural_alone),
    ("submission_r11_structural_gated.csv", gated),
    ("submission_r11_structural_spare.csv", spare),
]:
    moved = int(np.count_nonzero(
        pred != np.clip(pred, TAIL_CLIP, 1.0 - TAIL_CLIP)))
    if moved:
        print(f"tail clip moved {moved} row(s) in {name}")
    P.write_submission(ids, np.clip(pred, TAIL_CLIP, 1.0 - TAIL_CLIP),
                       OUT / name, sample_ids=ids)

subprocess.run(
    [sys.executable, "code/check_submission.py",
     str(OUT / "submission_r11_format_control.csv"),
     str(OUT / "submission_r11_structural_alone.csv"),
     str(OUT / "submission_r11_structural_gated.csv"),
     str(OUT / "submission_r11_structural_spare.csv")],
    cwd=WORK_DIR, check=True)

done = json.loads(MANIFEST.read_text())
done["board_files"] = [n for n in sorted(p.name for p in OUT.glob("submission_r11_*.csv"))]
done["blend_tag"] = BLEND_TAG
MANIFEST.write_text(json.dumps(done, indent=2))

print()
print(f"board files in {OUT}:")
for p in sorted(OUT.glob("submission_r11_*.csv")):
    print(f"  {p.name}")
'''

COLLECT = """## Collecting the results

Copy `MyDrive/zindi-financial-stress/out/` into the repository as
`outputs_gpu/` (the `cv_*.npz` files, the gate reports, the manifest and the
four submissions), then run the local checks.  The candidate to re-verify is
the one the gate chose, recorded in the manifest as
`chosen_candidate.members`; the command below assumes the `gpu_both` branch
(worst case: replace the candidate list with the manifest's).

```
.venv/bin/python code/ship_gate.py --extra-dir outputs_gpu \\
    --incumbent xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
    --candidate xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
               struct_lgb_pub_s20 cat_r11_gpu_avg3 xgb_r11_gpu_avg3 \\
    --calibrate poly3 --out outputs/ship_gate_r11_gpu.json
.venv/bin/python code/select_members.py --extra-dir outputs_gpu \\
    --calibrate poly3 --validate-seeds 13 21 101 202 303 404 505 \\
    --exact-gate-incumbent xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
    --exact-gate-candidate xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
               struct_lgb_pub_s20 cat_r11_gpu_avg3 xgb_r11_gpu_avg3 \\
    --out outputs/select_r11_gpu.json
.venv/bin/python code/check_submission.py submission_r11_format_control.csv \\
    submission_r11_structural_alone.csv submission_r11_structural_gated.csv \\
    submission_r11_structural_spare.csv
```

The ship gate is unchanged: positive blend weight, **>= +0.001** on all seven
fixed gate seeds (13/21/101/202/303/404/505) plus 30 fresh seeds, and no
regression on the written metric (Log Loss / ROC-AUC).  The thresholds are in
normalised board-score units, not `1 - RMSE` units and not the unnormalised
`comp` proxy.

The temporal probe (`cat_lopo_r11_gpu`, `xgb_lopo_r11_gpu`) is *not* a ship
candidate unless the gate passes it: it is a hypothesis test.  Its board
score answers whether the board's test really behaves like a future period.

The GPU round does **not** change the private slots by itself.  The retained
slots stay `submission_blend_gpu_r3_poly3.csv` (slot 1) and
`submission_blend_gpu_r3.csv` (slot 2) until the board confirms a candidate
that clears the gate; the four `submission_r11_*.csv` files are the board
candidates, and `code/check_submission.py` is the gate for each one.
"""


def build_cells() -> list[dict]:
    return [
        cell_md(MARKDOWN_HEAD),
        cell_code(SETTINGS),
        cell_code(CLONE),
        cell_code(DEPS),
        cell_code(DATA),
        cell_code(PREFLIGHT),
        cell_code(V6),
        cell_code(TUNE),
        cell_code(FEATURES),
        cell_code(RUNNER),
        cell_code(GATE),
        cell_code(BLEND),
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
