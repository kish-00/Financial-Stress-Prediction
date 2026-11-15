# Running the heavy models on Google Colab

The development machine has four cores and 7 GB of RAM. A tuned CatBoost
10-fold run takes **three hours** there, XGBoost is ~900 s per fold, and the
hyper-parameter searches that would fix the tuning mistakes we already found
are simply not affordable. Colab is where those run; the feature work, the
ablation harness and the final blending stay local.

## The handoff

| Step | Who | What happens |
|---|---|---|
| 1 | us | the notebook lives in this repository, on branch `v3`, and is generated so it cannot drift out of sync |
| 2 | you | open the notebook in Colab, switch the runtime to GPU, press *Run all* |
| 3 | us | the results come back in one Google Drive folder and the work continues locally |

No account access is shared. The repository is private, so the notebook clones
it with a **read-only, repo-scoped token** held as a Colab secret, and the
results come back through Google Drive — nothing is written to GitHub from
Colab and no write token is needed.

## Step 1 — the secret

The repository is private, so the notebook needs a token that can read **this
repository**. A token scoped to another project cannot clone it, even if it
is a fine-grained token with the same permissions.

* GitHub → Settings → Developer settings → Personal access tokens → Fine-grained
  tokens → `Contents: read` on `kish-00/Financial-Stress-Prediction` only
* Colab → the 🔑 **Secrets** panel → *Add a new secret* → name `GH_TOKEN`

Then grant the notebook access to the secret when asked (Colab asks once per
session).

## Step 2 — the runtime

1. **Runtime → Change runtime type → Hardware accelerator → GPU** (T4 on the
   free tier; if it is greyed out the notebook still runs, on CPU, with
   reduced iteration budgets — it just takes longer and does fewer searches).
2. Set the runtime shape to *standard*; no high-RAM runtime is needed, the data
   is 62 MB.

## Step 3 — open the notebook

The repository is private, so how you open it depends on whether Colab can
see your GitHub account.

**Upload (always works).** In Colab: **File → Open notebook → Upload**, then
pick `colab/run_colab.ipynb` from this repository on disk. It is 24 KB. You
can also drag the file onto a Colab notebook page.

**GitHub link (works once Colab is connected to your account).** Connect
Colab to GitHub — in the Open-notebook dialog, **GitHub tab → Connect to
GitHub** — and the private repositories you own appear in the picker. The
badge link then opens this notebook directly:

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kish-00/Financial-Stress-Prediction/blob/v3/colab/run_colab.ipynb)

Without that connection the link fails with `404 Not Found`: Colab's GitHub
browser queries GitHub anonymously, and GitHub does not tell anonymous
callers that a private repository exists.

Either way: press **Run all**. The probe cell prints what the runtime
actually got — GPU model, VRAM, RAM, disk — and the expected time for each job.

## Step 4 — collect the results

Everything is written to `MyDrive/zindi-financial-stress/out/`:

| file | what it is |
|---|---|
| `cv_<tag>.npz` | OOF and test predictions for each trained model |
| `submission_gpu_blend.csv` | the blend, ready for Zindi |
| `submission_gpu_single.csv` | the strongest single model, a second candidate |
| `run_manifest.json` | 1-RMSE and wall-clock time per job |
| `summary.json` | the combiner scores |

Download that folder into the repository as `outputs_gpu/` and the local work
picks it up: the GPU models are blended together with the 10-fold models already
trained locally and the candidate submissions are written from there.

## What the notebook trains

| job | model | budget | why it matters |
|---|---|---|---|
| `cat_gpu` | CatBoost GPU, 3 seeds × 10-fold | ~10 min per seed | the tuned CatBoost config is our best *ranking* model (AUC 0.91978) but costs 3 h per 10-fold locally |
| `xgb_gpu` | XGBoost GPU, 10-fold | ~10 min | the first genuinely decorrelated stack member |
| `mlp_gpu` | PyTorch MLP with embeddings, 3 seeds × 5-fold | ~15 min | the one model class never properly trained here (the sklearn MLP scored 0.707) |
| `tune_cat` | Optuna, CatBoost GPU, 40 trials | ~40 min | both local searches used a 60 % subsample and over-regularised; these use full data |
| `tune_xgb` | Optuna, XGBoost GPU, 60 trials | ~30 min | XGBoost has never been tuned on this data |
| `best_gpu` | full 10-fold on whatever the searches found | — | turns a search result into a usable model |
| `tfm` | TabICLv2 (classifier + regressor) and TabM, 10-fold | ~30–60 min | **different model families** — every other member is a GBDT and their residuals correlate at 0.986–0.995, so only a different inductive bias can clear the ship gate |

Two deliberate choices inside the notebook:

* **The MLP is trained to minimise squared error on the predicted probability**,
  not logloss. The leaderboard metric is `1 - RMSE`, so the loss matches the
  scoring rule instead of a different one.
* **Every job is resumable.** Each writes its own `.npz` to Drive as it
  finishes, and a re-run skips anything already there. If the session dies at
  hour nine, only the job in flight is lost.

### The `tfm` job in detail

`TabICLv2` is a tabular foundation model: it reads the training rows as
context and predicts in one forward pass, with frozen weights and **no
hyper-parameter search at all**. Its checkpoint downloads openly from
Hugging Face, which the challenge rules explicitly permit ("*You may use
pretrained models as long as they are openly available to everyone*").

Three members are trained, all at 10 folds on the same feature set as the
tree members:

| member | what |
|---|---|
| `tabicl_clf_k100_s42` | TabICLv2 classifier, top-100 columns by fold-local gain |
| `tabicl_reg_k100_s42` | TabICLv2 **regressor** — estimates the conditional mean, which is exactly what 1-RMSE scores |
| `tabm_clf_s42` | TabM classifier (parameter-efficient ensemble of MLPs), all features |

Two details that matter:

* **Top-100, not all 1442 columns.** TabICLv2 is pre-trained on 2–100
  columns and degrades beyond that. The ranking is fitted on the *training
  fold only*, so the CV numbers stay honest.
* **TabPFN is not here.** Its weights sit behind an account-gated licence
  (Prior Labs account + `TABPFN_TOKEN` API key) and the hosted API is a paid
  service; the challenge rules allow only tools that are available to
  everyone. `code/tfm.py` keeps the wrapper but refuses to run without a
  token and says why.

The new members write the same `cv_<tag>.npz` artefacts as the tree models,
so the local selection and blending run unchanged.

## Notes on the free tier

* **GPU access is not guaranteed.** The probe cell reports `RUNNING ON GPU` or
  `RUNNING ON CPU` after a warm-up call, so you always know which you got. The
  iteration budgets shrink automatically on CPU.
* **Sessions end.** At most 12 hours, and idle sessions are terminated. The
  per-job checkpointing makes that survivable.
* **No background execution.** The free tier cannot detach a run, so the
  notebook runs the pipeline in the foreground of a cell — that is why the jobs
  are ordered by value rather than by duration.
* **Disk is ephemeral.** Everything under `/content` dies with the session.
  Only the files written to `MyDrive/zindi-financial-stress/out/` survive, so
  the notebook writes there directly rather than downloading through the
  browser.

## Troubleshooting

**`these notebook cells are out of date (build '...', expected '...')`**

The browser tab is holding an older copy of the cells. Open the GitHub link in
a **new tab** and use that. The settings cell always prints which build it is
running. If the repository really is ahead, regenerate the notebook:

```bash
python colab/make_notebook.py
git add -A colab && git commit -m "colab: regenerate notebook" && git push
```

**`add a Colab secret named GH_TOKEN`**

The secret is missing or not granted for this session. Add it under the 🔑
panel and make sure the notebook's request is allowed.

**`clone failed`**

The token is wrong, expired, or not scoped to this repository. Colab masks
`userdata.get`, so a failed clone is almost always a permissions problem — the
token needs `Contents: read` on this specific repository.

**`RUNNING ON CPU` even though a GPU was selected**

Check with `!nvidia-smi`. The jobs complete anyway, with reduced iteration
budgets, but a GPU session is worth restarting if one can be had.

**CatBoost rejects its parameters on GPU**

`rsm` is not supported for every GPU objective and Ordered boosting is capped
by dataset size. The wrapper falls back to `Plain` with `rsm=1.0` instead of
failing the run, and reports which parameters it used in the model info.

**The session died part-way through**

Run the notebook again. Jobs already on Drive are skipped and the rest are
retrained.

## Regenerating the notebook

The notebook is generated so it stays consistent with the repository:

```bash
python colab/make_notebook.py     # writes run_colab.ipynb + notebook_build.txt
```

Commit both. The clone cell reads `colab/notebook_build.txt` from the cloned
repository and compares it with the `BUILD` stamped into the cells, which is how
a stale browser tab is caught. Bump `BUILD` in `make_notebook.py` whenever the
cells change.
