# Round 5 — new model families (TabICLv2, TabM)

## Why this round exists

Every member in the pool is a gradient-boosted tree variant (CatBoost, XGBoost,
LightGBM, HistGB). Their residuals correlate at **0.986–0.995**, which is why
rounds 3–4 could not clear the ship gate: no re-blend of near-identical models
produces a genuinely different prediction.

The diagnosed bottleneck is therefore **not** "find a better GBDT" but "find a
model with a different inductive bias". That is what this round searches for.

---

## 1. The read-up

Sources consulted (September–November 2026 state of the art):

| source | what it says | how it applies here |
|---|---|---|
| [TabICLv2](https://github.com/soda-inria/tabicl) (ICML 2026) | zero-shot tabular foundation model; beats *tuned and ensembled* XGBoost/CatBoost/LightGBM on ~80% of TabArena datasets, no hyper-parameter search. Pre-trained on **300–48K samples, 2–100 columns** | this dataset is 40K train rows — inside its pre-training range; 100 columns is a real constraint, hence the top-K selection |
| [TabArena](https://arxiv.org/html/2506.16791v4) (NeurIPS 2025) | post-hoc ensembling *across model families* advances the state of the art; DL models catch up to GBDTs under a larger budget | the blend is three GBDT flavours — cross-family ensembling is the missing axis |
| [BlockTabBench](https://engineering.block.xyz/blog/blocktabbench-evaluating-tabular-models-across-blocks-machine-learning-ecosystem) (Aug 2026) | at high label volume (~40K rows) **TabM overtakes** both XGBoost and TFMs; TFMs win when labels are scarce | we have 40K rows and 15% positives → the TabM regime |
| [Baesens et al., arXiv:2605.18147](https://arxiv.org/abs/2605.18147) (rev. Oct 2026) | 33 methods on 14 default-probability datasets: TabPFN-3 and TabICLv2 strongest on average, largest gains in small-sample and imbalanced settings | credit-risk-specific confirmation of the TFM approach |
| [TabM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf) | one network imitating a k-member MLP ensemble; best tabular DL on 46 datasets | explains why the old MLP member scored 0.7167: it was a *plain* MLP, not the tuned recipe |
| [Qlik, "Five Things 2026 Changed"](https://www.qlik.com/blog/results-for-tabular-machine-learning) | TFMs fall behind on temporal/grouped splits and >100K rows | the caveat does not apply: adversarial validation showed train/test are i.i.d. (AUC 0.5057) |

**The one caveat that does apply** is documented in the TabArena stress test:
TFMs degrade badly beyond their pre-training column range. That is why the
members select the top-K columns instead of feeding all 1442.

---

## 2. Rules audit (done before any code was written)

The competition rules were read in full. The decisive clauses:

| rule | consequence |
|---|---|
| *"The solution must use publicly-available, open-source packages only."* | `tabicl` and `pytabkit` are pip-installable and open source ✅ |
| *"You may use pretrained models as long as they are openly available to everyone."* | the TabICLv2 checkpoint downloads openly from Hugging Face — this clause is what makes the TFM member legal ✅ |
| *"You may use only the datasets provided for this challenge."* | only `Train.csv` / `Test.csv` are used; no synthetic pretraining data is touched ✅ |
| *"Automated machine learning tools such as automl are not permitted."* | every model is fitted explicitly; no AutoML framework ✅ |
| *"You may only use tools available to everyone i.e. no paid services or free trials that require a credit card."* | ⚠️ **this is what removed TabPFN** — see below |
| *"do not set thresholds (or round your probabilities)"* | unchanged ✅ |
| *"Always set the seed."* | every member takes `random_state`; the checkpoint version and package versions are recorded in `metrics_<tag>.json` ✅ |
| *"A requirements file with all packages and versions used."* | `requirements.txt` extended with the new packages ✅ |

### TabPFN was dropped — and it is worth knowing why

TabPFN was the strongest-looking candidate in the read-up (TabPFN-3.5 accepts
1M rows × 20K features). The local API contract test hit this:

```
tabpfn.errors.TabPFNLicenseError: TabPFN requires a one-time license acceptance
to download model weights for local inference.
  1. Open https://ux.priorlabs.ai in a browser and log in (or register)
  2. Accept the license on the Licenses tab
  3. Copy your API Key from https://ux.priorlabs.ai/account
  4. export TABPFN_TOKEN="<your-api-key>"
```

The weights are behind an **account-gated licence**. Combined with the hosted
TabPFN API (also gated, and a "service"), that conflicts with *"tools
available to everyone"*. So:

* TabPFN is **not** used for this competition;
* the wrapper stays in `code/tfm.py` but refuses to run without a token and
  explains why, so the decision is auditable rather than invisible;
* `tabpfn` is **not** in `requirements.txt`.

TabICLv2 has no such gate: its checkpoint downloads from Hugging Face without
an account. That, plus the permissive licence and open pre-training code, is
why it is the primary member.

---

## 3. What was built

| file | what |
|---|---|
| `code/tfm.py` | the three member families as `fit_predict` wrappers for `pipeline.run_cv`: `tabicl_fp`, `tabpfn_fp` (blocked), `tabm_fp`, plus `rank_features` |
| `code/tfm_members.py` | driver: builds the feature set, runs the CV, writes `cv_<tag>.npz` + `metrics_<tag>.json` in the standard format |
| `code/test_tfm_members.py` | fast API-contract test (synthetic data, no GPU, ~2 min) |
| `code/select_members.py` | **changed**: new `--min-solo` flag (see below) |
| `colab/make_notebook.py` | new `tfm` job + TFM cell (`--max-context`, regress-first, elapsed guard) + tier-3 kaggle dataset download; the round-5 TFM run reached BUILD `2026-11-15.7` |

### Feature selection is fold-local

The members that need fewer columns (TabICL) rank the columns by LightGBM
gain importance **fitted on the training fold only** — never on the validation
or test rows — and keep the top-K. The CV numbers therefore stay honest.

### Why `select_members.py` needed a change

The pool filter dropped any member whose solo score was more than 0.005 below
the pool best. That premise ("a member 0.005 below the best cannot earn its
place") was true when every member was a GBDT with 0.99-correlated residuals.
A *decorrelated* member can be weaker on its own and still add real value, so
the filter now has a `--min-solo` flag (default 0.005 — existing behaviour is
unchanged) and the TFM-inclusive search widens it.

---

## 4. How to run

### On Colab (GPU — the real run)

The notebook has a new `tfm` job. Open `colab/run_colab.ipynb`, set the
runtime to **GPU**, run all, then download `MyDrive/zindi-financial-stress/out/`
into the repo as `outputs_gpu/`.

The notebook trains, at 10 folds:

| member | what |
|---|---|
| `tabicl_clf_k100_s42` | TabICLv2 classifier, top-100 columns, 8 ensemble members |
| `tabicl_reg_k100_s42` | TabICLv2 **regressor** — estimates the conditional mean, which is exactly what 1-RMSE scores |
| `tabm_clf_s42` | TabM classifier, all features |

> TabICLv2 needs a GPU at this scale. On CPU it is O(n² + nm²) and the dev box
> (4 cores / 7 GB) is not the place to run it.

### Locally (smoke test)

```bash
# contract test, no competition data, no GPU
.venv/bin/python code/test_tfm_members.py

# a small end-to-end run (subsample + 2 folds)
.venv/bin/python code/tfm_members.py --model tabicl --task classify \
    --top-k 50 --rows 2000 --folds 2 --tag smoke_tabicl
```

---

## 5. How the result is judged

Same discipline as every earlier round — the member search is the arbiter,
not the public board:

```bash
cp outputs_gpu/cv_*.npz outputs/
.venv/bin/python code/select_members.py --extra-dir outputs_gpu \
    --min-solo 0.02 \
    --validate-seeds 13 21 101 202 303 404 505 \
    --out outputs/member_selection_tfm.json
.venv/bin/python code/blend_rmse.py --runs <selected> --tag blend_tfm --write
.venv/bin/python code/check_submission.py submission_blend_tfm.csv
```

**Ship gate (unchanged):** beat the round-3 nested 1-RMSE of **0.73719** on
*all seven* validation splits. The stricter `>0.73746` gate stays unreachable
by the existing members, so it is not the bar.

Two things to watch when reading the result:

1. **A TFM member may be weaker solo and still win the blend.** Judge it on
   the nested blend score, not on its solo score. This is the whole point of
   the round.
2. **The public leaderboard is not the judge.** The public split is ~30% of
   the test set, so its noise (±0.001–0.002) is the same size as the effect
   being measured. The seven-split nested CV is the only reliable signal.

### One deliberate hedge

The rules describe the metric as `0.6·LogLoss + 0.4·ROC-AUC`, while the
live board has been reverse-engineered (README, "Metric correction") to
`1 − RMSE`. The rules also say *"Before the end of the challenge you need to
choose 2 submissions to be judged on for the private leaderboard"*. If the
private scorer turns out to follow the written description, a submission
tuned purely for RMSE is not optimal for it. Cheap insurance: keep one
candidate that is best under the **written** metric (logloss + AUC) alongside
the RMSE-optimal one, and select both deliberately rather than taking the top
two public scores. Only worth doing if the logloss-optimised candidate is
within ~0.0005 on RMSE.

---

## 6. Results

*The GPU run landed on **Kaggle** (`kinuthiawachira/zindi-round-5-tfm`, BUILD
`2026-11-15.7`), not Colab: the Kaggle secrets service was down so the private
clone was dead, and the attached-dataset mount was flaky, so `CLONE_KAGGLE`
gained a third source — download the public `zindi-repo` snapshot with the
kaggle CLI that ships authenticated in the image (see the source cell). TabM
was kept off the Kaggle run and was not attempted this round.*

| member | solo 1-RMSE | solo AUC | residual corr. vs best member | nested blend (7 splits) |
|---|---|---|---|---|
| `tabicl_clf_k100_s42` | 0.72963 | 0.90983 | 0.9735 | not selected (≈0 blend weight) |
| `tabicl_reg_k100_s42` | 0.72932 | 0.90977 | 0.9718 | not selected (≈0 blend weight) |
| `tabm_clf_s42` | — | — | — | not run (deferred; kept off the Kaggle run) |

**The decorrelation hypothesis was directionally right, but too small to ship.**
TabICL's residuals correlate **0.972 / 0.974** with the best GBDT
(`xgb_tuned_gpu_multi_s1337`), versus **0.991 / 0.994** among the incumbent
GBDTs themselves — a real, different inductive bias, roughly the amount the
round hoped for. But at this budget (top-100 columns, max-context 20 000, single
seed 42, 8 estimators) TabICL is ~0.007 weaker solo, and that deficit outweighs
the decorrelation gain: the simplex combiner assigns it ≈0 weight, so
`incumbent-3 + TabICL` reproduces the incumbent blend score to **five decimals
on all seven splits**.

**Ship gate: NOT cleared.** Greedy forward selection returns the incumbent three
(`xgb_tuned_gpu_multi_s1337; cat_tuned_f10; cat_tuned_gpu_r3_c6000_s42`, mean
nested 1-RMSE **0.73719**); no TabICL-inclusive blend *strictly* beats it on all
seven splits, and a tie is not a beat. The incumbent stays the shipped candidate
(`submission_blend_gpu_r3.csv`, 0.73719). The members are recorded in
`outputs_gpu_tfm/` and the selection in `outputs/member_selection_tfm.json`.

---

## 7. Round 6 — recalibration of the shipped blend

Round 5 asked whether a *new model* could beat the incumbent blend. Round 6
asked a different question: the blend is already the best achievable combination
of those three members, but is what it predicts quite the probability the board
scores? It is not, and the residual distortion is worth more than every re-blend
attempted so far.

### The recipe

`code/blend_rmse.py --calibrate poly3_mean`:

1. fit the simplex weights on all OOF rows — the blend's base `Pm @ w`
2. fit a degree-3 polynomial of the label on that base
3. apply the polynomial to the test base `Pt @ w`
4. shift so the test predictions' mean equals the training base rate (0.15)
5. clip to [5e-4, 1-5e-4]

Step 2 is the only place this can leak. `BR.nested_calibrated_oof` therefore
fits the polynomial on an **inner** 5-fold of the outer training fold, so the
base the polynomial sees is out-of-fold with respect to the blend weights too.
Fitting it on the in-sample base gives the same five decimals and is *not*
equivalent: the same rows decide the shape of the map that then scores them.
Step 4 is a one-parameter affine stage that removes the mean drift the
polynomial cannot see — it is centred on the rows it was fitted on, not on the
rows it is applied to.

### The estimate

Honest, leak-free, on the three incumbent members. Higher is better:

| stage | nested 1-RMSE (mean, 7 splits) | min margin vs the gate |
|---|---|---|
| incumbent blend (prob) | 0.737187 | fails 3/7 |
| + degree-3 polynomial | 0.737223 | +0.000023 |
| **+ polynomial + recenter** | **0.737239** | **+0.000027** |

Two things worth stating plainly:

- **The gate thresholds are the incumbent's own scores rounded up**, so the
  incumbent itself fails 3 of the 7 (`0.7371964 < 0.73720` at seed 303, and
  likewise at 404 and 505). The gate demands a beat, not a tie — the same
  reading that stopped round 5.
- **Robustness.** At 10 folds the gate clears 7/7 with min margin **+0.000035**.
  On 52 fresh seeds (1000–1051) the calibrated blend beats the incumbent on
  **52/52 paired seeds**, mean delta **+0.000051**, worst delta **+0.000001** —
  never a loss. Plain `poly3` is itself beaten by `poly3_mean` on 52/52.

Full-data fit: simplex weights `[0.406754, 0.384011, 0.209235]`, polynomial
`[0.278007, -0.369040, 1.128614, -0.005523]`, OOF 1-RMSE applied to the same
rows **0.737293** (0.737219 without calibration), test mean 0.1503.

### Uploaded and verified — but the public board can't distinguish them

Both variants were uploaded (`_cal` and `_poly3`), then **downloaded back and
compared numerically against the repo copies before any score was believed** —
byte-identical in both cases, so the file↔score mapping was not in doubt.

| submission | public | OOF (nested) | offset |
|---|---|---|---|
| `submission_blend_gpu_r3_poly3.csv` | 0.737930402 | 0.737207 | +0.000723 |
| `submission_blend_gpu_r3_cal.csv` | 0.737074009 | 0.737229 | **−0.000155** |
| `submission_blend_gpu_r3.csv` (incumbent) | 0.737806961 | 0.737190 | +0.000617 |
| `submission_v6blend.csv` | 0.737670662 | 0.736978 | +0.000692 |

The two new files differ only by a constant shift (max 0.003334, mean
0.002882). That shift can move 1-RMSE by at most ~0.0001 on any row subset —
matching the observed 0.000856 gap would need a test base rate of **0.2404**,
not 0.15, and over 400 simulated random half-samples the largest gap the files
can produce is **0.000085**.

> **Corrected in round 10.** The conclusion drawn here — that the public split
> is re-drawn per submission, so the board's resolution is ~0.0016 and it
> cannot arbitrate a +0.000051 effect — is **false**. Re-submitting a file
> reproduces its score exactly, so the split is fixed. The board did
> arbitrate the +0.000051 effect, and it ruled against the recentering stage:
> the stage's shift is +0.000000 on the training rows (a no-op, so the gate
> never measured it) and −0.003334 on the test rows. Round 11 then falsified
> the round-10 reading of the board's response to the submission's mean (it is
> the log-loss response, and the implied Log Loss normalisation denominator is
> 0.576–0.638). See `docs/CLOSED_LEADS.md` §13.

**Private slots (as decided in round 10): `_poly3` + the incumbent** — not
`_cal` + `_poly3`. `_poly3` is the best-measured file on the board
(0.737930402) and the only one of the four that beat the incumbent; `_cal`
scored 0.737074009 and its stage is negative once it is actually evaluated.

### Why `v6blend` drops out

Both scales agree, so swapping `submission_v6blend.csv` out of slot #2 is free
(identical procedure, seed 7, 5-fold nested, prob combiner):

| candidate | 1-RMSE | written 0.6·LL + 0.4·AUC |
|---|---|---|
| `blend_gpu_r3_cal` (new) | 0.737229 | 0.506153 |
| `blend_gpu_r3_poly3` (new) | 0.737207 | 0.506100 |
| `blend_gpu_r3` (incumbent) | 0.737190 | 0.506523 |
| `v6blend` (slot #2 today) | 0.736978 | 0.506682 |

`v6blend` is worse than both new candidates on both metrics, so its slot is the
one to give up. This is the table that decides the swap; the table above is the
one that says which two of the three survivors to prefer, and it says they are
effectively tied on the metric that matters.

### How to run it

```bash
.venv/bin/python code/select_members.py \
    --min-solo 0.02 --max-members 3 \
    --validate-seeds 13 21 101 202 303 404 505 \
    --calibrate poly3_mean \
    --incumbent "xgb_tuned_gpu_multi_s1337;cat_tuned_f10;cat_tuned_gpu_r3_c6000_s42" \
    --out outputs/member_selection_cal.json
.venv/bin/python code/blend_rmse.py \
    --runs xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \
    --tag blend_gpu_r3_cal --write --calibrate poly3_mean
.venv/bin/python code/check_submission.py submission_blend_gpu_r3_cal.csv
```

`select_members.py` now checks the fixed per-seed bar itself (`GATE_SEEDS` /
`GATE_THRESHOLDS`), prints PASS/FAIL per seed and exits non-zero when any seed
fails — one failing seed means no ship, as a rule rather than as an intention.

The candidate is written, committed, and — with the user's approval — uploaded
(see below for the public scores and why they were not believed until they were
verified).

---

## 8. Round 6 GPU — TabM / RealMLP, the strength half of the same lever

§7 bought margin by recalibrating a blend that could not be improved. §8 goes
after the only lever left on the frontier: a genuinely different **inductive
bias**. The decorrelation hypothesis that round 5 half-validated is measurable
here (`docs/CLOSED_LEADS.md` §9), and it is not about correlation alone:

    rho vs blend | solo for any weight | solo for gain >= +0.001
    0.9734 (TabICL reg) | 0.7325      | 0.7367
    0.9352              | 0.7253      | 0.7326
    0.9303              | 0.7244      | 0.7320
    0.9160              | 0.7215      | 0.7299
    0.9043 (mlp_v3 rho) | 0.7193      | 0.7282

TabICL had the correlation (0.973) but not the strength, so it earned zero
weight and cost nothing. The pool's own MLPs have the MLP-family correlation
(0.904–0.935) but ~0.015 too little strength. What is missing is a *trained*
model at MLP-family correlation **and** decent solo — which is what TabM and
RealMLP are for.

### Configuration

| member | model | task | top-k | folds | cap |
|---|---|---|---|---|---|
| `tabm_reg_s42` | TabM_D | **regress** | 100 | 5 | `n_epochs=12, patience=6, batch_size=1024` |
| `realmlp_reg_s42` | RealMLP_TD | **regress** | 100 | 5 | none (defaults to 256) |

- **Both regress.** 1-RMSE scores the conditional mean; the regressor is the
  metric-aligned learner. A classifier would only serve the written metric.
- **TabM is capped.** Its constructor defaults to `n_epochs=1e9` bounded only
  by patience-16 early stopping, which is unbounded in practice: measured at
  ~108 s/epoch for 8k rows on 4 CPU cores, so 40k rows × 10 folds could eat the
  whole weekly quota in a single member. `tfm_members.py` writes its npz only
  after every fold, so a quota kill loses the member outright — there is no
  partial artefact to recover. `n_epochs=12` with `batch_size=1024` buys the
  speed back and bounds the worst case.
- **5 folds, not 10**, for the same reason: a valid OOF on all 40000 rows at
  half the cost, and the fold penalty is small next to the GPU-quota risk.
- **Order matters** because `TFM_LATE_START_S` gates only members after index
  0: member 0 always runs and lands, so it carries the member most likely to
  help.

### Acceptance — decided before the GPU hours were spent

```bash
.venv/bin/python code/eval_new_members.py \
    --incumbent "xgb_tuned_gpu_multi_s1337;cat_tuned_f10;cat_tuned_gpu_r3_c6000_s42" \
    --members tabm_reg_s42 realmlp_reg_s42 --extra-dir outputs_gpu_tfm
```

A member **ships** only if it (a) earns positive simplex weight on the real
4-member fit, (b) adds **≥ +0.001** over the *calibrated incumbent* on the
seven gate seeds, and (c) keeps all seven seeds above
`GATE_THRESHOLDS`. Clearing the fixed thresholds alone is not enough — the
calibration already clears them without any new member. Nothing in the current
pool clears (b) (best non-incumbent: +0.000026), so the bar is a real one.

If neither member clears, the incumbent-plus-calibration candidate stays the
ship and the next GPU round goes on *strength* rather than more members — a
member at MLP-family rho needs solo ≈ 0.732 for +0.001, which is the shortest
honest bar on the frontier.

### Result — the round failed, and the failure is the finding

Both members trained on one Kaggle kernel (`kinuthiawachira/zindi-round-6-tfm`,
BUILD `2026-11-16.1`) in 37 minutes of GPU: TabM 392 s, RealMLP 1490 s. The
epoch cap held and no member was lost.

| member | solo | rho vs blend | weight | verdict |
|---|---|---|---|---|
| `tabm_reg_k100_s42` | 0.73011 | 0.9763 | 0.0000 | **BLOCKED** |
| `realmlp_reg_k100_s42` | 0.72780 | 0.9691 | 0.0000 | **BLOCKED** |

TabM is the strongest non-GBDT member the pool has ever had — the previous best
MLP-family solo was 0.71769, so this is +0.0124 — and it still earns zero
weight, because at rho 0.9763 it needs solo ≈ 0.7371.

**The reason is structural, not incidental.** Decorrelation is a *consequence
of weakness*: across 100 members, `corr(solo, rho) = +0.9959` and a quadratic
fit gives **R² = 0.9990**. A member must sit 0.012–0.043 *below* that curve in
rho to be worth +0.001, and the best break any member has ever achieved is
**0.0028**. So the "add a decorrelated model" lever is closed with evidence
rather than with a failed attempt — and it explains rounds 3, 4 and 5 with one
mechanism. The full analysis is in `docs/CLOSED_LEADS.md` §9.

**Consequence:** no further GPU spend on adding members. The levers that still
pay do not add a model: recalibration (§7) and a richer combiner. A 12-family
calibration sweep on fresh seeds confirmed §7 is saturated — `poly3 + recenter`
(0.737228) beats poly4 (0.737221), poly5 (0.737208), 40-bin binned isotonic
(0.737120), 20-bin (0.736979) and plain isotonic (0.736916, which fails the
gate 0/7 and loses 52/52). Per-segment simplex weights gained +0.000057
*in-sample*, i.e. nothing honest. The residual miscalibration is genuinely a
smooth 4-parameter phenomenon.

The members are recorded in `outputs_gpu_tfm/` and the kernel log in
`outputs_gpu_tfm/zindi-round-6-tfm.log`.

---

## 9. Round 7a — recalibration-aware combiner selection

The last unresolved local lever was the "richer combiner". One thing was
blocking it: `code/blend_rmse.py` selected the combiner **before** calibration,
even when the calibrated blend was the artefact that shipped.

### What changed

- `code/blend_rmse.py`
  - `choose_combiner_for_pipeline()` separates raw selection from the pipeline
    that actually ships.
  - `--selection-stage calibrated` is now the default.
  - `--selection-stage raw` preserves the old behaviour for A/B comparison.
  - metrics now record the selection stage and every calibrated candidate.
- `code/eval_combiners.py`
  - reusable local harness for paired combiner evaluation.
  - scores `prob`, `logit`, `lin` on identical outer folds, with optional GBM.
  - reports the written metric and the robust-combiner selection counts.
- `code/test_blend_selection.py`
  - pins down calibrated selection, raw fallback, explicit override, and the
    missing-scores guard.
  - pins the real measured result: the tiny calibrated logit gain must not
    bypass the default robust-combiner margin.

### Result

Members: `xgb_tuned_gpu_multi_s1337`, `cat_tuned_f10`,
`cat_tuned_gpu_r3_c6000_s42`.

| combiner | mean 1-RMSE | written metric | vs simplex |
|---|---:|---:|---:|
| `prob` + `poly3_mean` | 0.737238603 | 0.169923466 | control |
| `logit` + `poly3_mean` | 0.737254153 | 0.169908545 | **+0.000015550** |
| `lin` + `poly3_mean` | 0.737238291 | 0.169924318 | −0.000000312 |

On the seven gate seeds, logit beats the calibrated simplex **7/7**
(`+0.000014608` to `+0.000017583`).

On 27 paired seeds — the same 7 gate seeds plus 20 fresh seeds
(`1000–1019`) — logit still wins **27/27**, with mean gain
**+0.000015291** and minimum **+0.000010276**. The `lin` unconstrained
variant is a wash: 13/27 wins and mean **−0.000000123**.

### Verdict

The calibrated-pipeline selection bug is fixed, but the richer combiner is
**not worth a submission change**:

- the calibrated `logit` gain is real, highly consistent, and larger than the
  pair-wise RMSE noise the nested harness can resolve;
- it is **+0.000015**, not the **+0.00005** material-gain bar set before the
  experiment;
- the default robust-combiner rule therefore keeps `prob` on **27/27** seeds.

**Recommendation:** treat the local combiner lever as **closed for practical
purposes**: a future candidate must first clear the calibrated-stage
consistency check and then reach the material-gain bar, not merely win a
paired comparison.

> **Superseded in round 11.** The private slots are now
> `submission_blend_gpu_r3_poly3.csv` (slot 1) and
> `submission_blend_gpu_r3.csv` (slot 2); `_cal` and
> `submission_r9_logit_p3m.csv` are retired as ship candidates.

Artifacts:
- `outputs/combiner_eval_round7a_gate.json`
- `outputs/combiner_eval_round7a_gate_fresh20.json`
