# Target B — published July 2026 Zindi financial-stress solutions

**Assessment date:** 2026-11-28  
**Target B question:** can a winner's or runner-up's published July 2026 artefact provide a mechanism that transfers to the October 2026 competition?  
**Authoritative plan:** `/home/kish/.opencode/plan/round-13-winner-recon.md` (§2 gates, §3.2 Target B, §9 risks)  
**Evidence root:** `/tmp/opencode/round13/B/`  
**Complete evidence manifest:** `/tmp/opencode/round13/B/SHA256SUMS.txt`  
**Manifest SHA-256:** `d6bedc3f3ea00ec8435426bbb74d710864fe1b563592ea5d82757767a73410b3`

---

## 1. Verdict

**Target B is a negative result.** No published solution artefact, notebook, or write-up was found for the July Starter Track's final winner (`hassanql`) or private runner-up (`AlexanderPfefferle`). Consequently:

- **G0 fails:** there is no winner/runner-up artefact URL, commit SHA, or per-file SHA-256.
- **G1 fails:** there is no published winner/runner-up OOF protocol/vector or solution artefact to reproduce.
- **G2 fails:** no mechanism family is known. Under the plan's rule that a missing transfer ratio is treated as zero, the **family transfer ratio is `0`** and the **predicted board gain is `0`**, below the required `+2.0e-4`.
- **G3 fails:** there is no winner/runner-up mechanism to implement.
- **G4 was not reached:** no board probe was justified or made.

A leaderboard score is not a mechanism. Nothing in this report infers a model, feature family, calibration method, or validation protocol from the winner's score.

**Decision effect: none.** No Target B source changed the October board, submission slots, promotion decisions, feature set, model, calibration, ship gate, or any other decision. No **Target B** repository edit, submission, commit, push, or GPU work occurred; unrelated pre-existing working-tree changes from other round-13 work were left untouched.

---

## 2. Scope and evidentiary standard

### 2.1 What counts as a qualifying Target B source

A source could inform October only if it supplied all of the following:

1. a **published artefact** belonging to the July 2026 winner or runner-up;
2. a resolvable **URL and commit SHA**;
3. **per-file SHA-256** hashes of the inspected artefact;
4. a sufficiently explicit **mechanism** and validation protocol to reproduce;
5. enough evidence to establish that it is the relevant July edition rather than another edition.

The July competition rules recovered in the participation metadata say that the top 10 are requested to submit code for review and that the first three must submit winning code for verification. That makes it especially important not to mistake an ordinary public repository for an official winner artefact.

### 2.2 Stop instruction and meaning of “exhaustive”

Broad searching was stopped when the finalisation instruction arrived. This report uses only findings already obtained. Its completeness is therefore **exhaustive with respect to the checked surfaces and recorded calls**, not a proof that no artefact exists anywhere on the internet. Every checked query and endpoint is inventoried in Appendix A and in the hash-pinned `web-surface-query-inventory.md`.

One explicit scope boundary is preserved: the Zindi profile of runner-up `AlexanderPfefferle` links `https://github.com/AlexanderPfefferle`, but that linked profile was **not opened before the stop instruction**. This report does not claim that surface was checked.

### 2.3 No reproduction claim

No training was run and no GPU was used. Published OOF/validation values in candidate repositories are reported as **publisher-reported evidence only**. This assessment makes **no claim that any July metric was reproduced locally**.

---

## 3. Edition identity: July Starter Track is not the main competition

The authoritative Target B edition recovered from Zindi's per-user participation response is:

| field | recovered value |
|---|---|
| competition id | `financial-stress-prediction-challenge-2026-07-01` |
| title | **Financial Stress Prediction Challenge - July Starter Track** |
| subtitle | Can you use mobile money transactions to spot early signs of financial hardship? |
| start | `2026-06-30T22:00:00.000Z` (1 July 2026 in South Africa) |
| end | `2026-09-27T21:59:00.000Z` (28 September 2026 in South Africa) |
| reward | `$300 USD` |
| state | `open=false`, `show_ranks=true`, `sealed=false` |
| embedded counters | `participations_count=333`, `leaderboard_participations_count=268`, `max_rank=261` |

The competition-filtered user inventory exposed **351 usernames** (`total_count=351`). That is an inventory endpoint count and is not silently equated with 351 ranked submissions; the embedded competition counters and the per-user records are kept separate in the evidence.

### 3.1 Explicit edition separation

- **Target B / July Starter Track:** `financial-stress-prediction-challenge-2026-07-01` — the edition assessed here.
- **Distinct main competition:** `financial-stress-prediction` — a separate slug. Its rendered page, API routes, and candidate artefacts were used only to check or exclude cross-edition contamination.
- Other slugs checked only to avoid misattribution included `financial-stress-prediction-challenge-2026-08-01`, `financial-stress-prediction-challenge-2026-09-01`, and `financial-stress-prediction-challenge-2026-10-09`.
- `taiki34/financial-stress-prediction-study` explicitly identifies the **AI4EAC Liquidity Stress Early Warning Challenge** and a 12th-place finish. It is a different challenge and was excluded from Target B.

---

## 4. Recovered final board

Zindi's direct closed-competition competition/participation/leaderboard/discussion routes returned empty or 404 responses. The final board was nevertheless recovered through the competition-filtered user inventory plus per-user participation responses. Those records expose absolute public/private ranks, scores, rubric values, teams, and submission timestamps.

### 4.1 Top six by final private rank

| private rank | handle | public rank | public score | private score | public LL / AUC | private LL / AUC | private submission time (UTC) |
|---:|---|---:|---:|---:|---|---|---|
| **1** | **`hassanql`** | **1** | **0.741927809** | **0.733687253** | 0.225767739 / 0.923981893 | 0.231807116 / 0.918605824 | 2026-09-27 21:16:41.244 |
| **2** | **`AlexanderPfefferle`** | 6 | 0.739544019 | 0.733221168 | 0.227518315 / 0.922435633 | 0.232283371 / 0.918641252 | 2026-09-27 20:18:40.326 |
| 3 | `PIO` | 2 | 0.740271433 | 0.733208465 | 0.227063980 / 0.923108787 | 0.233144821 / 0.917946218 | 2026-09-26 14:42:15.086 |
| 4 | `msugh` | 5 | 0.739769618 | 0.733205027 | 0.227388735 / 0.922672960 | 0.232287194 / 0.918610537 | 2026-09-27 20:31:03.839 |
| 5 | `rudolfstaline` | 3 | 0.739939132 | 0.732655574 | 0.227335131 / 0.922961607 | 0.232668808 / 0.918198959 | 2026-09-27 21:52:26.440 |
| 6 | `Nessrine` | 4 | 0.739837639 | 0.732555996 | 0.227349551 / 0.922744226 | 0.232782576 / 0.918236823 | 2026-09-27 20:10:00.706 |

This resolves the terminology precisely:

- **winner:** `hassanql`;
- **private runner-up:** `AlexanderPfefferle`;
- **public runner-up:** `PIO`.

`AlexanderPfefferle` was sixth publicly but second privately; treating the public leaderboard as the winner list would have selected the wrong runner-up.

### 4.2 Sweep completeness and rate limiting

All 351 inventory usernames were requested through `/v1/users/<username>/participations`:

- 196 responses contained a matching July participation record;
- 40 requests succeeded but contained no matching July record;
- 115 requests were rate-limited with HTTP 429.

The complete top six were recovered successfully, including both final winner and private runner-up. The sweep therefore establishes the required top-handle evidence despite partial rate limiting in the tail.

---

## 5. Winner and runner-up artefact search

### 5.1 Winner `hassanql`

Recovered public profile facts:

- handle `hassanql`, profile created `2026-07-26T15:29:14.939Z`;
- `count_of_discussions=4`, but no discussion authored by this account was found in the checked discussion response;
- `social_affiliations=[]` and `bio_text=null`: no public GitHub, LinkedIn, or personal-site link;
- July private rank 1 with private score 0.733687253 and the rubric in §4.1.

Checked follow-up surfaces:

- GitHub repository searches using the exact slug, July Starter Track, the target column, winner/place/rank/score terms, and the username;
- Zindi user-discussion and certificate routes;
- exact-slug Wayback/CDX surfaces.

No solution artefact or write-up was found. The certificate endpoint returned 404; that is not treated as evidence of absence of a certificate or artefact, only as absence of a usable certificate response.

### 5.2 Private runner-up `AlexanderPfefferle`

Recovered public profile facts:

- handle `AlexanderPfefferle`, profile created `2023-10-10T23:41:40.023Z`;
- public links:
  - GitHub: `https://github.com/AlexanderPfefferle`
  - LinkedIn: `https://www.linkedin.com/in/alexander-pfefferle`
  - bio/site: `https://alexanderpfefferle.com/`
- `count_of_discussions=0`;
- July private rank 2 with private score 0.733221168 and the rubric in §4.1.

No published solution was found in the checked search index, discussion, certificate, GitHub-search, or archive surfaces. The linked GitHub profile was not opened before the stop instruction, so this report does not assert that it has or does not have a relevant repository.

### 5.3 Remaining top handles

`PIO`, `msugh`, `rudolfstaline`, and `Nessrine` had no linked social affiliation in their recovered profiles. Their profile/discussion/certificate checks produced no solution write-up. The public runner-up `PIO` therefore does not supply a missing mechanism either.

### 5.4 Conclusion for the required handles

For both `hassanql` and `AlexanderPfefferle`, the required triple

> **artefact URL + commit SHA + per-file SHA-256**

does not exist in the recovered evidence. Their leaderboard rows are identity/rank evidence only; they are not artefact provenance and do not reveal a mechanism.

---

## 6. Candidate artefacts inspected

### 6.1 Qualifying-candidate table

| candidate | URL and commit | edition evidence | board evidence | mechanism | provenance / reproduction | disposition and decision effect |
|---|---|---|---|---|---|---|
| Sharruk team | `https://github.com/Sharruk/financial-stress-prediction` @ `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e` | README explicitly names **Financial Stress Prediction Challenge - July Starter Track**, 1 Jul–28 Sep 2026, and exact July slug | README historical public score 0.704044593; current API team `sem_5` is public/private rank 67 at 0.720992331 / 0.715557382 | 10-fold stratified CV; seeds 42/1337/2026; CatBoost, XGBoost, LightGBM-GOSS, Hist-GBM ensemble; v8 balance-trajectory/cash-flow/interaction features; isotonic-blend record | URL, commit, and file hashes pinned; **not reproduced** | Non-winning; **no decision effect** |
| Ilumiles | `https://github.com/Ilumiles/Financial-Stress-Prediction-Challenge---Zindi` @ `e593982f8bb1fa4fda9fa7ff569dd439be1935e5` | Screened from the plan's July candidates; README itself has no edition/rank metadata | Zindi handle `ilumiles`: public/private rank 150/150, 0.310699112 / 0.296477325 | One-hot categoricals; train/validation split; model comparison; tuned LightGBM (800 trees, lr 0.03, 31 leaves, depth 10); notebook reports LL 0.2803389038275426 and AUC 0.8806175245098038 | URL, commit, and notebook/submission hashes pinned; **not reproduced** | Non-winning and low-ranked; **no decision effect** |
| frenky869 | `https://github.com/frenky869/Financial-stress-prediction` @ `d6565d7aa3d1b8c63e0ac9c050705734d6863d73` | README badge links the **distinct main slug** `financial-stress-prediction`; not the July Starter Track | no published July rank or board score | README gives a generic problem/feature description but no winner/runner-up provenance or published result | URL, commit, and README hash pinned; **not reproduced** | Wrong-edition/unproven; **no decision effect** |

### 6.2 Sharruk mechanism detail

The pinned repository contains a coherent published pipeline, but it is not the winning solution:

- **Validation:** 10-fold stratified CV, seeds `42`, `1337`, `2026`.
- **Models:** CatBoost, XGBoost, LightGBM with GOSS, and scikit-learn HistGradientBoosting.
- **Features:** interaction features, peer-relative benchmarks, balance slope/drawdown/EMA/acceleration, cash-flow coverage and runway, emergency-drain indicators, entropy/Gini diversity, and activity/stress indexes.
- **Blending/calibration utilities:** probability, logit, rank, and stacking options; temperature scaling and prior alignment are implemented. The latest published experiment record labels its ensemble strategy `isotonic_blend`.
- **Published OOF record:** `experiments/run_20260826_162036.json` reports log loss `0.24526401610883303`, ROC-AUC `0.9087668750000001`, 10 folds, three seeds, and 498 features. The record names internal training commit `4f71d6ef867b57ba2cdf47f0f3e8dc6208d2e3ff`, while the repository HEAD inspected was `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e`.

The repository's README says the displayed 0.704044593 score was a current snapshot and explicitly not the final competition result. The recovered final API record supersedes it: team `sem_5` finished 67th privately. It is therefore neither the winner nor the runner-up and cannot satisfy the Target B objective.

### 6.3 Ilumiles mechanism detail

The notebook:

1. drops `ID` and `liquidity_stress_next_30d`;
2. one-hot encodes the five categorical columns and aligns train/test columns;
3. compares logistic, linear, tree, bagging, SVM, boosting, and neural models;
4. runs 5-fold stratified comparisons of LightGBM, XGBoost, CatBoost, GradientBoosting, and RandomForest;
5. random-searches LightGBM hyperparameters;
6. reports tuned holdout log loss `0.2803389038275426` and ROC-AUC `0.8806175245098038`;
7. writes `submission.csv`.

These values are publisher-reported, were not reproduced, and belong to a rank-150 entrant. They are not evidence about the winning mechanism.

### 6.4 Screened but not cloned candidate heads

All commit heads below were resolved. The pinned README responses were screened in `github-api-search-and-readme-ledger.json`; only the three repositories in §6.1 were cloned and file-inspected. Therefore no per-file SHA-256 exists for the other rows, and they cannot satisfy G0.

| repository | commit SHA | screen result / disposition |
|---|---|---|
| `PraiseTechzw/Financial-Stress-Prediction-Challeng` | `891eaf0e8f7c9d27d9b788bfe892df04fb25aba3` | no winner/runner-up artefact evidence; owner board record is rank 129/130, non-winning |
| `riotimo/financial_stress_prediction_using_LightGBM-` | `e07602d4660d63d3e2e81ac7ac80a0c0f0741e0b` | no qualifying edition/rank/write-up evidence |
| `Michngunya/Financial-stress-prediction` | `1da0a6b0270e4a05ed68daac99038279fb36e548` | README branch probe was 404; owner/team `MLX` finished 53/53, non-winning |
| `Rudolf-Staline/financial-stress-prediction` | `3bf4ce75ef52fb7e3025b99a0c7cd9114bd149c9` | sparse README; no provenance link to the rank-5 Zindi handle and no winner/runner-up artefact |
| `RockieRaheem/Financial-Stress-Prediction-Challenge` | `cf5a86967d7366f3cc61ade59f9fd6c0e95c6908` | CatBoost audit/baseline notes only; no edition, rank, or board score |
| `khalwaniev/financial-stress-prediction` | `27f50c288a6c62440de1aa89cada061075aa9878` | README explicitly says **August 2026** and reports 0.721714257; wrong edition, excluded |
| `seya2024/BPMS` | `e9db17ee75a89d074bc46bc8aec635cfe2f0f19d` | date-query candidate; no winner/runner-up artefact or rank |
| `Chrisolande/liquidity` | `ad3dad0adc6fff818570311648568ecbf43f3760` | README publishes OOF-oriented machinery but no edition, rank, or board score; excluded |
| `Chrisolande/final_submission` | `7ad2c39308738ff3476551f765d78578b270e8d5` | same; no edition, rank, or board score; excluded |
| `Alherma7/Financial_Stress_Prediction` | `47ee3f63469f261670b190079997ac1065f4bc50` | detailed tuned-LightGBM experiment, but its “1st place” phrase cites a Home Credit reference; owner finished 107/108, non-winning |
| `NeelM47/financial-stress-prediction` | `5e48571e0fcca0aec4f925cea00208db7c41f5b0` | README branch probe was 404; no qualifying artefact evidence |
| `theabrahamaudu/financial_stress_prediction` | `c137d75d35b8ef83192d1eac4c2986a5990e16d1` | generic cookiecutter project README; no winner/runner-up evidence |
| `taiki34/financial-stress-prediction-study` | `859405b4bab21739e0a7c6fe71400a8a05e68bb6` | explicitly AI4EAC Liquidity Stress Early Warning Challenge, 12th place; wrong competition |
| `HeroVoltsy/FinancialStressPrediction` | `5606c553d4b8c1f06fc09c86ff32b3008e4278d6` | generic ensemble description; no winner/runner-up provenance |
| `Ilumiles/Financial-Stress-Prediction-Challenge---Zindi` | `e593982f8bb1fa4fda9fa7ff569dd439be1935e5` | cloned and assessed in §6.1; non-winning |
| `Sharruk/financial-stress-prediction` | `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e` | cloned and assessed in §6.1; non-winning |
| `frenky869/Financial-stress-prediction` | `d6565d7aa3d1b8c63e0ac9c050705734d6863d73` | cloned and assessed in §6.1; distinct main competition |

Other repository-search hits included profiles or projects for `irene2024hub`, `Anik-Chowdhury`, `Lingu17`, `seya2024`, `Ogoun09gerbad`, `coleRodneyMigisha`, `FranckALPHA`, `raybesiga`, `abcreativeakshay`, and others. None supplied evidence that the July winner or runner-up published the artefact.

---

## 7. Gate assessment

| gate | winner `hassanql` | private runner-up `AlexanderPfefferle` | result |
|---|---|---|---|
| **G0 provenance** | no solution artefact URL, commit SHA, or per-file SHA-256 | no solution artefact URL, commit SHA, or per-file SHA-256 | **FAIL** |
| **G1 reproduction** | no published OOF protocol/vector/artefact | no published OOF protocol/vector/artefact | **FAIL** |
| **G2 predicted board gain** | OOF gain undefined; family unknown; ratio missing ⇒ 0 | same | **FAIL**: gain `0 < +2.0e-4` |
| **G3 implementability** | no mechanism | no mechanism | **FAIL** |
| **G4 board probe** | prerequisite gates failed | prerequisite gates failed | **NOT REACHED** |

### 7.1 Transfer-ratio determination

The plan's §1.4 transfer table measures board transfer for known mechanism families. The plan's §9.2 explicitly says to treat a missing transfer ratio as zero. Because neither the winner nor runner-up published a mechanism, their family cannot be mapped to that table.

- **family transfer ratio: `0`**
- **predicted board gain: `0`**

This is not an estimate that the July recipe would be worthless; it is the required no-evidence value. It means there is no portable, reproducible recipe to evaluate.

---

## 8. Source-by-source decision-impact audit

| source | what it established | did it affect a decision? |
|---|---|---|
| Zindi competition-filtered user inventory | 351-row participant inventory and route discovery | **No** — route recovery only |
| Zindi per-user participation responses | final winner, runner-up, top six, scores, rubrics, timestamps | **No** — negative-result evidence only |
| Zindi profiles | public social links and discussion counts | **No** |
| Zindi discussion/certificate responses | no usable solution write-up/certificate response | **No** |
| Search-engine queries | candidate/write-up discovery and negative coverage | **No** |
| GitHub repository searches and commit heads | candidate inventory and provenance heads | **No** |
| Sharruk repository | non-winning July pipeline | **No** |
| Ilumiles repository | non-winning rank-150 notebook | **No** |
| frenky repository | distinct main-competition README | **No** |
| Wayback/CDX | one exact-slug capture, but it is Zindi's 404 shell | **No** |
| Zindi frontend bundle | API route shapes used to recover the board | **No** — retrieval infrastructure only |

**Total decision-affecting Target B sources: zero.**

---

## 9. Evidence and integrity

### 9.1 Key evidence hashes

| evidence | SHA-256 |
|---|---|
| `SHA256SUMS.txt` | `d6bedc3f3ea00ec8435426bbb74d710864fe1b563592ea5d82757767a73410b3` |
| `target-B-board-summary.json` | `4cf8f53ad51b512558afe3371d81c7395088ad51accd791cff85905ef42392dc` |
| `web-surface-query-inventory.md` | see `SHA256SUMS.txt` |
| `tool-calls-transcript.json` | see `SHA256SUMS.txt` |
| `zindi-july-users-api-2026-11-28.json` | `e08a081f4b2b9eca785cd1106d5db4466f46be2450f699774bf0b82bf77697c7` |
| `zindi-july-participations-api-2026-11-28.json` | `7092b31da0912be03aa32347826cb943a4b85fa3152a1c934d9652f92be2c7ee` |
| `zindi-top-profiles-api-2026-11-28.json` | `c04c13a0a1c9a7645515cdadc3a46ea1a0db061f3e6d6573a28f7e3f252726bd` |
| `zindi-top-discussions-certificates-api-2026-11-28.json` | `fb892430e91a2a5ea7f9f7e5fdba98a8045ad2335cee011617d6990d36f43914` |
| `zindi-api-url-status-ledger.json` | see `SHA256SUMS.txt` |
| `github-api-search-and-readme-ledger.json` | see `SHA256SUMS.txt` |
| `july-starter-archive-20260811030256.html` | `37f4dc4654adeb2d9ce8723eafdfad35935a6a1f84507b4fe7d7e9d521979b73` |
| `zindi-index.Cr2aEaPl.js` | `bb0b43c936e8ff91939705e84de8720d5ff407cd9c53476ed51132fadf4eae85` |

### 9.2 Per-file hashes for the three cloned candidates

| file | SHA-256 |
|---|---|
| `repos/Sharruk-financial-stress-prediction/README.md` | `0aacd4df5217a5f59b5b52f7d5bef9981a04c4f1f74bcd573a93a71ccceeef86` |
| `repos/Sharruk-financial-stress-prediction/src/models.py` | `370c7b059051b123f6dd443ac525f529e6fa74a9b43fdbdf0bd152561c29bcdb` |
| `repos/Sharruk-financial-stress-prediction/src/features.py` | `19c309037b10e72f0b5b73b16e423247b4952af1350fb8327872c06c6fd098c1` |
| `repos/Sharruk-financial-stress-prediction/src/ensemble.py` | `91851fd9f6afc947bde9e70cd68444e43c4b4e6df4c6d58099a59ba9be51e405` |
| `repos/Sharruk-financial-stress-prediction/experiments/run_20260826_162036.json` | `b4739ba5d72a29b25d19cf1a3f6e3ee56e7bb9185d7f57f66bb0c2c12955c6c3` |
| `repos/Ilumiles-Financial-Stress-Prediction-Challenge---Zindi/README.md` | `5938da0c4301dc5f1ce35a94651e8d51eae4a5e361b18fac808074c0dd0d7baf` |
| `repos/Ilumiles-Financial-Stress-Prediction-Challenge---Zindi/Solution.ipynb` | `794e7968242ac8e0b228f256ed35cbb564a5587dc584c1512d4e6190a8b0b661` |
| `repos/Ilumiles-Financial-Stress-Prediction-Challenge---Zindi/submission.csv` | `93abf0b1501c896154ea9bc5bc5363787be353cb118ed2d62fdcf2d39e654c12` |
| `repos/frenky869-Financial-stress-prediction/README.md` | `da4040eedf83f376ec362f010758b927424288ebeb92122fd105af638007fb21` |

`SHA256SUMS.txt` contains the complete per-file manifest for all 157 evidence files under `/tmp/opencode/round13/B/`.

---

## 10. Exhaustive negative-result statement

Within the checked and hash-pinned evidence set:

1. the July Starter Track's final winner is `hassanql`;
2. its private runner-up is `AlexanderPfefferle`;
3. neither account has a published solution artefact in the checked surfaces;
4. no public notebook or write-up attributable to either account was found;
5. the checked GitHub candidates are non-winning, wrong-edition, unproven, or lack the required provenance;
6. the only exact-slug Wayback capture is a 404 shell;
7. no winner/runner-up mechanism can therefore be stated, reproduced, or mapped to a transfer family;
8. the required transfer ratio is `0`, predicted board gain is `0`, and no source affected a decision.

The correct operational conclusion is **do not spend a board slot or reopen a closed lever from Target B**.

---

# Appendix A — complete checked-surface and query inventory

The canonical hash-pinned inventory is `/tmp/opencode/round13/B/web-surface-query-inventory.md`; the raw exact call inputs are in `tool-calls-transcript.json`; URL/status evidence is in `zindi-api-url-status-ledger.json` and `github-api-search-and-readme-ledger.json`.

## A.1 Search-engine queries (40 unique)

1. `site:zindi.africa "Financial Stress Prediction Challenge" "July" 2026`
2. `"Financial Stress Prediction Challenge - July Starter Track"`
3. `"Financial Stress Prediction" "$150" Zindi`
4. `"Chrisolande" Zindi financial stress`
5. `site:zindi.africa/competitions/financial-stress-prediction/leaderboard`
6. `"financial-stress-prediction-challenge-2026-07-01"`
7. `"Financial Stress Prediction Challenge" "July Starter Track"`
8. `"Financial Stress Prediction" "$100" Zindi competition`
9. `site:github.com/Chrisolande/liquidity Zindi leaderboard`
10. `site:zindi.world/competitions/financial-stress-prediction/leaderboard`
11. `site:github.com "Financial Stress Prediction" Zindi 2026`
12. `"Financial Stress Prediction Challenge" "01 July 2026"`
13. `"Financial Stress Prediction" Zindi "July Starter"`
14. `"Financial Stress Prediction Challenge" "July" "1st place"`
15. `site:zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01/leaderboard`
16. `site:github.com "liquidity_stress_next_30d"`
17. `"Financial Stress Prediction Challenge" "28 September 2026"`
18. `"financial-stress-prediction" Zindi leaderboard`
19. `"Financial Stress Prediction Challenge" "July Edition" Zindi 2026`
20. `site:zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01`
21. `site:zindi.africa/competitions "Financial Stress Prediction Challenge"`
22. `"financial-stress-prediction-challenge-2026-07-01" leaderboard`
23. `"liquidity_stress_next_30d" Zindi leaderboard`
24. `"financial-stress-prediction" "July" Zindi winner`
25. `site:zindi.africa/competitions "Financial Stress Prediction Challenge" leaderboard`
26. `Zindi Financial Stress Prediction Challenge July 2026 winner`
27. `"financial stress prediction" "0.74" Zindi July`
28. `"liquidity_stress_next_30d" "0.74"`
29. `"financial-stress-prediction" "runner-up" Zindi`
30. `site:zindi.world/competitions "Financial Stress Prediction Challenge" leaderboard`
31. `site:github.com/Sharruk/financial-stress-prediction`
32. `Zindi "Financial Stress Prediction Challenge" winner July Starter Track`
33. `"liquidity_stress_next_30d" "0.704"`
34. `"financial-stress-prediction" "2nd place" Zindi`
35. `"financial-stress-prediction" "NathanielC"`
36. `site:github.com/Ilumiles "Financial-Stress-Prediction-Challenge---Zindi"`
37. `site:zindi.africa/competitions/financial-stress-prediction-challenge-2026`
38. `"Financial Stress Prediction Challenge" "July" "Leaderboard" Zindi`
39. `"financial-stress-prediction" "1st place" Zindi`
40. `"financial-stress-prediction" "0.74" Zindi July`

## A.2 Direct web-fetch URLs (13 unique)

1. `https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01`
2. `https://api.zindi.africa/v1/competitions/financial-stress-prediction-challenge-2026-07-01`
3. `https://zindi.africa/competitions/financial-stress-prediction`
4. `https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01/leaderboard`
5. `https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-07-01`
6. `https://zindi.africa/competitions/financial-stress-prediction/leaderboard`
7. `https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01/discussions`
8. `https://api.zindi.africa/v1/competitions/financial-stress-prediction-challenge-2026-07-01/leaderboard`
9. `https://zindi.africa/competitions/financial-stress-prediction/discussions`
10. `https://zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01/leaderboard`
11. `https://api.zindi.africa/v1/competitions/financial-stress-prediction-challenge-2026-07-01/discussions`
12. `https://zindi.world/competitions/financial-stress-prediction/leaderboard`
13. `https://zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01/discussions`

## A.3 GitHub repository-search queries (28 unique)

1. `"financial stress" zindi in:name,description,readme`
2. `"financial-stress-prediction" in:name,description,readme`
3. `"liquidity stress" zindi in:name,description,readme`
4. `"Financial Stress Prediction Challenge" in:readme`
5. `"financial-stress-prediction-challenge-2026-07-01" in:readme`
6. `"Financial Stress Prediction Challenge" "July" in:readme`
7. `"Financial Stress Prediction Challenge" score in:readme`
8. `"Financial Stress Prediction Challenge" rank in:readme`
9. `"Financial Stress Prediction Challenge" "place" in:readme`
10. `"July Starter Track" score in:readme`
11. `"July Starter Track" rank in:readme`
12. `"Financial Stress Prediction" "private leaderboard" in:readme`
13. `"https://zindi.africa/competitions/financial-stress-prediction" in:readme`
14. `"zindi.africa/competitions/financial-stress-prediction" in:readme`
15. `"financial-stress-prediction" "1st place" in:readme`
16. `"financial-stress-prediction" "2nd place" in:readme`
17. `"financial-stress-prediction" winner in:readme`
18. `"financial-stress-prediction" "leaderboard" in:readme`
19. `"Financial Stress Prediction Challenge" "Top 25" in:readme`
20. `"Financial Stress Prediction Challenge" "Top 10" in:readme`
21. `"Financial Stress Prediction" in:name zindi`
22. `"financial-stress-prediction" in:name`
23. `"liquidity_stress_next_30d" in:readme`
24. `"July Edition" "financial stress" in:readme`
25. `"July Starter Track" in:readme`
26. `"01 July 2026" "financial" in:readme`
27. `"financial stress" "1st place" zindi in:readme`
28. `"Financial Stress Prediction" zindi`

The GitHub rate-limit endpoint was checked; repository results carried fork metadata; candidate heads were resolved through `https://github.com/<repo>/commits/HEAD.atom`; pinned README responses were fetched through `raw.githubusercontent.com`.

## A.4 Zindi API route families checked

- `/v1/competitions` discovery, pagination, query/search, and closed/include filters;
- `/v1/competitions/<slug>` for the July, main, August, September, October, and two malformed/nearby slugs;
- `/v1/competitions/<slug>/participations`, `/leaderboard`, `/discussions`, `/teams`, `/users`, `/users/<name>/rank`, and `/users/<name>/certificate/verify`;
- `/v1/participations/<id>` and related participation-id probes;
- `/v1/users?leaderboard_type=competition&competition_id=<July slug>` (four pages);
- `/v1/users?leaderboard_type=competition&competition=<July slug>`;
- `/v1/users/<username>` and `/v1/users/<username>/participations` for every one of the 351 inventory usernames plus the explicitly listed candidate handles;
- `/v1/discussions` with user/competition/search parameters;
- the production frontend bundle used only to discover route shapes.

## A.5 Wayback/archive URLs checked

1. `http://web.archive.org/cdx/search/cdx?url=zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01*&output=json&filter=statuscode:200&filter=mimetype:text/html&collapse=digest`
2. `http://web.archive.org/cdx/search/cdx?url=zindi.africa/competitions/financial-stress-prediction*&output=json&filter=statuscode:200&filter=mimetype:text/html&collapse=digest`
3. `https://web.archive.org/cdx/search/cdx?url=zindi.world/competitions/financial-stress-prediction*&output=json&filter=statuscode:200&collapse=digest`
4. `https://web.archive.org/cdx/search/cdx?url=zindi.africa/competitions/financial-stress-prediction-challenge-2026-07-01&output=json`
5. `https://web.archive.org/web/20260811030256id_/https://zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01`
6. `https://web.archive.org/web/20260811030256/https://zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01`
7. `https://web.archive.org/cdx/search/cdx?url=zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01*&output=json&filter=statuscode:200&collapse=digest`
8. `https://web.archive.org/cdx/search/cdx?url=api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-07-01*&output=json&filter=statuscode:200&collapse=digest`
9. `https://web.archive.org/cdx/search/cdx?url=zindi.world/*financial-stress*&output=json&filter=statuscode:200&collapse=urlkey&fl=timestamp,original,statuscode,mimetype,digest&limit=1000`
10. `https://web.archive.org/cdx/search/cdx?url=zindi.world/competitions/*&output=json&filter=urlkey:financial&filter=statuscode:200&collapse=urlkey&fl=timestamp,original,statuscode,mimetype,digest&limit=1000`
11. `https://archive.org/wayback/available?url=https://zindi.world/competitions/financial-stress-prediction`
12. `https://archive.org/wayback/available?url=https://zindi.africa/competitions/financial-stress-prediction`
13. `https://archive.org/wayback/available?url=https://zindi.world/competitions/financial-stress-prediction-challenge-2026-07-01`

Only one exact-slug capture was found (`20260811030256`); the saved HTML is a Zindi HTTP-200 `404 not found` shell.

## A.6 Explicitly queried candidate handles

Top/private-board and certificate/discussion handles: `hassanql`, `AlexanderPfefferle`, `PIO`, `msugh`, `rudolfstaline`, `Nessrine`, `Shanon`, `Kevin2004`, `anas_elkot`, `umut34`, `taiki_causton`, `Jules_Duber`, `Ahsan_496`.

Other candidate owners/handles: `NathanielC`, `Sharruk_S`, `frenky869`, `khalwaniev`, `Chrisolande`, `Chris_olande`, `rockierapheem`, `RockieRaheem`, `abcreativeakshay`, `ilumiles`, `Praisetechzw`, `Michngunya`, `harshithvarma007`, `Rudolf-Staline`, `NeelM47`, `theabrahamaudu`, `irene2024hub`, `Alherma7`, `PraiseTechzw`, `riotimo`, `HeroVoltsy`, `taiki34`, `Anik-Chowdhury`, `peter302`, `konatesouleymane`, `Sagacity-Wurld`, `Udeani4`, `coleRodneyMigisha`, `asClement`, `GeovanioH`, `Lingu17`, `seya2024`, `khalid`, `cyril`, `Mouhamadmm466`, `Chipistay_1`, `clearout`, `Ethan233`, `Alihezaveh`, `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, `Summit`, `anik-chowdhury`, `devsolver`, `Afsa`, `vkadev`, `Mouhamad`, `Sam_Allela`, `not_so_cool`, `Senteu`, `shalini_1506`, `french_`, `Francis Boniface Martin`, `FrancisBonifaceMartin`, `martinfrancis`, `FrancisBMartin`, `FrancisB`, `RudolfStaline`, `AnikChowdhury`, `SagacityWurld`, `ChrisOlande`, `meganomaly`, `Kimyayd`, `Sophey`, `Peepalytics`, `PapaChuwe`, `Vermithor`, `mdhamidhosen`, `chayma67`, `sa3id`, `Raj_Patil`, `hlatses`, `davelee`.

---

## Appendix B — final audit statement

**Source used to influence any October decision:** none.  
**Winner/runner-up artefact found:** none.  
**Winner/runner-up mechanism stated:** none.  
**Local reproduction performed:** none.  
**Family transfer ratio:** `0`.  
**Predicted board gain:** `0`.  
**Board probes/submissions:** none.  
**Repository modifications/commits/pushes:** none by Target B.  
**Target B outcome:** exhaustive negative result within the checked, hash-pinned surface set.
