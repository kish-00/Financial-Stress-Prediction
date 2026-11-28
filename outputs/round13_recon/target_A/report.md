# Round 13 — Target A: September 2026 financial-stress winner recon

**Status:** **CLOSED — EXPLICIT NEGATIVE RESULT**  
**Recon date:** 2026-11-28  
**Scope:** web-only; no repository edit, submission, GPU run, reproduction, commit, or push  
**Authoritative plan:** `/home/kish/.opencode/plan/round-13-winner-recon.md`  
**Plan SHA-256:** `e994cfddfda91c9a4cdc23116e88e833361e3be10bb61a9e38653c07624a4a34`  
**Canonical competition slug:** `financial-stress-prediction-challenge-2026-09-01`  
**Canonical competition URL:** <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01>

## 1. Verdict

The final/private September winner is **`zaher-m` (Mahmoud Zaher)**. That identity and rank are supported by retained Zindi participation records with dates and per-metric receipts:

| view | rank | composite | log loss | ROC-AUC | receipt timing |
|---|---:|---:|---:|---:|---|
| private | **1** | **0.735756159** | 0.230225582 | 0.919791027 | best private submission 2026-10-24T00:44:20.098Z |
| public | 4 | 0.744620606 | 0.223617783 | 0.925293827 | best public submission 2026-10-23T23:08:42.409Z |

The exhaustive search found **no public winner artefact**: no winner repository, notebook, submission file, write-up, model description, OOF protocol, or published winner OOF metric was recovered. The winner's canonical Zindi-linked GitHub account is <https://github.com/zaher-m>; all 36 repository entries returned for that account were inspected and none is a financial-stress/Zindi solution.

This is therefore a **negative result**, not a mechanism discovery:

- **Winner handle:** found — `zaher-m`.
- **Winner repository/artefact:** not found.
- **Winner mechanism:** not found.
- **Winner OOF metrics/protocol:** not found.
- **Promotion:** none. No candidate was promoted or used to change a model, slot, ship decision, board decision, or promotion rule.

The public-rank-1 entry was **team `Giran`** (`Deysholey`, `Arcieeh`, `devinaasa`), public score 0.745440407, but it placed **private rank 6** at 0.735431435. It is not the final winner. The final runner-up was solo participant `Abdo_VDL`, private rank 2 at 0.735747898; the winner-minus-runner-up private gap is only **0.000008261**.

## 2. Why the identity/rank finding is credible despite the live 404

The canonical September page and its competition-record API route currently return a Zindi **404 not found** page. The catalogue endpoint was enumerated across all 528 currently visible competitions, and the September slug is absent. That state is consistent with a deleted or unpublished competition record; it is **not** proof that the competition never existed.

Two retained, public API surfaces still preserve the deleted competition's scored records:

1. **Winner receipt:**  
   <https://api.zindi.world/v1/users/zaher-m/participations?page=0&per_page=1000&sort=rank>
2. **Competition participant filter / leaderboard enumeration:**  
   <https://api.zindi.world/v1/users?page=0&per_page=100&competition_id=financial-stress-prediction-challenge-2026-09-01>  
   (enumerated over pages 0–3)

The filtered enumeration recovered 306 participant accounts. Fetching each account's participation record recovered 212 matching rows representing **210 unique participation/team IDs**. The top private rows were:

| private rank | entry | members | private score | public rank | public score |
|---:|---|---|---:|---:|---:|
| 1 | `zaher-m` | `zaher-m` | **0.735756159** | 4 | 0.744620606 |
| 2 | `Abdo_VDL` | solo | 0.735747898 | 3 | 0.744695808 |
| 3 | `defselom` | solo | 0.735626759 | 12 | 0.744023519 |
| 4 | `ToluOla` | solo | 0.735510842 | 11 | 0.744074705 |
| 5 | `DestinyleSnowy` | solo | 0.735480835 | 7 | 0.744472478 |
| 6 | `Giran` | `Deysholey`, `devinaasa`, `Arcieeh` | 0.735431435 | **1** | **0.745440407** |

The retained winner competition object records:

- title: `Beginner Track: Financial Stress Prediction Challenge (September Edition)`;
- start: `2026-08-31T22:00:00.000Z`;
- end: `2026-10-25T21:59:59.000Z`;
- winner team: one-person team `zaher-m` (`members: ["zaher-m"]`).

The winner's Zindi profile API response, <https://api.zindi.world/v1/users/zaher-m>, contains exactly one social affiliation: <https://github.com/zaher-m>. The GitHub profile identifies the account as **Mahmoud Zaher** and describes it as an AI/ML research-engineer account.

**Evidence limitation:** there was no authenticated Zindi session and no visible live leaderboard page. The retained public API participation records are therefore the strongest dated leaderboard evidence available. They were used only to establish winner identity/rank, not to infer a model mechanism.

## 3. Gate assessment for the winner

The plan's §2 gates apply to a candidate artefact, not to a leaderboard identity. There is no winner artefact to gate.

| gate | winner result | reason |
|---|---|---|
| **G0 provenance** | **NOT PASSED** | Identity/rank are pinned, but there is no winner owner/repo + immutable commit + per-file SHA-256 artefact to pin. |
| **G1 reproduction** | **NOT ASSESSABLE** | No winner code, published OOF protocol, OOF metrics, or verifiable test vector exists in the recovered evidence. No reproduction was attempted or claimed. |
| **G2 predicted board gain** | **UNAVAILABLE / NOT ASSESSABLE** | No winner OOF gain exists, so no §1.4 family can be assigned and no predicted gain over O1 can be computed. The plan's missing-ratio rule would default to zero, but no numeric gain is asserted for a non-qualifying candidate. |
| **G3 implementability** | **NOT ASSESSABLE** | No winner mechanism is known, so build effort and dependency on a new model family cannot be assessed. |
| G4 board probe | not entered | G0–G3 did not pass; no probe was submitted. |

**Mechanism classification under plan §1.4:** none is possible for the winner because no mechanism was recovered. In particular, the winner must not be assumed to use the runner-up's structural-probit/LightGBM/calibration recipe merely because the private scores are close.

## 4. The runner-up artefact — comparison only, explicitly not the winner

### 4.1 Canonical identity and immutable pin

- **Owner/repo:** `AbderrahmaneTB/financial-stress-prediction-2nd-place`
- **Canonical URL:** <https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place>
- **Pinned commit:** `24b058dd182e33d5e10615b839157e57132017c6`
- **Commit date/subject:** 2026-11-09T13:36:30+01:00, `2nd place solution - Zindi Financial Stress Prediction Challenge (September Edition)`
- **Local pin:** `/tmp/opencode/round13/A/runnerup-context/`

Every file relied on for the comparison below is pinned by SHA-256:

| relied-on file | SHA-256 |
|---|---|
| `README.md` | `b77619188a9d4ed640aed0732427f5875f31267e1d338b6508750db5317ba504` |
| `docs/DOCUMENTATION.md` | `e388c37b782ee0ab1ef5ce207e9dd749ab7fe1b6c0c344963cb51591d6934c94` |
| `docs/Documentation_Abdo_VDL.pdf` | `4a2963c070cc104a38ad71862147f0367fb159003436cf55d759ba65c197d8f9` |
| `best_model_r1mzf.py` | `ed0c0e225b12465832d76229a7778d94b18ab5e271138e2e117b5a20d5f7a9f5` |
| `final_model_mz.py` | `c5bdb3ff1bbbb05af054f608ec349ffedd23e890dc31575180b9830f379993c7` |
| `data_insights.py` | `932c7c0c9bbdfc9a904b1aa92aa60bc1607eac24f4277905f797762a744d75dd` |
| `requirements.txt` | `76c1edbd8ea07b09c564759e107a11b0a44208aece7f0a77bce5b7dfb4fcb656` |
| `submissions/v14_all_MZF_s50_avg5_mrank.csv` | `270ef799f124ec05cfd13f56593d43e022f3b6cfad42a6068941998aba6ac9a7` |
| `submissions/v14_all_MZF_s50_avg5_mrank_t200.csv` | `9bae8f1947b3cf4c6ed83d191b24d5428178165a671fe7feb96c176bcdd57169` |

### 4.2 Published mechanism

The repository publishes this mechanism:

1. Seven structural liquidity-risk factors: balance drop, income drop, withdrawal ratio, discretionary-spending ratio, outflow/income, balance volatility, and inactivity.
2. Each factor is capped at its 99% quantile and standardized within month; weights are `5:3:3:2:4:2:1`.
3. Structural probit: `P0 = Phi(c + S / 0.35)`.
4. LightGBM residual correction with `init_score = logit(P0)`, five settings × 50 seeds, using within-month percentile ranks.
5. Final calibration: every test month is solved to a 15% mean prediction.

### 4.3 Only the OOF metrics actually published by the runner-up

The runner-up's `docs/DOCUMENTATION.md` publishes a leave-one-month-out protocol and these self-reported metrics:

| runner-up model | published validation composite | published log loss | published ROC-AUC |
|---|---:|---:|---:|
| structural probit alone | 0.7404748 | 0.226702 | 0.922704 |
| selected final `75o4hiai` | 0.7405629 | 0.226641 | 0.922772 |
| twice-trees `QQZviRgL` | 0.7405652 | 0.226643 | 0.922781 |

These are repository-published numbers, not an independently reproduced result and not winner OOF metrics. The repository's selected final submission is published as public 0.744624874 / private 0.735747898; the separately recovered account receipt says the account's **best** public score was 0.744695808 while its best private score remained 0.735747898.

The documentation's ablation table also contains a reported private value of 0.735802 for a no-month-5-deposit-features variant. No canonical submission identity/receipt for that variant was recovered, while the retained account record says rank 2 at 0.735747898. The unresolved variant value is therefore **not** used to reinterpret the final winner or to promote a mechanism.

**Transfer-family caution (plan §1.4):** the runner-up's mechanism is a structural-probit baseline plus residual GBDT and prevalence calibration, with within-month rank features. Plan §1.4 validates 0.45–0.71 only for its observed logistic-calibration family and says interaction-heavy/rank/v8 gains transfer at zero or negative; it does not provide a validated ratio for this exact runner-up family. This report does not retrofit a ratio and does not compute a new predicted board gain for it.

## 5. Candidate corpus and exclusions

### 5.1 Retained, hash-pinned candidate corpus

Twelve additional repositories were cloned and retained long enough to pin their HEAD commit and hash every retained file. The complete **699-file** manifest is:

- `/tmp/opencode/round13/A/candidate_file_manifest.sha256`
- manifest SHA-256: `0e648d95e1dbc722e982869b286ede6103346148ff9de134d41056f895103022`

The manifest includes every retained file from every candidate below, so the decisive-file hashes in the table are a focused index into that immutable corpus. Candidate Git object directories were subsequently removed to save space; the commit SHAs remain recorded in each candidate's `.git/refs/heads/main`, while the runner-up clone remains fully verifiable.

No retained candidate file contains `zaher-m`, `Mahmoud Zaher`, `0.735756159`, or `0.744620606`.

| candidate URL | pinned commit | decisive file / SHA-256 | exclusion reason |
|---|---|---|---|
| <https://github.com/RockieRaheem/Financial-Stress-Prediction-Challenge> | `cf5a86967d7366f3cc61ade59f9fd6c0e95c6908` | `README.md` `28a2f729e80d7f21208042f438309c30cd2d3aa99b426d1dbee9481f77eee1ed`; `src/build_bagged_regularized_stack.py` `b3748a1c1ae8dce05fd1a49dfcc1696988535e456c52321002ead1a06682b30f` | Generic reproducible pipeline; self-reported public benchmark 0.738840989, not the winner's 0.744620606; no winner identity/rank claim. |
| <https://github.com/Anik-Chowdhury/ZIndi-Beginner-Track-Financial-Stress-Prediction-Challenge-August-Edition-> | `c975c031db3ade3a4cd7ce3f5d17553550b00631` | `README.md` `c48c34aad3ce2f463defa5b887708cd58491008ebe067fe5b72202c387fcfae4` | Explicitly the **August 2026** edition; reports top 25, not the September final winner. |
| <https://github.com/taiki34/financial-stress-prediction-study> | `859405b4bab21739e0a7c6fe71400a8a05e68bb6` | `README.md` `5296d5462f11ffc49405de1daad060f932b719b6eaf1ead847f8394090ea620b` | Explicitly the original AI4EAC challenge and **12th** final place, not September 2026. |
| <https://github.com/Chrisolande/liquidity> | `ad3dad0adc6fff818570311648568ecbf43f3760` | `README.md` `155c3b0b270c81c481bb9eae3a62d06c542db8e4fe4994bea81116fd4184916b` | Ordinary competition pipeline; README reports ~0.735–0.736 OOF; no winner identity/rank claim or `zaher-m` link. |
| <https://github.com/Chrisolande/final_submission> | `7ad2c39308738ff3476551f765d78578b270e8d5` | `README.md` `155c3b0b270c81c481bb9eae3a62d06c542db8e4fe4994bea81116fd4184916b` | Same project/content as the preceding repository; no winner identity/rank claim or `zaher-m` link. |
| <https://github.com/raybesiga/scuba> | `d87afc7added712744812f22f5c90e4637ccc0a4` | `README.md` `c2cac7fa5e05f9e9d3478ac6f061ced548f96a2653cb3b7d73f31dabb33a71f6` | Explicitly a **Prior Labs TabPFN-3.5 hackathon** project adapted from the September data, not the Zindi winner. |
| <https://github.com/khalwaniev/financial-stress-prediction> | `27f50c288a6c62440de1aa89cada061075aa9878` | `README.md` `69092a93ff6cc339a967ed4bf39e18fdd420b9b76a85b9511f49f46e398272ea` | Explicitly the **August 2026** edition; published public score 0.721714257. |
| <https://github.com/NeelM47/financial-stress-prediction> | `5e48571e0fcca0aec4f925cea00208db7c41f5b0` | `main.py` `c50879591c1e1ccbebbdebaedb85282448d180305916696c6b7de6ce6ae8fda9` | Code-only feature/model project; no README or winner identity/rank claim. |
| <https://github.com/irene2024hub/Financial-Stress-Prediction-using-Machine-Learning> | `e358f8675754948885685c19e5647afeca27b796` | `README.md` `ae69567ef855c9ae340790007a727a7d052d68f07b8168620f82a18965595920` | Standalone portfolio-quality ML project; no September winner identity/rank claim. |
| <https://github.com/HeroVoltsy/FinancialStressPrediction> | `5606c553d4b8c1f06fc09c86ff32b3008e4278d6` | `README.md` `7293cc8110f589c3ff42759a67164b877efef331bb4fbb4c4f15cae36f23b77d` | Generic end-to-end project; no winner identity/rank claim. |
| <https://github.com/Rudolf-Staline/financial-stress-prediction> | `3bf4ce75ef52fb7e3025b99a0c7cd9114bd149c9` | `README.md` `f9fe23df657ac2fe14dba910c3d1909d73b3c9395ad77f621393c1164d8056c1` | Experimental feature/model notebook set; no winner identity/rank claim. |
| <https://github.com/Sharruk/financial-stress-prediction> | `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e` | `README.md` `0aacd4df5217a5f59b5b52f7d5bef9981a04c4f1f74bcd573a93a71ccceeef86` | Explicitly the **July Starter Track**; no final winner claim. |

### 5.2 Search-result leads that were not retained as pinned artefacts

These URLs appeared in the hash-pinned GitHub search-response JSON and were fetched or clone-attempted. They did not yield a winner-linked, immutable candidate artefact in the retained corpus, so no commit/file hash is claimed for them and no file from them was used as decision evidence:

- <https://github.com/GeovanioH/Financial-Stress-Prediction-Challenge> — created 2026-11-26, after the competition ended.
- <https://github.com/kiptoolangz-rizzy/Financial-Stress-Prediction-Challenge> — created 2026-11-06, after the competition ended.
- <https://github.com/Sagacity-Wurld/Machine-learning---Financial-stress-prediction-challenge> — created 2026-11-27, after the competition ended.
- <https://github.com/konatesouleymane/financial-stress-prediction-2026> — ordinary project; no winner claim or winner identity link.
- <https://github.com/esalimbacyberhub-lgtm/liquidity-stress-prediction> — ordinary project; no winner claim or winner identity link.
- <https://github.com/coleRodneyMigisha/zindi-financial-stress-prediction> — ordinary project; no winner claim or winner identity link.
- <https://github.com/amkkoussay/amkkoussay> — multi-project profile; no winner claim or winner identity link.
- <https://github.com/Ogoun09gerbad/Home_Challenge_Zindi> — created 2026-11-17, after the competition ended.
- <https://github.com/frenky869/Financial-stress-prediction> — created/pushed in July–August 2026; ordinary `1st place` README-query hit, not a September winner receipt or identity.
- <https://github.com/Alherma7/Financial_Stress_Prediction> — created/pushed in July–August 2026; ordinary `1st place` README-query hit, not a September winner receipt or identity.

The complete names, canonical URLs, descriptions, creation/update times, and query membership for the broader result sets are preserved in:

- `/tmp/opencode/round13/A/github_api_repo_search.json` — SHA-256 `0a50c371b66bac8c114447322d759d8f4cef035c1acbc946d8d083022e4d5da1`
- `/tmp/opencode/round13/A/github_api_repo_search_readme.json` — SHA-256 `b999bdf9496e299913350632848652e7ab0c5df5bc8d69b6470c9e257f70cc98`

## 6. Winner GitHub/account exhaustion

The following winner-specific surfaces were checked:

- Zindi profile API and HTML GitHub link: `https://api.zindi.world/v1/users/zaher-m` and `https://github.com/zaher-m`.
- GitHub HTML tabs for profile, repositories, stars, and followers.
- GitHub API profile, public events, repositories, gists, stars, and repository fork networks.
- GitHub repository, README/description, code, commit, issue, user, owner, topic, and exact-score/identity searches.
- GitHub commit-search HTML pages, including paginated author searches.
- grep.app code index for the target column, exact slug, edition title, and winner identity.
- Google, Bing, and DuckDuckGo exact-identity/score queries.

The 36 repository entries returned by `https://api.github.com/users/zaher-m/repos?per_page=100&type=all` were:

```text
MarwanRadwan7/Library-System
zaher-m/Admin-Dashboard
zaher-m/agentscope
zaher-m/AraBigData
zaher-m/AutoMobile
zaher-m/B-DBMS
zaher-m/BAREC-Shared-Task-2026_SLR-OT
zaher-m/BAREC-Shared-Task-2026_SLR-ST
zaher-m/Client-Server-chatting
zaher-m/Course_Enrollment
zaher-m/CS
zaher-m/cvat
zaher-m/Django-Opt
zaher-m/dla
zaher-m/Face_Smile_Eyes-detection
zaher-m/FRA-Milestone
zaher-m/handson-ml2
zaher-m/HandWrittenRecognition
zaher-m/ITI-Bootstrap-Course-Labs
zaher-m/ITI-Django-Course-Labs
zaher-m/ITI-Jenkins-Labs
zaher-m/ITI-Python-Course-Labs
zaher-m/ITI-React-Course-Labs
zaher-m/jenkins-shared-library
zaher-m/Ling506AffectiveComputing
zaher-m/Mini-Mart
zaher-m/Movie-App
zaher-m/Mubert-Text-to-Music
zaher-m/Python-Machine-Learning
zaher-m/RandomizedSearchCV
zaher-m/StanceEval-2026
zaher-m/SynapseKit
zaher-m/tarchiver
zaher-m/ThinkAI
zaher-m/Vision-Chat-App
zaher-m/Win_Optimizer
```

None is a financial-stress solution. The one `Library-System` entry owned by `MarwanRadwan7` is unrelated; it is returned in the authenticated-access set and is not a winner artefact. No relevant deleted/renamed upstream was exposed through the fork-network checks.

The winner's public GitHub HTML, API repository set, and gists/stars checks are pinned at:

- `github_zaher_m_profile.html` — `42d5d7a754f84061cc667b8bdaafce1fbeadedc9762a1ca361f9aa7d59e3699a`
- `github_zaher_m_repos_api.json` — `ecc11ddbcbf4b2a891bc0c118267623d0dda32f309fd39a2c77815a1c18073e7`

## 7. Zindi discussion/catalogue/archive exhaustion

### 7.1 Discussions

The global Zindi discussions API was scanned for 78 pages / approximately 7,600 visible records with competition and content included. Eight records matched the September competition id or the target text; six belonged to the September edition:

1. “Which Classifier I have to Choose?” (`SOUVIK_01`, 2026-10-20)
2. “Data Analysis” (`ShiJin`, 2026-10-19)
3. “team help” (`rdstone`, 2026-09-28)
4. “Clarification: can data from the March 2026 AI4EAC Liquidity Stress challenge be used?” (`Deysholey`, 2026-09-28)
5. “Payout paperwork for a winner in Ukraine — which documents does Zindi accept?” (`obarskyi`, 2026-09-26)
6. “ICS — Identity Continuity System for Reducing Infrastructure-Induced Bias” (`StevenHenley`, 2026-09-19)

The two surrounding matches were the October edition's target-definition thread and the July welcome thread. None contains a winner solution, winner repository, model recipe, OOF protocol, or winner metric.

Pinned evidence:

- `zindi_global_discussion_matches_sept.json` — SHA-256 `64651e8fdbf18d2e521628766c4544675c887a88005cd2929f53c1a71d383587`
- `zindi_discussion_comp_counts.json` — SHA-256 `61a7f75cc7f9f9ae984207a342be6ad27055f31b008abcf688e9646bca34043d`

### 7.2 Competition catalogue and deleted-state routes

All current catalogue pages were enumerated: six pages, 528 entries. No September slug/title was present. The direct September competition, leaderboard, discussions, team-leaderboard, and nested/team API routes returned 404 or equivalent not-found responses.

Pinned evidence:

- `zindi_competitions_all_pages.json` — SHA-256 `0e63c436b5e6cd9d84fa8bc3cde8782becbba08505278a6b399d7d64d130affe`
- `zindi_sept_leaderboard_20261128.html` — SHA-256 `318877b9aaecdbf85418a0ea6e02cf7a17bd27f9298d6a54fcab18a8589bd076` (`<title>404 not found</title>`)
- `zindi_sept_retry.html` — same SHA-256/content as above.

### 7.3 Web archives

The following exact archive queries were checked:

```text
https://web.archive.org/cdx/search/cdx?url=zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01*&output=json&filter=statuscode:200&filter=mimetype:text/html&collapse=digest
https://web.archive.org/cdx/search/cdx?url=zindi.africa/competitions/financial-stress-prediction-challenge-2026-09-01*&output=json&filter=statuscode:200&collapse=digest
https://web.archive.org/cdx/search/cdx?url=api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-09-01*&output=json&filter=statuscode:200&collapse=digest
https://arquivo.pt/textsearch?versionHistory=https%3A//zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard&maxItems=50
```

Wayback responses 0 and 1 were empty arrays; Wayback response 2 was an “Internet Archive: Temporarily Offline” page; Arquivo reported zero results. No archive capture exposed a winner artefact. These are absence-of-capture results, not proof that no capture ever existed.

Pinned responses:

| file | SHA-256 | result |
|---|---|---|
| `webarchive_0.txt` | `37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570` | `[]` |
| `webarchive_1.txt` | `37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570` | `[]` |
| `webarchive_2.txt` | `e084d527921708642a79724e9f0210da659bbc0905c6ce9a3a1f416e4628091c` | Wayback temporarily offline |
| `webarchive_3.txt` | `6033b03cd0eb405e2e9944d612067bde9772d7f98fb4b19f1d1269acc9bce866` | Arquivo: zero results |

## 8. Did any source inform a decision?

| source class | decision use |
|---|---|
| Zindi participation/team records and metric receipts | **Yes, narrowly:** established the final/private winner identity, rank, score, team composition, and public/private disambiguation. |
| Winner Zindi profile + linked GitHub account | **Yes, narrowly:** established the canonical GitHub identity to search (`https://github.com/zaher-m`). |
| Pinned candidate README/code and GitHub search metadata | **Yes:** documented why ordinary repositories were excluded from the winner-artefact set. |
| Runner-up repository | **Comparison only:** documented the published runner-up mechanism/OOF metrics; it is not the winner artefact and did not create a new Target A promotion. |
| All Target A outputs and newly recovered sources | **No model, slot, ship, board, or promotion decision was changed.** No board probe, reproduction, or model implementation was performed. |

## 9. Evidence inventory and hashes

The complete call record is pinned at:

- `tool-calls-transcript.json` — SHA-256 `ae561a7a99e51368260a4278f4e31f075ec8dc6f4a13f994aed4d64729160213`
- `web-surface-transcript.txt` — SHA-256 `ed91a132d216439f9c37e19050eac311def5659ff723bca7e811f6df720f1ace`

Inventory:

- 249 tool records total: 61 `websearch`, 18 `webfetch`, 111 `shell`, 40 `read`, 15 `grep`, 3 `execute`, 1 `skill`.
- 61 web-search calls comprising **59 unique queries**. The two repeated queries were the exact slug and exact edition title.
- 18 unique direct-fetch URLs.
- 69 shell-surface command records (68 network-facing operations and one final local SHA-256 operation).

Other relied-on evidence hashes:

| file | SHA-256 |
|---|---|
| `zindi_sept_participations_by_user.json` | `ec4e6b762a3b96ab766155e6a05c85927f445da35d3b2a5f4ff0653767549e75` |
| `zindi_sept_competition_users_all.json` | `3d9c9cac7f19a4cd22eac1d07e7d4d7ec4d602a52365d42e077d7d42d0b7c99c` |
| `zindi_profile_zaher-m.json` | `f14750d02465124e7d2c667d58c0d1271d6482e66527e09207c26ad197399b87` |
| `zindi_Abdo_VDL_participations.json` | `3f13785c683faa398387e69df788e69ef02414e05d123fe45a6fc8072e820121` |
| `zindi_users_page0_100.json` | `c470453f093d2af165b5642f0c7f44cdaf202f9546ab3c25cd7a627702ccd843` |
| `zindi_sept_users_rank_page0.json` | `6b488153e1403a6c33f563ba47f7b21e7d9cc4826f1a675142cdaff4fecb585e` |
| `zindi_sept_users_rank_page1.json` | `f977c88e0604baf0b0548e865c10d6ce51146abfbe6f966fc3acba52220d7501` |
| `zindi_sept_users_rank_page2.json` | `f55c38e6538f7a4ec4c8a4844ba56b4be56e01d784fcc8003dc45f7e572da8e0` |
| `zindi_sept_users_rank_page3.json` | `39ddc91fcaa869b25eefc63cb951b25aa174a9c68149be29f6d9c0b40589c823` |

---

# Appendix A — exact web-search queries

The following are all **59 unique** queries from the 61 `websearch` calls. “Error” means the search tool call itself failed; the relevant surface was subsequently checked directly. Duplicate calls are marked where applicable.

```text
01. site:zindi.africa "Financial Stress Prediction Challenge" "September"
02. site:zindi.africa/competitions "financial stress" 2026
03. site:github.com "financial stress prediction" Zindi "1st place"
04. site:github.com "liquidity_stress_next_30d"
05. Zindi Financial Stress Prediction September 2026 leaderboard winner
06. "financial-stress-prediction-2nd-place"
07. "financial-stress-prediction-2026-09" Zindi
08. site:zindi.africa/competitions/financial-stress-prediction-challenge-2026-09 [tool error]
09. site:github.com "Financial Stress Prediction Challenge" "September" Zindi
10. site:linkedin.com Zindi "Financial Stress Prediction" winner
11. "financial-stress-prediction-challenge-2026-09-01" [called twice]
12. "Abdo_VDL" Zindi
13. "Financial Stress Prediction Challenge (September Edition)" [called twice]
14. "Financial Stress Prediction Challenge" "1st place" 2026
15. "Financial Stress Prediction" "winner" "Zindi" "September Edition"
16. site:zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard [tool error]
17. site:zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/discussions [tool error]
18. site:zindi.world "financial-stress-prediction-challenge-2026-09-01" "1st Place"
19. site:zindi.world "financial-stress-prediction-challenge-2026-09-01" winner
20. "2026-09-01" "liquidity_stress_next_30d"
21. "2026-09-01" "Financial Stress Prediction Challenge" Zindi GitHub
22. "September Edition" "liquidity stress" Zindi GitHub
23. "September Edition" "Financial Stress Prediction" GitHub
24. "0.735" "financial stress" Zindi September
25. "financial-stress-prediction-challenge-2026-09-01" Zindi leaderboard
26. "financial-stress-prediction-challenge-2026-09-01" score
27. "financial-stress-prediction-challenge-2026-09-01" github
28. "financial-stress-prediction-challenge-2026-09-01" rank
29. "financial stress prediction challenge" "0.735"
30. "Financial Stress Prediction Challenge" "0.744"
31. Zindi "Financial Stress Prediction Challenge (September Edition)" winner
32. Zindi "Financial Stress Prediction Challenge" September "1st"
33. Zindi "September Edition" liquidity stress winner
34. Zindi September financial stress challenge "rank 1"
35. Zindi financial stress challenge "private leaderboard" September
36. Zindi financial stress challenge September "GitHub" "1st place"
37. "m5_deposit_agents"
38. "v14_all_MZF_s50_avg5_mrank"
39. "0.735747898"
40. "0.744624874"
41. "75o4hiai"
42. "Abdo_VDL" financial stress
43. site:github.com "financial stress prediction challenge" "September" "winner"
44. site:github.com "financial stress prediction challenge" "September" "1st"
45. site:github.com "financial stress prediction challenge" "top" "September"
46. site:github.com "liquidity stress" "September Edition"
47. site:github.com "financial stress" "0.735" zindi
48. "Financial Stress Prediction Challenge" "September Edition" Zindi winner
49. site:zindi.world/competitions "September Edition" "Financial Stress"
50. site:zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01 [tool error]
51. site:zindi.world/leaderboard "Abdo_VDL"
52. site:zindi.world/community "Abdo_VDL"
53. "zaher-m" Zindi financial stress
54. "Mahmoud Zaher" Zindi "financial stress"
55. site:zindi.africa "Financial Stress Prediction Challenge" "September" winner
56. site:linkedin.com Zindi "Financial Stress Prediction" September 2026 winner
57. "0.735756159" Zindi
58. "0.744620606" Zindi
59. github "zaher-m" "financial stress"
```

# Appendix B — all 18 direct `webfetch` URLs

“Completed” below describes the fetch tool call; the Zindi September direct routes themselves returned not-found content.

| # | URL | fetch result / finding |
|---:|---|---|
| 1 | <https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place> | completed; runner-up repository |
| 2 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard> | completed; 404 page |
| 3 | <https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard> | completed; 404 page |
| 4 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01> | completed; 404 page |
| 5 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/discussions> | completed; 404 page |
| 6 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard/teams> | completed; 404 page |
| 7 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-09-01/leaderboard/teams/competitions/financial-stress-prediction-challenge-2026-09-01> | completed; nested route not found |
| 8 | <https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-09-01> | completed; competition object not found |
| 9 | <https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-09-01/participations?page=0&per_page=100> | tool error; endpoint unavailable, then alternative retained participation routes used |
| 10 | <https://github.com/Anik-Chowdhury/ZIndi-Beginner-Track-Financial-Stress-Prediction-Challenge-August-Edition-> | completed; August candidate |
| 11 | <https://github.com/GeovanioH/Financial-Stress-Prediction-Challenge> | completed; post-close candidate |
| 12 | <https://github.com/kiptoolangz-rizzy/Financial-Stress-Prediction-Challenge> | completed; post-close candidate |
| 13 | <https://github.com/RockieRaheem/Financial-Stress-Prediction-Challenge> | completed; ordinary candidate |
| 14 | <https://github.com/Sagacity-Wurld/Machine-learning---Financial-stress-prediction-challenge> | completed; post-close candidate |
| 15 | <https://github.com/konatesouleymane/financial-stress-prediction-2026> | completed; ordinary candidate |
| 16 | <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard> | completed; current-edition comparison surface |
| 17 | <https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09> | completed; current-edition comparison surface |
| 18 | <https://zindi.world/competitions> | completed; catalogue entry point |

# Appendix C — all 69 shell-surface records

This is the compact, ordered inventory of the shell-surface transcript. Loops are represented by their exact endpoint/query templates and stated ranges; the full executable commands remain in `web-surface-transcript.txt`.

1. GitHub API code search: `q=liquidity_stress_next_30d`.
2. `git clone` runner-up repository `https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place.git`.
3. Zindi HTML GETs: world leaderboard, world competition, world discussions, and `zindi.africa` leaderboard for the September slug.
4. Zindi world September leaderboard GET and local HTML capture.
5. Zindi API GETs: exact competition; competition participations; competition leaderboard; competition discussions; competition search by exact slug; competition page 0 search `financial stress`.
6. Zindi catalogue GET pages 0–9 (`per_page=100`) with financial/stress/liquidity/exact-slug filters.
7. Wayback CDX for world, Africa, and API exact-slug wildcards; Arquivo text search for the world leaderboard.
8. grep.app queries: `financial-stress-prediction-challenge-2026-09-01`; `"financial stress prediction" zindi september`; `liquidity_stress_next_30d`; `"Financial Stress Prediction Challenge"`; `topic:zindi financial stress`.
9. GitHub HTML repository search: `financial-stress-prediction-challenge-2026-09-01`; `"financial stress prediction" zindi september`; `liquidity_stress_next_30d`; `"Financial Stress Prediction Challenge"`; `topic:zindi financial stress`.
10. GitHub HTML repository and code search for: `"Financial Stress Prediction Challenge"`; `"Financial Stress Prediction" zindi`; `liquidity stress zindi`; `financial stress zindi`; `financial-stress-prediction`; `September Edition zindi`.
11. GitHub API repository searches for `"Financial Stress Prediction Challenge"` and `financial stress zindi`; user search `Abdo_VDL`; `users/Abdo_VDL/repos`.
12. Browser session: navigate to the exact September leaderboard; wait for network idle; read URL/text/network/console errors; screenshot; close tab.
13. GitHub API repository searches: `"Financial Stress Prediction Challenge"`; `financial stress zindi`; `liquidity stress zindi`; `financial-stress-prediction`; `September Edition zindi`; `topic:zindi stress`; `topic:financial-stress`; `topic:liquidity-stress`; `zindi winner`.
14. GitHub API code searches: `"financial-stress-prediction-challenge-2026-09-01"`; `"liquidity_stress_next_30d"`; `"Financial Stress Prediction Challenge (September Edition)"`; `"Financial Stress Prediction Challenge"`; `"m5_deposit_agents"`; `"v14_all_MZF_s50_avg5_mrank"`.
15. GitHub API README/description searches: `"Financial Stress Prediction Challenge" in:readme`; `"Financial Stress Prediction Challenge" in:description`; `"liquidity stress" zindi in:readme`; `"financial stress" zindi in:readme`; `"September Edition" zindi in:readme`; `"2026-09-01" zindi in:readme`; `"liquidity_stress_next_30d" in:readme`; `"0.735" "financial stress" in:readme`; `"1st place" "financial stress" zindi in:readme`.
16. GitHub avatar GETs and API profiles for: `Abdo_VDL`, `AbderrahmaneTB`, `clearout`, `Ethan233`, `Alihezaveh`, `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, `Summit`, `harshithvarma007`, `Chipistay_1`, `NathanielC`, `shalini_1506`, `Sharruk_S`, `mohboc`, `taiki34`.
17. GitHub API user/repos/public-events for `Abdo_VDL` and `AbderrahmaneTB`.
18. Git clone sweep for 18 exact repositories: `RockieRaheem/Financial-Stress-Prediction-Challenge`; `Anik-Chowdhury/ZIndi-Beginner-Track-Financial-Stress-Prediction-Challenge-August-Edition-`; `taiki34/financial-stress-prediction-study`; `Chrisolande/liquidity`; `Chrisolande/final_submission`; `raybesiga/scuba`; `khalwaniev/financial-stress-prediction`; `NeelM47/financial-stress-prediction`; `irene2024hub/Financial-Stress-Prediction-using-Machine-Learning`; `HeroVoltsy/FinancialStressPrediction`; `Rudolf-Staline/financial-stress-prediction`; `Sharruk/financial-stress-prediction`; `GeovanioH/Financial-Stress-Prediction-Challenge`; `kiptoolangz-rizzy/Financial-Stress-Prediction-Challenge`; `esalimbacyberhub-lgtm/liquidity-stress-prediction`; `coleRodneyMigisha/zindi-financial-stress-prediction`; `amkkoussay/amkkoussay`; `Ogoun09gerbad/Home_Challenge_Zindi`.
19. GET Zindi static JS bundle `https://zindi-app.lon1.digitaloceanspaces.com/static-site/production/bundles/index.Cr2aEaPl.js` and inspect API/participation strings.
20. Zindi API base/path matrix: bases `api.zindi.world/v1`, `api.zindi.world/api/v1`, `zindi.world/api/v1`, `api.zindi.africa/v1` × paths `/competitions`, `/competitions?page=0&per_page=100`, `/competitions/?page=0&per_page=100`, `/community/leaderboard`, exact September leaderboard, exact September participations.
21. Zindi competition catalogue variants: pages 0/1/2; `search=financial stress`; `q=financial stress`; `filter=financial stress`; `limit=100&offset=0`.
22. GitHub API profiles and public events for 11 candidate owners: `RockieRaheem`, `Anik-Chowdhury`, `Chrisolande`, `taiki34`, `khalwaniev`, `raybesiga`, `NeelM47`, `Rudolf-Staline`, `Sharruk`, `irene2024hub`, `HeroVoltsy`.
23. Zindi competition catalogue pages 0–5 and complete local catalogue capture.
24. Zindi profiles + `participations?page=0&per_page=1000&sort=rank` for 15 handles: `Abdo_VDL`, `AbderrahmaneTB`, `clearout`, `Ethan233`, `Alihezaveh`, `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, `Summit`, `harshithvarma007`, `Chipistay_1`, `NathanielC`, `shalini_1506`, `mohboc`, `taiki34`.
25. Zindi path probes: September competition participations, leaderboard, `leaderboard_entries`, `/leaderboard/{slug}`, `/leaderboard_entries/{slug}`, `/participations?competition={slug}`, competition submissions, competition discussions, `/competition-participations/{slug}`, competition object, and `users/Abdo_VDL/participations`.
26. GitHub API profiles for the 11 candidate owners (repeat with sparse fields).
27. GET and capture `users/Abdo_VDL/participations` without pagination parameters.
28. GET GitHub API `rate_limit`.
29. GitHub API profiles for the 11 candidate owners (retry).
30. Zindi profiles for 12 October/top-participant handles: `clearout`, `Ethan233`, `Alihezaveh`, `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, `Summit`, `harshithvarma007`, `Chipistay_1`, `NathanielC`, `shalini_1506`, `mohboc`.
31. Zindi profiles for 13 handles (retry set including `taiki34`).
32. GitHub HTML `.json` and API profile checks for the 11 candidate owners, stopping at the first successful form.
33. Zindi route variants: numeric competition 235206 (`/competitions/235206`, participations, leaderboard, rankings), participation IDs 235206/19, competition-id leaderboard filters, user query `financial stress` with/without leaderboard type, hidden catalogue, and all-status catalogue.
34. Zindi participation filtering for `Abdo_VDL`, `clearout`, `Ethan233`, `AliHezaveh`, `mohboc`, `Summit`, `harshithvarma007`, `NathanielC`, `shalini_1506`.
35. Zindi `/users` pages 0 and 1 at 10/page plus page 0 at 100/page.
36. GET and capture the exact September Zindi HTML; extract script URLs.
37. Zindi September competition participations variants: empty, page/per-page 50, metric-empty form, per-page 300, page 1, sorted rank, competition-id form; each with and without AJAX headers.
38. Zindi participation endpoint checks for sibling slugs: `liquidity-stress-early-warning-challenge`, `financial-stress-prediction-challenge-2026-10-09`, `financial-stress-prediction-challenge-2026-08-01`, `financial-stress-prediction-challenge-2026-07-01`.
39. GET and capture Zindi `/users?page=0&per_page=100`.
40. Zindi participation lookups for 12 candidate owners, trying canonical, lowercase, and hyphen-stripped spellings.
41. Zindi `/users` filter variants: competition leaderboard type, exact `competition_id` with/without leaderboard type, competition-id camel case, query `Abdo_VDL`, query `Abdo`, country `dz`.
42. Zindi leaderboard route variants across `api.zindi.world/v1`, `api.zindi.africa/v1`, and `api.zindi.world/api/v1`: `/leaderboards`, `/leaderboard`, exact competition leaderboard with/without slash/page params, and exact competition participations sorted by rank.
43. Zindi `/users?competition_id={exact slug}&page={0..3}&per_page=100`; capture all four pages and the assembled list.
44. Zindi profiles for `hamzalal`, `james_mayen`, `Rahmat9009`, `DamonC`, `meganomaly`, `DengJokAkuany`, `Zithobe`, `loGan7`, `Deysholey`, `Satoshi`.
45. Zindi participation receipts for the same 11 handles plus `Abdo_VDL`.
46. Concurrent Zindi participation retrieval for all 306 participant accounts from the competition-filtered user list; capture the 212 matching rows/210 IDs.
47. Zindi profiles for `zaher-m`, `Deysholey`, `Arcieeh`, `devinaasa`, `Abdo_VDL`.
48. Zindi team/participation route probes for `zaher-m`: user teams, participation 235, user object, exact competition my-team, user my-team, teams filtered by username, participation competition-id filter, and user query.
49. GitHub API repository searches: `"zaher-m"`; `"zaher m" zindi`; exact slug; exact edition title; `"0.735756159"`; `"0.744620606"`.
50. GitHub API profiles for `zaher-m`, `Deysholey`, `Arcieeh`, `devinaasa`, `AbderrahmaneTB`.
51. GitHub API repos + public events for `zaher-m`, `Deysholey`, `Arcieeh`, `devinaasa`.
52. GitHub HTML profile/repository/stars/followers tabs for `zaher-m`, `Deysholey`, `Arcieeh`, `devinaasa`.
53. Zindi `/users` exact-slug variants: per-page 10; sort/order; private leaderboard flags; leaderboard-type combinations.
54. GitHub API commit/repository searches: `author:zaher-m financial`; `author:zaher-m liquidity`; `author:zaher-m zindi`; `author:zaher-m stress`; `author:zaher-m competition`; `user:zaher-m zindi`; `user:zaher-m financial`; `user:zaher-m liquidity`.
55. GitHub API commit/repository/issue searches: `"financial stress" zindi`; `"liquidity stress" zindi`; `"financial-stress-prediction"`; `"liquidity_stress_next_30d"`; `"financial stress prediction challenge"`; `"September Edition" zindi`.
56. Google searches for username variants `zaher-m`, `MahmoudZaher`, `Mahmoud-Zaher`, `MahmoudZaherr`, `MahmoudZaher1`, `MahmoudZaherAI`, each with `zindi financial stress`, `"Mahmoud Zaher" zindi`, and `"Mahmoud Zaher" "financial stress"`.
57. Zindi discussions/blog probes: competition-id with competitions/content; competitionId; query `financial stress`; query `September Edition`; winner user discussions; blog query and blog search.
58. Bing and DuckDuckGo for eight queries: `"zaher-m" "financial stress"`; `"Mahmoud Zaher" "Zindi"`; `"financial stress prediction" "September Edition" Zindi`; `"0.735756159"`; `"0.744620606"`; `"zaher-m" zindi`; `site:github.com/zaher-m financial`; `site:linkedin.com/in "Mahmoud Zaher" Zindi`.
59. Zindi discussions page 0 with competitions/content; inspect response shape.
60. GitHub HTML code/commit/repository searches and grep.app: target-column code search; target-column + winner-user code search; `author:zaher-m` commits; `user:zaher-m` repositories; grep.app target column, exact slug, and `zaher-m`.
61. GitHub API `users/zaher-m/repos?type=all&per_page=100` and fork-network GET for every returned repository.
62. Parsed Bing results for eight queries: the first six from item 58, plus `site:github.com "financial stress prediction challenge" "September"` and `site:linkedin.com/in Zindi "Financial Stress Prediction Challenge"`.
63. Zindi discussions parameter variants: plain; competitions/content; exact competition id; exact competitionId.
64. GitHub HTML commit searches, pages 1–5: `author:zaher-m`; `author:"Mahmoud Zaher"`; `author:zaher-m financial`; `author:zaher-m stress`; `author:zaher-m zindi`; `author:zaher-m liquidity`.
65. GitHub API `users/zaher-m/gists` and `users/zaher-m/stars`.
66. Zindi global discussions pages 0–77, `per_page=100`, competitions/content included; capture September matches and per-competition counts.
67. Repeat of GitHub HTML commit searches from item 64.
68. Repeat of GitHub API gists/stars from item 65.
69. Local SHA-256 operation over the core local evidence files (not a network operation).

## 10. Closure

Target A is closed as an **exhaustive negative result for the September winner artefact**. The final winner and rank are known, but the winner's published recipe is not publicly recoverable from the checked surfaces. No unverified repository was promoted, and no new board or model decision was made.
