# Round 13 — Target D findings: October forum + “Nestor Arriaga / estrato” lead

**Run date:** 2026-11-28  
**Scope:** WEB-ONLY recon for `/home/kish/.opencode/plan/round-13-winner-recon.md` §3.4  
**Competition checked:** `Beginner Track: Financial Stress Prediction Challenge (October Edition)`  
**Competition slug / API id:** `financial-stress-prediction-challenge-2026-10-09`  
**Competition window in the global API:** 2026-09-30T22:00:00.000Z to 2026-11-29T21:59:59.999Z

## Executive verdict

**Target D is a negative result for the pre-close forum.** No qualifying October-edition recipe, notebook, repository, model description, OOF metric, test vector, or write-up was found in the publicly retrievable material.

**The “Nestor Arriaga / estrato” lead was not resolved into a competition artefact.** The matching public identity is a Mexican natural-resources / geospatial analyst. The only `ESTRATO` evidence found is:

1. profile/portfolio prose for a territorial-intelligence/GIS prototype;
2. a portfolio repository that contains screenshots and descriptive metadata for that prototype; and
3. no published `ESTRATO` competition code or liquidity-stress model in the fetched tree.

The alleged **24 November 2026** post was not found. The one exact Nestor Arriaga LinkedIn post recovered was the portfolio/cartography post with activity ID `7500246918481096704`; the activity-ID timestamp and the page's relative date both put it on **2026-08-31**, not 24 November. Its text is about sharing a Chapingo portfolio and contains no Zindi or first-place claim.

Accordingly:

- there is **no candidate** for the §2 G0–G4 workflow;
- there is **no mechanism or published metric** to reproduce;
- there is **no board gain to predict** under plan §1.4; and
- **no web source was used to change a model, reopen a closed lever, select a slot, prepare a board probe, or make a ship decision.**

The only operational conclusion is narrower: keep the current pair unchanged on the basis of the already-existing project state, and perform the planned 1–3 December post-close write-up harvest.

## 1. Claims versus evidence

| Claim | Evidence | Assessment |
|---|---|---|
| The current October edition has exactly six publicly indexed pre-close threads. | The global discussions API's newest 1,000-record page covers 2026-11-28 back to 2026-06-13, which fully spans this competition's 2026-09-30 start. Filtering that page by the exact competition id returned six records. Pin: `current_discussions_match.json`, SHA-256 `c3302197668e9e0b461870cd0457a5c8154ef1db51b0bd3bec11f006f0530b65`. | Supported for the public index. |
| None of the six accessible thread bodies/snippets contains a recipe, code, notebook, metrics, or public-split reconstruction. | The six records' accessible `content_text` and `last_comment` fields are reproduced in §3. | Supported for the accessible fields. |
| The six threads can be fully read. | They cannot: `GET /v1/discussions/{id}` and `GET /v1/discussions/{id}/comments` returned 404 for every id, and the current competition detail endpoint returned `{"data":{}}`. The competition is marked `is_access_restricted: true`; its public competition and nested-discussion pages returned “Page not found”. | Disproved. Full bodies/comments are an explicit access limitation. |
| The matching Nestor Arriaga identity is connected to the October competition. | No retrieved page or file connects that profile to Zindi, liquidity stress, `liquidity_stress_next_30d`, or a leaderboard handle. | Unsupported; no positive evidence found. |
| The matching Nestor profile's `ESTRATO` is a liquidity-stress model or feature family. | The profile index describes it as “inteligencia territorial para México”; the fetched portfolio calls it “inteligencia territorial sobre capas oficiales”, a polygon diagnosis/actor-network/scenario-comparison tool with demonstration figures. | Disproved for the identified `ESTRATO`. |
| `estrato` is code. | The portfolio tree contains ESTRATO metadata, screenshot assets, and generic portfolio-rendering code. `web/scripts/build_sistemas.py` says the captures originate in applications outside the repository and that only optimized derivatives and a neutral manifest are public. | It is a **project name and product concept**, with portfolio presentation code/assets; the ESTRATO application source is not in the fetched repository. |
| A 24 November Nestor post proves first place. | No exact 24 November post or activity URL was recovered. The recovered post is the 31 August cartography/portfolio post and makes no first-place claim. | Uncorroborated. The alleged post itself remains unresolved, while the identified public identity is unrelated. |
| A published October recipe exists elsewhere on the web. | Searches covered Zindi, LinkedIn, GitHub, Kaggle, and generic web/blog discovery; no repository or write-up tying a qualifying artefact to this edition was found. | Negative within the checked surfaces. |
| The March `AI4EAC Liquidity Stress Early Warning Challenge` threads count as October evidence. | Its slug is `liquidity-stress-early-warning-challenge`, and its API metadata gives 2026-03-28 to 2026-03-29. Its 11 discussions were separately captured and excluded. | Disproved; different edition. |

## 2. Candidate artefacts and provenance

### 2.1 The only concrete `ESTRATO` code candidate: Nestor Arriaga's portfolio

**Canonical repository:** <https://github.com/NestorArriaga/portfolio_nestor_arriaga>  
**Immutable commit:** `d3ffa872dcb69f2a7e46341effa0c1785439886d`  
**Commit URL:** <https://github.com/NestorArriaga/portfolio_nestor_arriaga/commit/d3ffa872dcb69f2a7e46341effa0c1785439886d>  
**Commit time:** 2026-08-17T21:46:59Z  
**Commit message:** `finalize portfolio navigation and downloads`  
**Tree API snapshot:** <https://api.github.com/repos/NestorArriaga/portfolio_nestor_arriaga/git/trees/d3ffa872dcb69f2a7e46341effa0c1785439886d?recursive=1>

Pinned API metadata:

| Local pin | SHA-256 | What it establishes |
|---|---|---|
| `github_portfolio_commit.json` | `ba534824b29479d38a61052e75f6ade1b015366247afc50a63ebb6001bf9f2ac` | Commit SHA, time, message, and canonical URL. |
| `github_portfolio_tree.json` | `d89d8a61f0c4df2df41501135f0bd719814910c1c4ca38e4e789ddc3aa59ca8d` | Recursive tree at the pinned commit; `truncated: false`, 1,125 entries. |
| `github_nestor_repos.json` | `d2e8d9008383fa19824d419b28096b677c7fa24774d49e7f0d16dc17cc1f8f19` | Public repository list for `NestorArriaga`. |

Fetched files, pinned by the immutable commit:

| Canonical raw URL at the pinned commit | Local file | SHA-256 |
|---|---|---|
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/README.md> | `github_portfolio_README.md` | `58056896672a7e75e33c087c43bffdd53112322d5d142c115e9bf07eae01af92` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/package.json> | `github_portfolio_web__package.json` | `8c09629165847d082580fd88d12ad359846881229b8d50e871245e25df79f255` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/public/sistemas/manifest.json> | `github_portfolio_web__public__sistemas__manifest.json` | `40d3d098d246e8858d985847463c8e4c84d53f01e0fefec38ff3cf62b728c507` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/scripts/build_sistemas.py> | `github_portfolio_web__scripts__build_sistemas.py` | `8f74d4b82e34f3cee70d14ecc44b02e4844702176500b8e699c908e8e7224855` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/components/sistemas/registro.ts> | `github_portfolio_web__src__components__sistemas__registro.ts` | `d4c711e900283e7860581ab045b530b3a5a7c245f327303510e85972c3a7070d` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/components/sistemas/Sistema.tsx> | `github_portfolio_web__src__components__sistemas__Sistema.tsx` | `0f6cc77338a21dd2e6849bce761ca5d3bc4ad9a7ed2c70add52757ba10fd273a` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/content/cases.ts> | `github_portfolio_web__src__content__cases.ts` | `ae79da0311ef6694c8208740ef735b10d751ad12b616884c462bd48cb7751cab` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/content/cv.ts> | `github_portfolio_web__src__content__cv.ts` | `9ad594ddeebd09aac74d54d99abeb0881749e02307a198c9d4c714af4d90a843` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/content/home.ts> | `github_portfolio_web__src__content__home.ts` | `be6e47030ddf87899832d9bb25b9b91b5c6da26a356b4d685e0b0187ae1e62a8` |
| <https://raw.githubusercontent.com/NestorArriaga/portfolio_nestor_arriaga/d3ffa872dcb69f2a7e46341effa0c1785439886d/web/src/content/identity.ts> | `github_portfolio_web__src__content__identity.ts` | `9f74541005c45c77be06792fc4c048fe8eb7b2719392193327d95bb7d9ca8b1c` |

Two guessed raw paths returned 404 and were not saved: `web/src/data/portfolio.ts` and `web/src/data/sistemas.ts`.

**What the repository actually contains for ESTRATO:**

- `README.md` calls the site “Portafolio Atlas”, describing cartography, territorial analysis, landscape, and four digital systems; ESTRATO is one of those four systems.
- `web/src/components/sistemas/registro.ts` defines ESTRATO as a **prototype** whose capability is “inteligencia territorial sobre capas oficiales”. Its actions are “cruzar / relacionar / comparar”; its function is to overlay official layers, diagnose constraints and risks for a polygon, display an actor network, and compare scenarios. Its scope says “Prototipo funcional con proyecto y cifras de demostración.”
- `web/public/sistemas/manifest.json` contains three ESTRATO screenshots dated 2026-08-11 and explicitly labels the project and figures as demonstration data; the base map credit is OpenStreetMap.
- The recursive tree's `web/public/sistemas/s02-estrato/` subtree contains only nine optimized `.webp` image derivatives.
- `web/scripts/build_sistemas.py` states that the captures originate outside the repository and that only optimized images and a neutral manifest are made public. It also says the local source/provenance record lives outside the repository.
- `web/src/components/sistemas/Sistema.tsx` is a generic Next/React page that renders those screenshots and metadata; it is not a liquidity-stress model.

**Mechanism family:** geospatial / GIS decision support (official-layer overlay, territorial diagnosis, actor network, scenario comparison), not tabular stress classification and not either transferable family in plan §1.4.

**Reproduction/provenance status:** the repository and files are now provenance-pinned, but this is a **negative candidate**, not a found solution. Its ESTRATO application source is absent; there is no model, training protocol, OOF log loss/AUC, test vector, or October-edition linkage. Therefore there is nothing to reproduce and no reproduction was attempted or claimed.

### 2.2 GitHub repository list for the matching identity

**Canonical API:** <https://api.github.com/users/NestorArriaga/repos?per_page=100&sort=full_name>  
**SHA-256 of response:** `d2e8d9008383fa19824d419b28096b677c7fa24774d49e7f0d16dc17cc1f8f19`

The five returned public repositories were:

1. `CEAFLO` — <https://github.com/NestorArriaga/CEAFLO>
2. `mapa_cartografia_participativa_chapingo` — <https://github.com/NestorArriaga/mapa_cartografia_participativa_chapingo>
3. `plataforma_maiz` — <https://github.com/NestorArriaga/plataforma_maiz>
4. `Plataforma_prueba` — <https://github.com/NestorArriaga/Plataforma_prueba>
5. `portfolio_nestor_arriaga` — <https://github.com/NestorArriaga/portfolio_nestor_arriaga>

None was identified as an October financial-stress solution. The first four were not downloaded because the fetched public repository metadata, descriptions, and the resolved portfolio evidence did not suggest a qualifying artefact. A later attempt to inspect GitHub events was rate-limited (`403`, GitHub API rate limit), so that optional surface was not available.

### 2.3 Incidental October-related search hits that are not candidate artefacts

These appeared in the pinned search-result transcript but do not supply code, a write-up, a model description, or an OOF protocol:

| Search hit | Published material actually visible | Why it is not a candidate |
|---|---|---|
| <https://github.com/amkkoussay> | Self-reported profile text: October edition, “Rank #56 of 196”, “best public score 0.7360881”, 25 submissions. | Profile metadata only; no solution repository, mechanism, OOF metric, or immutable artefact was fetched. It is not a winner artefact. |
| <https://linkedin.com/in/salphine-chemos> | Self-reported profile snippet: “Zindi Financial Stress Prediction Challenge (Ranked 76th, ROC AUC 0.91, Log Loss 0.24)”. | No recipe/code/test vector; metrics are not platform receipts and do not identify the October edition unambiguously. |
| <https://linkedin.com/in/gobinath-r-c-79a736246> | Indexed profile snippet: “Financial Liquidity Stress Prediction (Zindi) Developed a binary classification pipeline to predict 30-day liquidity distress across 70,000 …” | Prose only; no code, protocol, metrics, or repository. It is unrelated to Nestor Arriaga. |
| <https://linkedin.com/in/mouhamadmm> | Indexed profile snippet: “1st Place Hackathon … Financial Stress Solution Hackathon on Zindi.” | This is the March AI4EAC edition, not the October edition; excluded to avoid edition conflation. |

These metrics are quoted only as **published self-reports in search snippets**, not as authenticated platform receipts. None was used in a decision.

## 3. October-edition forum: exact indexed threads and accessible content

The authoritative accessible snapshot is:

- **Endpoint:** <https://api.zindi.world/v1/discussions?page=0&per_page=1000&include_competitions=true&include_content=true>
- **Local pin:** `zindi_global_discussions_page0_api.json`
- **SHA-256:** `56c407602d979ec46b86f5e0aa130005601900d1dc2bbafb3e6b6611f09dfe77`
- **Window:** newest 1,000 discussions, from 2026-11-28 through 2026-06-13.
- **Exact filter:** `competition.id == "financial-stress-prediction-challenge-2026-10-09"`.
- **Result:** six matches.

The filtered records are also pinned separately as `current_discussions_match.json`, SHA-256 `c3302197668e9e0b461870cd0457a5c8154ef1db51b0bd3bec11f006f0530b65`.

| Id | Published UTC | Author | Accessible body (`content_text`) | Accessible last comment | Recipe/artefact in accessible fields? |
|---|---|---|---|---|---|
| `36590` | 2026-11-26 | `taskforce` | “honestly this is one of the best competitions i've come across on zindi. i haven't seen many competitions this ineresting. really enjoying this one!” | none; `comments_count: 0` | No |
| `35823` | 2026-11-04 | `security` | “good morning please how is the training and modelling going for u people” | none; `comments_count: 0` | No |
| `35477` | 2026-10-21 | `Wogenie` | “Why still hard” | `taskforce`: “what lag ?” | No |
| `35471` | 2026-10-21 | `HHYurdagul` | “How is liquidity_stress_next_30d defined? For example, is it a balance threshold, a failed transaction, or an overdraft within the 30 days after the observation date? Also, is the public/private sp…” (API truncates at 200 characters) | `security`: “Binary target label. 1 indicates liquidity stress for that customer snapshot entry and 0 indicates no liquidity stress.” | No recipe; only a target-label clarification |
| `35414` | 2026-10-19 | `UdeaniIzuchukwu` | “Hello everyone. This is my first time in this competition. I wanted to ask if creating new features or dropping features that may weaken the model is permitted.” | `UdeaniIzuchukwu`: “Thank you very much. This was helpful” | No recipe. One earlier comment exists but its body is not exposed by this endpoint. |
| `35357` | 2026-10-16 | `delismajiko` | “Hi everyone” | `Pros_per`: “hi” | No |

**Exact API/page checks for those six:**

For each id in `{35471, 35477, 35414, 35357, 36590, 35823}`:

- `GET https://api.zindi.world/v1/discussions/{id}?include_content=true&include_competitions=true&per_page=100` → `404`, 43-byte `{"data":{"errors":{"message":"not found"}}}`;
- `GET https://api.zindi.world/v1/discussions/{id}/comments?include_content=true&include_competitions=true&per_page=100` → the same `404`.

Also checked:

- `GET https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09` → HTTP 200 with empty `{"data":{}}`; pinned as `current_competition.json`, SHA-256 `7fb9d166d1a15bce0b9f085f3818946fd9297e4513a4a034a0ceb749292b4c0d`.
- `GET https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/discussions?page=0&per_page=100&include_competitions=true&include_content=true` → 404; pinned as `current_discussions.json`, SHA-256 `48979a993ed9b6f07289d7138e3c9abe0c8fcf58bc517a50222be718c77c74b0`.
- `GET https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09` → “Page not found”.
- `GET https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/discussions` → “Page not found”.
- `GET https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard` → “Page not found”.
- `GET https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/discussions/36590` → “Page not found”.
- The same four nested URLs under `https://zindi.africa/...` redirected to `zindi.world` and returned the same “Page not found”.

**Why this is an explicit negative rather than a positive find:** the public index is complete for the competition's entire pre-close lifetime, and all six accessible body/last-comment fields contain no recipe. Full comments remain unavailable because the edition is access-restricted, so the claim is precisely “no qualifying artefact in the publicly retrievable pre-close forum”, not “no private/inaccessible comment could ever contain one”.

### 3.1 March edition checked only to prevent conflation

- **Canonical competition:** <https://zindi.world/competitions/liquidity-stress-early-warning-challenge>
- **API discussions endpoint:** <https://api.zindi.world/v1/competitions/liquidity-stress-early-warning-challenge/discussions?page=0&per_page=100&include_competitions=true&include_content=true>
- **Local pin:** `comp_discussions.json`, SHA-256 `a6e7462d8274495164a20133ff858b756fd49dfb55e24377b2e56cc64e7302c6`.
- **Result:** 11 discussions.
- **Dates from API metadata:** 2026-03-28T07:00:00.000Z to 2026-03-29T12:15:00.000Z.

This is the earlier AI4EAC hackathon, with the sibling multi-target submission format. It was not counted as October evidence, and its first-place/write-up claims were not used.

## 4. The Nestor Arriaga / `estrato` claim

### 4.1 Identity resolution

**Matching public profile:** <https://www.linkedin.com/in/nestor-arriaga-9198072b5>  
**Indexed profile description:** “Natural Resources Engineer and Early-Career Researcher | Territory, Rurality and Landscape”, based in Aguascalientes, Mexico.

The indexed profile's project entry reads:

> “ESTRATO — Inteligencia territorial para México”  
> “ESTRATO es un prototipo funcional de inteligencia territorial para México, diseñado para convertir información geoespacial compleja en decisiones claras para proyectos…”

The pinned GitHub repository independently corroborates that this is a geospatial territorial-intelligence prototype and supplies the implementation-level evidence described in §2.1.

No checked source associates this profile with:

- Zindi or this competition;
- `liquidity_stress_next_30d`;
- the leaderboard handle `clearout`;
- a liquidity-stress model, notebook, or submission; or
- a first-place finish in the October edition.

### 4.2 The exact post that was recovered is not the alleged post

**Canonical post:** <https://es.linkedin.com/posts/nestor-arriaga-9198072b5_cartography-gis-geospatial-activity-7500246918481096704-qaq1>  
**Fetched through:** <https://r.jina.ai/https://es.linkedin.com/posts/nestor-arriaga-9198072b5_cartography-gis-geospatial-activity-7500246918481096704-qaq1>  
**Local pin:** `linkedin_nestor_cartography_post_jina.md`  
**SHA-256:** `144f825629f3f981c1e8c388e8f7a6078741797b9a182e87077ae090416a48ac`

Its substantive text says, in translation, that the author is sharing the portfolio closing his Chapingo stage, containing cartography, territorial analysis, landscape, and information systems, and invites criticism from people working with territory, data, or cartography. It contains no Zindi, challenge, liquidity-stress, or first-place statement.

The activity ID `7500246918481096704` yields `1788198213215` under the observed LinkedIn activity-ID timestamp encoding (`id >> 22`, epoch milliseconds), i.e. **2026-08-31T17:43:33.215Z**. The retrieved page independently displayed the post as “2 meses” old on 2026-11-28. This is consistent with August and inconsistent with 24 November.

For comparison, the same encoding maps the investigated 24-Nov interval to approximately activity IDs `7530782235033600000`–`7531140000000000000`; no exact Nestor activity URL in that interval was recovered.

### 4.3 LinkedIn access results

Direct/Jina checks made:

- `https://www.linkedin.com/in/narriaga` — search result only; initial web fetch error. This was a different profile (US finance/architecture background) and was discarded as a name collision.
- `https://www.linkedin.com/in/nestor-arriaga-9198072b5` and `https://es.linkedin.com/in/nestor-arriaga-9198072b5` — direct HTTP 999/authwall responses.
- `https://www.linkedin.com/posts/nestor-arriaga-9198072b5` — HTTP 404.
- Jina profile variants for `www`, `es`, and `http` — authwall/sign-up pages, so they did not expose full profile content.
- Jina `recent-activity` variants for `www`, `mx`, and `es` — authwall/sign-up pages.
- Jina profile with `?trk=public_profile_browsemap` — authwall/sign-up page.
- Jina exact cartography post — successfully retrieved as described above.

Direct search-engine pages checked:

- Google query for `"nestor-arriaga-9198072b5" financial stress` — HTTP 429/captcha.
- Bing query for `"nestor-arriaga-9198072b5" "financial stress"` — HTTP 200; no qualifying hit.
- DuckDuckGo HTML query for `"nestor-arriaga-9198072b5" "financial stress"` — HTTP 200; no qualifying hit.
- Brave query `site:linkedin.com/posts/nestor-arriaga-9198072b5` — HTTP 429.
- Mojeek with the same query — HTTP 403.
- Yahoo with the same query — HTTP 500.
- Ecosia with the same query — HTTP 403.
- Google News with the same query — HTTP 429/captcha.

The web-search integration itself remained usable and was used for the 74 exact queries listed in Appendix A.

## 5. Gate assessment and mechanism transfer

| Gate | Status | Reason |
|---|---|---|
| **G0 provenance** | Not satisfied for a competition candidate | The concrete repository was pinned by commit and file SHA-256, but it is a geospatial portfolio, not an artefact of the October competition. There is no URL+commit+file provenance for an October recipe because no such artefact was found. |
| **G1 reproduction** | Not reached | No candidate published OOF log loss/AUC under a stated protocol and no test vector. No reproduction was performed or claimed. |
| **G2 predicted board gain** | Not computable; eligible value is zero | There is no OOF gain. `ESTRATO` is a GIS decision-support family, not a family in §1.4, so no transfer ratio exists. Plan §9 says a missing transfer ratio is treated as zero. No gain can be credited. |
| **G3 implementability** | Not applicable | The identified mechanism concerns official-layer GIS overlays, polygon diagnosis, actor networks, and scenario comparison; it cannot be built into the existing liquidity-stress pipeline as a stronger recipe. |
| **G4 board probe** | Not reached | No source passed G0–G3, so no probe was pre-registered or submitted. |

## 6. Explicit negative result

### Negative result statement

As of the end of this Target D run on 2026-11-28, no qualifying public artefact for the **October 2026 Financial Stress Prediction Challenge** was found in any checked surface. Specifically, no October-edition solution repository, notebook, public write-up, feature recipe, ensemble recipe, CV protocol, OOF log loss/AUC, prediction vector, or reproducible mechanism was recovered.

### Why the surfaces are exhausted

1. **Forum enumeration:** the global API's newest 1,000-record page fully spans the competition period and yielded exactly six current-edition records. All six were checked; no accessible body or last-comment field contains a recipe.
2. **Forum depth:** every per-thread detail and comments endpoint was checked for all six ids and is blocked by the access restriction. The public pages are also unavailable. This is the only residual blind spot.
3. **The claimed post:** the matching identity and its ESTRATO project were resolved in indexed profile prose and in a pinned repository. The exact post found is dated 31 August and contains no first-place claim. The alleged 24-Nov post was not found; date-, exact-phrase-, profile-scoped, and LinkedIn-site searches did not recover it.
4. **Code surfaces:** GitHub search for the competition and for Nestor/ESTRATO, plus the matching user's complete public repository list, produced no October solution. The sole concrete ESTRATO repository is a geospatial portfolio and explicitly omits the ESTRATO application source.
5. **Public write-up surfaces:** Zindi, LinkedIn, GitHub, Kaggle, and generic web/blog discovery were searched. The only competition-related hits were self-reported participant profiles or the separate March edition; none contained a qualifying artefact.
6. **Edition confusion was actively checked:** the March challenge and Mouhamad Mamane's “1st place” hit were identified and excluded rather than counted for October.

This negative result does **not** claim that the inaccessible comments are empty. It claims that the complete publicly indexed thread set and all retrievable public artefacts contain no qualifying October solution.

## 7. Was any source used for a decision?

| Decision type | Used a Target D web source? | Explanation |
|---|---|---|
| Change slot 1 or slot 2 | **No** | No candidate passed any gate; no board-facing file changed. |
| Make or prepare a board submission | **No** | No probe was submitted or pre-registered. |
| Reopen a closed modelling lever | **No** | No published artefact supported a new lever. |
| Modify the notebook, feature pipeline, or ship gate | **No** | Target D was read-only outside `/tmp`. |
| Classify the Nestor/ESTRATO lead | **Yes |** The pinned forum/profile/repository evidence was used to reject the identified GIS project as a liquidity-stress candidate and to expose the name/date mismatch. |
| Set Target D's status | **Yes |** The complete public thread index and pinned candidate files support a **negative** status. No public metric from those sources influenced the result. |

No published metric from a Target D source was used to select a model. No reproduction was attempted.

## 8. Post-close harvest checklist for 1–3 December 2026

This is intentionally a **future** checklist; none of these actions was performed after close in this run.

1. **Re-read the private board and record the actual October winner/top 10** separately from the public leaderboard.
2. **Re-query the global discussions API** with the exact current-edition filter and a sufficiently large page to cover all records created after 2026-11-28. Diff the thread-id set against `{36590, 35823, 35477, 35471, 35414, 35357}`.
3. **Retry all six old thread detail/comment endpoints** after the access restriction lifts, especially thread `35414` (one comment body was still hidden) and `35471` (the original body was truncated in the public index).
4. **Check the competition discussions page** on both `zindi.world` and `zindi.africa`, plus each new thread's canonical competition-nested URL.
5. **Harvest likely write-up signals** in titles and bodies: `1st place`, `winner`, `solution`, `write-up`, `notebook`, `CV`, `OOF`, `log loss`, `ROC-AUC`, `feature engineering`, `ensemble`, `blend`, `calibration`, `private leaderboard`, and `reproducibility`.
6. **Ask Zindi/top-10 code-request recipients for their published code** if the platform requests it; pin the exact repository URL, commit SHA, notebook, and per-file SHA-256.
7. **Search GitHub only for newly published artefacts** using the exact October slug, `liquidity_stress_next_30d`, the winner/top-10 handles, and repository creation/push dates 2026-11-29 through 2026-12-03.
8. **Retry the Nestor lead** when the alleged 24-Nov post can be supplied with its exact activity URL or when GitHub's rate limit resets. Do not infer that the identified Mexican GIS profile is the claimant without a direct post linking it to Zindi.
9. **Check participant profile hits** (`amkkoussay`, `SALPHINE CHEMOS`, `gobinath R C`) only if they publish code or a recipe; do not treat profile snippets as solutions.
10. **Apply plan §2 in order:** pin first (G0), reproduce only a published protocol/test vector (G1), calculate the §1.4 family-adjusted gain (G2), and assess implementability (G3). A public score alone is not a candidate.
11. **Record a second explicit negative result** if the post-close surfaces remain empty, including every new query and exact page/API checked.

## 9. Complete web-surface inventory

### 9.1 Exact search queries

All 74 exact queries issued through the web-search integration are preserved in `/tmp/opencode/round13/D/websearch_queries.txt`, SHA-256 `ed2fc3da6558419f4b716c04e882e08ef75d75369c8b8291baf01e82afb28c09`. The returned-result transcript is pinned as `/tmp/opencode/round13/D/websearch_results_transcript.txt`, SHA-256 `94df7d739f641be232ab24f58107061e5b7868043a46b3192b8577469938f2f4`.

**Outcome grouping covering every query:**

- **1–16 — competition discovery/edition discrimination:** no October solution artefact; results were the March liquidity challenge, data.org's Financial Health challenge, unrelated competitions, or generic financial-stress material.
- **17–26 — first Nestor/LinkedIn/competition searches:** no matching first-place post; the initial `narriaga` result was a different US finance/architecture profile and was discarded.
- **27–36 — exact profile and ESTRATO searches:** resolved the Mexican geospatial profile and its GIS ESTRATO description; no competition or first-place post.
- **37–56 — exact-phrase, date, and “primer lugar” searches:** no 24-Nov Nestor post and no Zindi/first-place linkage; results were the same profile or unrelated territorial content.
- **57–64 — GitHub/ESTRATO searches:** found only the portfolio repository; no October solution.
- **65–74 — alternative project/award checks:** Urban Challenge, Reto Verde, GIS/territory, and award wording; no Zindi/challenge first-place linkage.

The exact query list is:

```text
01. Zindi Financial Stress Prediction Challenge October Edition discussions 2026
02. site:zindi.africa/competitions "Financial Stress Prediction Challenge" October 2026 discussions
03. "Nestor Arriaga" "estrato"
04. "Nestor Arriaga" "Financial Stress" Zindi
05. site:linkedin.com/posts "Nestor Arriaga" "first place" stress prediction
06. site:github.com "financial stress prediction" Zindi October 2026
07. site:kaggle.com "Financial Stress Prediction Challenge" Zindi
08. Zindi "estrato" liquidity stress
09. site:zindi.africa/competitions "Financial Stress Prediction Challenge (Beginner Track, October Edition)"
10. site:zindi.world/competitions "Financial Stress Prediction Challenge" "November 2026"
11. site:zindi.africa/competitions/liquidity-stress-early-warning-challenge/discussions/ "public" "split"
12. site:zindi.africa/competitions/liquidity-stress-early-warning-challenge/discussions/ "log loss"
13. site:zindi.africa/competitions/liquidity-stress-early-warning-challenge/discussions/ October Edition
14. "AI4EAC Financial Stress Prediction Challenge" October Edition
15. "Financial Stress Prediction Challenge" "29 Nov 2026"
16. "Financial Stress Prediction Challenge" "30 Nov 2026" Zindi
17. site:linkedin.com/posts "estrato" "Zindi"
18. site:linkedin.com/posts "estrato" "financial stress"
19. site:linkedin.com/posts "Financial Stress Prediction Challenge" "first"
20. site:linkedin.com/posts "Financial Stress Prediction Challenge" Zindi
21. site:linkedin.com/posts "Nestor Arriaga" Zindi
22. site:linkedin.com/in "Nestor Arriaga" data scientist
23. "Nestor Arriaga" Zindi
24. "Néstor Arriaga" Zindi OR "Financial Stress"
25. "Nestor Arriaga" "1st place" machine learning 2026
26. "Nestor Arriaga" "primer lugar" Zindi
27. "nestor-arriaga-9198072b5"
28. "Nestor Arriaga" "estrato" data science
29. "Nestor Arriaga" "estratos" machine learning
30. "Nestor Arriaga" "proyecto personal" "primer lugar"
31. "Nestor Arriaga" "proyecto personal" Zindi
32. site:linkedin.com/in/nestor-arriaga-9198072b5 "Zindi" OR "data" OR "machine learning"
33. site:linkedin.com/posts/nestor-arriaga-9198072b5
34. site:linkedin.com/posts/nestor-arriaga-9198072b5 estrato
35. site:linkedin.com/posts/nestor-arriaga-9198072b5 "1" "lugar"
36. site:linkedin.com/posts/nestor-arriaga-9198072b5 "challenge"
37. "ESTRATO — Inteligencia territorial para México"
38. "ESTRATO" "Nestor Arriaga" "primer lugar"
39. "ESTRATO" "Nestor Arriaga" LinkedIn
40. site:linkedin.com/posts/nestor-arriaga-9198072b5 ESTRATO
41. site:es.linkedin.com/posts/nestor-arriaga-9198072b5 ESTRATO
42. site:linkedin.com "nestor-arriaga-9198072b5" "1er lugar"
43. site:linkedin.com "nestor-arriaga-9198072b5" "primer lugar"
44. "Nestor Arriaga" ESTRATO "1o lugar" OR "1er lugar" OR "primer puesto"
45. "Nestor Arriaga" ESTRATO geospatial project 2026
46. "Nestor Arriaga" "Inteligencia territorial para México"
47. "nestor-arriaga-9198072b5" "November 24, 2026"
48. "nestor-arriaga-9198072b5" "24 de noviembre"
49. "Nestor Arriaga" "24 de noviembre de 2026" proyecto
50. "Nestor Arriaga" "24 Nov 2026"
51. site:linkedin.com/posts "Nestor Arriaga" "primer lugar" "proyecto"
52. site:linkedin.com/posts "Nestor Arriaga" "1er lugar" "proyecto"
53. site:linkedin.com/posts "Nestor Arriaga" "ganó" "lugar" ESTRATO
54. site:linkedin.com/posts "Nestor Arriaga" "primer puesto" territorio
55. "Nestor Arriaga" "ganador" ESTRATO México
56. "Nestor Arriaga" "concurso" ESTRATO geospatial
57. github "Nestor Arriaga" ESTRATO
58. github "estrato" "Nestor" geospatial Mexico
59. github "estrato" "inteligencia territorial" Mexico
60. "ESTRATO" "Nestor Arriaga" github
61. "ESTRATO" "primer lugar" "proyecto personal" Mexico geospatial
62. "estrato" "primer lugar" "proyecto personal" Zindi
63. "estrato" "1er lugar" "proyecto personal" Zindi
64. "estrato" "primer lugar" "Zindi" "Arriaga"
65. "Nestor Arriaga" "Urban Challenge" SEDATU GIZ
66. "Nestor Arriaga" SEDATU GIZ "primer lugar"
67. "Nestor Arriaga" "Reto Verde"
68. "ESTRATO" "Reto Verde"
69. "Nestor Arriaga" "ganó" "ESTRATO"
70. "Nestor Arriaga" "ganador" "primer lugar" GIS México
71. "Nestor Elihu Arriaga Gallegos" premio OR ganador OR lugar
72. "Nestor Elihu Arriaga" "Urban Challenge"
73. "Nestor Arriaga" "desafío" "primer lugar"
74. "Nestor Arriaga" "reto" "primer lugar"
```

### 9.2 Direct Zindi pages and APIs

March edition / edition control:

- <https://zindi.africa/competitions/liquidity-stress-early-warning-challenge>
- <https://zindi.africa/competitions/liquidity-stress-early-warning-challenge/discussions>
- <https://zindi.africa/competitions/liquidity-stress-early-warning-challenge/leaderboard>
- <https://zindi.world/competitions/liquidity-stress-early-warning-challenge>
- <https://zindi.world/competitions/liquidity-stress-early-warning-challenge/discussions>
- <https://zindi.world/competitions/liquidity-stress-early-warning-challenge/leaderboard>
- <https://zindi.world/competitions?active=1>
- <https://api.zindi.world/v1/competitions/liquidity-stress-early-warning-challenge>
- <https://api.zindi.world/v1/competitions?per_page=100&page=0>
- <https://api.zindi.world/v1/competitions?search=Financial%20Stress&per_page=100>
- <https://api.zindi.world/v1/competitions?active=true&per_page=100>
- <https://api.zindi.world/v1/competitions?page={0..5}&per_page=100> — 528 public catalogue records.
- <https://api.zindi.world/v1/competitions/liquidity-stress-early-warning-challenge/discussions?page=0&per_page=100&include_competitions=true&include_content=true>
- <https://api.zindi.world/v1/discussions?page=0&per_page=100&include_competitions=true&include_content=true>

October edition:

- <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09>
- <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/discussions>
- <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard>
- <https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/discussions/36590>
- The corresponding four `zindi.africa` URLs.
- <https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09>
- <https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/discussions?page=0&per_page=100&include_competitions=true&include_content=true>
- <https://api.zindi.world/v1/discussions?page=0&per_page=100&include_competitions=true&include_content=true&competition_id=financial-stress-prediction-challenge-2026-10-09>
- <https://api.zindi.world/v1/discussions?page=0&per_page=100&include_competitions=true&include_content=true&competition=financial-stress-prediction-challenge-2026-10-09>
- <https://api.zindi.world/v1/discussions?page=0&per_page=100&include_competitions=true&include_content=true&filters%5Bsearch%5D=Financial+Stress>
- <https://api.zindi.world/v1/discussions?page=0&per_page=500&include_competitions=true&include_content=false>
- <https://api.zindi.world/v1/discussions?page=0&per_page=1000&include_competitions=true&include_content=false>
- <https://api.zindi.world/v1/discussions?page=0&per_page=2000&include_competitions=true&include_content=false>
- <https://api.zindi.world/v1/discussions?page=0&per_page=1000&include_competitions=true&include_content=true>
- For each of the six ids, `/v1/discussions/{id}` and `/v1/discussions/{id}/comments` with `include_content=true`, `include_competitions=true`, `per_page=100`.

SPA/API discovery:

- <https://zindi-app.lon1.digitaloceanspaces.com/static-site/production/bundles/index.Cr2aEaPl.js> — pinned as `zindi_index.Cr2aEaPl.js`, SHA-256 `af0af11a0f328146f9dd8f4f0ae31e5c20166547f5ddb21f00aea8deb3b3c80e`.
- <https://zindi.world/competitions/liquidity-stress-early-warning-challenge/discussions> SPA shell — pinned as `zindi_liquidity_discussions.html`, SHA-256 `f83de6e65914c50cd7441b4286275b43eafe45cf4ea03b7c133a0919e7da8a2a`.

### 9.3 Direct LinkedIn/search pages and GitHub APIs

See §4.3 for the exact LinkedIn and search-engine URLs and outcomes.

GitHub:

- <https://api.github.com/users/NestorArriaga/repos?per_page=100&sort=full_name>
- <https://api.github.com/repos/NestorArriaga/portfolio_nestor_arriaga/commits/main>
- <https://api.github.com/repos/NestorArriaga/portfolio_nestor_arriaga/git/trees/d3ffa872dcb69f2a7e46341effa0c1785439886d?recursive=1>
- The ten immutable raw-file URLs listed in §2.1.
- <https://api.github.com/users/NestorArriaga/events?per_page=100> — attempted; HTTP 403 rate-limit response, pinned as `github_users_NestorArriaga_events.json`, SHA-256 `52f2afe5d14b677d9fb97e32ccefeb9660e4d9882bd333160f04d92f6e5647da`.

### 9.4 Direct page-file hashes

| Local file | HTTP/outcome represented | SHA-256 |
|---|---|---|
| `web_0.html` | LinkedIn `www` profile direct fetch | `644031a68bde879af85bcc9cb3e6fa1e9a6b0f61d49307581974b5dbc09d3de8` |
| `web_1.html` | LinkedIn `es` profile direct fetch | `644031a68bde879af85bcc9cb3e6fa1e9a6b0f61d49307581974b5dbc09d3de8` |
| `web_2.html` | LinkedIn profile-posts base direct fetch | `f03bb6c5f6b4f1dcd9766025ef0a8d91310d0806a43b63e0f545c18a94611a8b` |
| `web_3.html` | Google exact-profile query | `8cb225a45f4778d22718540d34212ffa90802dc60d43292198a36e1b771a1b9c` |
| `web_4.html` | Bing exact-profile query | `c101aa03e61128cd58af85bf1154ffae8bfffe2fc0cdb68759e66e2c139480cb` |
| `web_5.html` | DuckDuckGo exact-profile query | `a45fe910bcacc7d94e42c64b11a4591b3d1604958eb341a0aada57397ab829b0` |
| `search_brave.html` | Brave exact-post-site query | `ab5face655b94bb32386666846c2cc66dae5461ff03cd3d8e57e58b011b5449b` |
| `search_ecosia.html` | Ecosia exact-post-site query | `3a7eb31bf42ebc790a2b17de77ffd9b5b39f1919c080252e0c4860fc44e03a54` |
| `search_google_news.html` | Google News exact-post-site query | `807d13124022446a7a4341c804266732bbf76b104e775823671a0d224f423d6a` |
| `search_mojeek.html` | Mojeek exact-post-site query | `22ec92c7f8d9d1514a34f67ed44bcf32378c63c07cfe283d6f1dcd24d2f62641` |
| `search_yahoo.html` | Yahoo exact-post-site query | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

The aggregate hash lists are pinned as:

- `evidence_sha256.txt` — SHA-256 `01cf10ca284a3752c205278c2f0f8a56e6b61d0d72f80a3b59d78227b308e3d7`;
- `evidence_all_sha256.txt` — SHA-256 `8778ed0406aa6252f346441074e477cfdfd6477226bb135bb602d6705cf9fbe4`.

## 10. Limitations and no-reproduction statement

- The current competition's direct public pages and per-thread full-comment APIs are unavailable because the competition is access-restricted. The negative conclusion is therefore bounded to publicly retrievable material.
- LinkedIn authwalls prevented direct recent-activity enumeration. Search-index evidence and the one recoverable exact post were used instead.
- Search engines intermittently returned 429/403/500 responses. The successful web-search integration, direct Bing/DuckDuckGo results, Zindi APIs, GitHub APIs, and immutable GitHub raw files provided the substantive evidence.
- GitHub's events API became rate-limited before it could be inspected.
- **No model was trained or reproduced. No OOF run was performed. No GPU was used. No board submission was made. No board score was claimed. No code or notebook from a candidate was executed.**
- No publication metric was invented or inferred. The only quoted metrics are explicitly labelled self-reported search/profile snippets in §2.3.

## 11. Repository and scope hygiene

- Target D wrote only under `/tmp/opencode/round13/D/` and to this report, `/tmp/opencode/round13_target_D.md`.
- No repository file was edited by Target D.
- No commit or push was made; no submission was made.
- The repository working tree is **not globally clean** because of concurrent/pre-existing round-13 work (`git status --short` shows modified and untracked files), but Target D made no repository writes. The observed branch/HEAD at final verification were `v3` / `66ce327cd90e79b27ff7ef03d53b08d1e7195856`.

## 12. Final disposition

**Target D closes as negative for the pre-close forum.** Keep the current board pair unchanged on the basis of the project's existing evidence; do not spend a probe slot on this lead. Preserve the 1–3 December post-close write-up harvest, especially a retry of the six inaccessible threads and a search for the winner's newly published code.

The identified `ESTRATO` is a GIS/territorial-intelligence prototype presented through a portfolio repository—not a found liquidity-stress recipe. The alleged 24-November Nestor post remains unverified, while the only recoverable Nestor post is an August cartography/portfolio post with no first-place claim.
