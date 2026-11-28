# Target B — exhaustive web-surface and query inventory

**Scope:** July 2026 Zindi financial-stress solutions.  
**Evidence date:** 2026-11-28.  
**Canonical raw call inputs:** `tool-calls-transcript.json` (all tool calls and exact inputs).  
**Machine-readable result ledgers:** `zindi-api-url-status-ledger.json`, `github-api-search-and-readme-ledger.json`.

This inventory records the surfaces already checked before the instruction to stop broad searching. It does not claim any new search after that instruction.

## 1. Search-engine queries (40 unique)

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

## 2. Direct web-fetch URLs (13 unique)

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

The rendered pages returned Zindi's `Page not found` shell. The closed-competition API competition, participation, leaderboard, and discussion routes returned empty/404 responses. The participant inventory and per-user participation routes did work; they are the source of the recovered board below.

## 3. Zindi API surfaces

### 3.1 Competition discovery and metadata

- `GET /v1/competitions` with page/per-page, `query=financial stress`, `search=financial stress`, closed/include filters, and large-page variants.
- `GET /v1/competitions/<slug>` for:
  - `financial-stress-prediction`
  - `financial-stress-prediction-challenge-2026-07-01`
  - `financial-stress-prediction-challenge-2026-08-01`
  - `financial-stress-prediction-challenge-2026-09-01`
  - `financial-stress-prediction-challenge-2026-10-09`
  - `financial-stress-prediction-challenge-2026-07-01-starter`
  - `financial-stress-prediction-challenge-july-2026`
  - numeric probes `1`, `100`, `700`, `720`, `750`, `800`, and participation-id probes.
- July metadata was ultimately recovered from the embedded competition object in a per-user participation response.

### 3.2 Closed-edition routes tested

For the July slug (and, where relevant, the main slug):

- `/v1/competitions/<slug>/participations`
- `/v1/competitions/<slug>/participations?page={0,1}&per_page={10,100}`
- `/v1/competitions/<slug>/leaderboard`
- `/v1/competitions/<slug>/discussions`
- `/v1/competitions/<slug>/discussions?page=0&per_page=100`
- `/v1/competitions/<slug>/discussions?limit=100`
- `/v1/competitions/<slug>/teams`
- `/v1/competitions/<slug>/users?page=0&per_page=20`
- `/v1/competitions/<slug>/users/<username>/rank`
- `/v1/competitions/<slug>/users/<username>/certificate/verify`
- `/v1/participations/<id>`, `/rank`, `/competition_participations/<id>`, and `/users/participations/<id>` probes.

The direct July participation, leaderboard, discussion, team, and certificate routes returned 404/empty responses. This does **not** mean there was no board; the routes below exposed it.

### 3.3 Participant and board recovery

- `GET /v1/users?leaderboard_type=competition&competition_id=financial-stress-prediction-challenge-2026-07-01` (four pages, `per_page=100`; saved inventory reports `total_count=351`).
- The equivalent `competition=<slug>` and `/v1/competitions/<slug>/users` forms were checked.
- `GET /v1/users/<username>/participations?page=0&per_page=100` was requested for every one of the 351 inventory usernames.
- The per-user route was also checked for the candidate owner set listed in §3.4.
- Top-handle profile routes: `GET /v1/users/<username>`.
- User-discussion routes: `GET /v1/discussions?page=0&per_page=30&user_username=<username>&include_competitions=true&sort=views`.
- Certificate routes: `GET /v1/competitions/<slug>/users/<username>/certificate/verify`.

The per-user sweep produced 196 matching July participation records, 40 successful responses without a matching July record, and 115 HTTP 429 responses. The top six private ranks were all recovered successfully; each record contains absolute public/private rank, score, timestamps, and both scoring rubrics.

### 3.4 Explicitly queried profile/participation handles

- **Top/private-board and certificate/discussion handles:** `hassanql`, `AlexanderPfefferle`, `PIO`, `msugh`, `rudolfstaline`, `Nessrine`, `Shanon`, `Kevin2004`, `anas_elkot`, `umut34`, `taiki_causton`, `Jules_Duber`, `Ahsan_496`.
- **Other candidate owners/handles:** `NathanielC`, `Sharruk_S`, `frenky869`, `khalwaniev`, `Chrisolande`, `Chris_olande`, `rockierapheem`, `RockieRaheem`, `abcreativeakshay`, `ilumiles`, `Praisetechzw`, `Michngunya`, `harshithvarma007`, `Rudolf-Staline`, `NeelM47`, `theabrahamaudu`, `irene2024hub`, `Alherma7`, `PraiseTechzw`, `riotimo`, `HeroVoltsy`, `taiki34`, `Anik-Chowdhury`, `peter302`, `konatesouleymane`, `Sagacity-Wurld`, `Udeani4`, `coleRodneyMigisha`, `asClement`, `GeovanioH`, `Lingu17`, `seya2024`, `khalid`, `cyril`, `Mouhamadmm466`, `Chipistay_1`, `clearout`, `Ethan233`, `Alihezaveh`, `Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, `Summit`, `anik-chowdhury`, `devsolver`, `Afsa`, `vkadev`, `Mouhamad`, `Sam_Allela`, `not_so_cool`, `Senteu`, `shalini_1506`, `french_`, `Francis Boniface Martin`, `FrancisBonifaceMartin`, `martinfrancis`, `FrancisBMartin`, `FrancisB`, `RudolfStaline`, `AnikChowdhury`, `SagacityWurld`, `ChrisOlande`, `meganomaly`, `Kimyayd`, `Sophey`, `Peepalytics`, `PapaChuwe`, `Vermithor`, `mdhamidhosen`, `chayma67`, `sa3id`, `Raj_Patil`, `hlatses`, `davelee`.

### 3.5 Zindi frontend

- Fetched the production bundle `https://zindi-app.lon1.digitaloceanspaces.com/static-site/production/bundles/index.Cr2aEaPl.js` to locate API route shapes. Saved as `zindi-index.Cr2aEaPl.js`.

## 4. GitHub surfaces

### 4.1 Repository-search queries (28 unique)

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

The GitHub rate-limit endpoint was checked before/among searches. Repository responses included fork metadata. Candidate commit heads were then resolved with `https://github.com/<repo>/commits/HEAD.atom`, and README evidence was fetched at the pinned commit via `raw.githubusercontent.com`.

### 4.2 Commit heads resolved (17)

| repository | resolved commit |
|---|---|
| `PraiseTechzw/Financial-Stress-Prediction-Challeng` | `891eaf0e8f7c9d27d9b788bfe892df04fb25aba3` |
| `riotimo/financial_stress_prediction_using_LightGBM-` | `e07602d4660d63d3e2e81ac7ac80a0c0f0741e0b` |
| `Michngunya/Financial-stress-prediction` | `1da0a6b0270e4a05ed68daac99038279fb36e548` |
| `Rudolf-Staline/financial-stress-prediction` | `3bf4ce75ef52fb7e3025b99a0c7cd9114bd149c9` |
| `RockieRaheem/Financial-Stress-Prediction-Challenge` | `cf5a86967d7366f3cc61ade59f9fd6c0e95c6908` |
| `khalwaniev/financial-stress-prediction` | `27f50c288a6c62440de1aa89cada061075aa9878` |
| `seya2024/BPMS` | `e9db17ee75a89d074bc46bc8aec635cfe2f0f19d` |
| `Chrisolande/liquidity` | `ad3dad0adc6fff818570311648568ecbf43f3760` |
| `Chrisolande/final_submission` | `7ad2c39308738ff3476551f765d78578b270e8d5` |
| `Alherma7/Financial_Stress_Prediction` | `47ee3f63469f261670b190079997ac1065f4bc50` |
| `NeelM47/financial-stress-prediction` | `5e48571e0fcca0aec4f925cea00208db7c41f5b0` |
| `theabrahamaudu/financial_stress_prediction` | `c137d75d35b8ef83192d1eac4c2986a5990e16d1` |
| `taiki34/financial-stress-prediction-study` | `859405b4bab21739e0a7c6fe71400a8a05e68bb6` |
| `Ilumiles/Financial-Stress-Prediction-Challenge---Zindi` | `e593982f8bb1fa4fda9fa7ff569dd439be1935e5` |
| `Sharruk/financial-stress-prediction` | `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e` |
| `frenky869/Financial-stress-prediction` | `d6565d7aa3d1b8c63e0ac9c050705734d6863d73` |
| `HeroVoltsy/FinancialStressPrediction` | `5606c553d4b8c1f06fc09c86ff32b3008e4278d6` |

### 4.3 Cloned and file-inspected repositories

- `https://github.com/Sharruk/financial-stress-prediction` @ `c2ab2b24d033b3088051bb1bcd3ce40571ff8b8e`
- `https://github.com/Ilumiles/Financial-Stress-Prediction-Challenge---Zindi` @ `e593982f8bb1fa4fda9fa7ff569dd439be1935e5`
- `https://github.com/frenky869/Financial-stress-prediction` @ `d6565d7aa3d1b8c63e0ac9c050705734d6863d73`

## 5. Wayback Machine / archive surfaces

The following exact CDX/availability/archive URLs were checked:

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

Only one exact-slug capture was found (`20260811030256`); the saved HTML is a Zindi HTTP-200 `404 not found` shell, not a leaderboard or solution page.

## 6. Scope boundary

- `AlexanderPfefferle` publicly links `https://github.com/AlexanderPfefferle` and `https://www.linkedin.com/in/alexander-pfefferle`, with `https://alexanderpfefferle.com/` in the bio.
- The linked GitHub profile was **not opened/inspected before the instruction to stop broad searching and finalize**. This report does not silently claim that surface was checked.
- `hassanql`, `PIO`, `msugh`, `rudolfstaline`, and `Nessrine` had no linked social affiliation in the recovered Zindi profiles.
