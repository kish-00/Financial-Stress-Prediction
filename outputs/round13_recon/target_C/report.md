# Round 13 Target C report: current October leader and nearby board handles

**Run date:** 2026-11-28  
**Scope:** WEB-ONLY recon for the October edition, `financial-stress-prediction-challenge-2026-10-09` / **Beginner Track: Financial Stress Prediction Challenge (October Edition)**.  
**Plan followed:** `/home/kish/.opencode/plan/round-13-winner-recon.md`, especially §3.3 and the provenance rules in §§0, 1.4, 2 and 9.  
**Pinned evidence directory:** `/tmp/opencode/round13/C/`  
**Complete local hash manifest:** `/tmp/opencode/round13/C/SHA256SUMS.txt`  
**Manifest SHA-256:** `856a3772255e81622b3b6389e7f403f1c63b17635694247ecb95ea1ebb7c93e6`  
**Manifest contents:** 196 captured evidence files.

## Executive result

**Target C is NEGATIVE. No qualifying, identity-corroborated solution artefact was found for `clearout` or any of the listed nearby handles.**

There are exact-name GitHub accounts for `Clearout`, `Ethan233`, `summit`, and `Harshithvarma007`, but there is **no corroborating Zindi profile link, signed announcement, repository metadata linking the accounts, or October solution repository** for any of them. Under the plan's explicit rule, an exact/name-similar handle alone is not identity proof. The only exact GitHub account with plausible contemporaneous October/November activity is `Harshithvarma007`, but its complete public repository inventory contains no financial-stress solution and no Zindi link, so it cannot be attributed.

The public Zindi profile API confirms the current board positions/scores for five exact handles. The four malformed/alternate handles (`Alikelzaveth`, `linoadeeb`, `Irnoaebeh`, and `Chipistay_1`) do not exist in the public Zindi user API. `Alihezaveh` resolves canonically to Zindi username `AliHezaveh`.

The competition permits teams of up to four. Public profile participation objects expose rank/score but no team object. The access-restricted leaderboard/team endpoints returned 404 without an authenticated participant session. I therefore found **no affirmative team identity or team-published artefact**. This team sub-surface was blocked by access control, not falsely reported as a clean 404/no-team proof. No public October discussion from the target handles exposed a team title or GitHub link either.

**Decision impact: none.** No source from this Target C run was used to select a model, predict a board gain, make a submission, alter a slot, or claim reproduction.

---

## 1. Public Zindi facts established

Canonical profile endpoint pattern:

```text
https://api.zindi.world/v1/users/{username}
```

Canonical public participation endpoint pattern:

```text
https://api.zindi.world/v1/users/{username}/participations?page=0&per_page=1000&sort=rank
```

The captured participation response identifies the competition as:

```text
id:      financial-stress-prediction-challenge-2026-10-09
title:   Beginner Track: Financial Stress Prediction Challenge (October Edition)
start:   2026-09-30T22:00:00.000Z
end:     2026-11-29T21:59:59.999Z
teams:   allow_teams=true
max team members: 4
leaderboard participations: 214
total participations: 792
```

### Exact handles and current captured board facts

| queried handle | canonical Zindi username | public rank | captured public score | submissions | best public submission time | result |
|---|---|---:|---:|---:|---|---|
| `clearout` | `clearout` | 1 | `0.745028417` | 27 | `2026-11-23T00:27:46.405Z` | current leader confirmed |
| `Ethan233` | `Ethan233` | 2 | `0.744989859` | 81 | `2026-11-27T08:51:07.637Z` | confirmed |
| `Alihezaveh` | `AliHezaveh` | 4 | `0.744731646` | 96 | `2026-11-21T20:24:02.224Z` | confirmed |
| `Alikelzaveth` | none | — | — | — | — | public profile endpoint 404 |
| `linoadeeb` | none | — | — | — | — | public profile endpoint 404 |
| `Irnoaebeh` | none | — | — | — | — | public profile endpoint 404 |
| `Summit` | `Summit` | 6 | `0.744695931` | 25 | `2026-11-28T07:23:49.827Z` | confirmed |
| `harshithvarma007` | `harshithvarma007` | 7 | `0.744658525` | 14 | `2026-11-24T07:13:35.978Z` | confirmed |
| `Chipistay_1` | none | — | — | — | — | public profile endpoint 404 |

The live API now reports `AliHezaveh` at `0.744731646`, whereas the plan recorded `0.744731046`. The captured difference is `+0.000000600`; the plan's leader/score values for `clearout` and `Ethan233` are unchanged.

### Public profile corroboration fields

All five existing target profiles returned an **empty `social_affiliations` array and empty `affiliations` array**. Thus none publicly links a GitHub account.

| Zindi handle | country | account created | profile title/name | public GitHub/social link |
|---|---|---|---|---|
| `clearout` | Canada | `2026-09-22T10:18:32.342Z` | title: “i like quackin numbers” | none |
| `Ethan233` | China | `2026-10-16T13:33:01.634Z` | none | none |
| `AliHezaveh` | United States of America | `2026-10-29T15:12:32.296Z` | first/last name: Ali Hezaveh | none |
| `Summit` | Kenya | `2025-12-13T13:43:15.920Z` | none | none |
| `harshithvarma007` | India | `2026-07-13T09:55:02.449Z` | none | none |

---

## 2. Candidate identities and artefacts

### 2.1 Exact GitHub handles

Canonical endpoint pattern:

```text
https://api.github.com/users/{login}
https://api.github.com/users/{login}/repos?per_page=100&type=owner&sort=updated
```

| Zindi handle | exact GitHub account | public GitHub identity metadata | repository inventory finding | attribution verdict |
|---|---|---|---|---|
| `clearout` | `https://github.com/Clearout` | Joacim André Jakobsen; account created 2012; no location/blog/bio | 17 repos: generic web/software projects, old Minsevra/NFL/Tidal/etc.; no financial-stress repository | **not corroborated**; exact handle alone is insufficient; no candidate artefact |
| `Ethan233` | `https://github.com/Ethan233` | no public name; created 2018-08-13; API profile last updated 2018-08-17 | exactly 3 homework repos from Aug 2018 | **not corroborated**; no candidate artefact |
| `AliHezaveh` | no exact account (`Alihezaveh` returns 404) | closest search result `AliHezaveh29`, but no name/location/social metadata and zero repos | no repository, no Zindi link | **not corroborated**; no candidate artefact |
| `Summit` | `https://github.com/summit` | Summit Tuladhar, Google; account created 2010; API profile last updated 2023 | 4 old repos (bitcoin, python-lz4, libcrash, EmbeddedLinux); no financial-stress repository | **not corroborated**; exact handle alone is insufficient; no candidate artefact |
| `harshithvarma007` | `https://github.com/Harshithvarma007` | N Sai Harshith Varma, Confluent, `https://harshithvarma.in/`; account created 2022 | 20 public repos; recent AI/software projects but **no financial-stress repository** | strongest timing/name candidate, but still **not corroborated** and no candidate artefact |
| `linoadeeb` | no exact account (GitHub user search: 0) | none | none | no candidate |
| `Irnoaebeh` | no exact account (GitHub user search: 0) | none | none | no candidate |
| `Alikelzaveth` | no exact account (GitHub user search: 0) | none | none | no candidate |
| `Chipistay_1` | no exact account (GitHub user search: 0) | none | none | no candidate |

Recent/login variants were also checked to avoid stopping at one exact spelling:

- `clearoutapp`, `clearout-in`, `Clearout2026`, `Clearout11`, `clearout-dev`, `clearout1`, and the remaining GitHub user-search results beginning with `clearout`: no Zindi link and no attributable financial-stress solution. `Clearout2026/Clearout` is a generic one-repo account created in September 2026; it is not a solution repository and is not linked to the Zindi account.
- `ethan2339`, `Ethan23333333`, `Ethan233333`, `ethan2332122`, and the other Ethan-login variants: none has a Zindi link or financial-stress solution. `ethan2339` has four old RISC-V/hardware repositories and a public name `THN`; that does not corroborate Zindi `Ethan233`.
- `AliHezaveh29`: zero public repositories and no profile metadata.

### 2.2 GitHub repositories surfaced by competition/data searches

These are **search hits, not attributable candidates**. No author metadata, signed announcement, profile link, or board receipt ties them to a target handle. I did not fetch their code files, so there is no per-file SHA-256 and no responsible mechanism/metric claim to make from them.

| repository | why surfaced | provenance status | artefact status |
|---|---|---|---|
| `https://github.com/asClement/financial-stress-prediction` | created `2026-10-06`; contains `liquidity_stress_next_30d` | no link to any target handle | unproven; metadata only; no commit/file pinned; **not a candidate** |
| `https://github.com/hardeykunley7/financial-stress-project` | created `2026-11-17`; description says it predicts 30-day liquidity stress | no link to any target handle | unproven; metadata only; **not a candidate** |
| `https://github.com/kolistic4u/customer-liquidity-stress-ml` | created `2026-11-18`; description says end-to-end liquidity-stress pipeline | no link to any target handle | unproven; metadata only; **not a candidate** |
| `https://github.com/kiptoolangz-rizzy/Financial-Stress-Prediction-Challenge` | created `2026-11-06`; contains target-field code hit | no link to any target handle | unproven; metadata only; **not a candidate** |
| `https://github.com/Izzytech254/Financial-Stress-Prediction` | created `2026-11-16`; already-known external source | no link to `clearout` or another target handle | context-only, not a current-leader candidate |

The code search for `liquidity_stress_next_30d` returned 185 results across two pages and 24 unique repositories. The October-era/non-excluded entries were the four above plus `Izzytech254`; the other hits were older July/September/August editions or already-excluded repositories. None supplied a target-handle provenance link.

### 2.3 Context-only pinned artefact, explicitly not a leader artefact

The plan's already-known external repository was fetched only to pin the file and understand its published mechanism:

- Repository: `https://github.com/Izzytech254/Financial-Stress-Prediction`
- Immutable commit: `a8c5a35` (the plan's pinned commit; the captured raw URL below is commit-addressed)
- Canonical file URL: `https://raw.githubusercontent.com/Izzytech254/Financial-Stress-Prediction/a8c5a35/README.md`
- Local pinned copy: `/tmp/opencode/round13/C/pinned/Izzytech254-a8c5a35/README.md`
- File SHA-256: `5400d9330782f172cb50a883b9f3d66f754e3c9e5fbb3f244cdbe09810a718d0`

Published mechanism in that README: a seven-factor structural probit (balance decline, income decline, withdrawal/income, spend/income, outflow/income, balance volatility, inactivity), followed by a strongly regularized LightGBM residual; later variants add factors/rank transforms and were reported not to improve the public board. The README publishes public scores `0.744516108` (structural probit), `0.744632428` (LightGBM residual), and `0.744671189` (drop-`m5` structural variant).

**This is not a `clearout` artefact and was not treated as one.** There is no signed link, Zindi profile link, author metadata, or announcement tying that repository to `clearout`. It therefore has no new candidate family ratio, predicted gain, or gate result in this run. No reproduction was attempted or claimed.

### 2.4 Excluded repositories

The prompt's six excluded repositories were not re-audited:

- `abcreativeakshay/…`
- `peter302/…`
- `Sagacity-Wurld/…`
- `Udeani4/…`
- `konatesouleymane/…`
- `Mouhamadmm466/…`

`abcreativeakshay/financial-stress-prediction-challenge-2026-10-09` appeared in generic GitHub/web search and its public page was visible, but I did not redo the prior exclusion audit. No fork/commit with different provenance was found in the searches performed. The other five were not opened or audited.

---

## 3. Team tabs and team-membership checks

The competition's public participation payload confirms `allow_teams=true` and a maximum of four members. Checks performed:

1. Read the embedded October competition rules and metadata from the public profile participation payload.
2. Requested the public leaderboard participation endpoint:
   `https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/participations?page=0&per_page=100` → HTTP 404 (access-restricted competition).
3. Requested the teams endpoint:
   `https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/teams` → HTTP 404.
4. Requested the competition discussions endpoint:
   `https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/discussions?page=0&per_page=100` → HTTP 404.
5. Queried public user-discussion endpoints for each valid target handle. `clearout` had two posts and `harshithvarma007` one, all on a different competition (French Embassy underwater vessel noise); `Ethan233`, `AliHezaveh`, and `Summit` had none. The visible `clearout` excerpt says “our team” but exposes no team title and no GitHub link; its discussion payload's team field was null.
6. Checked the public October participation object for every valid target handle. It exposes participation id, rank, score, submission count, submission time, and competition metadata, but no `user` or `team` object. The captured IDs were distinct (`245917`, `239304`, `241388`, `244635`, `226589`).

**Conclusion:** no affirmative platform-team identity, team title, team member list, or team-published artefact was found. The leaderboard/team tab itself could not be read without an authenticated participant session, so team membership remains unresolved rather than proven absent.

---

## 4. Gates, mechanism family, ratio, and predicted gain

There is **no identity-corroborated candidate artefact**, so no candidate passes G0 and no further gate can honestly be evaluated.

| gate | Target C result | reason |
|---|---|---|
| G0 provenance | **FAIL for every proposed target-handle artefact** | no canonical Zindi→GitHub link, signed announcement, linked profile, or repository author metadata; no attributable October solution repository |
| G1 reproduction | **NOT ASSESSABLE** | no attributable artefact published an OOF metric/test vector that can be tied to a target handle; no reproduction was attempted or claimed |
| G2 predicted board gain | **0 under the plan's conservative rule** | no attributable OOF gain and therefore no family transfer ratio; the plan says a missing ratio is treated as 0, below the `+2.0e-4` requirement |
| G3 implementability | **NOT ASSESSABLE** | no attributable mechanism to implement |
| G4 board probe | **not triggered** | G0–G3 did not pass; no submission/probe made |

The `Izzytech254` context artefact belongs to the already-known structural-probit/residual lineage discussed in the plan; it was **not** a new candidate, has no new Target C provenance, and was not used to manufacture a candidate or predicted gain.

---

## 5. Every web surface and query actually checked

### 5.1 Search-provider queries

Initial:

```text
Zindi "Financial Stress Prediction Challenge" October 2026 leaderboard clearout
"clearout" Zindi financial stress prediction GitHub
"Ethan233" Zindi GitHub financial stress
"Alihezaveh" GitHub Zindi
"linoadeeb" GitHub Zindi
"Chipistay_1" GitHub Zindi
```

Exact-string/profile/cache checks:

```text
"linoadeeb"
"Irnoaebeh"
"Alikelzaveth"
"Chipistay_1"
site:zindi.africa/users "clearout"
site:zindi.world/users clearout financial stress
```

Handle-plus-competition checks:

```text
"clearout" "Financial Stress Prediction Challenge"
"Ethan233" "Financial Stress Prediction"
"AliHezaveh" "Financial Stress Prediction" Zindi
"Summit" "Financial Stress Prediction Challenge" Zindi GitHub
"harshithvarma007" Zindi financial stress
"Chipistay" Zindi financial stress
```

These search-provider checks produced no attributable target-handle solution.

### 5.2 Zindi site/API surfaces

```text
https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-10-09
https://zindi.africa/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard
https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09
https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard
https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/teams
```

The site routes returned public 404 pages because this is an access-restricted competition.

API checks:

```text
https://api.zindi.world/v1/competitions?page={0..5}&per_page=100
https://api.zindi.world/v1/competitions/{each guessed slug}/  # six candidate slug spellings
https://api.zindi.world/v1/users/{clearout,Ethan233,Alihezaveh,Alikelzaveth,linoadeeb,Irnoaebeh,Summit,harshithvarma007,Chipistay_1}
https://api.zindi.world/v1/users/{five valid handles}/participations?page=0&per_page=1000&sort=rank
https://api.zindi.world/v1/discussions?page=0&per_page=100&user_username={five valid handles}&include_competitions=true&include_content=true
https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/participations?page=0&per_page=100
https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/teams
https://api.zindi.world/v1/competitions/financial-stress-prediction-challenge-2026-10-09/discussions?page=0&per_page=100
```

The current front-end JavaScript bundle was captured solely to identify the canonical public API endpoint shapes:

- URL: `https://zindi-app.lon1.digitaloceanspaces.com/static-site/production/bundles/index.Cr2aEaPl.js`
- Local path: `/tmp/opencode/round13/C/zindi/index.Cr2aEaPl.js`
- SHA-256: `bb0b43c936e8ff91939705e84de8720d5ff407cd9c53476ed51132fadf4eae85`

### 5.3 GitHub API/search surfaces

Exact/near-exact user endpoints:

```text
GET /users/{clearout,Ethan233,Alihezaveh,Alikelzaveth,linoadeeb,Irnoaebeh,Summit,harshithvarma007,Chipistay_1}
GET /users/{candidate}/repos?per_page=100&type=owner&sort=updated
```

GitHub user-search queries actually issued:

```text
clearout in:login
Ethan233 in:login
Alihezaveh in:login
Alikelzaveth in:login
linoadeeb in:login
Irnoaebeh in:login
Summit in:login
harshithvarma007 in:login
Chipistay_1 in:login
"Ali Hezaveh" in:fullname
"Alihezaveh" in:fullname
```

GitHub repository-search queries actually issued:

```text
financial-stress-prediction-challenge-2026-10-09 in:name,description,readme
"liquidity_stress_next_30d" in:readme
"financial stress prediction" zindi in:name,description,readme
"Financial Stress Prediction Challenge" in:readme
```

GitHub code-search queries actually issued:

```text
liquidity_stress_next_30d                # pages 1 and 2, 100/page; 185 total; 24 unique repos
"clearout"
"Ethan233"
"Alihezaveh"
"Alikelzaveth"
"linoadeeb"
"Irnoaebeh"
"Summit"
"harshithvarma007"
"Chipistay_1"
```

For `clearout` and `Summit`, GitHub tokenized the quoted terms and returned hundreds of thousands/millions of unrelated hits, so those two broad code results were not treated as discriminating evidence. The targeted repository search, exact user search, per-user repository inventories, and `liquidity_stress_next_30d` code search were the discriminating surfaces.

GitHub web pages/files actually fetched:

```text
https://github.com/abcreativeakshay/financial-stress-prediction-challenge-2026-10-09
https://raw.githubusercontent.com/Izzytech254/Financial-Stress-Prediction/a8c5a35/README.md
```

The `abcreativeakshay` page is in the prompt's excluded set and was not re-audited. The `Izzytech254` README is pinned above as context only.

---

## 6. Hashes of the primary captured evidence

These are SHA-256 hashes of the exact local JSON bodies captured on 2026-11-28. The complete 196-file manifest is at `/tmp/opencode/round13/C/SHA256SUMS.txt`.

### Zindi profiles and participations

| local file | SHA-256 |
|---|---|
| `zindi/users/clearout.json` | `1209281c5ffef8dd5bc353a8c555e2e18bacc1a6f9eafb54f72ca7bdfbdb523e` |
| `zindi/users/Ethan233.json` | `18bb8668f148cfb2b532a43a6e35f27266a88ad228fd2359a909615acc128f54` |
| `zindi/users/Alihezaveh.json` | `98942aa804bcd5ede050ccca5b1c2c205d1e7e9c24c66c118838028a0358ae6e` |
| `zindi/users/Alikelzaveth.json` | `48979a993ed9b6f07289d7138e3c9abe0c8fcf58bc517a50222be718c77c74b0` |
| `zindi/users/linoadeeb.json` | `48979a993ed9b6f07289d7138e3c9abe0c8fcf58bc517a50222be718c77c74b0` |
| `zindi/users/Irnoaebeh.json` | `48979a993ed9b6f07289d7138e3c9abe0c8fcf58bc517a50222be718c77c74b0` |
| `zindi/users/Summit.json` | `9ba8f1367b20a3a2724436d6935b9db5aeb172d4b620dbda35aa1cc850ace2c1` |
| `zindi/users/harshithvarma007.json` | `ca9a3ee094fff630021fff6aa0aec068162e6407cfce579d1f9ddb61a9403e5f` |
| `zindi/users/Chipistay_1.json` | `48979a993ed9b6f07289d7138e3c9abe0c8fcf58bc517a50222be718c77c74b0` |
| `zindi/users/clearout_participations.json` | `1f17f51b8404f303870d8beaf78ce7f60258bc8a65fdaba5112dfc5733796091` |
| `zindi/users/Ethan233_participations.json` | `5cb845e22336f765301f216140ce4fcd4d0e6583f0071b4f1c0f3c361bd303ef` |
| `zindi/users/Alihezaveh_participations.json` | `9c3dd66e9ca5f18c1134e823fb72699f42c2c0f1873634f4632fca8c51eabde5` |
| `zindi/users/Summit_participations.json` | `2965870ff3a797ae0f18ddbad5beca549b667452fab603610c04fcb82b78bffe` |
| `zindi/users/harshithvarma007_participations.json` | `45fe422d4e7901739d7d3c40357ff815d00ec3fdf02929d62461b81e78a7cd20` |

The four identical hashes above are the same public API 404 error body for the four non-existent usernames.

### GitHub exact-user and repository-inventory snapshots

| local file | SHA-256 |
|---|---|
| `github_users/clearout.body.json` | `18839c2fe145e73687e768788f2585c66435265d6ae053b9d8dab2d6bb57dc9f` |
| `github_users/Ethan233.body.json` | `bdf087526e55317815fe824e75472498ccde95bf3f1bff08790532b7261b61f5` |
| `github_users/Summit.body.json` | `7950a0bc75c5ae7cf53e0e99a33cf8b29d107bb45dd823a54aa839f722b40233` |
| `github_users/harshithvarma007.body.json` | `95fce01254cb8fba939f3ffa9b5f0ca2f81b1286978c8823c0b48b116e7d8fa6` |
| `github_users/candidates/AliHezaveh29.json` | `1e60880150cc0fd2dea37b38af30725042746fc2fd43ae5903982181bf68b178` |
| `github_users/candidate_repos/Clearout.json` | `71ad6f3092fc614eb30d86e9b0d44f39ae07bfe84c40e1a8d98f0a227aa85b34` |
| `github_users/candidate_repos/Ethan233.json` | `ffe9092a03d8e7d0461a1bb327e85525215d62a8c60669808db14df6a8e9c5b4` |
| `github_users/candidate_repos/summit.json` | `6933428f85f6a99b7cffea20e7d0cf36144f3549a4821804411a055076f23e54` |
| `github_users/candidate_repos/Harshithvarma007.json` | `b7e3ff7c1c84babd46fe57fdd92e3b559ae56367bb1593b69f3898d1e8b6608e` |
| `github_users/candidate_repos/AliHezaveh29.json` | `4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945` |

---

## 7. Why the search is closed as negative

1. **Identity surface exhausted for the named handles.** Every exact handle was checked against both public Zindi profiles and GitHub users. Five Zindi profiles exist; four exact GitHub accounts exist; none has a public social/GitHub link, and all exact-account repository inventories were inspected.
2. **No current-leader artefact under the obvious identity.** `Clearout`'s 17 repositories contain no October financial-stress solution. `Ethan233`, `summit`, and `AliHezaveh29` likewise contain none. `Harshithvarma007` is active but has no financial-stress solution.
3. **Corroboration threshold was not relaxed.** Exact handle similarity, first/last name similarity, geography, and the `clearout` discussion phrase “our team” were not treated as identity proof without a link/announcement/author metadata.
4. **Repository/code surface exhausted for public artefacts.** Target-field code and competition-title repository searches were run, both pages of the 185-result target-field code search were captured, and all 24 unique repositories were identified. No October-era hit was attributable to a target handle.
5. **Team check was attempted and its access limitation is explicit.** No team title, member list, team post, or team artefact was found; direct team/leaderboard endpoints require participant authentication and returned 404.
6. **No decision source.** These observations support only a negative/exclusion result. They do not support a candidate, family ratio, predicted gain, reproduction claim, or board action.

**Final Target C verdict: NEGATIVE, no qualifying artefact; no source used for a decision.**
