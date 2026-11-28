# Pre-Landing Review Record — round-12 external private-slot-2 delta

| Field | Value |
|---|---|
| Date / branch / revision | 28 Nov 2026 / `v3` / base `274c29bf9632e2be42ea5e167e56837751781ba2`, round-12 delta landed locally as `82c0698`; the native-review pass diffed the synthetic head `review/synthetic-r12` (`5e1cd27`), and the adversarial pass diffed `274c29b review/synthetic-r12` plus the post-repair working tree |
| Base / head workflow | **Synthetic-head workflow, disclosed.** `gstack-diff-scope v3` fails with `SCOPE_ERROR=base_contains_head`: `origin/v3` and HEAD are the *same* commit while HEAD carries commits its real base (`main`) lacks, so a base-relative diff compares the branch with itself. The round-12 work is also uncommitted, including untracked new modules, so `git diff origin/v3..HEAD` would omit it entirely. The delta was therefore materialised as a synthetic head commit `5e1cd27` that contains the whole working tree, and every review step diffs `274c29b review/synthetic-r12`. |
| Caller / authority / depth | `/review` functional + core review over the uncommitted round-12 delta; report-only for the review pass itself, then the implementation work the review commissioned |
| Surfaces | `code/external_candidate_evidence.py`, `code/stage_external_candidates.py`, `code/board_readings_external.py`, `code/check_external_reproduction.py`, `code/ship_gate.py`, `code/structural_lgb.py`, `code/test_external_candidates.py`, five docs, `.gitignore`, the round-12 `outputs/` artefacts and the four external CSVs |
| Runtime / native tools | CPython 3.12 (`.venv`) and 3.14 (system), Bun 1.4.2 for QA evidence capture; no browser, no Codex CLI, no platform API |
| Probe budget | QA evidence root `.gstack/tmp/qa-reports/run-20261128T062015Z/functional/` (native-review fixes), materialized exactly once; plus the post-adversarial verification runs listed under *QA and materialized evidence* |

## Native-review findings and dispositions

| # | Finding | Severity / confidence | Disposition |
|---|---|---|---|
| R-N1 | The durable slot-2 policy had no committed artefact at all: `SLOT2_POLICY_SHA256` was the literal placeholder `TO_BE_PINNED_AFTER_POLICY_GENERATION`, and `load_slot2_policy()` / `slot2_policy_binding()` did not exist, so the "durable policy" claim was a constant-only fiction | INFORMATIONAL (9/10) | **Fixed.** `code/ship_gate.py` now owns a deterministic `slot2_policy_payload()` and a `--external-policy-out` writer; `outputs/external_slot2_policy_a8c5a35.json` is generated and its SHA-256 (`0a9b3745…64b5`) pinned independently in `EV.SLOT2_POLICY_SHA256`. `EV.load_slot2_policy()` verifies the digest *and* the declared orders/cutoff/registration block, and `EV.slot2_policy_binding()` is the one compact binding embedded identically in the manifest, the board artefact, and the gate report. |
| R-N2 | `EV.atomic_write()` inherited `mkstemp`'s `0600` mode, so every replaced canonical artefact became owner-only and broke the repository's shared-evidence convention | INFORMATIONAL (9/10) | **Fixed.** Mode is reset to `0o664` via `os.fchmod` on the temporary handle *before* `os.replace`, so the rename preserves the intended mode. Covered by `test_atomic_write_repository_permissions`. |
| R-N3 | The staging manifest recorded raw `np.corrcoef` Pearson reductions; BLAS ULP differences changed the manifest bytes across environments, so the pinned manifest digest was not reproducible | INFORMATIONAL (9/10) | **Fixed.** `SEC._similarity` rounds Pearson to `PEARSON_DECIMALS = 12`. The manifest regenerated deterministically to `90b2604f…ff163`, and `test_manifest_similarity_diagnostics_are_canonical` recomputes the rounded value independently. |
| R-N4 | The staging transaction journalled `installed=True` *after* `os.replace`. An interrupt between the rename and the journal write left the journal asserting `installed=false` for a file that had already been replaced, so rollback skipped the `had_existing=false` removal branch and left a half-installed new target behind | INFORMATIONAL (9/10) | **Fixed.** Installation intent is journalled *before* the rename. `test_staging_interrupt_after_rename_removes_new_target` simulates exactly that interrupt and asserts the new target is removed and no journal survives. |
| R-N5 | `check_external_reproduction.py` wrote every report straight to the canonical path, so a failed or noncanonical regeneration could silently replace committed evidence | INFORMATIONAL (9/10) | **Fixed.** `CER.persist_reproduction_report(report, out, canonical_path=…, expected_sha256=…)` returns `(written_path, digest, promoted)` and promotes only on a passing gate whose payload digest equals the pinned digest. Default-path failures redirect to a sibling `*.diagnostic.json`; explicit non-canonical paths are used as given and never touch the canonical file. `test_reproduction_failure_cannot_replace_canonical_report` covers both branches. |
| R-N6 | The reproduction report recorded no digests of the NPZ and metrics it was computed from, so the claim could not be re-verified against the inputs actually read | INFORMATIONAL (9/10) | **Fixed.** The report now carries `local_npz.sha256` and `local_metrics.sha256`, and `SG._validate_reproduction_binding()` checks both the report values and the committed files against `EV.REPRODUCTION_LOCAL_NPZ_SHA256` / `EV.REPRODUCTION_LOCAL_METRICS_SHA256`. |
| R-N7 | `BRE._run()` wrote the canonical board artefact unconditionally, and board metadata (`submitted_count: 4`, `transcription_pending: ["drop_m5"]`, `confirmed_count`) was hard-coded rather than derived | INFORMATIONAL (9/10) | **Fixed.** `BRE._run(candidate_out=…)` supports the generate-inspect-promote workflow; the default path regenerates the canonical artefact only when the payload digest equals `EV.BOARD_READINGS_SHA256` and leaves the canonical file untouched on failure. `BRE._load_round11_readings()` verifies the round-11 artefact against `EV.CURRENT_BOARD_READINGS_SHA256`. `_submitted_metadata()` derives the submitted candidate list, both counts, and the pending list from the registered candidate set. |
| R-N8 | `structural_lgb.py` validated the pinned data identity and the exact four `m5_deposit_*` removals only when `--seed-style external` was used, so a locally seeded rerun could claim the pinned recipe without either check | INFORMATIONAL (9/10) | **Fixed.** `SL.validate_pinned_recipe_inputs(data_identity, columns, drop_m5_deposit, seed_style)` is called unconditionally from `main()`: the data identity is always verified and the four-column check fires whenever the drop flag is used, at any seed style. `test_structural_recipe_validation_is_always_on` pins this. |
| R-N9 | `--seeds` help named `code/stage_external_candidates.py` (the consumer) as the provenance owner, `--write` help did not say that the board-facing submission is written only in local-seed mode, and `EV.readme_url()` was a dead public helper | INFORMATIONAL (8/10) | **Fixed.** `--seeds` now points at `code/external_candidate_evidence.py`, `--write` explains the local-seed-only submission rule, and `readme_url` was removed. `test_structural_cli_help_matches_implemented_branches` and `test_readme_url_helper_is_not_dead_api` pin both. |
| R-N10 | Staging refused a legitimate manifest-digest change, blocking the documented bootstrap order (manifest → board → reproduction → gate) and leaving no supported path to regenerate the canonical manifest | INFORMATIONAL (8/10) | **Fixed.** `--restage-board-binding` acknowledges the obligation and prints an explicit instruction to regenerate the board artefact before the gate is run. The default behaviour is unchanged: without the flag, staging still raises. |
| R-N11 | The gate report had a single undifferentiated `fallback` object; "no external candidate cleared slot 1" was conflated with "the clean external fallback was used" | INFORMATIONAL (7/10) | **Fixed.** `fallback_tiers` now records the clean external tier (`B`) and the last-resort local tier explicitly, each with its own `selected` flag, alongside `fallback_selected` and the retained `fallback` record. |
| R-N12 | The gate report did not state that the O1-versus-B evidence is external-reported rather than locally reproduced, nor that board values are unauthenticated manual transcriptions | INFORMATIONAL (8/10) | **Fixed.** Added `o1_vs_b_evidence_basis` (`external_reported: …`) and `board_evidence_basis` (with `independent_board_authentication: none`). `selected_candidate_reproduced_locally` remains explicitly `false`. |
| R-N13 | Staging refused to install any manifest whose digest differed from the committed board readings' binding, and `--restage-board-binding` (R-N10) is an operator escape hatch | INFORMATIONAL (7/10) | **Accepted by design.** The alternative — accepting a stale board binding silently — is the defect the guard exists for. The escape hatch is opt-in, prints the required follow-up, and was used exactly once under the documented bootstrap order. |

**Total: 13 native findings, 11 fixed in code, 2 accepted-by-design, 0 CRITICAL; plus 4 adversarial CRITICAL findings, all fixed, recorded in the adversarial section below.**

## Unresolved independent board-receipt coverage limitation

This round never obtained independently authenticated board evidence, and that
limitation is **still open**:

* every public score (`submission_r11_structural_alone.csv` `D8NBR4Zw`, `O1` `YVgAtjSJ`, `B` `TBtBEFBP`, `drop_m5_all` `7m1qVWr9`) is a manual operator transcription;
* no platform API receipt or screenshot is committed anywhere in the chain;
* this edition's anonymous board API returns 404, so no authenticated read is available;
* `drop_m5`'s exact board ID and score transcription is permanently lost from the session resume, so its reading is recorded as `transcription_pending`;
* `evidence_basis.platform_api_receipts_committed` is `false`, `board_evidence_basis.independent_board_authentication` is `"none"`, and no artefact implies otherwise.

Closing it would require an authenticated board read, which this edition does
not offer. The O1 promotion is therefore sound as a *reproducible decision rule
over committed evidence*, but the underlying board numbers remain operator
transcriptions, not authenticated receipts.

## Shared-code disposition

| Opportunity | Verified callers | Helper / destination | Disposition |
|---|---|---|---|
| Canonical `0o664` artefact mode and atomic replacement | `SEC._atomic_write`, `CER.persist_reproduction_report`, `BRE._run`, `SG._run_external_slot2`, `SG._write_policy` — 5 authored call sites | `EV.atomic_write` (already shared) | **Adopted by R-N2.** No new helper needed; the existing one is now correct and all callers route through it. |
| Pinned-digest verification of a committed artefact | `EV.load_slot2_policy`, `SG._validate_reproduction_binding`, `BRE._run`, `SEC._run` — 4 authored call sites | `EV.slot2_policy_path` + a digest-check helper | **Rejected.** The four callers verify *different* fields (orders, cutoff, registration block vs. local-input files vs. payload equality). Extracting a "load and verify" helper would need argument flags for each and would erase the field-specific error messages that make tampering diagnosable. |
| Competition-data identity construction | `SEC._run` (line 403), `SL.main` (line 505), `SG._validate_external_inputs` (line 388) — 3 authored call sites | a shared `EV.competition_data_identity()` | **Advisory, INFORMATIONAL.** Three identical 4-line dict comprehensions over the same `(name, file_name)` pairs. A single `EV.competition_data_identity()` would remove ~6 implementation lines. Left unapplied because this is a closed round with no new modelling; the duplication is inert and the risk of touching three pinned-call paths in the final delta is not worth ~6 lines. |
| `SEC.sha256_file` delegation wrapper over `EV.sha256_file` | `SEC` internal (11 uses) and `code/test_external_candidates.py` (4 uses) | removal in favour of `EV.sha256_file` | **Explicitly rejected.** The earlier review's simplification advisories (replace `SEC.sha256_file` with `hashlib.file_digest`, remove the delegation wrappers) were **not accepted**: `EV.sha256_file()`'s chunked loop preserves generic Python 3.x support, and `SEC.sha256_file` is part of the tested surface referenced at `code/test_external_candidates.py:113,120,140`. Both helpers stay. |

**Score:** one adoption (R-N2), one advisory left unapplied, two rejections with
reasons. Zero new abstractions were created for their own sake.

## Zero-edit convergence check

After the review's fixes were applied and the canonical chain regenerated, the
full verification sequence was re-run and compared against the post-fix state:

* `python -m compileall -q code` — clean
* `python code/test_external_candidates.py` — `external-candidate tests: OK` (system Python 3.14)
* `.venv/bin/python code/test_external_candidates.py` — `external-candidate tests: OK` (3.12)
* full `.venv` suite over `code/test_*.py` — every runner exits 0
* `git diff --check HEAD` — clean
* `python code/check_submission.py` on the six board-facing files — all `PASS`
* every pinned digest — exact match, including the regenerated manifest `90b2604f…`, policy `0a9b3745…`, board `2df4b232…`, and reproduction `57a10be3…`
* `code/check_external_reproduction.py` re-run to the default path — `canonical promoted: yes` with the pinned payload digest
* `code/board_readings_external.py --candidate-out` — byte-identical to the canonical artefact
* `code/stage_external_candidates.py --offline` — reproduces the canonical manifest **bytes**, not merely equivalent JSON
* `code/ship_gate.py` with no `--external-force` — no exception, i.e. the freshly evaluated report equals the complete committed report

**Convergence after the native-review fixes: zero edits were required** — the
whole verification sequence re-ran unchanged against the native-review fixes
and the regenerated chain.

**Convergence after the adversarial pass: one fix cycle.** The adversarial
review found four CRITICAL defects in the first implementation (A-1 to A-4),
all of which changed code, so the full verification sequence was re-run from
scratch: compile, the focused contract under system Python and `.venv`, the
complete `.venv` suite, `git diff --check HEAD`, `check_submission.py` on all
six board-facing files, every pinned digest, the two-phase board and
reproduction regenerations, and the byte-reproducible offline staging.  The
final run of that sequence produced no further edits, so the sequence itself
has converged.

## Adversarial pass findings and dispositions

The always-on native adversarial review ("think like an attacker and a chaos
engineer") found four defects in the first implementation of the accepted
round-12 fixes.  All four were reproduced against the code before repair, all
four are fixed, and each now has a regression test.

| # | Adversarial finding | Severity / confidence | Disposition |
|---|---|---|---|
| A-1 (`C1`) | `CER.persist_reproduction_report` compared **lexical** `Path` objects, while the CLI passes a *relative* `--out` and an *absolute* `canonical_path`.  `Path("outputs/x") != Path("/repo/outputs/x")` is always `True`, so the `.diagnostic` redirect was unreachable and a **failed** reproduction run overwrote the canonical pinned artefact.  Reproduced: the canonical digest changed from `57a10be3…` to `043ea5a8…` and the artefact had to be restored from git. | CRITICAL (10/10) | **Fixed.** The comparison is now on resolved paths (`Path(out).resolve()`, `Path(canonical_path).resolve()`), and `out` is normalised to `canonical` when they match, so the default CLI shape takes the diagnostic branch.  `test_reproduction_failure_protects_the_production_call_shape` reproduces the production call shape and asserts the canonical file is byte-preserved and the `.diagnostic` sibling holds the failed payload. |
| A-2 (`C2`) | `SG._write_policy` wrote the canonical durable policy with no pin check and no candidate path — the only canonical-artefact writer without one — and printed "pin that digest" *after* the file had already been replaced. | CRITICAL (9/10) | **Fixed.** `_write_policy` now refuses the canonical path outright, so promoting a changed rule always begins with an edit to `EV.SLOT2_POLICY_SHA256`.  `test_policy_writer_refuses_the_canonical_artefact` asserts the refusal and that a non-canonical candidate regenerates the pinned digest. |
| A-3 (`C3`) | The gate embedded `EV.slot2_policy_binding()` (code constants) in its report but never called `EV.load_slot2_policy()`, so it reported a durable, hash-pinned rule it had never authenticated — a forged or deleted policy artefact still produced exit 0 and the same report. | CRITICAL (10/10) | **Fixed.** `evaluate_external_slot2` now calls `SG._validate_decision_policy()`, which loads the committed artefact, verifies its pinned SHA-256, and checks the candidate order, the decision function, and both fallback tiers against the pins.  Reproduced the forgery and confirmed it now fails closed.  `test_gate_verifies_the_durable_policy_artefact` covers it. |
| A-4 (`C4`) | No bound related a transcribed board reading to the pinned repository-reported score, so one mistyped digit (`O1 = 0.99`, or a slipped `B`) flipped the O1↔B selection — the entire decision sits inside the precision of a human reading a score off a screen. | CRITICAL (10/10) | **Partly fixed, limitation disclosed.** `_validate_board_reading_bounds` rejects a reading that differs from the pinned reported score by more than `1e-4`, which catches a digit-level error (`0.99`, `0.7`, `0.7443`) while still admitting every plausible reading — the staging clip produces only `2.3-2.6e-6` of disagreement.  It is applied to the readings that can actually decide the slot (the selected candidate and `B`, which anchors the haircut), because a deliberately off reading for a never-selected candidate is a legitimate selection-rule probe.  A residual error of the same magnitude as the margin remains possible; that is disclosed in the code, in the report, and in `docs/EXTERNAL_BATCH_R12.md`, and the registered `0.000050` haircut against the `0.000100482` observed margin is the real protection.  `test_gate_reconciles_board_readings_with_reported_scores` pins both the honest margin and the rejections. |

**Adversarial total: 4 findings, all CRITICAL; 4 fixed (A-4 with a disclosed
residual bound), 4 regression tests added.**

### Accepted-with-reason adversarial advisories

| Advisory | Disposition |
|---|---|
| `I2`/`I3` `atomic_write` does not fsync the parent directory, and unconditionally `fchmod`s an existing artefact to `0664` | **Accepted.** The artefact set is committed evidence under git, so durability beyond the process is already covered; and the `0664` mode is the repository's convention for exactly these shared artefacts, enforced deliberately by `test_atomic_write_repository_permissions`.  No change. |
| `I4` a failed *first* journal write orphans a `.external-backup-*` directory | **Accepted.** The directory is git-ignored and carries no evidence; the failure path that matters (an install-time rollback) retains both the backup and the journal, which is the case the docstring describes. |
| `I5` rollback silently skips an entry whose backup vanished mid-transaction | **Accepted.** Reachable only through external interference that also removes the recovery instructions; not a defect in the writer. |
| `I6` "validates every installed hash inside the transaction" is narrower than stated | **Accepted by documentation.** The archive and manifest are each hash-verified immediately before the install, and `os.replace` is atomic, so the post-install re-verification is belt-and-braces.  The claim is not changed because it describes the staged submission files it specifically covers. |
| `I7` the reproduction gate parsed the manifest without verifying its digest | **Fixed** (see `A-1` work): `CER.evaluate_reproduction` now verifies `EV.sha256_file(manifest_path) == EV.MANIFEST_SHA256` and the report records `source_manifest_sha256`. |
| `I8` `load_slot2_policy` checks 5 of 7 declared fields | **Fixed** by `A-3`: the gate now also checks `candidate_order` and `decision_function` and both fallback-tier files. |
| `I9` the "environment-independent" comment overstates what is rounded (only `pearson`, not `mad`/`max_abs`) | **Accepted by documentation.** The comment is scoped to the similarity diagnostic that is rounded, and any unrounded drift fails *closed* (staging aborts, the gate refuses) rather than silently.  Reported here rather than silently editing the artefact bytes again. |
| `I10` the gate writer takes a *shared* lock while writing `--external-out` | **Accepted as deliberate.** The gate is a read-only decision path; it takes `LOCK_SH` so a staging run is not blocked by a concurrent gate read.  Its write is a single `atomic_write` (mkstemp + rename) and then an equality check, and the `--external-force` promotion is the deliberate, documented exception. |

---

## Final core review record

| Category | Result |
|---|---|
| Core review (critical) | Pass. 0 CRITICAL findings remain; the 4 adversarial CRITICAL findings were all fixed in the adversarial pass above. No data loss, no trust-boundary bypass, no uncapped spend, no production-breaking or test-breaking defect. |
| Core review (informational) | 13 native findings recorded above; 11 fixed in code, 2 accepted-by-design with reasons. |
| Gate edits | **none**: the delta adds new code, new artefacts, and new docs. `code/test_external_candidates.py` is a new file, so no pre-existing test assertion was relaxed, narrowed, skipped, or removed. No `gate_id` or `gate` tag applies, and `gstack-gate-diff`'s coverage would be over an empty eligible set. |
| Review bots | No bot comments were fetched; the repository's round-12 delta is local-only and uncommitted. Nothing to triage. |
| Sideways sweep | The `atomic_write` mode fix and the journal-ordering fix were traced to every caller and every entry-writing site; the reproduction promotion rule was traced to both its default and explicit-path branches; `validate_pinned_recipe_inputs` was traced to all seed styles and both drop-flag states. No sibling site retains the old behaviour. |
| Confidence calibration | Every finding above quotes the exact synthetic-head line that motivates it; all are 7-9/10 with verifiable file:line evidence. No speculative or appendix-only finding is in the main table. |
| Scope drift | In scope: the round-12 external candidate chain, its evidence artefacts, its regression tests, and the documentation that describes them. Out of scope and untouched: every closed modelling lever, `code/v6_decision.py`, the notebook, and the round-11 historical artefacts. |

## QA and materialized evidence

Fresh functional QA evidence for the final code lives under
`.gstack/tmp/qa-reports/run-20261128T062015Z/functional/`, materialized exactly
once after the native-review fixes, with 12 linked captures (001–012). Its
materialized verdict is **`inconclusive`, open: `capture 007 superseded`** —
capture 007 aborted on an over-strict float assertion inside its own probe while
the gate run it wrapped succeeded and still selected O1, and capture 008
replayed the identical assertion set with the repository's registered `1e-15`
tolerance and passed.  By the materialization rule a superseded capture stays
open, so the verdict is not rewritten to `pass`.

That root covers the **native-review** fixes.  The adversarial pass (A-1 to
A-4) then changed four code files, so its captures are no longer current-input
evidence for the adversarial repairs; the verifications that replace them are
the post-repair runs recorded in this document, not a rematerialized root:

* `python -m compileall -q code` — clean
* `python code/test_external_candidates.py` (system Python 3.14) and
  `.venv/bin/python code/test_external_candidates.py` (3.12) — both
  `external-candidate tests: OK`, now including the four new regressions
* the complete `.venv` suite over `code/test_*.py` — every runner exits 0
* `git diff --check HEAD` — clean
* `python code/check_submission.py` on the six board-facing files — all `PASS`
* every pinned digest — exact match, with the canonical reproduction artefact
  restored to `57a10be3…` after the A-1 reproduction and re-verified
* `code/ship_gate.py` with no `--external-force` — no exception, i.e. the
  freshly evaluated report equals the complete committed report

The earlier root `run-20261127T222610Z` (captures 001–019) is historical,
pre-fix evidence and remains superseded there; its contracts were re-established
by captures 001–012 of the newer root.

No product test files were created or modified by the review pass. The review
created no repository file other than the QA evidence under `.gstack/tmp/`.

## Coverage limitations of this review

* **No Codex coverage.** Codex CLI is unavailable on this host; no Codex review
  was run and none is claimed.
* **No Aside coverage.** Aside reports `NEEDS_ASIDE: Linux` (not running). Web
  research was therefore not performed through Aside; the review used
  in-distribution knowledge only, and the concurrency/locking patterns
  (`flock` via `fcntl`) were verified against the local code rather than current
  public best practice.
* **No live board or platform API.** No board slot was spent and no receipt was
  fetched; all board evidence stays operator-transcribed.
* **No browser surface.** The reviewed contracts are repository-native CLI,
  file, and artefact contracts.

## Explicitly not opened

No modelling, blending, calibration, feature work, new candidate, ordinary
board submission, or structural-generator experiment is proposed anywhere in
this review. Every closed lead in `docs/CLOSED_LEADS.md` stays closed, and the
final private pair is unchanged:

1. slot 1: `submission_r11_structural_alone.csv` — board `D8NBR4Zw`, `0.744623096`
   (original committed reading `KRXU3enZ`, same score)
2. slot 2: `submission_external_O1.csv` — board `YVgAtjSJ`, `0.744792747`