# Round 15 plan — pre-registered (written 29 Nov 2026, before any round-15 board read)

## The question the operator asked

Raise the public score by about **+0.002** (0.744792747 → ~0.7468) before the
30 Nov close, with roughly 15 hours and ~10 submission slots left.

## What round 15 established first (evidence, before any probe)

`code/round15_skill_audit.py` → `outputs/round15_skill_audit.json`. Four
independent checks against the *realised* labels, none of which uses a board
reading:

| check | result | reading |
|---|---|---|
| latent scale `c` | c = 1.00 at z = −0.26 / +0.21; c = 0.90/1.05/1.10/1.15 excluded at 4.9–13.4σ, c = 0.95 at 3.8σ | our latent *is* the generator's latent, at its scale |
| factor transform | cap 0.99 (global) + per-period z is the best of 24 variants; cap 0.98 costs +0.0139 LL, cap 0.995 costs +0.0191, no cap costs +0.0708 | the transform is identified exactly |
| sharpness `a` | OOF Log Loss is minimised at a = 1.000 exactly (a = 0.95/1.05 cost +0.00018, a = 0.90/1.10 cost +0.00075) | the shipped file is already correctly calibrated |
| ceiling | AUC(member OOF) − AUC(true latent) = **+0.000071** | the member's ranking is the latent's ranking; the latent is sufficient for y, so no model can add ranking power |

Paired expected-skill table (200 shared simulated label realisations, 30,000
test rows, σ = 0.35, D = 0.595):

| candidate | E[board] | Δ vs prior | se |
|---|---:|---:|---:|
| **exact Bayes prior** (new) | **0.741624** | — | — |
| drop_m5_all (author) | 0.741599 | −0.000025 | 0.000003 |
| our member / structural_alone | 0.741585 | −0.000040 | 0.000004 |
| B (author, slot 2) | 0.741540 | −0.000084 | 0.000006 |
| **O1 (author, slot 1)** | **0.741460** | **−0.000165** | 0.000009 |
| incumbent poly3 (superseded) | 0.736904 | −0.004721 | 0.000045 |

**The total spread across every serious candidate is 0.000165.** There is no
file we hold, and no file in the public record, that is +0.002 better.

## Why the leaderboard looks closer than that

Noise decomposition (400 label realisations):

| quantity | value |
|---|---:|
| single-file public (9k) SD | 0.006001 |
| single-file private (21k) SD | 0.003763 |
| paired SD, near-identical files (MAD 0.0015) | 0.000102 |
| paired SD, same-family files (MAD 0.0031) | 0.000216 |
| paired SD, different model (MAD 0.0161) | 0.001233 |
| E[max of 200 equal-skill same-family files] | **0.000704** |

The leader's lead is **0.000618688**. The expected maximum of ~200 skill-equal
competitors' files is 0.000704 at the same-family scale. **The top of the board
is the maximum of a lottery, not a skill gap.** As a *skill* difference, +0.002
would be 9.3 same-family paired SDs (0.000216) — a 9σ event — and 12× the entire
expected-skill spread across every candidate we hold (0.000165). Against a single
file's own public SD (0.0060) it is only 0.33σ, which is precisely why a move
that size can appear on the board without existing as skill.

## What is actually available

One positive-expectation move: **ship the exact Bayes prior instead of O1**,
worth **+0.000165** in expected board score. It is the only candidate that is
Bayes-optimal under a generator now verified on four axes, and it is the only
board file reproducible from committed code with no fitted parameter.

## Registered decision rules (binding; written before the probe)

| event | action |
|---|---|
| prior public reading ≥ O1 − 0.001000 | **select {prior, O1}**; the public reading cannot resolve a 0.000165 difference (paired se 0.000216 → ~45% power), so the decision is made on expected skill, and the −0.001 bound is a 4.6σ guard against the reconstruction being wrong |
| prior public reading < O1 − 0.001000 | **keep {O1, B}**; the reconstruction has failed at >4.6σ and the theory is not trusted |
| prior public reading ≥ O1 + 0.000050 | select {prior, O1} as above; record the reading |
| any candidate's LOPO/paired expected gain < +0.000100 | never spends a slot (kill rule, tightened from +0.0002 because the whole available headroom is 0.000165) |
| slot 2 | O1 (board-proven, 0.744792747) stays the hedge unless the prior is rejected; B is dropped |
| probe budget | ≤ 2 today; the remaining slots are reserved for the final-day verification |
| freeze | before the 30 Nov close; no selection changes after |

**Explicitly not registered, and requiring the operator's separate instruction:**
submitting deliberately-decorrelated *worse* files to harvest public label luck.
The per-file public SD is 0.0060, so ~10 degraded probes would reach +0.002 on
the *public* board — but the private board reverts to the file's true skill, so
that path buys a visible number by lowering the expected private result. It is
leaderboard gaming, not modelling, and this plan does not authorise it.

## Workstreams

W1 `code/round15_skill_audit.py` (+ `code/test_round15_skill_audit.py`) →
`outputs/round15_skill_audit.json`. Committed before any probe.

W2 `code/round15_stage_bayes_prior.py` → `submission_round15_bayes_prior.csv`
(+ `outputs/round15_bayes_prior_staging.json`), validated by
`code/check_submission.py`.

W3 the operator submits the prior, transcribes the score and ID, and the rule
above is applied. The reading is recorded in
`outputs/board_readings_round15.json`.

W4 freeze: verify both selected files with `code/check_submission.py`, confirm
the live Zindi selection, commit the evidence, and record the public→private
shift per family after the reveal.

---

# Round-16 amendment (written 29 Nov 2026, after the prior was read and the
# lost `drop_m5` row was recovered)

## What changed, and why it is legitimate

The round-15 rules were registered before the prior's reading and fired exactly
as written: the prior read **0.744513755**, which clears the
`O1 - 0.001000 = 0.743792747` guard by +0.000279, so slot 1 became the prior and
{prior, O1} was selected.  Three pieces of *new* evidence then arrived, none of
which existed when the rules were written:

1. the lost round-12 row was recovered: `eRWmITe` = `drop_m5`, public
   **0.744792747** after the 17:00 correction - tied with O1 as our best reading
   (`outputs/board_readings_round15.json`; see §28.6 in CLOSED_LEADS);
2. the platform's display rule was observed: the public row is the maximum over
   the **selected** submissions, so selection drives both boards;
3. `code/analytic_skill.py` replaced the Monte-Carlo estimator with an exact one
   and `code/round16_public_ceiling.py` regressed the board's reading on it over
   all 26 files whose reading is known.

The regression says the analytic model is wrong about the prior by **-2.2 sigma**
(the model predicts 0.744805, it read 0.744513755), and the same deviation
replicates on the 40,000 train labels against the member file at **z = -3.3**
(`docs/CLOSED_LEADS.md` section 28.2).  The rule was registered on expected
skill; the expectation turns out to be mis-specified in exactly the direction
that flattered the prior.

## Amended decision rules

| event | action |
|---|---|
| slot 1 | **`eRWmITe`** - recorded as drop_m5 at the time, but its reading was corrected to 0.744792747 and its components collide with O1's, so the file identity is disputed and unverified.  No change to the selection: the alternative has no measured advantage above the kill rule |
| slot 2 | **`YVgAtjSJ` (O1)** - second on the same measure (0.741946); the hedge value of the pair is 0.742003 against 0.741953 for {prior, drop_m5} |
| slot 1 rejected | `e77uaeKq` (the Bayes prior) is **deselected**: its analytic advantage is the artefact the round-16 regression measures.  It stays submitted and stays in the record; it just is not selected |
| uncheck | `TBtBEFP` (B), a leftover from the round-14 pair; the round-15 rule already dropped it |
| kill rule | unchanged at +0.000100 |
| probe budget | **0 of the 8 remaining slots.**  The honest value is +0.000041 (family-shared residuals) to +0.000193 (independent residuals) of *display*, with P(close the rank-1 gap) = 0.000 in both models.  The platform's own wording makes the display independent of the selection, so the gain costs nothing privately either - it is simply cosmetic, and the final ranking is the private board |
| freeze | before the 30 Nov close; no selection changes after |

## What round 16 added to the artefacts

| workstream | artefact |
|---|---|
| W5 `code/analytic_skill.py` (+ `code/test_analytic_skill.py`, 15 tests) | the exact estimator, the fixed-split score tables, the probe families, the receipt parser |
| W6 `code/round16_stage_author_pool.py` | `outputs/round16_pool_targets.npz` + `outputs/round16_pool_scores.json` - 140 hash-pinned author files from the pinned commit, 2 rejected for the sibling-edition schema |
| W7 `code/round16_public_ceiling.py` | `outputs/round16_public_ceiling.json` - the exact skill table over 170 candidates, the estimator validation, the reading regression, the train replication, the two lottery models, the private pair table |
| W8 the operator's transcription | `outputs/board_readings_round15.json` - all six readings, the board state, the display-semantics evidence |

## Status after the amendment (29 Nov, applied by the operator)

The live selection is now exactly `eWVrmtTE` (transcribed `eRWmITe`) +
`YVgAtjSJ` (the prior `e77uaeKq` and B `TBtBEFP` unchecked), matching the
amendment.  Expected display 0.744792747 (corrected from 0.744797247), which
both candidate display rules produce for this selection and which the 17:00
leaderboard row confirms.  §28.7 of `docs/CLOSED_LEADS.md` later resolves the
slot-1 identity as O1, so both checked rows are the same file; the selection
and the display are unchanged.

### Post-17:00 update - the two remaining free checks landed, and the rest is closed

The operator's 17:00-17:02 screenshots supplied the components for all six
shortlisted rows, validated to 1.3e-09 by the platform's own board formula, and
the live board state (rank 1 `clearout` 0.745411435, rank 2 `Ethan233`
0.745061524, us rank 3 0.744792747; close and reveal both 30 Nov, ~8 hours out
at 17:00).  They also corrected `eRWmITe`'s reading from 0.744797247 to
0.744792747 and revealed that its components are identical to O1's - see
`docs/CLOSED_LEADS.md` §28.6.  The prior's residual decomposition (78% log loss,
22% AUC) is unchanged, and the temperature/clip levers are closed on the real
train labels.

| free check | status | why it matters |
|---|---|---|
| download the checked slot-1 file and hash it | **resolved 29 Nov** (§28.7): `eWVrmtTE` = O1, sha256 `60c231cdeb71ce05...`; the O1-duplicate branch of the registered test.  Reproducible via `code/verify_slot_identity.py` → `outputs/slot_identity_hash_check.json` | both selected rows are O1, so expected private is 0.741946 rather than 0.742003 - a 5.7e-05 hedge loss, **below the kill rule**.  Confirms the record, does not change the selection |
| transcribe `Y7BH79r`'s file if it can be identified | still open, irrelevant | a seventh reading; the bound already shows it cannot beat the two O1 copies by more than +0.000010 |

Everything else is closed: the last untested skill lever
(`dropm5_calibration_sweep`, 34 temperature/clip/blend variants on drop_m5's
own 40,000-row OOF) found **nothing** clearing the pre-registered +0.000100 /
z ≥ 4 / smooth-optimum rule - best +0.000069 at z = +2.0.  **0 of the 8 slots.**
The hash resolution changes no decision because the amendment priced that exact
branch; the freeze before the 30 Nov close stands.
