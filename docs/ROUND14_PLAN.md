# Round 14 plan — pre-registered (written 29 Nov 2026, before any new board read)

## State at registration (read from the live board, 29 Nov 2026)

| | public | when |
|---|---:|---|
| rank 1 `clearout` | **0.745411435** | ~3 h ago (37 submissions) |
| rank 2 `Ethan233` | **0.745061524** | ~5 h ago (93 submissions) |
| rank 3 **us** (`YVgAtjSJ`, O1) | **0.744792747** | 1 day ago (31 submissions) |

Yesterday's snapshot had rank 1 at 0.744833171 and rank 2 at 0.744763066, so the
top of this board moved **+0.00038 / +0.00030 in under a day** and is unpublished.
Current gaps: **−0.000618688** to rank 1, **−0.000268777** to rank 2, +0.000061101
to the observed rank-4 score.

Our submission count is 31/200; the operator budgets ~10 submissions/day.

## The live private selection (read from the Submissions page, 29 Nov 2026)

Checked: `YVgAtjSJ` (O1, 0.744792747) and `TBtPBEFP` (B, 0.744692265).
Unchecked: `D8NBR4Zw` (structural_alone, 0.744623096).

This **differs from the round-12 recorded slots** (`docs/CLOSED_LEADS.md` §24
recorded slot 1 = `D8NBR4Zw`, slot 2 = `YVgAtjSJ`). The board, not the record, is
the operative state; this plan adopts and documents the live selection rather
than silently re-enacting the record.

## Slot-pair decision (evidence, decided before any round-14 board read)

Private scoring is "the best of the two selected submissions", so slot 2 only
matters when it beats O1 on the private rows. Measured on the confirmed vectors:

| hedge candidate | public | MAD vs O1 | Pearson vs O1 |
|---|---:|---:|---:|
| B (`TBtPBEFP`) | 0.744692265 | 0.002248 | 0.999871 |
| structural_alone (`D8NBR4Zw`) | 0.744623096 | 0.003029 | 0.999740 |
| drop_m5_all (`7m1qVWr9`) | 0.744668836 | 0.002849 | 0.999768 |

`structural_alone` is the *most* diversified file from O1 we hold (MAD 0.00303),
but B is +0.000069 on public and 1.3x less diversified. Both candidates are
within one public-split paired standard error (2.2e-4) of each other on the
difference-relevant scale, so the pair choice is second-order. **Decision: keep
the live pair {O1, B}.** Rationale: it is the top-2 confirmed files by public
score, B is board-confirmed and hash-pinned, the diversification loss against
`structural_alone` is ~0.0008 of MAD, and re-checking `D8NBR4Zw` on the board is
one click if the leaderboard shifts. `structural_alone` stays the fallback.

## What is honest about the gap

Closing 0.000618688 needs, at fixed AUC, public LL −0.00023x *and then* the same
story again for rank 2. The leader's public lead is ~2.8 paired standard errors
and *mostly AUC*, and every ranked lever in `docs/CLOSED_LEADS.md` is closed for
statistical learners on the existing features. Round 13 established that no
published artefact beats O1 (and the fresh sweep now running re-checks the top
handles). **Rank 1 is therefore treated as out of reach on current evidence**;
the round-14 targets are, in order:

1. a better *model* than O1 (the only non-closed lever: a logistic-interaction
   calibration layer fitted leave-one-period-out — see below);
2. a fresher public artefact from a top handle (the background sweep);
3. keeping the pair and the selection correct through the 30 Nov reveal.

## Registered decision rules

| event | action |
|---|---|
| new candidate board score ≥ O1 + 0.000050 | promote into slot 2 (policy amendment via `code/ship_gate.py` chain) |
| new candidate board score ≥ 0.745028417 (rank-1-at-registration bar) | eligible for slot 1; slot 2 goes to the next best confirmed file |
| new candidate board score < O1 + 0.000050 | do not touch the slots; record the reading and stop |
| candidate LOPO delta vs member-alone < +0.0002 comp | never spends a board slot (kill rule) |
| probe budget | ≤ 6 today; ≥ 4 reserved for the final day |
| freeze | T+11:30 (24 Nov 26 calendar: before the 30 Nov close), no changes after |

## Workstreams

W1 fresh-artefact hunt (background recon subagent): top handles' GitHub accounts
and their recent commits, repos created/updated since 28 Nov, the participant
repo list, Zindi discussions. Artefacts hash-pinned under
`outputs/round14_sweep/`.

W2 `code/round14_logistic_layer.py`: rebuild O1's transferred mechanism — the
author's `logistic_ix_all_C3` layer (logistic regression on engineered features,
`LogisticRegression(C, solver="lbfgs")`, blended onto the structural member) —
under **our** leave-one-period-out protocol, on **our** member OOF
(`outputs/cv_struct_lgb_pub_s20.npz`). Contract test
`code/test_round14_layer.py`. This is not a closed lever: the closed set is
member-addition on existing features, the prior's own link (probit is Bayes), and
feature families; this is a new layer with a fit protocol we never used, and the
author's own random-fold selections inverted on the board (C/D) while the
moderate interaction family transferred.

W3 probes: stage → hash-pin → `code/check_submission.py` → submit → operator
transcribes → apply the rules above.

W4 freeze: apply rule, amend the slot-2 policy artefact, verify both files with
`code/check_submission.py`, record the outcome in `docs/CLOSED_LEADS.md`.