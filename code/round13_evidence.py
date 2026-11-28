"""Round-13 evidence: October's metric constant, transfer ratios, and noise.

This script turns one immutable third-party report into three decision
artefacts.  It does no modelling and it does not read the live board.

1. ``october_metric_constant.json`` solves the published platform rule

       board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC

   from the two per-metric receipts transcribed in the pinned external
   repository.  The two independent rows give D = 0.595 to better than 2e-9.
   The receipt is still third-party evidence, not an authenticated pull from
   our own Zindi account; that limitation is recorded in the artefact.

2. ``transfer_table_external_a8c5a35.json`` audits every public submission
   for which the same frozen CV and a board reading exist.  OOF gain alone is
   deliberately not a selection rule: the table exposes the measured ratio
   between OOF gain and board gain by mechanism family.

3. ``mdd_public_split.json`` estimates the sampling noise of a *difference*
   between near-identical submissions on a public subset.  It uses the paired
   row-level log-loss difference from committed OOF predictions and reports
   both 6,000-row and 9,000-row assumptions.  The public split is fixed, so
   this is an estimate of subset-to-subset sampling variability, not a claim
   that the board score itself is random.

All inputs are local and hash-pinned.  Run:

    python code/round13_evidence.py
    python code/round13_evidence.py --check
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as E
import pipeline as P

COMPETITION_SLUG = "financial-stress-prediction-challenge-2026-10-09"
DENOMINATOR = 0.595
PROMOTION_BAR = 0.000300

METRIC_OUTPUT = "october_metric_constant.json"
TRANSFER_OUTPUT = "transfer_table_external_a8c5a35.json"
NOISE_OUTPUT = "mdd_public_split.json"

RAW_FINAL_REPORT = (
    f"{E.RAW_BASE}{E.ROUND13_FINAL_REPORT_FILE}"
)

# Every value below is transcribed from the pinned final report (or, for the
# exact N/O OOF deltas, the already-pinned O1 report).  The loader verifies
# the required source tokens before constructing the table, so a changed
# source cannot silently produce a changed artefact.
TRANSFER_ROWS = [
    # candidate, family, OOF delta vs B, board score, source token
    ("E1", "model_blend", -4.519820671844421e-06, 0.744693992,
     "`0.744693992`"),
    ("E2", "model_blend", -4.3287626037780136e-05, 0.744678116,
     "`0.744678116`"),
    ("E3", "model_blend", -7.45697397465106e-05, 0.744675143,
     "`0.744675143`"),
    ("F1", "clip_control", 0.000017684062923351007, 0.744692858,
     "`0.744692858`"),
    ("F2", "regularized_logistic_calibration", 0.000012031395394518363,
     0.744702799, "`0.744702799`"),
    ("F3", "regularized_logistic_calibration", 1.351863732279579e-05,
     0.744704184, "`0.744704184`"),
    ("G1", "regularized_logistic_calibration", 2.5825809450874537e-05,
     0.744711831, "`0.744711831`"),
    ("H1", "regularized_logistic_calibration", 5.827398042657084e-05,
     0.744724040, "`0.744724040`"),
    ("I1", "regularized_logistic_calibration", 8.61065858611676e-05,
     0.744733669, "`0.744733669`"),
    ("K2", "moderate_logistic_interaction", 0.00015665359437777582,
     0.744780206, "| K2 | 0.744780206 |"),
    ("L1", "moderate_logistic_interaction", 0.00015920091498189404,
     0.744777292, "| L1 | 0.744777292 |"),
    ("L2", "moderate_logistic_interaction", 0.0001609841280918456,
     0.744778268, "| L2 | 0.744778268 |"),
    ("M1", "high_weight_expanded_interaction", 0.00028308921089681416,
     0.744707523, "| M1 | 0.744707523 |"),
    ("M2", "high_weight_expanded_interaction", 0.00031654240429512814,
     0.744659467, "| M2 | 0.744659467 |"),
    ("M3", "high_weight_expanded_interaction", 0.00034138395306781977,
     0.744548276, "| M3 | 0.744548276 |"),
    ("N1", "moderate_logistic_interaction", 0.00017402232159968722,
     0.744782951, "| N1 | 0.744782951 |"),
    ("N2", "moderate_logistic_interaction", 0.00019079128247379007,
     0.744792129, "| N2 | 0.744792129 |"),
    ("O1", "moderate_logistic_interaction", 0.00022158262852611799,
     0.744795320, "`0.744795320`"),
    ("C", "v8_structural_blend", 0.000518241, 0.744365653,
     "| C | 0.744365653 |"),
    ("D", "v8_structural_blend", 0.000620754, 0.744325022,
     "| D | 0.744325022 |"),
    ("A", "rank_isotonic", 0.000383310, 0.743551,
     "but scored `0.743551` vs B `0.744695`"),
]

# Where the exact frozen-CV delta for each row comes from.  E's report has no
# candidate name, so its rows are addressed by position; every other report is
# addressed by the candidate name.  This prevents a hand-transcribed delta from
# silently changing the transfer table without a pinned source change.
EXACT_OOF_SOURCES = {
    "E1": ("E", 0),
    "E2": ("E", 1),
    "E3": ("E", 2),
    "F1": ("F", "F1"),
    "F2": ("F", "F2"),
    "F3": ("F", "F3"),
    "G1": ("G", "G1"),
    "H1": ("H", "H1"),
    "I1": ("I", "I1"),
    "K2": ("K", "K2"),
    "L1": ("L", "L1"),
    "L2": ("L", "L2"),
    "M1": ("M", "M1"),
    "M2": ("M", "M2"),
    "M3": ("M", "M3"),
    "N1": ("N", "N1"),
    "N2": ("N", "N2"),
    "O1": ("O", "O1"),
}

FAMILY_VERDICTS = {
    "model_blend": "no_positive_oof_gain",
    "clip_control": "does_not_transfer",
    "regularized_logistic_calibration": "transfers",
    "moderate_logistic_interaction": "transfers_at_low_or_moderate_dose",
    "high_weight_expanded_interaction": "does_not_transfer",
    "v8_structural_blend": "does_not_transfer",
    "rank_isotonic": "does_not_transfer",
}


def board_score(logloss: float, auc: float, denominator: float = DENOMINATOR) -> float:
    """The platform rule, with ROC-AUC entering raw."""
    return 0.6 * (1.0 - float(logloss) / float(denominator)) + 0.4 * float(auc)


def denominator_from_receipt(score: float, logloss: float, auc: float) -> float:
    """Solve D from one platform score and its two raw metric values."""
    denominator = 0.6 * float(logloss) / (
        0.6 + 0.4 * float(auc) - float(score)
    )
    if denominator <= 0.0:
        raise ValueError("the receipt does not imply a positive denominator")
    return float(denominator)


def build_metric_constant() -> dict:
    """Build the D=0.595 receipt artefact from the pinned O1 report."""
    report = E.load_report("O1")
    results = report.get("public_results", {})
    n_report = E.load_round13_n_report()
    n_results = n_report.get("public_results", {})
    selected = []
    for name in ("N2", "O1"):
        if name not in results:
            raise ValueError(f"the pinned O1 report has no {name} receipt")
        row = results[name]
        if row.get("log_loss") is None or row.get("auc") is None:
            raise ValueError(f"the pinned {name} receipt has no per-metric values")
        score = float(row["score"])
        logloss = float(row["log_loss"])
        auc = float(row["auc"])
        estimate = denominator_from_receipt(score, logloss, auc)
        mapping_confirmed = bool(
            row.get("mapping_confirmed")
            or n_results.get(name, {}).get("mapping_confirmed")
        )
        selected.append({
            "candidate": name,
            "external_board_id": row.get("code"),
            "public_score": score,
            "public_logloss": logloss,
            "public_auc": auc,
            "denominator_estimate": estimate,
            "reconstructed_score_at_estimate": board_score(logloss, auc, estimate),
            "mapping_confirmed_in_source": mapping_confirmed,
            "source_role": (
                "public_results mapping_confirmed row"
                if mapping_confirmed
                else "public_best_metrics row"
            ),
        })

    estimates = [row["denominator_estimate"] for row in selected]
    spread = max(estimates) - min(estimates)
    if spread > 2e-9:
        raise ValueError(f"receipt denominators disagree by {spread:.3e}")
    if max(abs(value - DENOMINATOR) for value in estimates) > 2e-9:
        raise ValueError("the receipts do not identify D = 0.595")

    return {
        "round": 13,
        "competition_slug": COMPETITION_SLUG,
        "formula": "board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC",
        "denominator": DENOMINATOR,
        "denominator_estimates": estimates,
        "denominator_agreement_spread": spread,
        "maximum_absolute_error_from_0_595": max(
            abs(value - DENOMINATOR) for value in estimates
        ),
        "receipts": selected,
        "source": {
            "repository": E.REPOSITORY,
            "commit": E.COMMIT,
            "reports": [
                {
                    "file": E.ROUND13_N_REPORT_FILE,
                    "sha256": E.ROUND13_N_REPORT_SHA256,
                    "raw_url": (
                        f"{E.RAW_BASE}{E.ROUND13_N_REPORT_FILE}"
                    ),
                },
                {
                    "file": "reports/submission_candidates_O.json",
                    "sha256": E.REPORT_SHA256["O1"],
                    "raw_url": (
                        f"{E.RAW_BASE}reports/submission_candidates_O.json"
                    ),
                },
            ],
        },
        "evidence_class": "third_party_transcription_of_platform_receipts",
        "limitation": (
            "These are the external repository author's platform receipts, not "
            "an authenticated receipt from our own Zindi account. They identify "
            "the October rule and denominator but do not decompose our own "
            "submission IDs."
        ),
    }


def _require_tokens(text: str, tokens: list[str]) -> None:
    missing = [token for token in tokens if token not in text]
    if missing:
        raise ValueError(f"the pinned final report is missing tokens: {missing}")


def build_transfer_table() -> dict:
    """Build the measured OOF-to-board transfer table."""
    text = E.load_round13_final_report()
    o_report = E.load_report("O1")
    _require_tokens(text, [row[4] for row in TRANSFER_ROWS])

    baseline_score = 0.744694601
    baseline_oof = 0.740863078
    _require_tokens(text, [
        "`0.744694601`",
        "`0.740863078`",
        "`+0.000518241`",
        "`+0.000620754`",
        "0.741246388",
    ])

    # Every exact frozen-CV delta is checked against the pinned report that
    # produced it.  The final report supplies C/D and A in prose rather than a
    # machine-readable candidate row, so their source tokens are checked above.
    n_report = E.load_round13_n_report()
    report_cache = {
        "N": n_report,
        "O": o_report,
    }

    def _pinned_oof_delta(batch: str, key: int | str) -> float:
        if batch not in report_cache:
            report_cache[batch] = E.load_round13_transfer_report(batch)
        candidates = report_cache[batch].get("candidates", [])
        if isinstance(key, int):
            row = candidates[key]
        else:
            matching = [item for item in candidates if item.get("name") == key]
            if len(matching) != 1:
                raise ValueError(
                    f"the pinned {batch} report has {len(matching)} {key} rows"
                )
            row = matching[0]
        if row.get("oof_delta_vs_B") is None:
            raise ValueError(f"the pinned {batch} report has no OOF delta for {key}")
        return float(row["oof_delta_vs_B"])

    expected_exact = {
        name: _pinned_oof_delta(batch, key)
        for name, (batch, key) in EXACT_OOF_SOURCES.items()
    }
    expected_exact.update({
        "C": 0.000518241,
        "D": 0.000620754,
        "A": 0.741246388 - baseline_oof,
    })
    table_exact = {row[0]: row[2] for row in TRANSFER_ROWS}
    if set(expected_exact) != set(table_exact):
        raise ValueError("the transfer table and its source map disagree")
    for name, expected in expected_exact.items():
        if abs(expected - table_exact[name]) > 1e-15:
            raise ValueError(f"the {name} OOF delta disagrees with its pinned report")

    rows = []
    for name, family, oof_delta, board_score_value, source_token in TRANSFER_ROWS:
        board_delta = board_score_value - baseline_score
        ratio = board_delta / oof_delta if oof_delta else None
        if oof_delta <= 0.0:
            verdict = "no_positive_oof_gain"
        elif board_delta <= 0.0:
            verdict = "does_not_transfer"
        elif family == "high_weight_expanded_interaction":
            verdict = "does_not_transfer_at_family_level"
        else:
            verdict = "transfers"
        rows.append({
            "candidate": name,
            "family": family,
            "oof_delta_vs_B": oof_delta,
            "board_score": board_score_value,
            "board_delta_vs_B": board_delta,
            "transfer_ratio": ratio,
            "verdict": verdict,
            "source_token": source_token,
        })

    families = []
    for family in sorted({row["family"] for row in rows}):
        members = [row for row in rows if row["family"] == family]
        ratios = [
            row["transfer_ratio"] for row in members
            if row["transfer_ratio"] is not None and row["oof_delta_vs_B"] > 0.0
        ]
        families.append({
            "family": family,
            "members": [row["candidate"] for row in members],
            "measured_transfer_ratio_min": min(ratios) if ratios else None,
            "measured_transfer_ratio_median": (
                statistics.median(ratios) if ratios else None
            ),
            "measured_transfer_ratio_max": max(ratios) if ratios else None,
            "verdict": FAMILY_VERDICTS[family],
        })

    return {
        "round": 13,
        "protocol": {
            "source": "external repository's frozen repeated CV",
            "folds": "5-fold x 3 seeds (42/2026/7)",
            "baseline_candidate": "B",
            "baseline_oof_proxy": baseline_oof,
            "baseline_public_score": baseline_score,
            "oof_metric": "0.6*(1-LogLoss/0.595)+0.4*AUC",
        },
        "rows": rows,
        "families": families,
        "selection_rule": (
            "Do not rank by OOF gain. Apply the measured transfer ratio of the "
            "candidate's mechanism family; treat an unknown family as zero. "
            "The regularized logistic family transferred at 0.45-0.71, while "
            "rank/isotonic, high-weight expanded interactions, and the v8 "
            "structural blends transferred at zero or below."
        ),
        "source": {
            "repository": E.REPOSITORY,
            "commit": E.COMMIT,
            "final_report_file": E.ROUND13_FINAL_REPORT_FILE,
            "final_report_sha256": E.ROUND13_FINAL_REPORT_SHA256,
            "final_report_raw_url": RAW_FINAL_REPORT,
            "pinned_reports": [
                {
                    "file": E.ROUND13_N_REPORT_FILE,
                    "sha256": E.ROUND13_N_REPORT_SHA256,
                    "raw_url": f"{E.RAW_BASE}{E.ROUND13_N_REPORT_FILE}",
                },
                {
                    "file": "reports/submission_candidates_O.json",
                    "sha256": E.REPORT_SHA256["O1"],
                    "raw_url": f"{E.RAW_BASE}reports/submission_candidates_O.json",
                },
            ] + [
                {
                    "file": file_name,
                    "sha256": sha256,
                    "raw_url": f"{E.RAW_BASE}{file_name}",
                }
                for file_name, sha256 in E.ROUND13_TRANSFER_REPORTS.values()
            ],
        },
        "limitations": (
            "The OOF numbers and public scores are the external author's "
            "transcriptions. The transfer ratios are like-for-like only within "
            "this repository's frozen protocol; they are not universal priors."
        ),
    }


def _logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-15, 1.0 - 1e-15)
    return -(y * np.log(clipped) + (1 - y) * np.log(1.0 - clipped))


def _member(tag: str) -> tuple[np.ndarray, np.ndarray]:
    path = Path(P.OUT_DIR) / f"cv_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing member artefact: {path}")
    with np.load(path) as data:
        return data["oof"].astype(float), data["test"].astype(float)


def build_noise_estimate() -> dict:
    """Estimate public-subset sampling noise for a paired candidate difference.

    The local structural pair is deliberately used rather than a random blend
    pair: it brackets the actual O1-versus-slot-1 test displacement, and the
    labelled OOF rows expose the paired log-loss dispersion that cannot be
    measured on the unlabelled test rows.
    """
    train, _, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()

    candidate = "struct_lgb_lopo_s42"
    comparator = "r11_structural_gated"
    candidate_oof, candidate_test = _member(candidate)
    comparator_oof, comparator_test = _member(comparator)
    diff = (
        _logloss_rows(y, candidate_oof)
        - _logloss_rows(y, comparator_oof)
    )
    paired_sd = float(diff.std())
    comparator_test_mad = float(
        np.mean(np.abs(candidate_test - comparator_test))
    )
    board_scale = 0.6 / DENOMINATOR

    split_sizes = {}
    for size in (6000, 9000, 30000):
        standard_error = paired_sd / np.sqrt(size)
        split_sizes[str(size)] = {
            "log_loss_standard_error": standard_error,
            "board_standard_error": standard_error * board_scale,
        }

    o1 = P.read_submission_targets(P.ROOT / "submission_external_O1.csv")
    structural = P.read_submission_targets(
        P.ROOT / "submission_r11_structural_alone.csv"
    )
    prediction_mad = float(np.mean(np.abs(o1 - structural)))
    if comparator_test_mad <= prediction_mad:
        raise ValueError(
            "the OOF comparator no longer brackets the target test displacement"
        )

    # A second local structural pair provides a sensitivity check at a smaller
    # test displacement.  The working estimate is the larger (conservative)
    # 9,000-row value from the pair whose displacement is at least the target's.
    sensitivity_candidate = "struct_lgb_pub_s20"
    sensitivity_oof, sensitivity_test = _member(sensitivity_candidate)
    sensitivity_diff = (
        _logloss_rows(y, sensitivity_oof)
        - _logloss_rows(y, comparator_oof)
    )
    sensitivity_sd = float(sensitivity_diff.std())
    sensitivity_mad = float(
        np.mean(np.abs(sensitivity_test - comparator_test))
    )
    sensitivity_9k = sensitivity_sd / np.sqrt(9000) * board_scale

    artefact_paths = [
        Path(P.OUT_DIR) / f"cv_{candidate}.npz",
        Path(P.OUT_DIR) / f"cv_{comparator}.npz",
        Path(P.OUT_DIR) / f"cv_{sensitivity_candidate}.npz",
        P.ROOT / "submission_external_O1.csv",
        P.ROOT / "submission_r11_structural_alone.csv",
    ]
    source_hashes = {
        str(path.relative_to(P.ROOT)): E.sha256_file(path)
        for path in artefact_paths
    }

    return {
        "round": 13,
        "quantity": "one_sigma_sampling_standard_error_of_a_paired_board_difference",
        "near_identical_oof_pair": {
            "candidate": candidate,
            "comparator": comparator,
            "mean_logloss_gain": float(-diff.mean()),
            "paired_logloss_sd": paired_sd,
            "test_probability_mad": comparator_test_mad,
            "brackets_target_test_displacement": True,
        },
        "sensitivity_pair": {
            "candidate": sensitivity_candidate,
            "comparator": comparator,
            "paired_logloss_sd": sensitivity_sd,
            "test_probability_mad": sensitivity_mad,
            "board_standard_error_at_9000_rows": sensitivity_9k,
        },
        "test_prediction_pair": {
            "candidate": "submission_external_O1.csv",
            "comparator": "submission_r11_structural_alone.csv",
            "probability_mad": prediction_mad,
        },
        "split_sizes": split_sizes,
        "working_public_split_rows": 9000,
        "working_public_noise_estimate": split_sizes["9000"][
            "board_standard_error"
        ],
        "working_public_noise_estimate_rounded": 0.00022,
        "promotion_bar_for_a_public_only_reading": PROMOTION_BAR,
        "interpretation": (
            "The public split is fixed, so a repeated score for the same file is "
            "exact. This estimate describes how much the subset mean can move "
            "for a near-identical candidate when the labelled rows change. The "
            "working local pair's test displacement is larger than the actual "
            "O1-versus-slot-1 displacement, so its 9,000-row estimate is "
            "conservative. It is not a probability that a public ordering "
            "transfers to the private split."
        ),
        "source": {
            "artefact_sha256": source_hashes,
            "paired_noise_reference": "outputs/paired_noise.json",
        },
    }


def build_reports() -> dict[str, dict]:
    return {
        METRIC_OUTPUT: build_metric_constant(),
        TRANSFER_OUTPUT: build_transfer_table(),
        NOISE_OUTPUT: build_noise_estimate(),
    }


def render(report: dict) -> str:
    return json.dumps(report, indent=2) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(P.OUT_DIR))
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare the committed artefacts with regenerated bytes",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    failed = False
    for name, report in build_reports().items():
        payload = render(report).encode("utf-8")
        path = out_dir / name
        if args.check:
            if not path.exists():
                print(f"MISSING {path}")
                failed = True
                continue
            actual = path.read_bytes()
            if actual != payload:
                print(f"DIFFERS {path}")
                failed = True
            else:
                print(f"OK {path}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        E.atomic_write(path, payload)
        print(f"wrote {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
