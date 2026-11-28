"""Contract tests for the round-13 metric, transfer, and noise evidence.

Run:
    python code/test_round13_evidence.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
import round13_evidence as R


def _artefact(name: str) -> dict:
    return json.loads((R.P.OUT_DIR / name).read_text())


def test_committed_artefacts_are_reproducible() -> None:
    for name, report in R.build_reports().items():
        path = R.P.OUT_DIR / name
        assert path.exists(), path
        assert path.read_bytes() == R.render(report).encode("utf-8"), name


def test_october_metric_constant() -> None:
    report = _artefact(R.METRIC_OUTPUT)
    assert report["denominator"] == 0.595
    assert report["denominator_agreement_spread"] <= 2e-9
    assert report["maximum_absolute_error_from_0_595"] <= 2e-9
    assert report["evidence_class"] == (
        "third_party_transcription_of_platform_receipts"
    )
    assert {row["candidate"] for row in report["receipts"]} == {"N2", "O1"}
    for row in report["receipts"]:
        reconstructed = R.board_score(
            row["public_logloss"], row["public_auc"],
            row["denominator_estimate"],
        )
        assert math.isclose(
            reconstructed, row["public_score"], rel_tol=0.0, abs_tol=1e-15
        )
    assert next(
        row for row in report["receipts"] if row["candidate"] == "N2"
    )["mapping_confirmed_in_source"] is True


def test_transfer_table_exposes_the_oof_trap() -> None:
    report = _artefact(R.TRANSFER_OUTPUT)
    rows = {row["candidate"]: row for row in report["rows"]}

    assert rows["C"]["oof_delta_vs_B"] > 0.0005
    assert rows["C"]["board_delta_vs_B"] < 0.0
    assert rows["D"]["oof_delta_vs_B"] > 0.0006
    assert rows["D"]["board_delta_vs_B"] < 0.0
    assert rows["A"]["transfer_ratio"] < 0.0
    assert rows["M3"]["transfer_ratio"] < 0.0

    assert 0.45 < rows["F2"]["transfer_ratio"] < 0.72
    assert 0.45 < rows["I1"]["transfer_ratio"] < 0.72
    assert 0.45 < rows["O1"]["transfer_ratio"] < 0.55

    families = {row["family"]: row for row in report["families"]}
    logistic = families["regularized_logistic_calibration"]
    assert 0.45 <= logistic["measured_transfer_ratio_min"]
    assert logistic["measured_transfer_ratio_max"] <= 0.71
    assert families["rank_isotonic"]["verdict"] == "does_not_transfer"
    assert families["v8_structural_blend"]["verdict"] == "does_not_transfer"
    assert len(report["source"]["pinned_reports"]) == 10
    assert all(
        item["raw_url"].startswith(EV.RAW_BASE)
        for item in report["source"]["pinned_reports"]
    )


def test_public_split_noise_is_measured_not_assumed() -> None:
    report = _artefact(R.NOISE_OUTPUT)
    target_mad = report["test_prediction_pair"]["probability_mad"]
    local_mad = report["near_identical_oof_pair"]["test_probability_mad"]
    assert target_mad > 0.003
    assert local_mad > target_mad
    assert report["near_identical_oof_pair"][
        "brackets_target_test_displacement"
    ]
    assert report["split_sizes"]["6000"]["board_standard_error"] > 0.00025
    assert 0.00021 < report["split_sizes"]["9000"]["board_standard_error"] < 0.00023
    assert (
        report["split_sizes"]["9000"]["board_standard_error"]
        < report["split_sizes"]["6000"]["board_standard_error"]
    )
    assert report["working_public_split_rows"] == 9000
    assert report["working_public_noise_estimate_rounded"] == 0.00022
    assert abs(report["working_public_noise_estimate"] - 0.00022) < 5e-6
    assert report["promotion_bar_for_a_public_only_reading"] == 0.0003
    assert "fixed" in report["interpretation"]
    assert (
        report["sensitivity_pair"]["board_standard_error_at_9000_rows"]
        < report["working_public_noise_estimate"]
    )
    assert report["source"]["artefact_sha256"]


def test_round13_source_pins_fail_closed() -> None:
    with mock.patch.object(EV, "ROUND13_FINAL_REPORT_SHA256", "0" * 64):
        try:
            EV.load_round13_final_report()
        except ValueError:
            pass
        else:
            raise AssertionError("a changed final report digest was accepted")

    with mock.patch.object(EV, "ROUND13_N_REPORT_SHA256", "0" * 64):
        try:
            EV.load_round13_n_report()
        except ValueError:
            pass
        else:
            raise AssertionError("a changed N report digest was accepted")

    changed = dict(EV.ROUND13_TRANSFER_REPORTS)
    changed["M"] = (changed["M"][0], "0" * 64)
    with mock.patch.object(EV, "ROUND13_TRANSFER_REPORTS", changed):
        try:
            EV.load_round13_transfer_report("M")
        except ValueError:
            pass
        else:
            raise AssertionError("a changed M report digest was accepted")


def main() -> int:
    test_committed_artefacts_are_reproducible()
    test_october_metric_constant()
    test_transfer_table_exposes_the_oof_trap()
    test_public_split_noise_is_measured_not_assumed()
    test_round13_source_pins_fail_closed()
    print("round-13 evidence tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
