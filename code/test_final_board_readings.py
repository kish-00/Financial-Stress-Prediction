"""Contract tests for the final October board artefact."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import final_board_readings as F


def test_artefact_is_reproducible() -> None:
    payload = (json.dumps(F.build_report(), indent=2, sort_keys=True) + "\n").encode()
    assert F.OUT.exists(), F.OUT
    assert F.OUT.read_bytes() == payload
    assert hashlib.sha256(payload).hexdigest() == F.PINNED_PAYLOAD_SHA256


def test_final_result_and_formula() -> None:
    r = F.build_report()["our_result"]
    assert r["private_rank"] == 12
    assert r["public_rank"] == 3
    assert r["certificate_available"] is True
    assert r["private_score"] == 0.735507387
    assert r["provisional_private_rank_29_nov"] == 14
    assert r["components"]["max_formula_gap"] < 3e-9


def test_final_public_column_is_the_private_scoring_submission() -> None:
    rows = F.build_report()["final_board_top_20"]
    verified = [r for r in rows if r["api_verified"]]
    assert len(verified) == 15
    for r in verified:
        assert r["public_score"] == r["api_private_scoring_submission_public_score"]
    inflated = [r for r in verified
                if r["api_best_public_score_of_all_submissions"] > r["public_score"]]
    assert {"clearout", "Ethan233", "AliHezaveh"} <= {r["display_name"] for r in inflated}


def test_shifts_and_rank_agreement() -> None:
    report = F.build_report()
    shift = report["analysis"]["shift_public_minus_private"]
    assert abs(shift["ours"] - 0.00928536) < 1e-12
    assert abs(shift["top20_mean"] - 0.00867387) < 1e-8
    assert 1.0 < shift["our_z"] < 1.1
    same = report["same_file_components"]
    assert same["n_teams"] == 7
    assert abs(same["mean_delta_board"] + 0.009076) < 1e-5
    agreement = report["analysis"]["public_private_rank_agreement"]
    assert agreement["20"]["spearman"] > 0.5
    assert agreement["12"]["spearman"] < 0
    assert agreement["10"]["spearman"] < agreement["12"]["spearman"]


def test_ceiling_cannot_reach_the_podium() -> None:
    ceiling = F.build_report()["analysis"]["ceiling"]
    assert ceiling["implied_rank"] == 8
    assert ceiling["hypothetical_private_score"] < 0.735753488  # rank 1
    assert ceiling["hypothetical_private_score"] > 0.735653011  # rank 8


def test_certificate_is_pinned() -> None:
    result = F.build_report()["our_result"]
    cert = result["certificate"]
    assert cert["printed_rank"] == 12
    assert cert["printed_denominator"] == 204
    assert cert["printed_label"] == "Ranked top 10%"
    assert cert["printed_date"] == "2026-11-29"
    assert cert["image"].endswith("_redacted.png")
    assert cert["sha256"] == hashlib.sha256(
        (F.ROOT / cert["image"]).read_bytes()).hexdigest()
    assert cert["raw_sha256"] == F.CERTIFICATE_RAW_SHA256
    assert "masked" in cert["redaction"]


def test_changed_pin_fails_closed() -> None:
    with mock.patch.object(F, "PINNED_PAYLOAD_SHA256", "0" * 64):
        try:
            F.build_report()
        except ValueError:
            pass
        else:
            raise AssertionError("a changed payload digest was accepted")


def main() -> int:
    test_artefact_is_reproducible()
    test_final_result_and_formula()
    test_final_public_column_is_the_private_scoring_submission()
    test_shifts_and_rank_agreement()
    test_ceiling_cannot_reach_the_podium()
    test_certificate_is_pinned()
    test_changed_pin_fails_closed()
    print("final board tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
