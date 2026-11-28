"""Contract tests for the pinned external candidates and slot-2 decision.

Run:
    python code/test_external_candidates.py

The tests are deliberately offline and do not spend a board slot.  They pin:

* the four source vectors and evidence reports to their committed SHA-256s;
* the staged board files to the local October contract;
* the pre-registered slot-2 policy, including the O1-over-B transfer haircut;
* the exact external structural recipe's seed list and seed semantics; and
* strict failure of the reproduction gate under a perturbed prediction vector.
"""
from __future__ import annotations

import copy
import json
import math
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import board_readings_external as BRE
import check_external_reproduction as CER
import external_candidate_evidence as EV
import pipeline as P
import ship_gate as SG
import stage_external_candidates as SEC
import structural_lgb as SL

MANIFEST = P.OUT_DIR / SEC.MANIFEST_PATH.name


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def _synthetic_board(
    manifest: dict, scores: dict[str, float], start_id: int = 1
) -> dict:
    rows = {row["name"]: row for row in manifest["candidates"]}
    readings = {}
    for offset, (name, score) in enumerate(scores.items()):
        readings[name] = {
            "file": rows[name]["staged_file"],
            "staged_sha256": rows[name]["staged_sha256"],
            "board_id": f"TEST{start_id + offset:04d}",
            "public_score": score,
        }
    return {
        "read_on": "2026-11-28",
        "source_manifest": f"outputs/{EV.MANIFEST_FILE}",
        "source_manifest_sha256": EV.sha256_file(MANIFEST),
        "evidence_basis": {
            "type": "manual_operator_transcription",
            "platform_api_receipts_committed": False,
        },
        "baseline_public": manifest["current"]["public_score"],
        "baseline": {
            "file": manifest["current"]["file"],
            "staged_sha256": manifest["current"]["sha256"],
            "board_public": manifest["current"]["public_score"],
            "board_id": SG.EXTERNAL_SLOT1_BOARD_ID,
            "original_board_id": SG.EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
        },
        "baseline_evidence": {
            "source_board_readings": (
                f"outputs/{EV.CURRENT_BOARD_READINGS_FILE}"
            ),
            "source_board_readings_sha256": EV.CURRENT_BOARD_READINGS_SHA256,
            "original_board_id": SG.EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
            "original_public_score": SG.EXTERNAL_SLOT1_PUBLIC_SCORE,
        },
        "readings": readings,
    }


def _expect_value_error(callable_, *args, **kwargs) -> None:
    try:
        callable_(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n")


def test_pinned_files() -> None:
    manifest = _manifest()
    rows = {row["name"]: row for row in manifest["candidates"]}
    assert set(rows) == {"drop_m5", "drop_m5_all", "B", "O1"}, set(rows)
    assert tuple(manifest["normalized_denominators"]) == tuple(
        SG.DEFAULT_NORMALIZATION_DENOMINATORS
    )
    assert manifest["source"]["data_sha256"] == EV.DATA_SHA256
    assert manifest["source"]["readme_sha256"] == EV.README_SHA256
    assert manifest["source"]["evidence_report_sha256"] == EV.REPORT_SHA256

    for name, row in rows.items():
        raw_path = SEC.RAW_DIR / row["source_file"]
        assert raw_path.exists(), f"missing pinned raw source {raw_path}"
        assert SEC.sha256_file(raw_path) == row["source_sha256"], name
        assert EV.sha256_file(EV.report_path(name)) == EV.REPORT_SHA256[name], name
        expected = EV.values_for_candidate(name, EV.load_report(name))
        EV.assert_values_match(name, row, expected)

        staged = P.ROOT / row["staged_file"]
        assert staged.exists(), f"missing staged file {staged}"
        assert SEC.sha256_file(staged) == EV.STAGED_SHA256[name], name
        raw = SEC._validated_candidate(
            raw_path.read_bytes(),
            pd.read_csv(P.DATA_DIR / "SampleSubmission.csv"),
            name,
        )
        expected_staged = SEC._clip(raw)
        assert np.array_equal(
            P.read_submission_targets(staged), expected_staged
        ), name
        assert row["raw_stats"]["min"] < SEC.TAIL_CLIP, name
        assert row["staged_stats"]["min"] == SEC.TAIL_CLIP, name
        assert row["staged_stats"]["max"] == 1.0 - SEC.TAIL_CLIP, name
        assert row["similarity_to_current"]["representation"] == "raw-to-raw"
        assert (
            row["similarity_to_current_staged"]["representation"]
            == "staged-to-staged"
        )

    EV.assert_data_hashes({
        name: SEC.sha256_file(P.DATA_DIR / file_name)
        for name, file_name in (
            ("train", "Train.csv"),
            ("test", "Test.csv"),
            ("sample", "SampleSubmission.csv"),
        )
    })


def test_slot2_policy() -> None:
    manifest = _manifest()

    # All four confirmed: O1 must keep half of its public gain over B.
    confirmed = _synthetic_board(manifest, {
        "drop_m5": 0.744632428,
        "drop_m5_all": 0.744671189,
        "B": 0.744694601,
        "O1": 0.744795320,
    })
    report = SG._evaluate_external_slot2_decision(manifest, confirmed)
    assert report["selected_slot_2"]["name"] == "O1"
    assert report["selected_slot_2"]["board_id"] == "TEST0004"
    assert report["slot_1"]["unchanged"] is True
    assert report["fallback_selected"] is False
    assert report["oof_vs_slot1_evidence_role"].startswith("supporting_only:")
    transfer = report["o1_over_b_transfer_gate"]
    assert transfer["required_board_margin"] == (
        SG.EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
    )
    assert math.isclose(
        transfer["observed_board_margin"],
        0.744795320 - 0.744694601,
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert transfer["margin_passed"] is True

    # If O1 collapses to less than the transfer haircut, B is selected.
    weak_o1 = _synthetic_board(manifest, {
        "drop_m5": 0.744632428,
        "drop_m5_all": 0.744671189,
        "B": 0.744694601,
        "O1": 0.744744600,
    })
    report = SG._evaluate_external_slot2_decision(manifest, weak_o1)
    assert report["selected_slot_2"]["name"] == "B"
    assert report["fallback_selected"] is False
    assert report["o1_over_b_transfer_gate"]["margin_passed"] is False

    # B need not itself clear slot 1 when it is only the public denominator for
    # O1's transfer haircut.
    below_baseline_b = _synthetic_board(manifest, {
        "B": 0.744600000,
        "O1": 0.744792747,
    })
    report = SG._evaluate_external_slot2_decision(manifest, below_baseline_b)
    assert report["selected_slot_2"]["name"] == "O1"
    assert report["fallback_selected"] is False

    # Without B/O1, the September-private analogue prefers drop_m5 over the
    # higher-board but locally regressive drop_m5_all.
    published_only = _synthetic_board(manifest, {
        "drop_m5": 0.744632428,
        "drop_m5_all": 0.744671189,
    })
    report = SG._evaluate_external_slot2_decision(manifest, published_only)
    assert report["selected_slot_2"]["name"] == "drop_m5"

    # A confirmed candidate below slot 1 cannot replace the known-good fallback.
    below_slot1 = _synthetic_board(manifest, {
        "drop_m5_all": 0.744500000,
    })
    report = SG._evaluate_external_slot2_decision(manifest, below_slot1)
    assert report["selected_slot_2"] is None
    assert report["fallback_selected"] is True

    # Nothing confirmed: no selection is invented.
    empty = _synthetic_board(manifest, {})
    report = SG._evaluate_external_slot2_decision(manifest, empty)
    assert report["selected_slot_2"] is None
    assert report["fallback_selected"] is True


def test_gate_rejects_tampered_evidence() -> None:
    manifest = _manifest()
    board = _synthetic_board(manifest, {
        "drop_m5_all": 0.744668836,
        "B": 0.744692265,
        "O1": 0.744792747,
    })

    # O1's local evidence must be strictly positive on every registered metric.
    zero_evidence = copy.deepcopy(manifest)
    o1 = next(
        row for row in zero_evidence["candidates"] if row["name"] == "O1"
    )
    o1["local_evidence_vs_B"]["date3_delta"] = 0.0
    assert SG._local_evidence_ok(o1) is False
    _expect_value_error(SG._evaluate_external_slot2_decision, zero_evidence, board)

    negative_evidence = copy.deepcopy(manifest)
    o1 = next(
        row for row in negative_evidence["candidates"] if row["name"] == "O1"
    )
    o1["local_evidence_vs_B"]["auc_gain"] = -1e-6
    assert SG._local_evidence_ok(o1) is False
    _expect_value_error(SG._evaluate_external_slot2_decision, negative_evidence, board)

    # A stale persisted delta cannot override the canonical recomputation.
    stale_delta = copy.deepcopy(manifest)
    o1 = next(
        row for row in stale_delta["candidates"] if row["name"] == "O1"
    )
    o1["normalized_oof_delta_vs_current"][
        str(SG.DEFAULT_NORMALIZATION_DENOMINATORS[0])
    ] = 1.0
    _expect_value_error(SG._evaluate_external_slot2_decision, stale_delta, board)

    # The denominator set itself is registered and cannot be silently narrowed.
    wrong_denominators = copy.deepcopy(manifest)
    wrong_denominators["normalized_denominators"] = [
        SG.DEFAULT_NORMALIZATION_DENOMINATORS[0]
    ]
    _expect_value_error(
        SG._evaluate_external_slot2_decision, wrong_denominators, board
    )

    # A mixed-denominator candidate is rejected by the minimum-gain rule even
    # when it looks positive under the other registered denominator.
    denominator_case = copy.deepcopy(manifest)
    candidate = next(
        row for row in denominator_case["candidates"]
        if row["name"] == "drop_m5"
    )
    current = denominator_case["current"]
    candidate["oof_logloss"] = current["oof_logloss"] + 0.0004
    candidate["oof_auc"] = current["oof_auc"] + 0.00103
    candidate["normalized_oof_delta_vs_current"] = {
        str(denominator): (
            SG.normalized_board_score(
                candidate["oof_logloss"], candidate["oof_auc"], denominator
            )
            - SG.normalized_board_score(
                current["oof_logloss"], current["oof_auc"], denominator
            )
        )
        for denominator in SG.DEFAULT_NORMALIZATION_DENOMINATORS
    }
    mixed_delta = SG._recompute_external_deltas(
        denominator_case, candidate
    )
    assert min(mixed_delta.values()) < 0.0
    assert max(mixed_delta.values()) > 0.0

    # A board reading is bound to its staged filename.
    wrong_file = copy.deepcopy(board)
    wrong_file["readings"]["O1"]["file"] = "another_file.csv"
    _expect_value_error(SG._evaluate_external_slot2_decision, manifest, wrong_file)

    # Board IDs are unique evidence identifiers.
    duplicate_id = copy.deepcopy(board)
    duplicate_id["readings"]["O1"]["board_id"] = (
        duplicate_id["readings"]["B"]["board_id"]
    )
    _expect_value_error(SG._evaluate_external_slot2_decision, manifest, duplicate_id)

    # The baseline cannot contradict the canonical slot-1 reading.
    wrong_baseline = copy.deepcopy(board)
    wrong_baseline["baseline_public"] = 0.73
    _expect_value_error(SG._evaluate_external_slot2_decision, manifest, wrong_baseline)

    # Unsupported duplicate-reproduction claims are not accepted as controls.
    unsupported_duplicate = copy.deepcopy(board)
    unsupported_duplicate["baseline"]["duplicate_reproduces_exactly"] = True
    _expect_value_error(
        SG._evaluate_external_slot2_decision, manifest, unsupported_duplicate
    )

    missing_evidence_basis = copy.deepcopy(board)
    missing_evidence_basis.pop("evidence_basis")
    _expect_value_error(
        SG._evaluate_external_slot2_decision, manifest, missing_evidence_basis
    )

    # The manifest cannot claim a different hash for the selected board file.
    wrong_hash = copy.deepcopy(manifest)
    o1 = next(row for row in wrong_hash["candidates"] if row["name"] == "O1")
    o1["staged_sha256"] = "0" * 64
    _expect_value_error(SG._evaluate_external_slot2_decision, wrong_hash, board)


def test_gate_requires_manifest_and_registered_candidate_set() -> None:
    manifest = _manifest()
    board = _synthetic_board(manifest, {
        "drop_m5_all": 0.744668836,
        "B": 0.744692265,
        "O1": 0.744792747,
    })

    missing_digest = copy.deepcopy(board)
    missing_digest.pop("source_manifest_sha256")
    _expect_value_error(SG.evaluate_external_slot2, manifest, missing_digest)

    invalid_digest = copy.deepcopy(board)
    invalid_digest["source_manifest_sha256"] = "not-a-sha256"
    _expect_value_error(SG.evaluate_external_slot2, manifest, invalid_digest)

    wrong_digest = copy.deepcopy(board)
    wrong_digest["source_manifest_sha256"] = "0" * 64
    _expect_value_error(SG.evaluate_external_slot2, manifest, wrong_digest)

    wrong_manifest_path = copy.deepcopy(board)
    wrong_manifest_path["source_manifest"] = "outputs/another_manifest.json"
    _expect_value_error(SG.evaluate_external_slot2, manifest, wrong_manifest_path)

    missing_candidate = copy.deepcopy(manifest)
    missing_candidate["candidates"] = [
        row for row in missing_candidate["candidates"] if row["name"] != "B"
    ]
    _expect_value_error(
        SG._validate_external_inputs, missing_candidate, board
    )

    extra_candidate = copy.deepcopy(manifest)
    extra_candidate["candidates"].append({
        **copy.deepcopy(extra_candidate["candidates"][0]),
        "name": "unregistered",
    })
    _expect_value_error(SG._validate_external_inputs, extra_candidate, board)

    traversal_metrics = copy.deepcopy(manifest)
    traversal_metrics["current"]["metrics_file"] = "../outside.json"
    _expect_value_error(
        SG._validate_external_inputs, traversal_metrics, board
    )

    traversal_staged = copy.deepcopy(manifest)
    o1 = next(
        row for row in traversal_staged["candidates"] if row["name"] == "O1"
    )
    o1["staged_file"] = "../outside.csv"
    _expect_value_error(
        SG._validate_external_inputs, traversal_staged, board
    )


def test_recorded_board_decision() -> None:
    """The committed readings must select O1 without manual intervention."""
    board = json.loads(
        (P.OUT_DIR / EV.BOARD_READINGS_FILE).read_text()
    )
    manifest = _manifest()
    public_report = SG.evaluate_external_slot2(manifest, board)
    assert public_report["selected_slot_2"]["name"] == "O1"
    assert public_report["external_artifacts"] == {
        "manifest_file": f"outputs/{EV.MANIFEST_FILE}",
        "manifest_sha256": EV.MANIFEST_SHA256,
        "board_readings_file": f"outputs/{EV.BOARD_READINGS_FILE}",
        "board_readings_sha256": EV.BOARD_READINGS_SHA256,
    }

    tampered_board = copy.deepcopy(board)
    tampered_board["readings"]["B"]["public_score"] = 0.9
    _expect_value_error(
        SG.evaluate_external_slot2, manifest, tampered_board
    )

    with mock.patch.object(EV, "REPRODUCTION_SHA256", "0" * 64):
        _expect_value_error(SG.evaluate_external_slot2, manifest, board)

    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        alternate_board = Path(tmp) / EV.BOARD_READINGS_FILE
        alternate_board.write_text(json.dumps(board, indent=2) + "\n")
        _expect_value_error(
            SG.evaluate_external_slot2,
            manifest,
            board,
            P.OUT_DIR / EV.MANIFEST_FILE,
            alternate_board,
        )

    assert board["baseline"]["board_id"] == "D8NBR4Zw"
    assert board["baseline"]["original_board_id"] == "KRXU3enZ"
    assert board["evidence_basis"] == {
        "type": "manual_operator_transcription",
        "platform_api_receipts_committed": False,
    }
    assert board["baseline_evidence"] == {
        "source_board_readings": f"outputs/{EV.CURRENT_BOARD_READINGS_FILE}",
        "source_board_readings_sha256": EV.CURRENT_BOARD_READINGS_SHA256,
        "original_board_id": SG.EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
        "original_public_score": SG.EXTERNAL_SLOT1_PUBLIC_SCORE,
    }
    assert board["readings"]["drop_m5_all"]["public_score"] == 0.744668836
    assert board["readings"]["B"]["public_score"] == 0.744692265
    assert board["readings"]["O1"]["public_score"] == 0.744792747
    assert "duplicate_board_ids" not in board["readings"]["O1"]

    report = json.loads(
        (P.OUT_DIR / "ship_gate_external_slot2.json").read_text()
    )
    assert report["selected_slot_2"]["name"] == "O1"
    assert report["selected_slot_2"]["file"] == "submission_external_O1.csv"
    assert report["selected_slot_2"]["board_id"] == "YVgAtjSJ"
    assert report["selected_slot_2"]["board_public"] == 0.744792747
    assert report["slot_1"]["file"] == "submission_r11_structural_alone.csv"
    assert report["slot_1"]["unchanged"] is True
    assert report["fallback_selected"] is False
    assert report["submission_validation"]["check_submission_passed"] is True
    transfer = report["o1_over_b_transfer_gate"]
    assert transfer["required_board_margin"] == (
        SG.EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
    )
    assert math.isclose(
        transfer["observed_board_margin"],
        0.000100482,
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert transfer["margin_passed"] is True
    assert report["oof_vs_slot1_evidence_role"].startswith("supporting_only:")
    reproduction = report["external_reproduction"]
    assert reproduction["artifact_file"] == (
        f"outputs/{EV.REPRODUCTION_FILE}"
    )
    assert reproduction["artifact_sha256"] == EV.REPRODUCTION_SHA256
    assert reproduction["reproduced_candidate"] == "drop_m5"
    assert reproduction["selected_slot_2_candidate"] == "O1"
    assert reproduction["selected_candidate_reproduced_locally"] is False


def test_external_structural_recipe() -> None:
    seeds, seed_style = SL.parse_seed_argument(["external50"])
    assert seed_style == "external"
    assert len(seeds) == 50
    assert seeds[:5] == [909, 11, 22, 33, 44]
    assert seeds[-1] == 1045
    assert SL._median_rounds([[1, 2], [3, 4], [5, 10]]) == [3, 4]
    assert SL.drop_columns_by_prefix(
        ["m5_deposit_volume", "m5_deposit_agents", "m4_deposit_agents"],
        SL.DROP_M5_DEPOSIT_PREFIX
    ) == ["m5_deposit_volume", "m5_deposit_agents"]
    assert SL.validated_external_drop_columns(
        list(EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS)
    ) == list(EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS)
    try:
        SL.validated_external_drop_columns(
            list(EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS) + ["m5_deposit_extra"]
        )
    except ValueError:
        pass
    else:
        raise AssertionError("external drop-column schema drift was accepted")

    local_params = SL._params("base", 42, "local")
    external_params = SL._params("base", 42, "external")
    assert "bagging_seed" in local_params
    assert "feature_fraction_seed" in local_params
    assert "bagging_seed" not in external_params
    assert "feature_fraction_seed" not in external_params
    assert external_params["seed"] == 42


def test_reproduction_gate_rejects_mutation() -> None:
    local_npz = P.OUT_DIR / "cv_struct_lgb_external_dropm5_s50.npz"
    local_metrics = P.OUT_DIR / "metrics_struct_lgb_external_dropm5_s50.json"
    clean = CER.evaluate_reproduction(local_npz, local_metrics)
    assert clean["gate"]["passed"] is True
    assert clean["checks"]["raw_archive_matches_pinned_source_csv"] is True
    assert clean["reproduction_scope"].startswith("drop_m5_only:")
    assert "does not reproduce the O1 blend" in clean["reproduction_scope"]

    with tempfile.TemporaryDirectory() as tmp:
        mutated_path = Path(tmp) / "cv_mutated.npz"
        with np.load(local_npz) as source:
            arrays = {name: source[name] for name in source.files}
        arrays["test"] = arrays["test"].copy()
        arrays["test"][0] += 1e-6
        np.savez_compressed(mutated_path, **arrays)
        mutated = CER.evaluate_reproduction(mutated_path, local_metrics)
    assert mutated["gate"]["passed"] is False
    assert mutated["checks"]["test_vector_within_strict_tolerance"] is False


def test_reproduction_rejects_mutated_provenance_bundle() -> None:
    """A self-consistent forged bundle must not satisfy the pinned contract."""
    local_npz = P.OUT_DIR / "cv_struct_lgb_external_dropm5_s50.npz"
    local_metrics = P.OUT_DIR / "metrics_struct_lgb_external_dropm5_s50.json"

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        raw_root = work / "raw"
        raw_root.mkdir()
        source = pd.read_csv(
            EV.CACHE_ROOT / EV.SOURCE_FILES["drop_m5"]
        )
        source.loc[0, "Target"] = float(source.loc[0, "Target"]) + 1e-12
        source_path = raw_root / EV.SOURCE_FILES["drop_m5"]
        source.to_csv(source_path, index=False)
        mutated_test = source["Target"].to_numpy(dtype=float)

        archive_path = work / EV.RAW_ARCHIVE_FILE
        np.savez_compressed(
            archive_path,
            source=np.array(f"{EV.REPOSITORY}@{EV.COMMIT}"),
            drop_m5=mutated_test,
        )

        manifest = copy.deepcopy(_manifest())
        row = next(
            item for item in manifest["candidates"] if item["name"] == "drop_m5"
        )
        row["source_sha256"] = EV.sha256_file(source_path)
        manifest["raw_archive_sha256"] = EV.sha256_file(archive_path)
        manifest_path = work / EV.MANIFEST_FILE
        _write_json(manifest_path, manifest)

        mutated_npz = work / "cv_forged.npz"
        with np.load(local_npz) as original:
            arrays = {name: original[name] for name in original.files}
        arrays["test"] = mutated_test
        np.savez_compressed(mutated_npz, **arrays)

        _expect_value_error(
            CER.evaluate_reproduction,
            mutated_npz,
            local_metrics,
            manifest_path,
            archive_path,
            raw_root,
        )


def test_staging_transaction_rolls_back() -> None:
    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        work = Path(tmp)
        first_target = work / "first.csv"
        second_target = work / "second.csv"
        first_source = work / "new-first.csv"
        missing_source = work / "missing-second.csv"
        first_target.write_text("old-first\n")
        second_target.write_text("old-second\n")
        first_source.write_text("new-first\n")
        try:
            SEC._install_transaction(
                [
                    (first_source, first_target),
                    (missing_source, second_target),
                ],
                backup_root=work,
                journal_path=work / "transaction.json",
            )
        except OSError:
            pass
        else:
            raise AssertionError("expected the transaction to fail")
        assert first_target.read_text() == "old-first\n"
        assert second_target.read_text() == "old-second\n"
        assert not (work / "transaction.json").exists()


def test_staging_validation_failure_rolls_back() -> None:
    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        work = Path(tmp)
        target = work / "submission.csv"
        source = work / "new-submission.csv"
        target.write_text("old\n")
        source.write_text("new\n")

        def fail_validation(_targets: list[Path]) -> None:
            raise RuntimeError("forced validation failure")

        try:
            SEC._install_transaction(
                [(source, target)],
                validate=fail_validation,
                backup_root=work,
                journal_path=work / "transaction.json",
            )
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected transaction validation to fail")
        assert target.read_text() == "old\n"
        assert not (work / "transaction.json").exists()


def test_staging_rollback_failure_retains_recovery_copy() -> None:
    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        work = Path(tmp)
        target = work / "submission.csv"
        source = work / "new-submission.csv"
        journal_path = work / "transaction.json"
        target.write_text("old\n")
        source.write_text("new\n")

        def fail_validation(_targets: list[Path]) -> None:
            raise RuntimeError("forced validation failure")

        real_replace = os.replace

        def fail_one_restore(source_path, target_path) -> None:
            if (
                Path(source_path).name.startswith("0000-")
                and Path(target_path) == target
            ):
                raise OSError("simulated restore failure")
            real_replace(source_path, target_path)

        try:
            with mock.patch.object(
                SEC.os, "replace", side_effect=fail_one_restore
            ):
                SEC._install_transaction(
                    [(source, target)],
                    validate=fail_validation,
                    backup_root=work,
                    journal_path=journal_path,
                )
        except RuntimeError as exc:
            assert "rollback was incomplete" in str(exc)
        else:
            raise AssertionError("expected the failed rollback to be reported")

        assert target.read_text() == "new\n"
        journal = json.loads(journal_path.read_text())
        assert journal["status"] == "rollback_failed"
        assert journal["rollback_errors"]
        backup = Path(journal["entries"][0]["backup"])
        assert backup.exists()
        assert backup.read_text() == "old\n"


def test_artifact_lock_serializes_processes() -> None:
    child = (
        "import fcntl\n"
        f"handle = open({str(EV.ARTIFACT_LOCK_PATH)!r}, 'a+b')\n"
        "try:\n"
        "    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError:\n"
        "    print('LOCK_BLOCKED')\n"
        "else:\n"
        "    print('LOCK_ACQUIRED')\n"
    )
    with EV.artifact_lock(exclusive=True):
        blocked = subprocess.run(
            [sys.executable, "-c", child],
            cwd=P.ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    released = subprocess.run(
        [sys.executable, "-c", child],
        cwd=P.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert blocked.stdout.strip() == "LOCK_BLOCKED"
    assert released.stdout.strip() == "LOCK_ACQUIRED"


def test_atomic_write_repository_permissions() -> None:
    """Shared JSON artefacts must remain group-readable after replacement."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "artifact.json"
        EV.atomic_write(path, b"{}\n")
        assert stat.S_IMODE(path.stat().st_mode) == 0o664


def test_durable_slot2_policy_binding() -> None:
    """The cutoff, order, and decision function must have one pinned source."""
    policy = EV.load_slot2_policy()
    assert policy["selection_order"] == ["O1", "B", "drop_m5", "drop_m5_all"]
    assert policy["board_submission_order"] == [
        "drop_m5", "drop_m5_all", "O1", "B"
    ]
    assert policy["o1_over_b_min_board_gain"] == (
        SG.EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
    )
    assert policy["registration"]["pre_reading_durable_receipt_committed"] is False
    assert policy["registration"][
        "durable_artifact_finalized_after_board_readings"
    ] is True

    binding = EV.slot2_policy_binding()
    manifest = _manifest()
    assert manifest["decision_policy"] == binding
    board = json.loads((P.OUT_DIR / EV.BOARD_READINGS_FILE).read_text())
    assert board["decision_policy"] == binding
    report = json.loads(
        (P.OUT_DIR / "ship_gate_external_slot2.json").read_text()
    )
    assert report["decision_policy"]["sha256"] == EV.SLOT2_POLICY_SHA256


def test_manifest_similarity_diagnostics_are_canonical() -> None:
    """Environment-dependent Pearson reductions must not change the manifest."""
    manifest = _manifest()
    current_raw = np.load(P.OUT_DIR / "cv_struct_lgb_pub_s20.npz")["test"].astype(float)
    for row in manifest["candidates"]:
        raw = pd.read_csv(SEC.RAW_DIR / row["source_file"])["Target"].to_numpy(float)
        expected = round(float(np.corrcoef(raw, current_raw)[0, 1]), 12)
        assert row["similarity_to_current"]["pearson"] == expected, row["name"]


def test_reproduction_failure_cannot_replace_canonical_report() -> None:
    """Failed or noncanonical reproduction runs must be diagnostic-only."""
    with tempfile.TemporaryDirectory() as tmp:
        canonical = Path(tmp) / "canonical.json"
        canonical.write_bytes(b"known-good\n")
        original = canonical.read_bytes()
        failed = {"gate": {"passed": False}}

        written, digest, promoted = CER.persist_reproduction_report(
            failed,
            canonical,
            canonical_path=canonical,
            expected_sha256="0" * 64,
        )
        assert not promoted
        assert canonical.read_bytes() == original
        assert written != canonical
        assert json.loads(written.read_text()) == failed
        assert len(digest) == 64

        noncanonical = Path(tmp) / "diagnostic.json"
        written, _, promoted = CER.persist_reproduction_report(
            {"gate": {"passed": True}},
            noncanonical,
            canonical_path=canonical,
            expected_sha256="0" * 64,
        )
        assert not promoted
        assert written == noncanonical
        assert canonical.read_bytes() == original


def test_reproduction_failure_protects_the_production_call_shape() -> None:
    """The documented CLI shape must not destroy the canonical artefact.

    Regression test for the defect where the CLI passed a *relative* ``out``
    and an *absolute* ``canonical_path``, so the lexical ``Path`` comparison
    never matched and a failed run overwrote the pinned reproduction report.
    """
    canonical = P.OUT_DIR / EV.REPRODUCTION_FILE
    original = canonical.read_bytes()
    assert EV.sha256_file(canonical) == EV.REPRODUCTION_SHA256
    report = json.loads(canonical.read_text())
    failed = {**report, "gate": {**report["gate"], "passed": False}}
    try:
        # The CLI resolves ``--out`` to an absolute path; the default is the
        # absolute canonical path, and the comparison must still hold.
        written, _digest, promoted = CER.persist_reproduction_report(
            failed,
            P.OUT_DIR / EV.REPRODUCTION_FILE,
            canonical_path=canonical,
            expected_sha256=EV.REPRODUCTION_SHA256,
        )
        assert not promoted
        assert canonical.read_bytes() == original
        diagnostic = canonical.with_name(
            canonical.stem + CER.DIAGNOSTIC_SUFFIX + canonical.suffix
        )
        assert written == diagnostic
        assert json.loads(diagnostic.read_text()) == failed
        diagnostic.unlink(missing_ok=True)
    finally:
        assert canonical.read_bytes() == original
        assert EV.sha256_file(canonical) == EV.REPRODUCTION_SHA256


def test_reproduction_writer_rejects_foreign_canonical_targets() -> None:
    """A mistyped ``--out`` must not replace a different pinned artefact."""
    canonical = P.OUT_DIR / EV.REPRODUCTION_FILE
    for foreign, owner in (
        (EV.REPRODUCTION_LOCAL_NPZ_FILE, "reproduction"),
        (EV.MANIFEST_FILE, "reproduction"),
        (EV.BOARD_READINGS_FILE, "reproduction"),
        (EV.SLOT2_POLICY_FILE, "reproduction"),
    ):
        target = P.OUT_DIR / foreign
        if target == canonical:
            continue
        original = target.read_bytes()
        _expect_value_error(EV.assert_not_other_canonical, target, owner)
        assert target.read_bytes() == original
    # The writer's own artefact is always allowed.
    EV.assert_not_other_canonical(canonical, "reproduction")


def test_gate_verifies_the_durable_policy_artefact() -> None:
    """Citing a policy digest is not enough; the artefact must authenticate."""
    policy = SG._validate_decision_policy()
    assert policy["sha256"] == EV.SLOT2_POLICY_SHA256
    assert policy["selection_order"] == list(EV.SLOT2_SELECTION_ORDER)
    assert policy["board_submission_order"] == list(
        EV.SLOT2_BOARD_SUBMISSION_ORDER
    )
    assert EV.load_slot2_policy()["policy_id"] == policy["policy_id"]

    with mock.patch.object(EV, "SLOT2_POLICY_SHA256", "0" * 64):
        _expect_value_error(SG._validate_decision_policy)
        _expect_value_error(EV.load_slot2_policy)


def test_gate_reconciles_board_readings_with_reported_scores() -> None:
    """One mistyped digit must not silently flip the slot-2 selection."""
    manifest = json.loads((P.OUT_DIR / EV.MANIFEST_FILE).read_text())
    board = json.loads((P.OUT_DIR / EV.BOARD_READINGS_FILE).read_text())
    baseline = SG._evaluate_external_slot2_decision(manifest, board)
    assert baseline["selected_slot_2"]["name"] == "O1"
    assert math.isclose(
        baseline["o1_over_b_transfer_gate"]["observed_board_margin"],
        0.000100482,
        rel_tol=0.0,
        abs_tol=1e-15,
    )

    # The committed readings are all within the staging clip of the pinned
    # repository-reported scores, far inside the bound.
    for name, reading in board["readings"].items():
        row = next(
            item for item in manifest["candidates"] if item["name"] == name
        )
        assert abs(
            reading["public_score"] - row["reported_public"]
        ) < SG.REPORTED_TO_BOARD_MAX_DELTA, name

    for name, bad in (("O1", 0.99), ("B", 0.74432265)):
        tampered = copy.deepcopy(board)
        tampered["readings"][name]["public_score"] = bad
        _expect_value_error(
            SG._evaluate_external_slot2_decision, manifest, tampered
        )


def test_reproduction_report_binds_local_inputs() -> None:
    """The reproduction claim must authenticate the NPZ and metrics inputs."""
    local_npz = P.OUT_DIR / "cv_struct_lgb_external_dropm5_s50.npz"
    local_metrics = P.OUT_DIR / "metrics_struct_lgb_external_dropm5_s50.json"
    clean = CER.evaluate_reproduction(local_npz, local_metrics)
    assert clean["local_npz"]["sha256"] == EV.REPRODUCTION_LOCAL_NPZ_SHA256
    assert clean["local_metrics"]["sha256"] == EV.REPRODUCTION_LOCAL_METRICS_SHA256

    with mock.patch.object(EV, "REPRODUCTION_LOCAL_NPZ_SHA256", "0" * 64):
        _expect_value_error(SG._validate_reproduction_binding)


def test_staging_interrupt_after_rename_removes_new_target() -> None:
    """An interrupt between rename and journal update must still roll back."""
    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        work = Path(tmp)
        target = work / "submission.csv"
        source = work / "new-submission.csv"
        source.write_text("new\n")
        real_replace = os.replace

        def replace_then_interrupt(source_path, target_path) -> None:
            real_replace(source_path, target_path)
            if Path(target_path) == target:
                raise KeyboardInterrupt("simulated interrupt after rename")

        try:
            with mock.patch.object(
                SEC.os, "replace", side_effect=replace_then_interrupt
            ):
                SEC._install_transaction(
                    [(source, target)],
                    backup_root=work,
                    journal_path=work / "transaction.json",
                )
        except KeyboardInterrupt:
            pass
        else:
            raise AssertionError("expected the transaction to be interrupted")

        assert not target.exists()
        assert not (work / "transaction.json").exists()


def test_board_reading_candidate_promotion_workflow() -> None:
    """Board updates must support generate, inspect, then digest promotion."""
    canonical = P.OUT_DIR / EV.BOARD_READINGS_FILE
    original = canonical.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "board-candidate.json"
        BRE._run(candidate_out=candidate)
        assert candidate.read_bytes() == original

    with mock.patch.object(EV, "BOARD_READINGS_SHA256", "0" * 64):
        try:
            BRE._run()
        except ValueError:
            pass
        else:
            raise AssertionError("expected a noncanonical board digest to fail")
    assert canonical.read_bytes() == original


def test_board_reading_source_and_metadata_are_verified() -> None:
    """Round-11 provenance and submitted/pending metadata must be derived."""
    with mock.patch.object(EV, "CURRENT_BOARD_READINGS_SHA256", "0" * 64):
        _expect_value_error(BRE._load_round11_readings)

    board = json.loads((P.OUT_DIR / EV.BOARD_READINGS_FILE).read_text())
    assert board["submitted_candidates"] == [
        "B", "O1", "drop_m5", "drop_m5_all"
    ]
    assert board["confirmed_count"] == len(board["readings"])
    assert board["submitted_count"] == len(board["submitted_candidates"])
    assert board["transcription_pending"] == [
        name for name in board["submitted_candidates"]
        if name not in board["readings"]
    ]


def test_structural_recipe_validation_is_always_on() -> None:
    """Drop-column and data-identity checks cannot depend on seed style."""
    columns = list(EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS)
    with mock.patch.object(SL.EV, "assert_data_hashes") as assert_hashes:
        SL.validate_pinned_recipe_inputs(
            {}, columns, drop_m5_deposit=True, seed_style="local"
        )
        assert_hashes.assert_called_once()

    with mock.patch.object(SL.EV, "assert_data_hashes") as assert_hashes:
        SL.validate_pinned_recipe_inputs(
            {}, columns, drop_m5_deposit=False, seed_style="external"
        )
        assert_hashes.assert_called_once()


def test_structural_cli_help_matches_implemented_branches() -> None:
    """CLI help must identify the provenance owner and local-only submission."""
    result = subprocess.run(
        [sys.executable, str(P.ROOT / "code" / "structural_lgb.py"), "--help"],
        cwd=P.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "external_candidate_evidence.py" in result.stdout
    assert "local-seed mode" in result.stdout


def test_readme_url_helper_is_not_dead_api() -> None:
    """Unused public helpers must not remain in the new evidence module."""
    assert not hasattr(EV, "readme_url")


def test_policy_writer_refuses_the_canonical_artefact() -> None:
    """The policy writer must never silently replace the pinned artefact."""
    canonical = EV.slot2_policy_path()
    original = canonical.read_bytes()
    assert EV.sha256_file(canonical) == EV.SLOT2_POLICY_SHA256
    _expect_value_error(SG._write_policy, canonical)
    assert canonical.read_bytes() == original

    # A non-canonical candidate path is the documented workflow: the payload
    # is regenerated from the rule, so a candidate that hashes to the pin would
    # prove the artefact is reproducible rather than over-written.
    with tempfile.TemporaryDirectory(dir=P.ROOT) as tmp:
        candidate = Path(tmp) / "slot2-policy-candidate.json"
        SG._write_policy(candidate)
        payload = json.loads(candidate.read_text())
        assert payload["policy_id"] == EV.SLOT2_POLICY_ID
        assert payload["o1_over_b_min_board_gain"] == (
            SG.EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
        )
        assert payload["selection_order"] == list(EV.SLOT2_SELECTION_ORDER)
        assert EV.sha256_file(candidate) == EV.SLOT2_POLICY_SHA256
    assert canonical.read_bytes() == original


def main() -> int:
    test_pinned_files()
    test_slot2_policy()
    test_gate_rejects_tampered_evidence()
    test_gate_requires_manifest_and_registered_candidate_set()
    test_recorded_board_decision()
    test_external_structural_recipe()
    test_reproduction_gate_rejects_mutation()
    test_reproduction_rejects_mutated_provenance_bundle()
    test_staging_transaction_rolls_back()
    test_staging_validation_failure_rolls_back()
    test_staging_rollback_failure_retains_recovery_copy()
    test_artifact_lock_serializes_processes()
    test_atomic_write_repository_permissions()
    test_durable_slot2_policy_binding()
    test_manifest_similarity_diagnostics_are_canonical()
    test_reproduction_failure_cannot_replace_canonical_report()
    test_reproduction_failure_protects_the_production_call_shape()
    test_reproduction_writer_rejects_foreign_canonical_targets()
    test_gate_verifies_the_durable_policy_artefact()
    test_gate_reconciles_board_readings_with_reported_scores()
    test_policy_writer_refuses_the_canonical_artefact()
    test_reproduction_report_binds_local_inputs()
    test_staging_interrupt_after_rename_removes_new_target()
    test_board_reading_candidate_promotion_workflow()
    test_board_reading_source_and_metadata_are_verified()
    test_structural_recipe_validation_is_always_on()
    test_structural_cli_help_matches_implemented_branches()
    test_readme_url_helper_is_not_dead_api()
    print("external-candidate tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
