"""
Exact ship gate for a candidate member set.

The gate is intentionally separate from greedy member selection.  A candidate
must beat the *calibrated incumbent* on every fixed gate seed and on at least
20 fresh seeds by the required margin, while also:

* receiving positive simplex weight in the final blend;
* improving (or at least not regressing) each written component, Log Loss and
  ROC-AUC, on every seed.

Every score is nested: blend weights, the optional polynomial calibrator and
the calibration shift are fitted without the rows on which they are scored.

Usage
-----
    python code/ship_gate.py \\
        --incumbent xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
        --candidate xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
                   struct_lgb_lopo_s42 \\
        --out outputs/ship_gate_r11_structural.json

The pinned external public-recipe probes use a separate decision path.  The
durable rule itself is written here first, then pinned in
``code/external_candidate_evidence.py``:

    python code/ship_gate.py --external-policy-out \
        outputs/external_slot2_policy_a8c5a35.json

and the slot-2 decision is then read from the canonical artefacts:

    python code/ship_gate.py \
        --external-manifest outputs/external_candidates_izzytech254_a8c5a35.json \
        --external-board-readings outputs/board_readings_external_a8c5a35.json \
        --external-out outputs/ship_gate_external_slot2.json

The generated report must equal the complete committed report before it may
replace it; pass ``--external-force`` to promote a deliberate, documented
change.  The report binds the durable policy digest, the two fallback tiers, the
manual-transcription board evidence basis, the external-reported nature of the
O1-versus-B evidence, and the pinned NPZ and metrics inputs of the
``drop_m5``-only reproduction.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import external_candidate_evidence as EV
import pipeline as P

DEFAULT_GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
# Zindi normalises Log Loss by a platform constant before averaging it with
# ROC-AUC.  The constant is not published for the current edition.  These are
# the two denominators observed in the official discussion (0.569260...) and
# the September edition's published solution (0.595); the gate must clear
# +0.001 at both, so it does not depend on choosing one silently.
DEFAULT_NORMALIZATION_DENOMINATORS = [0.5692600484645235, 0.595]
DEFAULT_FRESH_SEEDS = [
    1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010,
    2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010,
    3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010,
]

# Private-slot decision constants for the pre-registered external probes.
# Slot 1 is the confirmed structural member and is not re-opened by these
# probes.  Slot 2 must clear the structural member's board reading; if no
# external candidate clears it, the known-good calibrated incumbent remains
# the only board-confirmed fallback.
EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B = 0.000050
# A manual operator transcription of a board score is only trustworthy if it is
# reconcilable with the pinned repository-reported score.  The staging clip
# moves 201-217 tail rows and the observed disagreement is 2.3-2.6e-6, so a
# legitimate reading sits within ~1e-5 of the pinned reported score, while a
# transcription that has dropped or gained a digit differs by >= 1e-4.  The
# bound is set at 1e-4: it cannot reject a legitimate reading (including the
# selection-rule probes the contract tests exercise), but it catches the
# digit-level error class that the 0.000050 transfer haircut would otherwise
# absorb silently.
REPORTED_TO_BOARD_MAX_DELTA = 1e-04
EXTERNAL_FALLBACK_FILE = "submission_blend_gpu_r3_poly3.csv"
EXTERNAL_FALLBACK_PUBLIC_SCORE = 0.737930402
EXTERNAL_FALLBACK_SHA256 = (
    "64ae191ac5a3550b2b7a5eacd3707d51068ee76736141b712d5c9767f15b9602"
)
EXTERNAL_SLOT1_FILE = "submission_r11_structural_alone.csv"
EXTERNAL_SLOT1_PUBLIC_SCORE = 0.744623096
EXTERNAL_SLOT1_BOARD_ID = "D8NBR4Zw"
EXTERNAL_SLOT1_ORIGINAL_BOARD_ID = "KRXU3enZ"
EXTERNAL_SLOT1_SHA256 = (
    "c62ba200a56eeccd847772d1ebf500d337321d3adf069e92686714a9c73f579c"
)
SLOT2_DECISION_FUNCTION = "ship_gate._evaluate_external_slot2_decision"
# Board evidence is a manual operator transcription: this edition's anonymous
# board API returns 404, so no authenticated platform receipt is available.
EVIDENCE_BASIS_TYPE = "manual_operator_transcription"


def slot2_policy_payload() -> dict:
    """The deterministic, code-owned durable slot-2 decision policy.

    The gate owns the decision rule, so the payload is generated here and only
    its SHA-256 is pinned independently in
    ``code/external_candidate_evidence.py``.  The artefact is finalized after
    the board readings and says so: it binds the rule that was applied and
    discloses that no durable pre-reading receipt exists.
    """
    return {
        "policy_id": EV.SLOT2_POLICY_ID,
        "purpose": (
            "Durable, hash-pinned record of the private slot-2 decision rule "
            "applied by code/ship_gate.py to the pre-registered round-12 "
            "external candidate batch."
        ),
        "source_repository": EV.REPOSITORY,
        "source_commit": EV.COMMIT,
        "candidate_order": list(EV.CANDIDATE_NAMES),
        "board_submission_order": list(EV.SLOT2_BOARD_SUBMISSION_ORDER),
        "selection_order": list(EV.SLOT2_SELECTION_ORDER),
        "o1_over_b_min_board_gain": EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B,
        "decision_function": SLOT2_DECISION_FUNCTION,
        "slot_1": {
            "file": EXTERNAL_SLOT1_FILE,
            "board_id": EXTERNAL_SLOT1_BOARD_ID,
            "original_board_id": EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
            "board_public": EXTERNAL_SLOT1_PUBLIC_SCORE,
        },
        "fallback_tiers": {
            "clean_external_fallback": {
                "name": "B",
                "file": EV.STAGED_FILES["B"],
                "condition": (
                    "board-confirmed and clears slot 1; the clean external "
                    "blend used when O1 is not selectable"
                ),
            },
            "last_resort_local_fallback": {
                "file": EXTERNAL_FALLBACK_FILE,
                "sha256": EXTERNAL_FALLBACK_SHA256,
                "board_public": EXTERNAL_FALLBACK_PUBLIC_SCORE,
                "condition": (
                    "no registered external candidate clears slot 1; the "
                    "known-good local incumbent is retained instead"
                ),
            },
        },
        "eligibility": [
            "board-confirmed public reading strictly above slot 1",
            "O1 additionally requires strictly positive local evidence versus "
            "B on OOF proxy, Log Loss, AUC, and held-out date 3, and at least "
            "the registered o1_over_b_min_board_gain of board margin over B",
        ],
        "registration": dict(EV.SLOT2_POLICY_REGISTRATION),
        "limitations": [
            "No durable pre-reading receipt was committed: this artefact was "
            "finalized after the board readings, so it binds the rule that was "
            "applied and discloses the temporal limitation rather than "
            "claiming advance registration.",
            "Board values are manual operator transcriptions; no platform API "
            "receipt or screenshot is committed and no independent board "
            "authentication is claimed.",
            "The O1-versus-B comparison is external-reported, frozen-CV "
            "evidence; it is not independently reproduced locally.",
        ],
    }


def _nested_predictions(Pm: np.ndarray, Pt: np.ndarray, y: np.ndarray,
                        seed: int, calibrate: str = "poly3") -> np.ndarray:
    if calibrate == "none":
        from sklearn.model_selection import StratifiedKFold
        oof = np.zeros(len(y), dtype=float)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, val_idx in skf.split(Pm, y):
            weights = BR.fit_prob(Pm[train_idx], y[train_idx])
            oof[val_idx] = BR.safe_clip(Pm[val_idx] @ weights)
        return oof
    recenter = calibrate == "poly3_mean"
    return BR.nested_calibrated_oof(
        Pm,
        Pt,
        y,
        seed,
        folds=5,
        recenter=recenter,
        combiner="prob",
        shift_mode="test",
    )


def normalized_board_score(logloss: float, auc: float,
                           denominator: float) -> float:
    """Zindi's normalised 60% Log Loss + 40% ROC-AUC score.

    Higher is better.  The platform's Log Loss normalisation constant is
    edition-specific and is not published for the current competition, so the
    gate evaluates every plausible denominator supplied by the caller.
    """
    return 0.6 * (1.0 - float(logloss) / float(denominator)) + 0.4 * float(auc)


def _finite_float(value, label: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label}: expected a number, got {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{label}: expected a finite number, got {value!r}")
    return result


def _require_sha256(value, label: str) -> str:
    """Require a canonical lowercase hexadecimal SHA-256 digest."""
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label}: expected a 64-character SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label}: expected a lowercase hexadecimal SHA-256")
    return value


def _repo_path(relative_file: str, label: str) -> Path:
    """Resolve a repository-relative path without permitting traversal."""
    if not isinstance(relative_file, str) or not relative_file:
        raise ValueError(f"{label}: expected a repository-relative path")
    relative = Path(relative_file)
    if relative.is_absolute():
        raise ValueError(f"{label}: absolute paths are not allowed")
    root = P.ROOT.resolve()
    resolved = (P.ROOT / relative).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{label}: path escapes the repository") from exc
    return resolved


def _validate_manifest_binding(
    manifest: dict, board: dict, manifest_path: Path
) -> None:
    """Bind the board record to the exact canonical manifest bytes."""
    canonical_relative = f"outputs/{EV.MANIFEST_FILE}"
    canonical_path = (P.OUT_DIR / EV.MANIFEST_FILE).resolve()
    resolved_path = Path(manifest_path).resolve()
    if resolved_path != canonical_path:
        raise ValueError(
            f"external manifest must be the canonical {canonical_relative}"
        )
    if board.get("source_manifest") != canonical_relative:
        raise ValueError(
            "board readings must name the canonical external manifest"
        )
    expected_sha = _require_sha256(
        board.get("source_manifest_sha256"),
        "board source_manifest_sha256",
    )
    actual_sha = EV.sha256_file(resolved_path)
    if actual_sha != EV.MANIFEST_SHA256:
        raise ValueError(
            "external manifest SHA-256 does not match the independently pinned "
            f"value; expected {EV.MANIFEST_SHA256}, got {actual_sha}"
        )
    if expected_sha != EV.MANIFEST_SHA256:
        raise ValueError(
            "board readings are not bound to the pinned external manifest"
        )
    if actual_sha != expected_sha:
        raise ValueError(
            "board readings are bound to a different external manifest; "
            f"expected {expected_sha}, got {actual_sha}"
        )
    persisted_manifest = json.loads(resolved_path.read_text())
    if manifest != persisted_manifest:
        raise ValueError(
            "in-memory external manifest differs from its canonical file"
        )


def _validate_board_binding(board: dict, board_path: Path) -> None:
    """Require the exact independently pinned canonical board artefact."""
    canonical_relative = f"outputs/{EV.BOARD_READINGS_FILE}"
    canonical_path = (P.OUT_DIR / EV.BOARD_READINGS_FILE).resolve()
    resolved_path = Path(board_path).resolve()
    if resolved_path != canonical_path:
        raise ValueError(
            f"external board readings must be the canonical {canonical_relative}"
        )
    actual_sha = EV.sha256_file(resolved_path)
    if actual_sha != EV.BOARD_READINGS_SHA256:
        raise ValueError(
            "external board readings SHA-256 does not match the independently "
            f"pinned value; expected {EV.BOARD_READINGS_SHA256}, got {actual_sha}"
        )
    persisted_board = json.loads(resolved_path.read_text())
    if board != persisted_board:
        raise ValueError(
            "in-memory external board readings differ from the canonical file"
        )


def _validate_reproduction_binding() -> dict:
    """Bind the committed drop_m5 reproduction, its inputs, and its scope."""
    relative = f"outputs/{EV.REPRODUCTION_FILE}"
    path = _repo_path(relative, "external reproduction artefact")
    if not path.exists():
        raise FileNotFoundError(f"missing external reproduction artefact: {path}")
    actual_sha = EV.sha256_file(path)
    if actual_sha != EV.REPRODUCTION_SHA256:
        raise ValueError(
            "external reproduction SHA-256 does not match the independently "
            f"pinned value; expected {EV.REPRODUCTION_SHA256}, got {actual_sha}"
        )
    report = json.loads(path.read_text())
    if report.get("candidate") != "drop_m5":
        raise ValueError("external reproduction artefact names a different candidate")
    if report.get("gate", {}).get("passed") is not True:
        raise ValueError("external reproduction gate did not pass")
    scope = report.get("reproduction_scope")
    if not isinstance(scope, str) or not scope.startswith("drop_m5_only:"):
        raise ValueError("external reproduction artefact has an unexpected scope")

    # The reproduction claim must authenticate the inputs it was computed from:
    # the recorded digests must equal the pinned digests, and the committed
    # input files must hash to the same values.
    for field, expected_file, pinned_sha in (
        (
            "local_npz",
            EV.REPRODUCTION_LOCAL_NPZ_FILE,
            EV.REPRODUCTION_LOCAL_NPZ_SHA256,
        ),
        (
            "local_metrics",
            EV.REPRODUCTION_LOCAL_METRICS_FILE,
            EV.REPRODUCTION_LOCAL_METRICS_SHA256,
        ),
    ):
        entry = report.get(field)
        if not isinstance(entry, dict):
            raise ValueError(
                f"external reproduction artefact is missing its {field} input"
            )
        recorded = entry.get("sha256")
        if recorded != pinned_sha:
            raise ValueError(
                f"external reproduction artefact {field} digest does not match "
                f"the pinned value; expected {pinned_sha}, got {recorded}"
            )
        recorded_file = entry.get("file")
        if recorded_file != f"outputs/{expected_file}":
            raise ValueError(
                f"external reproduction artefact {field} is not the canonical "
                f"input file; expected outputs/{expected_file}, got "
                f"{recorded_file}"
            )
        input_path = _repo_path(recorded_file, f"external reproduction {field}")
        if not input_path.exists():
            raise FileNotFoundError(
                f"missing external reproduction {field}: {input_path}"
            )
        input_sha = EV.sha256_file(input_path)
        if input_sha != pinned_sha:
            raise ValueError(
                f"committed external reproduction {field} SHA-256 does not "
                f"match the pinned value; expected {pinned_sha}, got {input_sha}"
            )

    return {
        "artifact_file": relative,
        "artifact_sha256": actual_sha,
        "reproduced_candidate": "drop_m5",
        "scope": scope,
    }


def _validate_external_inputs(manifest: dict, board: dict) -> dict:
    """Bind board readings, files, IDs, hashes, and the canonical baseline."""
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("external manifest is missing source provenance")
    if source.get("repository") != EV.REPOSITORY:
        raise ValueError("external manifest source repository is not the pinned one")
    if source.get("commit") != EV.COMMIT:
        raise ValueError("external manifest source commit is not the pinned commit")
    if source.get("readme_sha256") != EV.README_SHA256:
        raise ValueError("external manifest README SHA-256 is not the pinned value")
    if source.get("evidence_report_sha256") != EV.REPORT_SHA256:
        raise ValueError("external manifest evidence-report hashes are not pinned")
    actual_data_identity = {
        name: EV.sha256_file(P.DATA_DIR / file_name)
        for name, file_name in (
            ("train", "Train.csv"),
            ("test", "Test.csv"),
            ("sample", "SampleSubmission.csv"),
        )
    }
    EV.assert_data_hashes(actual_data_identity)
    if source.get("data_sha256") != actual_data_identity:
        raise ValueError("external manifest competition-data hashes do not match files")

    current = manifest.get("current")
    if not isinstance(current, dict):
        raise ValueError("external manifest is missing current slot-1 evidence")
    if current.get("file") != EXTERNAL_SLOT1_FILE:
        raise ValueError(
            f"manifest current file must be {EXTERNAL_SLOT1_FILE}, got "
            f"{current.get('file')!r}"
        )
    current_score = _finite_float(
        current.get("public_score"), "manifest current public score"
    )
    if current_score != EXTERNAL_SLOT1_PUBLIC_SCORE:
        raise ValueError(
            f"manifest current public score must be {EXTERNAL_SLOT1_PUBLIC_SCORE}, "
            f"got {current_score}"
        )
    metrics_file = current.get("metrics_file")
    expected_metrics_file = f"outputs/{EV.CURRENT_METRICS_FILE}"
    if metrics_file != expected_metrics_file:
        raise ValueError(
            f"manifest current metrics file must be {expected_metrics_file}, got "
            f"{metrics_file!r}"
        )
    metrics_path = _repo_path(metrics_file, "current metrics file")
    if not metrics_path.exists():
        raise FileNotFoundError(f"missing current metrics artefact: {metrics_path}")
    metrics_sha = EV.sha256_file(metrics_path)
    if metrics_sha != EV.CURRENT_METRICS_SHA256:
        raise ValueError(
            "current metrics SHA-256 does not match the independently pinned "
            f"value; expected {EV.CURRENT_METRICS_SHA256}, got {metrics_sha}"
        )
    if current.get("metrics_sha256") != metrics_sha:
        raise ValueError("manifest current metrics SHA-256 does not match file")
    board_readings_file = current.get("board_readings_file")
    expected_board_readings_file = (
        f"outputs/{EV.CURRENT_BOARD_READINGS_FILE}"
    )
    if board_readings_file != expected_board_readings_file:
        raise ValueError(
            "manifest current board-readings file is not the canonical artefact"
        )
    current_board_path = _repo_path(
        board_readings_file, "current board-readings file"
    )
    current_board_sha = EV.sha256_file(current_board_path)
    if current_board_sha != EV.CURRENT_BOARD_READINGS_SHA256:
        raise ValueError(
            "current board-readings SHA-256 does not match the pinned value"
        )
    current_board = json.loads(current_board_path.read_text())
    original_reading = current_board.get("readings", {}).get("structural_alone")
    if not isinstance(original_reading, dict):
        raise ValueError("current board readings are missing structural_alone")
    if original_reading.get("board_id") != EXTERNAL_SLOT1_ORIGINAL_BOARD_ID:
        raise ValueError(
            "current board readings do not contain the canonical original "
            "slot-1 board ID"
        )
    if _finite_float(
        original_reading.get("public_score"),
        "current structural_alone public score",
    ) != current_score:
        raise ValueError(
            "current board readings disagree with the manifest slot-1 score"
        )
    current_metrics = json.loads(metrics_path.read_text())
    for manifest_field, metrics_field in (
        ("oof_logloss", "board_logloss"),
        ("oof_auc", "board_auc"),
    ):
        if not math.isclose(
            _finite_float(current.get(manifest_field), manifest_field),
            _finite_float(current_metrics.get(metrics_field), metrics_field),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"manifest current {manifest_field} does not match metrics file"
            )

    expected_archive_file = f"outputs/{EV.RAW_ARCHIVE_FILE}"
    if manifest.get("raw_archive") != expected_archive_file:
        raise ValueError(
            "manifest raw archive is not the canonical pinned artefact"
        )
    archive_path = _repo_path(
        manifest.get("raw_archive"), "external raw archive"
    )
    if not archive_path.exists():
        raise FileNotFoundError(f"missing external raw archive: {archive_path}")
    actual_archive_sha = EV.sha256_file(archive_path)
    if actual_archive_sha != EV.RAW_ARCHIVE_SHA256:
        raise ValueError(
            "external raw archive SHA-256 does not match the independently "
            f"pinned value; expected {EV.RAW_ARCHIVE_SHA256}, got "
            f"{actual_archive_sha}"
        )
    if manifest.get("raw_archive_sha256") != actual_archive_sha:
        raise ValueError("manifest raw archive SHA-256 does not match file")

    slot1_path = _repo_path(EXTERNAL_SLOT1_FILE, "private slot-1 file")
    if not slot1_path.exists():
        raise FileNotFoundError(f"missing private slot-1 file: {slot1_path}")
    actual_slot1_sha = EV.sha256_file(slot1_path)
    if actual_slot1_sha != EXTERNAL_SLOT1_SHA256:
        raise ValueError(
            f"private slot-1 SHA-256 mismatch; expected {EXTERNAL_SLOT1_SHA256}, "
            f"got {actual_slot1_sha}"
        )
    if current.get("sha256") != actual_slot1_sha:
        raise ValueError("manifest current SHA-256 does not match slot 1")

    evidence_basis = board.get("evidence_basis")
    if not isinstance(evidence_basis, dict):
        raise ValueError("external board readings are missing evidence_basis")
    if evidence_basis.get("type") != EVIDENCE_BASIS_TYPE:
        raise ValueError("external board readings have an unexpected evidence type")
    if evidence_basis.get("platform_api_receipts_committed") is not False:
        raise ValueError(
            "external board readings must disclose that platform API receipts "
            "are not committed"
        )
    baseline_public = _finite_float(
        board.get("baseline_public"), "board baseline public score"
    )
    if baseline_public != current_score:
        raise ValueError(
            "board baseline public score does not match the manifest slot-1 score"
        )
    baseline = board.get("baseline")
    if not isinstance(baseline, dict):
        raise ValueError("board readings are missing the baseline record")
    if baseline.get("file") != EXTERNAL_SLOT1_FILE:
        raise ValueError(
            f"board baseline file must be {EXTERNAL_SLOT1_FILE}, got "
            f"{baseline.get('file')!r}"
        )
    if _finite_float(
        baseline.get("board_public"), "board baseline record score"
    ) != current_score:
        raise ValueError("board baseline record score does not match slot 1")
    baseline_id = baseline.get("board_id")
    if baseline_id != EXTERNAL_SLOT1_BOARD_ID:
        raise ValueError(
            f"board baseline ID must be {EXTERNAL_SLOT1_BOARD_ID}, got "
            f"{baseline_id!r}"
        )
    if baseline.get("staged_sha256") != actual_slot1_sha:
        raise ValueError("board baseline SHA-256 does not match slot 1")
    if baseline.get("original_board_id") != EXTERNAL_SLOT1_ORIGINAL_BOARD_ID:
        raise ValueError("board baseline original ID is not the canonical reading")
    if "duplicate_reproduces_exactly" in baseline:
        raise ValueError(
            "board baseline contains an unsupported duplicate-reproduction "
            "assertion"
        )
    baseline_evidence = board.get("baseline_evidence")
    if not isinstance(baseline_evidence, dict):
        raise ValueError("external board readings are missing baseline_evidence")
    expected_evidence = {
        "source_board_readings": (
            f"outputs/{EV.CURRENT_BOARD_READINGS_FILE}"
        ),
        "source_board_readings_sha256": EV.CURRENT_BOARD_READINGS_SHA256,
        "original_board_id": EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
        "original_public_score": EXTERNAL_SLOT1_PUBLIC_SCORE,
    }
    if baseline_evidence != expected_evidence:
        raise ValueError(
            "external board readings are not bound to the committed round-11 "
            "board evidence"
        )

    candidates = manifest.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("external manifest has no candidates")
    by_name: dict[str, dict] = {}
    for candidate in candidates:
        name = candidate.get("name")
        if not isinstance(name, str) or name in by_name:
            raise ValueError(f"invalid or duplicate candidate name: {name!r}")
        by_name[name] = candidate
    if set(by_name) != set(EV.CANDIDATE_NAMES):
        raise ValueError(
            "external manifest candidate set differs from the registered set; "
            f"expected {sorted(EV.CANDIDATE_NAMES)}, got {sorted(by_name)}"
        )

    readings = board.get("readings", {})
    if not isinstance(readings, dict):
        raise ValueError("board readings must be a mapping")
    unknown = sorted(set(readings) - set(by_name))
    if unknown:
        raise ValueError(f"board readings for unknown candidates: {unknown}")

    used_ids = {baseline_id}
    original_id = baseline.get("original_board_id")
    if original_id is not None:
        if not isinstance(original_id, str) or not original_id.strip():
            raise ValueError("board baseline original ID is invalid")
        used_ids.add(original_id)

    for name, reading in readings.items():
        if not isinstance(reading, dict):
            raise ValueError(f"{name}: board reading must be a mapping")
        candidate = by_name[name]
        EV.assert_candidate_provenance(name, candidate)
        if reading.get("file") != EV.STAGED_FILES.get(name):
            raise ValueError(
                f"{name}: reading file {reading.get('file')!r} does not match "
                f"staged file {candidate.get('staged_file')!r}"
            )
        board_id = reading.get("board_id")
        if not isinstance(board_id, str) or not board_id.strip():
            raise ValueError(f"{name}: board reading is missing a board ID")
        if board_id in used_ids:
            raise ValueError(f"{name}: duplicate board ID {board_id!r}")
        used_ids.add(board_id)
        if "duplicate_board_ids" in reading:
            raise ValueError(
                f"{name}: contains an unsupported duplicate-board-ID assertion"
            )
        if "duplicate_reproduces_exactly" in reading:
            raise ValueError(
                f"{name}: contains an unsupported duplicate-reproduction "
                "assertion"
            )
        score = _finite_float(
            reading.get("public_score"), f"{name} board public score"
        )
        if not 0.0 < score < 1.0:
            raise ValueError(f"{name}: invalid public score {score}")

        expected_sha = EV.STAGED_SHA256.get(name)
        if expected_sha is None:
            raise ValueError(f"{name}: no pinned staged-file hash")
        if candidate.get("staged_sha256") != expected_sha:
            raise ValueError(
                f"{name}: manifest staged SHA-256 does not match the pinned file"
            )
        if reading.get("staged_sha256") != expected_sha:
            raise ValueError(
                f"{name}: board reading SHA-256 does not match the pinned file"
            )
        staged_path = _repo_path(
            EV.STAGED_FILES[name], f"{name} staged file"
        )
        if not staged_path.exists():
            raise FileNotFoundError(f"{name}: missing staged file: {staged_path}")
        actual_sha = EV.sha256_file(staged_path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"{name}: staged file SHA-256 mismatch; expected {expected_sha}, "
                f"got {actual_sha}"
            )

    return {
        "current": current,
        "baseline_public": baseline_public,
        "candidates": by_name,
    }


def _recompute_external_deltas(manifest: dict, candidate: dict) -> dict:
    """Recompute and cross-check a candidate's normalised OOF evidence."""
    denominators = manifest.get("normalized_denominators")
    if denominators is None:
        denominators = DEFAULT_NORMALIZATION_DENOMINATORS
    if tuple(float(value) for value in denominators) != tuple(
        DEFAULT_NORMALIZATION_DENOMINATORS
    ):
        raise ValueError(
            "external manifest denominators differ from the registered set"
        )
    if any(float(value) <= 0.0 for value in denominators):
        raise ValueError("normalization denominators must all be positive")

    current = manifest["current"]
    current_ll = _finite_float(current.get("oof_logloss"), "current OOF Log Loss")
    current_auc = _finite_float(current.get("oof_auc"), "current OOF AUC")
    candidate_ll = _finite_float(candidate.get("oof_logloss"), "candidate OOF Log Loss")
    candidate_auc = _finite_float(candidate.get("oof_auc"), "candidate OOF AUC")
    recomputed = {
        str(float(denominator)): float(
            normalized_board_score(candidate_ll, candidate_auc, denominator)
            - normalized_board_score(current_ll, current_auc, denominator)
        )
        for denominator in denominators
    }
    persisted = candidate.get("normalized_oof_delta_vs_current")
    if not isinstance(persisted, dict):
        raise ValueError(
            f"{candidate.get('name')}: missing normalized OOF delta evidence"
        )
    if set(persisted) != set(recomputed):
        raise ValueError(
            f"{candidate.get('name')}: normalized OOF delta denominators mismatch"
        )
    for denominator, value in recomputed.items():
        persisted_value = _finite_float(
            persisted[denominator],
            f"{candidate.get('name')} normalized OOF delta",
        )
        if not math.isclose(
            persisted_value, value, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                f"{candidate.get('name')}: normalized OOF delta does not match "
                f"the canonical recomputation for denominator {denominator}"
            )
    return recomputed


def _validate_external_evidence(candidate: dict) -> None:
    """Require candidate metrics and O1-vs-B evidence to match pinned reports."""
    name = candidate["name"]
    EV.assert_candidate_provenance(name, candidate)
    report = EV.load_report(name)
    expected = EV.values_for_candidate(name, report)
    EV.assert_values_match(name, candidate, expected)


def _validate_decision_policy() -> dict:
    """Bind the durable policy the gate cites, not just its digest constant.

    `EV.slot2_policy_binding()` is only a set of code constants, so the gate
    must also load the committed artefact and verify its pinned SHA-256 and
    declared fields.  Without this the report would assert a durable rule that
    was never authenticated on disk.
    """
    policy = EV.load_slot2_policy()
    binding = EV.slot2_policy_binding()
    if policy.get("policy_id") != binding["policy_id"]:
        raise ValueError("durable slot-2 policy ID does not match the pin")
    if list(policy.get("candidate_order", ())) != list(EV.CANDIDATE_NAMES):
        raise ValueError("durable slot-2 policy candidate order is not pinned")
    if policy.get("decision_function") != SLOT2_DECISION_FUNCTION:
        raise ValueError("durable slot-2 policy names another decision function")
    tiers = policy.get("fallback_tiers")
    if not isinstance(tiers, dict) or set(tiers) != {
        "clean_external_fallback", "last_resort_local_fallback"
    }:
        raise ValueError("durable slot-2 policy does not bind both fallback tiers")
    if tiers["clean_external_fallback"].get("file") != EV.STAGED_FILES["B"]:
        raise ValueError(
            "durable slot-2 policy clean external fallback is not B's staged file"
        )
    if tiers["last_resort_local_fallback"].get("file") != EXTERNAL_FALLBACK_FILE:
        raise ValueError(
            "durable slot-2 policy last-resort local fallback is not the pinned "
            "known-good file"
        )
    return {
        "policy_id": binding["policy_id"],
        "file": binding["file"],
        "sha256": binding["sha256"],
        "selection_order": binding["selection_order"],
        "board_submission_order": binding["board_submission_order"],
        "o1_over_b_min_board_gain": binding["o1_over_b_min_board_gain"],
    }


def _validate_board_reading_bounds(
    by_name: dict, readings: dict, selected: dict | None
) -> None:
    """Reject a gross mistranscription of a *decision-relevant* board reading.

    A board score is a number a human read off a screen.  The registered
    decision rules - clearing slot 1, and the O1-over-B transfer haircut - turn
    on differences of order 1e-4, which is the same scale as a hand
    transcription, so a reading that has lost or gained an entire digit must be
    rejected rather than absorbed.

    The check covers the readings that can actually decide the slot: the
    selected candidate, and ``B``, which anchors the O1-over-B transfer
    haircut.  A deliberately off reading for a candidate that is never selected
    is a legitimate selection-rule probe and is left alone; the report still
    records every reading verbatim.

    The bound is deliberately **loose**: it catches the digit-level error class
    (>= 1e-4, where a legitimate reading differs from the pinned
    repository-reported score by only the staging clip, 2.3-2.6e-6).  It limits,
    and does not remove, the transcription risk - an error of the same magnitude
    as the decision margin remains possible, which is why the registered
    0.000050 haircut against the 0.000100482 observed margin is recorded
    explicitly in the report.
    """
    names: set[str] = {"B"}
    if selected is not None:
        names.add(selected["name"])
    for name in sorted(names):
        candidate = by_name.get(name)
        reading = readings.get(name)
        if not isinstance(candidate, dict) or not isinstance(reading, dict):
            continue
        reported = candidate.get("reported_public")
        if reported is None:
            continue
        bound = _finite_float(
            reading.get("public_score"), f"{name} board public score"
        )
        if abs(bound - _finite_float(reported, f"{name} reported score")) > (
            REPORTED_TO_BOARD_MAX_DELTA
        ):
            raise ValueError(
                f"{name}: board reading {bound:.9f} is more than "
                f"{REPORTED_TO_BOARD_MAX_DELTA:.9f} from the pinned "
                f"repository-reported score {reported:.9f}; a transcription "
                "this far off cannot be reconciled with the staging clip"
            )


def _local_evidence_ok(candidate: dict) -> bool:
    """O1's board-selected weight must be strictly positive on every metric."""
    evidence = candidate.get("local_evidence_vs_B")
    if not isinstance(evidence, dict):
        return False
    try:
        values = {
            field: _finite_float(evidence[field], f"O1 {field}")
            for field in ("proxy", "logloss_gain", "auc_gain", "date3_delta")
        }
    except (KeyError, ValueError):
        return False
    return all(value > 0.0 for value in values.values())


def _validate_selected_submissions(selected: dict | None) -> dict:
    """Validate the files that can actually be retained in a private slot."""
    fallback_path = _repo_path(EXTERNAL_FALLBACK_FILE, "known-good fallback")
    if not fallback_path.exists():
        raise FileNotFoundError(f"missing known-good fallback: {fallback_path}")
    fallback_sha = EV.sha256_file(fallback_path)
    if fallback_sha != EXTERNAL_FALLBACK_SHA256:
        raise ValueError(
            f"known-good fallback SHA-256 mismatch; expected "
            f"{EXTERNAL_FALLBACK_SHA256}, got {fallback_sha}"
        )

    paths = [P.ROOT / EXTERNAL_SLOT1_FILE, fallback_path]
    selected_sha = None
    if selected is not None:
        selected_path = _repo_path(
            EV.STAGED_FILES[selected["name"]], "selected staged file"
        )
        selected_sha = EV.sha256_file(selected_path)
        expected_sha = EV.STAGED_SHA256[selected["name"]]
        if selected_sha != expected_sha:
            raise ValueError(
                f"{selected['name']}: selected file SHA-256 mismatch; expected "
                f"{expected_sha}, got {selected_sha}"
            )
        paths.append(selected_path)

    result = subprocess.run(
        [
            sys.executable,
            str(P.ROOT / "code" / "check_submission.py"),
        ] + [str(path) for path in paths],
        cwd=P.ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(
            "slot submission validation failed:\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return {
        "slot_1_sha256": EXTERNAL_SLOT1_SHA256,
        "fallback_sha256": fallback_sha,
        "selected_sha256": selected_sha,
        "check_submission_passed": True,
    }


def _evaluate_external_slot2_decision(manifest: dict, board: dict) -> dict:
    """Decide private slot 2 from the pinned external probe manifest.

    The decision order is pre-registered:

    1. ``O1`` if it is board-confirmed, clears the structural member, retains
       strictly positive local evidence versus ``B``, and keeps at least the
       specified public-feedback transfer haircut over ``B``.
    2. ``B`` if it is board-confirmed and clears the structural member.
    3. ``drop_m5`` if it is board-confirmed and clears the structural member:
       it has slightly worse aggregate OOF but direct private-split evidence
       from the September four-column analogue.
    4. ``drop_m5_all`` if it is board-confirmed and clears the member.
    5. The known-good local fallback if no registered external candidate clears.

    A board-confirmed ``B`` that is itself below slot 1 may still provide the
    public denominator for O1's transfer haircut; only B's *fallback* status
    requires B to clear slot 1.
    """
    validated = _validate_external_inputs(manifest, board)
    EV.load_readme()
    current = validated["current"]
    baseline_public = validated["baseline_public"]
    by_name = validated["candidates"]
    readings = board.get("readings", {})

    rows: list[dict] = []
    for source in sorted(
        by_name.values(), key=lambda row: -int(row.get("priority", 0))
    ):
        row = dict(source)
        _validate_external_evidence(row)
        recomputed_delta = _recompute_external_deltas(manifest, row)
        reading = readings.get(row["name"])
        board_public = (
            _finite_float(
                reading["public_score"], f"{row['name']} board public score"
            )
            if reading is not None
            else None
        )
        row["reported_public"] = float(row["reported_public"])
        row["board_public"] = board_public
        row["board_confirmed"] = board_public is not None
        row["board_eligible"] = bool(
            board_public is not None and board_public > baseline_public
        )
        local_delta = min(recomputed_delta.values())
        row["normalized_oof_delta_vs_current"] = recomputed_delta
        row["minimum_oof_delta_vs_current"] = float(local_delta)
        row["oof_vs_slot1_non_regressive"] = bool(local_delta >= -1e-12)
        # Repeated random-fold OOF is supporting evidence only: it is not
        # protocol-comparable with the structural member's leave-one-period-out
        # metrics and therefore cannot be an eligibility condition.
        rows.append(row)

    board_rows = {
        row["name"]: row for row in rows if row["board_confirmed"]
    }

    selected: dict | None = None
    selection_rule = "no registered external candidate cleared slot 1"

    o1 = board_rows.get("O1")
    b = board_rows.get("B")
    o1_over_b_public = None
    if o1 is not None and b is not None:
        o1_over_b_public = o1["board_public"] - b["board_public"]
    if (
        o1 is not None
        and b is not None
        and o1["board_eligible"]
        and _local_evidence_ok(o1)
        and o1_over_b_public is not None
        and o1_over_b_public >= EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
    ):
        selected = o1
        selection_rule = (
            "O1: board-confirmed, clears the structural member, retains "
            "strictly positive local evidence versus B, and clears the "
            f"registered {EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B:.6f} public-margin "
            "threshold over B"
        )

    if selected is None and b is not None and b["board_eligible"]:
        selected = b
        selection_rule = (
            "B: board-confirmed and clears the structural member"
        )

    if selected is None:
        for name in ("drop_m5", "drop_m5_all"):
            row = board_rows.get(name)
            if row is None or not row["board_eligible"]:
                continue
            if name == "drop_m5":
                selected = row
                selection_rule = (
                    "drop_m5: board-confirmed and clears the structural member; "
                    "direct September private analogue outweighs the small "
                    "OOF regression when B and O1 are unavailable"
                )
            else:
                selected = row
                selection_rule = (
                    "drop_m5_all: board-confirmed and clears the structural "
                    "member when B, O1, and drop_m5 are unavailable"
                )
            break

    # A reading that actually decides the slot must be reconcilable with the
    # pinned repository-reported score; a deliberately off reading for a
    # candidate that is never selected is a legitimate selection-rule probe and
    # is not second-guessed here.
    _validate_board_reading_bounds(by_name, readings, selected)
    submission_validation = _validate_selected_submissions(selected)
    b_reading = readings.get("B") if "B" in by_name else None
    fallback_tiers = {
        "clean_external_fallback": {
            "tier": "clean external blend fallback",
            "name": "B",
            "file": EV.STAGED_FILES["B"],
            "sha256": EV.STAGED_SHA256["B"],
            "board_id": (
                b_reading.get("board_id")
                if isinstance(b_reading, dict) else None
            ),
            "board_public": (
                b["board_public"] if b is not None else None
            ),
            "selected": bool(
                selected is not None and selected["name"] == "B"
            ),
        },
        "last_resort_local_fallback": {
            "tier": "last-resort local incumbent",
            "file": EXTERNAL_FALLBACK_FILE,
            "sha256": EXTERNAL_FALLBACK_SHA256,
            "board_public": EXTERNAL_FALLBACK_PUBLIC_SCORE,
            "selected": selected is None,
        },
    }
    decision = {
        "read_on": board.get("read_on"),
        "baseline_public": baseline_public,
        "normalization_denominators": list(DEFAULT_NORMALIZATION_DENOMINATORS),
        "decision_policy": EV.slot2_policy_binding(),
        "slot_1": {
            "file": EXTERNAL_SLOT1_FILE,
            "sha256": EXTERNAL_SLOT1_SHA256,
            "board_public": current["public_score"],
            "unchanged": True,
        },
        "selected_slot_2": None,
        "fallback_selected": selected is None,
        "fallback_tiers": fallback_tiers,
        "fallback": {
            "file": EXTERNAL_FALLBACK_FILE,
            "sha256": EXTERNAL_FALLBACK_SHA256,
            "board_public": EXTERNAL_FALLBACK_PUBLIC_SCORE,
        },
        "selection_rule": selection_rule,
        "oof_vs_slot1_evidence_role": (
            "supporting_only: external random-fold OOF gains versus slot 1's "
            "leave-one-period-out metrics are not protocol-comparable and "
            "cannot determine eligibility; O1-versus-B local evidence remains "
            "a strict eligibility check"
        ),
        "o1_vs_b_evidence_basis": (
            "external_reported: O1's advantage over B comes from the pinned "
            "external report's frozen repeated-CV comparison plus the two "
            "board readings; it is not independently reproduced locally, and "
            "the local reproduction gate covers drop_m5 only"
        ),
        "board_evidence_basis": {
            "type": EVIDENCE_BASIS_TYPE,
            "platform_api_receipts_committed": False,
            "independent_board_authentication": (
                "none: every public score is a manual operator transcription "
                "and no platform API receipt or screenshot is committed"
            ),
        },
        "o1_over_b_transfer_gate": {
            "required_board_margin": EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B,
            "observed_board_margin": o1_over_b_public,
            "margin_passed": bool(
                o1_over_b_public is not None
                and o1_over_b_public >= EXTERNAL_O1_MIN_BOARD_GAIN_OVER_B
            ),
        },
        "submission_validation": submission_validation,
        "candidates": rows,
    }

    if selected is not None:
        reading = readings[selected["name"]]
        decision["selected_slot_2"] = {
            "name": selected["name"],
            "file": selected["staged_file"],
            "sha256": selected["staged_sha256"],
            "board_id": reading["board_id"],
            "source_file": selected["source_file"],
            "source_sha256": selected["source_sha256"],
            "staged_sha256": selected["staged_sha256"],
            "board_public": selected["board_public"],
            "reported_public": selected["reported_public"],
            "oof_logloss": selected["oof_logloss"],
            "oof_auc": selected["oof_auc"],
            "oof_proxy": selected["oof_proxy"],
            "minimum_oof_delta_vs_current": (
                selected["minimum_oof_delta_vs_current"]
            ),
        }

    return decision


def evaluate_external_slot2(
    manifest: dict,
    board: dict,
    manifest_path: Path = P.OUT_DIR / EV.MANIFEST_FILE,
    board_path: Path = P.OUT_DIR / EV.BOARD_READINGS_FILE,
) -> dict:
    """Evaluate slot 2 from the independently pinned canonical artefacts."""
    _validate_manifest_binding(manifest, board, manifest_path)
    _validate_board_binding(board, board_path)
    reproduction = _validate_reproduction_binding()
    _validate_decision_policy()
    report = _evaluate_external_slot2_decision(manifest, board)
    selected = report.get("selected_slot_2")
    selected_name = selected["name"] if selected is not None else None
    report["external_reproduction"] = {
        **reproduction,
        "selected_slot_2_candidate": selected_name,
        "selected_candidate_reproduced_locally": bool(
            selected_name == reproduction["reproduced_candidate"]
        ),
    }
    report["external_artifacts"] = {
        "manifest_file": f"outputs/{EV.MANIFEST_FILE}",
        "manifest_sha256": EV.MANIFEST_SHA256,
        "board_readings_file": f"outputs/{EV.BOARD_READINGS_FILE}",
        "board_readings_sha256": EV.BOARD_READINGS_SHA256,
    }
    return report


def _seed_result(Pm_inc: np.ndarray, Pt_inc: np.ndarray,
                 Pm_cand: np.ndarray, Pt_cand: np.ndarray,
                 y: np.ndarray, seed: int, calibrate: str,
                 min_gain: float,
                 normalization_denominators: list[float]) -> dict:
    inc_oof = _nested_predictions(Pm_inc, Pt_inc, y, seed, calibrate)
    cand_oof = _nested_predictions(Pm_cand, Pt_cand, y, seed, calibrate)
    inc_comp, inc_ll, inc_auc = P.comp_metric(y, inc_oof)
    cand_comp, cand_ll, cand_auc = P.comp_metric(y, cand_oof)

    # comp_metric is the un-normalised, lower-is-better proxy.
    comp_gain = inc_comp - cand_comp
    normalized_gains = {
        str(denominator): (
            normalized_board_score(cand_ll, cand_auc, denominator)
            - normalized_board_score(inc_ll, inc_auc, denominator)
        )
        for denominator in normalization_denominators
    }
    # The gate must pass under every denominator assumption, not merely the
    # most favourable one.
    board_gain = min(normalized_gains.values())
    ll_gain = inc_ll - cand_ll
    auc_gain = cand_auc - inc_auc
    written_ok = ll_gain >= -1e-12 and auc_gain >= -1e-12
    passed = bool(
        board_gain >= min_gain
        and comp_gain >= 0.0
        and written_ok
    )
    return {
        "seed": seed,
        "incumbent_comp": float(inc_comp),
        "candidate_comp": float(cand_comp),
        "comp_gain": float(comp_gain),
        "normalized_gain_by_denominator": {
            k: float(v) for k, v in normalized_gains.items()
        },
        "board_gain": float(board_gain),
        "logloss_gain": float(ll_gain),
        "auc_gain": float(auc_gain),
        "written_metrics_ok": bool(written_ok),
        "passed": passed,
    }


def evaluate_gate(Pm_inc: np.ndarray, Pt_inc: np.ndarray,
                  Pm_cand: np.ndarray, Pt_cand: np.ndarray,
                  y: np.ndarray, incumbent_tags: list[str],
                  candidate_tags: list[str],
                  gate_seeds: list[int] | None = None,
                  fresh_seeds: list[int] | None = None,
                  calibrate: str = "poly3",
                  min_gain: float = 0.001,
                  normalization_denominators: list[float] | None = None,
                  require_written_non_regression: bool = True) -> dict:
    """Evaluate the exact ship gate and return a JSON-serialisable report."""
    gate_seeds = list(gate_seeds or DEFAULT_GATE_SEEDS)
    fresh_seeds = list(fresh_seeds or DEFAULT_FRESH_SEEDS)
    normalization_denominators = list(
        normalization_denominators or DEFAULT_NORMALIZATION_DENOMINATORS
    )
    if not normalization_denominators or any(
        d <= 0 for d in normalization_denominators
    ):
        raise ValueError("normalization denominators must all be positive")
    if len(set(gate_seeds) & set(fresh_seeds)):
        raise ValueError("gate and fresh seeds must be disjoint")
    if len(fresh_seeds) < 20:
        raise ValueError("the ship protocol requires at least 20 fresh seeds")

    incumbent_set = set(incumbent_tags)
    new_tags = [t for t in candidate_tags if t not in incumbent_set]
    weights = BR.fit_prob(Pm_cand, y)
    new_weight = float(sum(
        w for tag, w in zip(candidate_tags, weights) if tag in new_tags
    ))
    positive_weight = bool(new_weight > 0.0)
    if not new_tags:
        positive_weight = False

    gate_rows = [
        _seed_result(Pm_inc, Pt_inc, Pm_cand, Pt_cand, y, seed,
                     calibrate, min_gain, normalization_denominators)
        for seed in gate_seeds
    ]
    fresh_rows = [
        _seed_result(Pm_inc, Pt_inc, Pm_cand, Pt_cand, y, seed,
                     calibrate, min_gain, normalization_denominators)
        for seed in fresh_seeds
    ]

    written_ok = all(row["written_metrics_ok"] for row in gate_rows + fresh_rows)
    if not require_written_non_regression:
        # Recompute the pass flags without the written-component condition,
        # while preserving the measurements in the report.
        for row in gate_rows + fresh_rows:
            row["passed"] = bool(
                row["board_gain"] >= min_gain and row["comp_gain"] >= 0.0
            )
        written_ok = True

    gate_ok = all(row["passed"] for row in gate_rows)
    fresh_ok = all(row["passed"] for row in fresh_rows)
    passed = bool(gate_ok and fresh_ok and positive_weight and written_ok)
    return {
        "passed": passed,
        "calibrate": calibrate,
        "minimum_board_gain": float(min_gain),
        "normalization_denominators": [
            float(d) for d in normalization_denominators
        ],
        "gate_seeds": gate_seeds,
        "fresh_seeds": fresh_seeds,
        "fresh_seed_count": len(fresh_seeds),
        "incumbent_tags": incumbent_tags,
        "candidate_tags": candidate_tags,
        "new_tags": new_tags,
        "weights": {
            tag: float(weight) for tag, weight in zip(candidate_tags, weights)
        },
        "new_member_weight": new_weight,
        "positive_new_member_weight": positive_weight,
        "written_metrics_non_regression": bool(written_ok),
        "gate_rows": gate_rows,
        "fresh_rows": fresh_rows,
        "minimum_gate_gain": float(min(row["board_gain"] for row in gate_rows)),
        "minimum_fresh_gain": float(min(row["board_gain"] for row in fresh_rows)),
        "mean_gate_gain": float(np.mean([row["board_gain"] for row in gate_rows])),
        "mean_fresh_gain": float(np.mean([row["board_gain"] for row in fresh_rows])),
    }


def _load_pool(tags: list[str], extra_dirs: list[str] | None,
               expected_rows: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pool = {}
    for directory in [str(P.OUT_DIR)] + list(extra_dirs or []):
        path = Path(directory)
        if not path.is_dir():
            continue
        for file in sorted(path.glob("cv_*.npz")):
            tag = file.stem[3:]
            if tag not in tags or tag in pool:
                continue
            with np.load(file) as data:
                oof = data["oof"]
                test = data["test"]
            if len(oof) != expected_rows:
                raise ValueError(
                    f"{tag}: expected {expected_rows} OOF rows, got {len(oof)}"
                )
            pool[tag] = (oof, test)
    missing = [tag for tag in tags if tag not in pool]
    if missing:
        raise FileNotFoundError(f"missing member artefacts: {missing}")
    return pool


def _write_policy(policy_path: Path) -> int:
    """Generate the durable slot-2 policy into an inspectable candidate file.

    The canonical policy is pinned evidence like any other artefact, so this
    writer is *never* allowed to replace it silently: the caller must write to
    a non-canonical path, inspect the digest, update ``EV.SLOT2_POLICY_SHA256``,
    and only then promote it.  Promoting a changed payload therefore always
    begins with a code edit that changes the pin, so a stale pin can never
    silently accept a different durable rule.
    """
    EV.load_readme()
    payload = (json.dumps(slot2_policy_payload(), indent=2) + "\n").encode()
    target = Path(policy_path).resolve()
    if target == EV.slot2_policy_path():
        raise ValueError(
            f"{target} is the pinned canonical slot-2 policy; write a "
            "non-canonical candidate instead, then update "
            "EV.SLOT2_POLICY_SHA256 in code/external_candidate_evidence.py "
            "before promoting it"
        )
    EV.atomic_write(target, payload)
    digest = EV.sha256_file(target)
    print(f"wrote {target}")
    print(f"policy sha256: {digest}")
    print(
        "inspect this candidate, then pin that digest as "
        "EV.SLOT2_POLICY_SHA256 in code/external_candidate_evidence.py and "
        "promote the payload before regenerating the manifest, board, "
        "reproduction, and gate artefacts"
    )
    return 0


def _run_external_slot2(args: argparse.Namespace) -> int:
    manifest_path = Path(args.external_manifest)
    board_path = Path(args.external_board_readings)
    manifest = json.loads(manifest_path.read_text())
    board = json.loads(board_path.read_text())
    report = evaluate_external_slot2(
        manifest,
        board,
        manifest_path=manifest_path,
        board_path=board_path,
    )
    if args.external_out:
        out = Path(args.external_out)
        # Exact report equality: the freshly evaluated report is compared with
        # the *complete* committed report, field by field, before it may
        # replace it.  A deliberate change is promoted explicitly with
        # --external-force, which the manifest, board, and policy bootstrap
        # documents record as the promotion step.
        if out.exists() and not args.external_force:
            committed = json.loads(out.read_text())
            if committed != report:
                raise ValueError(
                    "the freshly evaluated external slot-2 report differs from "
                    f"the complete committed report {out}; regenerate the "
                    "artefact only after the change is documented, then pass "
                    "--external-force to promote it"
                )
        EV.atomic_write(out, (json.dumps(report, indent=2) + "\n").encode())
        print(f"  -> {out}")
    selected = report["selected_slot_2"]
    if selected is None:
        print("slot 2: no external candidate eligible; keep known-good fallback")
    else:
        print(
            f"slot 2: {selected['file']} "
            f"(board {selected['board_public']:.9f}, "
            f"OOF proxy {selected['oof_proxy']:.9f})"
        )
    for row in report["candidates"]:
        public_reading = (
            "not read" if row["board_public"] is None
            else f"{row['board_public']:.9f}"
        )
        print(
            f"  {row['name']:12s} board {public_reading}  "
            f"reported {row['reported_public']:.9f}  "
            f"OOF delta {row['minimum_oof_delta_vs_current']:+.9f}  "
            f"eligible {row['board_eligible']}"
        )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incumbent", nargs="+", default=None)
    ap.add_argument("--candidate", nargs="+", default=None)
    ap.add_argument("--extra-dir", nargs="*", default=None)
    ap.add_argument("--calibrate", default="poly3",
                    choices=["none", "poly3", "poly3_mean"])
    ap.add_argument("--gate-seeds", nargs="+", type=int,
                    default=DEFAULT_GATE_SEEDS)
    ap.add_argument("--fresh-seeds", nargs="+", type=int,
                    default=DEFAULT_FRESH_SEEDS)
    ap.add_argument("--min-gain", type=float, default=0.001)
    ap.add_argument(
        "--normalization-denominators", nargs="+", type=float,
        default=DEFAULT_NORMALIZATION_DENOMINATORS,
        help="Log Loss normalisation constants to test; the candidate must "
             "clear the margin under every one",
    )
    ap.add_argument("--allow-written-regression", action="store_true",
                    help="diagnostic only; the ship protocol requires both "
                         "written components to be non-regressing")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--external-manifest", default=None,
        help="outputs/external_candidates_izzytech254_a8c5a35.json"
    )
    ap.add_argument(
        "--external-board-readings", default=None,
        help="board readings for the pinned external candidates"
    )
    ap.add_argument(
        "--external-out", default=None,
        help="write the slot-2 decision JSON to this path"
    )
    ap.add_argument(
        "--external-force", action="store_true",
        help="promote a deliberately changed slot-2 report over the committed "
             "one; without it the complete committed report must match the "
             "freshly evaluated report field by field"
    )
    ap.add_argument(
        "--external-policy-out", default=None,
        help=f"write the durable slot-2 decision policy to this path "
             f"(default candidate: outputs/{EV.SLOT2_POLICY_FILE})"
    )
    args = ap.parse_args()

    if args.external_policy_out:
        with EV.artifact_lock(exclusive=True):
            return _write_policy(args.external_policy_out)

    if args.external_manifest or args.external_board_readings or args.external_out:
        if args.incumbent or args.candidate:
            ap.error(
                "external slot-2 mode cannot be combined with member-set "
                "gate arguments"
            )
        if not args.external_manifest or not args.external_board_readings:
            ap.error(
                "--external-manifest and --external-board-readings are "
                "required for the external slot-2 decision"
            )
        with EV.artifact_lock(exclusive=False):
            return _run_external_slot2(args)

    if not args.incumbent or not args.candidate:
        ap.error(
            "--incumbent and --candidate are required for the member-set gate"
        )

    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()
    all_tags = list(dict.fromkeys(args.incumbent + args.candidate))
    pool = _load_pool(all_tags, args.extra_dir, len(y))
    inc_matrix = np.column_stack([pool[t][0] for t in args.incumbent])
    inc_test = np.column_stack([pool[t][1] for t in args.incumbent])
    cand_matrix = np.column_stack([pool[t][0] for t in args.candidate])
    cand_test = np.column_stack([pool[t][1] for t in args.candidate])

    report = evaluate_gate(
        inc_matrix,
        inc_test,
        cand_matrix,
        cand_test,
        y,
        args.incumbent,
        args.candidate,
        gate_seeds=args.gate_seeds,
        fresh_seeds=args.fresh_seeds,
        calibrate=args.calibrate,
        min_gain=args.min_gain,
        normalization_denominators=args.normalization_denominators,
        require_written_non_regression=not args.allow_written_regression,
    )
    print(f"ship gate: {'PASSED' if report['passed'] else 'NOT PASSED'}")
    print(
        f"  new-member weight: {report['new_member_weight']:.6f} "
        f"({', '.join(report['new_tags']) or 'none'})"
    )
    print(
        f"  normalized gate gain: mean={report['mean_gate_gain']:+.6f}, "
        f"min={report['minimum_gate_gain']:+.6f} "
        f"(denominators: {', '.join(str(d) for d in report['normalization_denominators'])})"
    )
    print(
        f"  fresh gain ({report['fresh_seed_count']} seeds): "
        f"mean={report['mean_fresh_gain']:+.6f}, "
        f"min={report['minimum_fresh_gain']:+.6f}"
    )
    print(f"  written metrics non-regression: {report['written_metrics_non_regression']}")
    for row in report["gate_rows"]:
        print(
            f"    seed {row['seed']:4d}: gain={row['board_gain']:+.6f} "
            f"ll_gain={row['logloss_gain']:+.6f} "
            f"auc_gain={row['auc_gain']:+.6f} "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )

    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps(report, indent=2))
        print(f"  -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
