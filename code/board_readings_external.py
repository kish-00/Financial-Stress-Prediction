"""Record confirmed board readings for the pinned external candidates.

Board readings are manual, exact transcriptions from the board because the
current Zindi API returns 404 anonymously for this edition.  This script keeps
them reproducible: the source candidate set comes from the committed staged
manifest, and every reading is bound to its staged filename, SHA-256, and
unique board ID before the slot-2 gate may interpret it.

Fill in ``READINGS`` after each confirmed reading, then rerun

    python code/board_readings_external.py

before running the slot-2 decision.  Do not interpret a reading as board
evidence until it is transcribed here and matched to a staged file.

Writing is two-phase.  Generate a candidate artefact with
``_run(candidate_out=...)`` (or ``--candidate-out``), inspect its bytes, update
``EV.BOARD_READINGS_SHA256`` with the candidate digest, and only then run the
default path, which regenerates the canonical artefact and rejects a digest
that does not match the independently pinned value.  The canonical file is
byte-for-byte identical to the accepted candidate and is never replaced by a
digest that differs from its pin.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
import ship_gate as SG
import stage_external_candidates as SEC

OUT = SEC.P.OUT_DIR / EV.BOARD_READINGS_FILE
MANIFEST = SEC.P.OUT_DIR / EV.MANIFEST_FILE

# These are the 27 Nov readings already committed for round 11/12; the
# structural candidate is the private slot-1 reference for the external batch.
# Board values are manual operator transcriptions because this edition's
# anonymous API returns 404.  The committed round-11 artefact independently
# records the original KRXU3enZ score; no unsupported duplicate-reproduction
# assertion is used as a control.
BASELINE = {
    "file": SEC.CURRENT_FILE,
    "board_public": SG.EXTERNAL_SLOT1_PUBLIC_SCORE,
    "board_id": SG.EXTERNAL_SLOT1_BOARD_ID,
    "original_board_id": SG.EXTERNAL_SLOT1_ORIGINAL_BOARD_ID,
}

EVIDENCE_BASIS = {
    "type": "manual_operator_transcription",
    "platform_api_receipts_committed": False,
}

# Add ``{name: {"file": ..., "board_id": ..., "public_score": ...}}`` entries
# only after the board returns the corresponding staged file.  Each entry is a
# manual operator transcription; unsupported duplicate-reproduction claims are
# intentionally not stored.
READINGS: dict[str, dict] = {
    "drop_m5_all": {
        "file": "submission_external_drop_m5_all.csv",
        "board_id": "7m1qVWr9",
        "public_score": 0.744668836,
    },
    "B": {
        "file": "submission_external_B.csv",
        "board_id": "TBtBEFBP",
        "public_score": 0.744692265,
    },
    "O1": {
        "file": "submission_external_O1.csv",
        "board_id": "YVgAtjSJ",
        "public_score": 0.744792747,
    },
}


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _load_round11_readings() -> dict:
    """Load the committed round-11 board evidence after verifying its pin.

    The slot-1 baseline is round-11 evidence: this function reads that
    artefact and rejects anything whose digest is not independently pinned in
    ``code/external_candidate_evidence.py``.
    """
    path = SEC.P.OUT_DIR / SEC.CURRENT_BOARD_READINGS
    _require_file(path, "round-11 board readings")
    actual_sha = EV.sha256_file(path)
    if actual_sha != EV.CURRENT_BOARD_READINGS_SHA256:
        raise ValueError(
            "round-11 board readings SHA-256 does not match the independently "
            f"pinned value; expected {EV.CURRENT_BOARD_READINGS_SHA256}, got "
            f"{actual_sha}"
        )
    readings = json.loads(path.read_text())
    if not isinstance(readings, dict) or not isinstance(
        readings.get("readings"), dict
    ):
        raise ValueError("round-11 board readings have an unexpected format")
    return readings


def _submitted_metadata(candidates: dict) -> dict:
    """Derive the submitted/confirmed counts instead of hard-coding them."""
    submitted = sorted(candidates)
    return {
        "submitted_candidates": submitted,
        "submitted_count": len(submitted),
        "confirmed_count": len(READINGS),
        "transcription_pending": [
            name for name in submitted if name not in READINGS
        ],
    }


def _run(candidate_out: Path | None = None) -> int:
    _require_file(MANIFEST, "external manifest")
    manifest = json.loads(MANIFEST.read_text())
    manifest_sha = EV.sha256_file(MANIFEST)
    if manifest_sha != EV.MANIFEST_SHA256:
        raise ValueError(
            "external manifest SHA-256 does not match the independently pinned "
            f"value; expected {EV.MANIFEST_SHA256}, got {manifest_sha}"
        )
    candidates = {row["name"]: row for row in manifest["candidates"]}
    unknown = sorted(set(READINGS) - set(candidates))
    if unknown:
        raise KeyError(f"readings for unknown candidates: {unknown}")

    # The board artefact binds the durable slot-2 policy, so the policy must
    # exist and match its own pin before the binding can be emitted.
    EV.load_slot2_policy()

    current = manifest["current"]
    original_readings = _load_round11_readings()
    original = original_readings["readings"]["structural_alone"]
    round11_evidence_ok = bool(
        original.get("board_id") == BASELINE["original_board_id"]
        and float(original["public_score"]) == float(BASELINE["board_public"])
        and original_readings.get("control_passes") is True
    )
    if not round11_evidence_ok:
        raise ValueError(
            "the committed round-11 board reading or its format control did "
            "not match the slot-1 baseline"
        )

    if current.get("file") != BASELINE["file"]:
        raise ValueError(
            f"manifest current file {current.get('file')!r} does not match "
            f"the board baseline {BASELINE['file']!r}"
        )
    if float(current["public_score"]) != float(BASELINE["board_public"]):
        raise ValueError("manifest current score does not match the board baseline")
    current_path = SEC.P.ROOT / BASELINE["file"]
    _require_file(current_path, "private slot-1 submission")
    current_sha = EV.sha256_file(current_path)
    if current_sha != SG.EXTERNAL_SLOT1_SHA256:
        raise ValueError(
            f"private slot-1 SHA-256 mismatch; expected "
            f"{SG.EXTERNAL_SLOT1_SHA256}, got {current_sha}"
        )
    if current.get("sha256") != current_sha:
        raise ValueError("manifest slot-1 SHA-256 does not match the file")

    used_ids = {BASELINE["board_id"], BASELINE["original_board_id"]}
    for name, reading in READINGS.items():
        row = candidates[name]
        staged_file = row["staged_file"]
        if reading.get("file") != staged_file:
            raise ValueError(
                f"{name}: reading file {reading.get('file')!r} does not match "
                f"staged file {staged_file!r}"
            )
        staged_path = SEC.P.ROOT / staged_file
        _require_file(staged_path, f"{name} staged submission")
        actual_sha = EV.sha256_file(staged_path)
        expected_sha = EV.STAGED_SHA256[name]
        if actual_sha != expected_sha:
            raise ValueError(
                f"{name}: staged SHA-256 mismatch; expected {expected_sha}, "
                f"got {actual_sha}"
            )
        if row.get("staged_sha256") != actual_sha:
            raise ValueError(f"{name}: manifest staged SHA-256 does not match file")

        board_id = reading.get("board_id")
        if not isinstance(board_id, str) or not board_id.strip():
            raise ValueError(f"{name}: reading is missing a board ID")
        if board_id in used_ids:
            raise ValueError(f"{name}: duplicate board ID {board_id!r}")
        used_ids.add(board_id)

        score = float(reading["public_score"])
        if not 0.0 < score < 1.0:
            raise ValueError(f"{name}: invalid public score {score}")
        reading["public_score"] = score
        reading["staged_sha256"] = actual_sha

    baseline = {
        **BASELINE,
        "staged_sha256": current_sha,
    }
    board = {
        "read_on": "2026-11-27",
        "source_manifest": str(MANIFEST.relative_to(SEC.P.ROOT)),
        "source_manifest_sha256": manifest_sha,
        "evidence_basis": EVIDENCE_BASIS,
        "baseline_public": BASELINE["board_public"],
        "baseline": baseline,
        "baseline_evidence": {
            "source_board_readings": (
                f"outputs/{SEC.CURRENT_BOARD_READINGS}"
            ),
            "source_board_readings_sha256": (
                EV.CURRENT_BOARD_READINGS_SHA256
            ),
            "original_board_id": BASELINE["original_board_id"],
            "original_public_score": BASELINE["board_public"],
        },
        "readings": READINGS,
        **_submitted_metadata(candidates),
        "decision_policy": EV.slot2_policy_binding(),
        "note": "readings are manual operator transcriptions, not API receipts. "
                "The drop_m5 submission was made and scored, but its exact "
                "score/ID image was lost when the session was resumed; the "
                "missing row cannot change the O1 promotion because O1 and B "
                "both clear the baseline and O1 passes their registered "
                "comparison",
    }
    payload = (json.dumps(board, indent=2) + "\n").encode()
    payload_sha = hashlib.sha256(payload).hexdigest()
    target = Path(candidate_out) if candidate_out is not None else OUT
    if candidate_out is None and payload_sha != EV.BOARD_READINGS_SHA256:
        raise ValueError(
            "generated board readings do not match the independently pinned "
            f"SHA-256; expected {EV.BOARD_READINGS_SHA256}, got {payload_sha}"
        )
    EV.atomic_write(target, payload)
    print(f"wrote {target}  (payload sha256 {payload_sha})")
    print(f"confirmed external readings: {len(READINGS)}")
    for name in sorted(candidates):
        score = READINGS.get(name, {}).get("public_score")
        if score is None:
            print(f"  {name}: not read")
        else:
            print(f"  {name}: {score:.9f}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidate-out", default=None,
        help="generate an inspectable candidate artefact instead of replacing "
             "the canonical board-reading file"
    )
    args = ap.parse_args()
    with EV.artifact_lock(exclusive=True):
        return _run(candidate_out=args.candidate_out)


if __name__ == "__main__":
    raise SystemExit(main())
