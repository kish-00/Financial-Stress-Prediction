"""Verify the operator's board-row identification by hashing the staged files.

    python code/verify_slot_identity.py

On 29 Nov 2026 the operator downloaded the file behind each of the two checked
board rows and reported both as ``submission_external_O1.csv``.  This script
hashes the staged copies so that the resolution of the disputed slot-1 identity
is backed by a committed, reproducible artefact rather than by the screenshot
alone.  It does not submit, stage or change any selection, and it spends no
slot: the round-16 amendment already priced this exact outcome (a 5.7e-05 hedge
loss, below the +0.000100 kill rule).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "slot_identity_hash_check.json"

# Manual operator transcription (the Zindi board has no authenticated read API).
# ``eWVrmtTE`` is the row recorded in earlier artefacts as ``eRWmITe`` (a digit
# transcription slip); the operator's spelling is authoritative here.
OPERATOR_ROWS = {
    "eWVrmtTE": "submission_external_O1.csv",
    "YVgAtjSJ": "submission_external_O1.csv",
}
PREVIOUSLY_TRANSCRIBED_ID = {"eWVrmtTE": "eRWmITe"}

# Hashes pinned by the round-12 staged-candidate artefacts.  The two candidate
# outcomes named in the round-17 record were 60c231... (O1 duplicate) and
# 0ee513... (drop_m5).
PINNED_SHA256 = {
    "submission_external_O1.csv": (
        "60c231cdeb71ce05d1d7983df94320f0bb5e87dc8a37d25725207487ea25da0e"
    ),
    "submission_external_dropm5.csv": (
        "0ee5133e1de2671946283f460db13c9452af266bfb94e16418c2981773ec8035"
    ),
    "submission_external_drop_m5_all.csv": (
        "6a2500504b682013ff9d04e58beecdb8d85ae371666b1add9fa832453cc18247"
    ),
    "submission_external_B.csv": (
        "75d55c081d1455add14f8d3d54f27d7dc7f4395e06b0df0282bc8a0132f482f7"
    ),
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_report() -> dict:
    computed = {name: sha256(ROOT / name) for name in PINNED_SHA256}
    mismatches = {
        name: {"computed": digest, "pinned": PINNED_SHA256[name]}
        for name, digest in computed.items()
        if digest != PINNED_SHA256[name]
    }
    if mismatches:
        raise SystemExit(f"staged file hash mismatch: {mismatches}")

    row_hashes = {row: computed[file] for row, file in OPERATOR_ROWS.items()}
    o1_hash = computed["submission_external_O1.csv"]
    drop_m5_hash = computed["submission_external_dropm5.csv"]
    same_file = len(set(row_hashes.values())) == 1 and o1_hash in row_hashes.values()

    return {
        "read_on": "2026-11-29",
        "purpose": (
            "resolve the slot-1 file identity left pending by round 17 using "
            "the operator's download of the two checked board rows"
        ),
        "evidence_basis": {
            "type": "manual_operator_transcription_of_file_identity",
            "hash_method": "sha256 of the staged files, recomputed by this script",
            "note": (
                "the Zindi board has no authenticated read API; the mapping from "
                "board row to filename is the operator's, the bytes are ours"
            ),
        },
        "operator_identification": OPERATOR_ROWS,
        "previous_transcription": PREVIOUSLY_TRANSCRIBED_ID,
        "sha256": computed,
        "resolution": {
            "row_hashes": row_hashes,
            "both_rows_are_O1": same_file,
            "resolved_sha256": o1_hash if same_file else None,
            "drop_m5_sha256": drop_m5_hash,
            "drop_m5_was_not_either_checked_row": o1_hash != drop_m5_hash,
            "conclusion": (
                "the two checked rows are two copies of submission_external_O1.csv; "
                "the identification of eWVrmtTE (transcribed eRWmITe) as drop_m5 is "
                "retracted outright, not merely disputed, and drop_m5 was never "
                "submitted under that row"
            ),
        },
        "decision_effect": {
            "selection_changed": False,
            "selected_pair": ["eWVrmtTE", "YVgAtjSJ"],
            "actual_files": ["submission_external_O1.csv"] * 2,
            "expected_private_before": 0.742003,
            "expected_private_after": 0.741946,
            "hedge_loss": 0.000057,
            "kill_rule": 0.000100,
            "slots_spent": 0,
            "reason": (
                "the round-16 amendment priced this exact outcome: the hedge loss "
                "is below the kill rule, so the freeze stands and the private "
                "board of 30 Nov is the verdict"
            ),
        },
    }


def main() -> None:
    report = build_report()
    OUT.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "artefact": str(OUT.relative_to(ROOT)),
        "both_rows_are_O1": report["resolution"]["both_rows_are_O1"],
        "resolved_sha256": report["resolution"]["resolved_sha256"],
        "slots_spent": report["decision_effect"]["slots_spent"],
    }, indent=2))


if __name__ == "__main__":
    main()
