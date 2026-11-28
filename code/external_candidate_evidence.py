"""Pinned provenance contracts for the external candidates and round 13.

The four external prediction vectors, their supporting evidence reports, and
the competition-data identity are all tied to one immutable public commit:

    Izzytech254/Financial-Stress-Prediction@a8c5a355...

Round 13 adds two more reports from that same commit (the consolidated final
report and the N-batch report); their pins are independent of the round-12
candidate pins and are consumed only by `code/round13_evidence.py`.

This module owns the hashes, the durable slot-2 decision-policy pin, and the
small amount of report parsing shared by staging, the ship gate, and the
reproduction checker.  The ship gate remains the owner of the decision rule;
this module only answers "is this evidence the pinned evidence?".
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - this repository's supported host is Linux
    fcntl = None

REPOSITORY = "Izzytech254/Financial-Stress-Prediction"
COMMIT = "a8c5a355c947aab777a029be303b7192a44541f3"
RAW_BASE = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/"

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = (
    REPO_ROOT / "outputs" / "external_raw" / "izzytech254_a8c5a35"
)

# Staging, board-transcription updates, and gate reads share one repository
# lock.  The lock file is deliberately ignored by git; it contains no data.
ARTIFACT_LOCK_FILE = ".external_candidates.lock"
TRANSACTION_JOURNAL_FILE = ".external_candidates.transaction.json"
ARTIFACT_LOCK_PATH = REPO_ROOT / ARTIFACT_LOCK_FILE
TRANSACTION_JOURNAL_PATH = REPO_ROOT / TRANSACTION_JOURNAL_FILE

# Canonical artefacts replaced by ``atomic_write`` are shared evidence and must
# stay group-readable and group-writable, not ``mkstemp``'s private 0600.
ARTIFACT_FILE_MODE = 0o664

REPORT_FILES = {
    "drop_m5": "reports/v6_residual_dropm5.json",
    "drop_m5_all": "reports/v9_drop_m5_all_s50.json",
    "B": "reports/baseline_verification.json",
    "O1": "reports/submission_candidates_O.json",
}

REPORT_SHA256 = {
    "drop_m5": "b7af3493f262453faef40518178607b31bf6c0db8421792febc01ecd45f96384",
    "drop_m5_all": "abc52193b1f4587e170b7fd6f866e78ada2cf384214ecc24c1fac4f54cf452ff",
    "B": "96597c70d6e0cc802620a5a41a4c12d8369737121f5a7548439638383c516294",
    "O1": "b4f47436e1ca207f8bce47ddd75bd41ba0e3181b8e21eb632495c0efc2dd8437",
}

README_FILE = "README.md"
README_SHA256 = "5400d9330782f172cb50a883b9f3d66f754e3c9e5fbb3f244cdbe09810a718d0"

# Round 13 uses one additional report from the same immutable commit: the
# repository's consolidated final report.  It is the source for the public
# outcomes of the F/O submission batches and therefore for the OOF-to-board
# transfer table.  Pinning it separately keeps the round-13 evidence bound to
# exact bytes without changing any round-12 candidate pin.
ROUND13_FINAL_REPORT_FILE = "reports/FINAL_REPORT.md"
ROUND13_FINAL_REPORT_SHA256 = (
    "eff78104ff03f41e8052ad8123fddf29d582a29668dc848deed4b0ddaecc2526"
)
ROUND13_N_REPORT_FILE = "reports/submission_candidates_N.json"
ROUND13_N_REPORT_SHA256 = (
    "ee653f8c3221323685b90bc688577d65fec5aca7b2f5ce4113732e6123e50a70"
)

# The remaining batch reports back the exact frozen-CV deltas used by the
# round-13 transfer table.  Each file is pinned independently before use.
ROUND13_TRANSFER_REPORTS = {
    "E": (
        "reports/submission_candidates_E.json",
        "08b450a089cce879eff1271c54925742795383cfcf1c16a8d3b2ccf1e1e522bc",
    ),
    "F": (
        "reports/submission_candidates_F.json",
        "7118475c6d068685d388519167af940621c82372154a0fea5cb66f75b6602846",
    ),
    "G": (
        "reports/submission_candidates_G.json",
        "b247420547b951f538e29b718ba712b514fb53e7f5cecc8f9562eae51cb8a460",
    ),
    "H": (
        "reports/submission_candidates_H.json",
        "8b17b7c859634d0eb5514f55387fc04714390dd38ad1776945fd66063391a922",
    ),
    "I": (
        "reports/submission_candidates_I.json",
        "f1a11135dd781139147fe589dec8893854cc59c2d12e82f864f918dbb52ccd7a",
    ),
    "K": (
        "reports/submission_candidates_K.json",
        "256710b4b4e4589c628d5a9a659aa25714371c511e1ca1ce75509bb8b4b96262",
    ),
    "L": (
        "reports/submission_candidates_L.json",
        "afd8c66ff45843b9d7f44ad6e169c2e241d8f52eae6284b05bd6e21c46ee945c",
    ),
    "M": (
        "reports/submission_candidates_M.json",
        "979e2351660384a6de4d9990cfc7417c5ca0b470c7dd1a62d399c06f7effb8ba",
    ),
}

SOURCE_FILES = {
    "drop_m5": "submission_v6_residual_dropm5.csv",
    "drop_m5_all": "submission_v9_drop_m5_all_s50.csv",
    "B": "submission_B.csv",
    "O1": "submission_O1.csv",
}

SOURCE_SHA256 = {
    "drop_m5": "31e845bb7c49b004186a49207e487f4ef449b911d8bd656e897c57d6e1a3aa7e",
    "drop_m5_all": "ae54b2cb49dbaf353dc66fe9301a897b9cbf139e9c83e393cb330034631e5730",
    "B": "5278fb77528a3701f733cef622b2c19c4df04d4321b893d1e581a98909ff4a2c",
    "O1": "6e6055c885405f1111142f839a06c20b5c44fe95cbf97dd0e27d59da421b2294",
}

# The registered batch is closed.  Downstream gates must reject an added,
# removed, or renamed candidate rather than silently changing the decision.
CANDIDATE_NAMES = tuple(SOURCE_FILES)

# Canonical artefacts are pinned independently of any manifest or board JSON.
# The board reading binds its manifest digest, while these constants prevent a
# self-certified manifest from redirecting the gate to another metrics file or
# raw archive.
MANIFEST_FILE = "external_candidates_izzytech254_a8c5a35.json"
MANIFEST_SHA256 = (
    "90b2604f168940342ed4307bda4c41c296cf9a793a459007c6e90307502ff163"
)
BOARD_READINGS_FILE = "board_readings_external_a8c5a35.json"
BOARD_READINGS_SHA256 = (
    "2df4b232aa2c7c97b76d4e4149e01a964994635b4fee8556f8f323a127526676"
)
RAW_ARCHIVE_FILE = "external_izzytech254_a8c5a35_raw.npz"
RAW_ARCHIVE_SHA256 = (
    "1325076bda1fd5403ea18fa6663c38a7b03e9fdd229e6712de1b7948460135d2"
)
REPRODUCTION_FILE = "reproduction_struct_lgb_external_dropm5_s50.json"
REPRODUCTION_SHA256 = (
    "57a10be3bc52801ed3cab77c7adc848ad7ba2e44d1e97a6f4edb76710fd2d953"
)
REPRODUCTION_LOCAL_NPZ_FILE = "cv_struct_lgb_external_dropm5_s50.npz"
REPRODUCTION_LOCAL_NPZ_SHA256 = (
    "02e0c06b9d7b869e0daa1659552beaf9057fe61fac9fe289413424fa1ff48e76"
)
REPRODUCTION_LOCAL_METRICS_FILE = (
    "metrics_struct_lgb_external_dropm5_s50.json"
)
REPRODUCTION_LOCAL_METRICS_SHA256 = (
    "d6606cf6d260a03c00252e68d9c5114e99344cc79279a0486a158d1ed4a5cde5"
)

# The slot-2 decision rule is durable evidence, not only an in-memory code
# constant.  This policy was finalised after the board readings, so it makes no
# claim that a digest was durably committed before those readings; it instead
# discloses that limitation and binds the rule actually used by the gate.
SLOT2_POLICY_FILE = "external_slot2_policy_a8c5a35.json"
SLOT2_POLICY_SHA256 = (
    "0a9b3745a0ef14fe78c63b9f9a10fa66bbdbc5a379afdf041735a25992e664b5"
)
SLOT2_POLICY_ID = "round12_external_slot2_a8c5a35"
SLOT2_SELECTION_ORDER = ("O1", "B", "drop_m5", "drop_m5_all")
SLOT2_BOARD_SUBMISSION_ORDER = ("drop_m5", "drop_m5_all", "O1", "B")
SLOT2_O1_MIN_BOARD_GAIN_OVER_B = 0.000050

# The policy artefact is durable evidence for the rule the gate applied, but it
# was finalized *after* the board readings.  The registration block therefore
# discloses that timing instead of claiming an advance receipt.
SLOT2_POLICY_REGISTRATION = {
    "pre_reading_durable_receipt_committed": False,
    "durable_artifact_finalized_after_board_readings": True,
}

CURRENT_METRICS_FILE = "metrics_struct_lgb_pub_s20.json"
CURRENT_METRICS_SHA256 = (
    "6169f9d3f27830d36c686288cb3715db6f997fc8bf634b6a9c00d06787093097"
)
CURRENT_BOARD_READINGS_FILE = "board_readings_r11.json"
CURRENT_BOARD_READINGS_SHA256 = (
    "4c0c7fc7aa4e3e2695042ab61152f7db35c6686874555240876ffde99d7b9fe0"
)

# The staged files are the board-facing bytes.  These hashes bind each board
# reading to the exact file that was submitted, independently of the mutable
# manifest.
STAGED_FILES = {
    "drop_m5": "submission_external_dropm5.csv",
    "drop_m5_all": "submission_external_drop_m5_all.csv",
    "B": "submission_external_B.csv",
    "O1": "submission_external_O1.csv",
}

STAGED_SHA256 = {
    "drop_m5": "0ee5133e1de2671946283f460db13c9452af266bfb94e16418c2981773ec8035",
    "drop_m5_all": "6a2500504b682013ff9d04e58beecdb8d85ae371666b1add9fa832453cc18247",
    "B": "75d55c081d1455add14f8d3d54f27d7dc7f4395e06b0df0282bc8a0132f482f7",
    "O1": "60c231cdeb71ce05d1d7983df94320f0bb5e87dc8a37d25725207487ea25da0e",
}

# These are the hashes recorded by the pinned repository's
# reports/baseline_verification.json.  They bind the external vectors to the
# exact Train/Test/Sample files against which they were produced.
DATA_SHA256 = {
    "train": "d7b5f10e7f7855644337ad2a8f460f8581596ffc787b0a1e11944bf7ed46f185",
    "test": "d77a87cd19d06e364cad49404fdd1f60172d35812e6572ffbaf774e8fc0200a6",
    "sample": "abe8491a7a01fb2567632589ed2633db62352d4711de29a911fff0c26db45535",
}

EXPECTED_DROP_M5_DEPOSIT_COLUMNS = (
    "m5_deposit_volume",
    "m5_deposit_total_value",
    "m5_deposit_highest_amount",
    "m5_deposit_agents",
)

EXPECTED_CONFIGS = (
    {},
    {"max_depth": 4, "num_leaves": 15},
    {"min_data_in_leaf": 100},
    {"learning_rate": 0.01},
    {"learning_rate": 0.05},
)

# Public readings quoted by the pinned repository.  The README itself is
# hash-pinned below, so these values are source-derived rather than free-form
# local constants.
README_REPORTED_PUBLIC = {
    "drop_m5": 0.744632428,
    "drop_m5_all": 0.744671189,
}


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, payload: bytes) -> None:
    """Replace one repository file atomically and durably.

    ``tempfile.mkstemp`` deliberately creates the temporary file with mode
    ``0600``.  These artefacts are shared repository evidence, so the mode is
    reset to the repository's group-readable/group-writable convention *before*
    the rename; the rename preserves the temporary file's mode, so the replaced
    artefact never inherits ``mkstemp``'s private mode.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fchmod(handle.fileno(), ARTIFACT_FILE_MODE)
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def artifact_lock(exclusive: bool = True):
    """Serialize external-candidate artefact updates and reads."""
    if fcntl is None:
        raise RuntimeError(
            "interprocess artefact locking requires fcntl on this host"
        )
    ARTIFACT_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ARTIFACT_LOCK_PATH.open("a+b") as handle:
        operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(handle.fileno(), operation)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def report_path(name: str) -> Path:
    if name not in REPORT_FILES:
        raise KeyError(f"unknown external candidate {name!r}")
    return CACHE_ROOT / REPORT_FILES[name]


def report_url(name: str) -> str:
    return RAW_BASE + REPORT_FILES[name]


def readme_path() -> Path:
    return CACHE_ROOT / README_FILE


def round13_final_report_path() -> Path:
    """The pinned consolidated report used by the round-13 transfer audit."""
    return CACHE_ROOT / ROUND13_FINAL_REPORT_FILE


def load_round13_final_report() -> str:
    """Load the round-13 consolidated report after verifying its digest."""
    path = round13_final_report_path()
    if not path.exists():
        raise FileNotFoundError(f"missing pinned final report: {path}")
    digest = sha256_file(path)
    if digest != ROUND13_FINAL_REPORT_SHA256:
        raise ValueError(
            f"round-13 final report SHA-256 mismatch; expected "
            f"{ROUND13_FINAL_REPORT_SHA256}, got {digest}"
        )
    return path.read_text()


def load_round13_n_report() -> dict:
    """Load the pinned N-batch report used for exact N1/N2 OOF deltas."""
    path = CACHE_ROOT / ROUND13_N_REPORT_FILE
    if not path.exists():
        raise FileNotFoundError(f"missing pinned N report: {path}")
    digest = sha256_file(path)
    if digest != ROUND13_N_REPORT_SHA256:
        raise ValueError(
            f"round-13 N report SHA-256 mismatch; expected "
            f"{ROUND13_N_REPORT_SHA256}, got {digest}"
        )
    return json.loads(path.read_text())


def load_round13_transfer_report(batch: str) -> dict:
    """Load one pinned batch report behind the round-13 transfer table."""
    if batch not in ROUND13_TRANSFER_REPORTS:
        raise KeyError(f"unknown round-13 transfer batch {batch!r}")
    file_name, expected = ROUND13_TRANSFER_REPORTS[batch]
    path = CACHE_ROOT / file_name
    if not path.exists():
        raise FileNotFoundError(f"missing pinned {batch} report: {path}")
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(
            f"round-13 {batch} report SHA-256 mismatch; expected "
            f"{expected}, got {digest}"
        )
    return json.loads(path.read_text())


def _validate_report(name: str, report: dict) -> None:
    if name in {"drop_m5", "drop_m5_all"}:
        if tuple(report.get("configs", ())) != EXPECTED_CONFIGS:
            raise ValueError(f"{name}: pinned LightGBM configuration mismatch")
        if tuple(report.get("seeds", ())) != tuple(
            (909, 11, 22, 33, 44) + tuple(range(1001, 1046))
        ):
            raise ValueError(f"{name}: pinned seed list mismatch")

    if name == "drop_m5":
        if tuple(report.get("drop_cols", ())) != EXPECTED_DROP_M5_DEPOSIT_COLUMNS:
            raise ValueError(
                "drop_m5 evidence report does not contain the exact four "
                "m5_deposit_* columns"
            )

    if name == "B":
        if report.get("selected") != "submission_B.csv":
            raise ValueError("B evidence report selects a different submission")
        if not all(report.get("checks", {}).values()):
            raise ValueError("B evidence report contains a failed check")
        if report.get("submission_sha256") != (
            "5278fb77528a3701f733cef622b2c19c4df04d4321b893d1e581a98909ff4a2c"
        ):
            raise ValueError("B evidence report has an unexpected source hash")
        raw_sha256 = report.get("raw_sha256", {})
        if any(raw_sha256.get(name) != expected for name, expected in DATA_SHA256.items()):
            raise ValueError("B evidence report has unexpected competition-data hashes")

    if name == "O1":
        candidates = [
            row for row in report.get("candidates", [])
            if row.get("name") == "O1"
        ]
        if len(candidates) != 1:
            raise ValueError("O1 evidence report must contain exactly one O1 row")
        if candidates[0].get("sha256") != (
            "6e6055c885405f1111142f839a06c20b5c44fe95cbf97dd0e27d59da421b2294"
        ):
            raise ValueError("O1 evidence report has an unexpected source hash")


def load_report(name: str) -> dict:
    """Load one cached evidence report after verifying its pinned SHA-256."""
    path = report_path(name)
    if not path.exists():
        raise FileNotFoundError(f"missing pinned evidence report: {path}")
    digest = sha256_file(path)
    expected = REPORT_SHA256[name]
    if digest != expected:
        raise ValueError(
            f"{name}: evidence report SHA-256 mismatch; expected {expected}, "
            f"got {digest}"
        )
    report = json.loads(path.read_text())
    _validate_report(name, report)
    return report


def load_readme() -> str:
    """Load the pinned repository README after verifying its SHA-256."""
    path = readme_path()
    if not path.exists():
        raise FileNotFoundError(f"missing pinned repository README: {path}")
    digest = sha256_file(path)
    if digest != README_SHA256:
        raise ValueError(
            f"repository README SHA-256 mismatch; expected {README_SHA256}, "
            f"got {digest}"
        )
    text = path.read_text()
    for name, score in README_REPORTED_PUBLIC.items():
        if f"`{score:.9f}`" not in text:
            raise ValueError(f"pinned README does not contain {name}'s public score")
    return text


def values_for_candidate(name: str, report: dict) -> dict:
    """Extract the decision-relevant values from one pinned report."""
    if name == "drop_m5":
        values = report["validation"]["residual"]
        return {
            "oof_proxy": float(values["composite"]),
            "oof_logloss": float(values["log_loss"]),
            "oof_auc": float(values["auc"]),
            "reported_public": README_REPORTED_PUBLIC[name],
        }

    if name == "drop_m5_all":
        values = report["validation"]
        return {
            "oof_proxy": float(values["composite"]),
            "oof_logloss": float(values["log_loss"]),
            "oof_auc": float(values["auc"]),
            "reported_public": README_REPORTED_PUBLIC[name],
        }

    if name == "B":
        values = report["oof"]
        return {
            "oof_proxy": float(values["proxy"]),
            "oof_logloss": float(values["log_loss"]),
            "oof_auc": float(values["auc"]),
            "reported_public": float(report["public"]["score"]),
        }

    if name == "O1":
        candidates = [
            row for row in report.get("candidates", [])
            if row.get("name") == "O1"
        ]
        if len(candidates) != 1:
            raise ValueError("O1 evidence report must contain exactly one O1 row")
        values = candidates[0]
        return {
            "oof_proxy": float(values["oof_proxy"]),
            "oof_logloss": float(values["oof_log_loss"]),
            "oof_auc": float(values["oof_auc"]),
            "reported_public": float(report["public_best_metrics"]["score"]),
            "local_evidence_vs_B": {
                "proxy": float(values["oof_delta_vs_B"]),
                "logloss_gain": float(-values["oof_log_loss_delta_vs_B"]),
                "auc_gain": float(values["oof_auc_delta_vs_B"]),
                "date3_delta": float(values["oof_date3_delta_vs_B"]),
            },
        }

    raise KeyError(f"unknown external candidate {name!r}")


def canonical_artifact_paths() -> dict[str, Path]:
    """Every committed evidence file whose bytes are independently pinned."""
    return {
        "manifest": REPO_ROOT / "outputs" / MANIFEST_FILE,
        "slot2_policy": REPO_ROOT / "outputs" / SLOT2_POLICY_FILE,
        "board_readings": REPO_ROOT / "outputs" / BOARD_READINGS_FILE,
        "raw_archive": REPO_ROOT / "outputs" / RAW_ARCHIVE_FILE,
        "reproduction": REPO_ROOT / "outputs" / REPRODUCTION_FILE,
        "reproduction_local_npz": (
            REPO_ROOT / "outputs" / REPRODUCTION_LOCAL_NPZ_FILE
        ),
        "reproduction_local_metrics": (
            REPO_ROOT / "outputs" / REPRODUCTION_LOCAL_METRICS_FILE
        ),
        "current_metrics": REPO_ROOT / "outputs" / CURRENT_METRICS_FILE,
        "current_board_readings": (
            REPO_ROOT / "outputs" / CURRENT_BOARD_READINGS_FILE
        ),
    }


def assert_not_other_canonical(target: Path, owner: str) -> None:
    """Reject a write aimed at a *different* piece of pinned evidence.

    Each writer legitimately replaces exactly one named artefact.  This guard
    stops a mistyped or careless ``--out`` from silently replacing another
    artefact whose bytes are independently pinned: the pins would fail closed,
    but only after the evidence had already been destroyed.  ``owner`` names the
    artefact this writer is allowed to replace.
    """
    target = Path(target).resolve()
    for label, canonical in canonical_artifact_paths().items():
        if label == owner or target != canonical:
            continue
        raise ValueError(
            f"{target} is the pinned {label} artefact, which this writer does "
            f"not own; refusing to replace it (this writer owns {owner})"
        )


def slot2_policy_path() -> Path:
    """The committed, hash-pinned durable slot-2 decision-policy artefact."""
    return REPO_ROOT / "outputs" / SLOT2_POLICY_FILE


def load_slot2_policy() -> dict:
    """Load the durable slot-2 policy after verifying its pinned SHA-256.

    The payload is generated by ``code/ship_gate.py`` (the owner of the
    decision rule); this function only answers "is this the pinned policy?".
    """
    path = slot2_policy_path()
    if not path.exists():
        raise FileNotFoundError(f"missing durable slot-2 policy: {path}")
    digest = sha256_file(path)
    if digest != SLOT2_POLICY_SHA256:
        raise ValueError(
            f"durable slot-2 policy SHA-256 mismatch; expected "
            f"{SLOT2_POLICY_SHA256}, got {digest}"
        )
    policy = json.loads(path.read_text())
    if policy.get("policy_id") != SLOT2_POLICY_ID:
        raise ValueError("durable slot-2 policy names an unexpected policy ID")
    if policy.get("o1_over_b_min_board_gain") != SLOT2_O1_MIN_BOARD_GAIN_OVER_B:
        raise ValueError(
            "durable slot-2 policy disagrees with the pinned O1-over-B cutoff"
        )
    if list(policy.get("selection_order", ())) != list(SLOT2_SELECTION_ORDER):
        raise ValueError("durable slot-2 policy disagrees with the pinned order")
    if list(policy.get("board_submission_order", ())) != list(
        SLOT2_BOARD_SUBMISSION_ORDER
    ):
        raise ValueError(
            "durable slot-2 policy disagrees with the pinned submission order"
        )
    registration = policy.get("registration")
    if registration != SLOT2_POLICY_REGISTRATION:
        raise ValueError(
            "durable slot-2 policy registration block does not match the "
            "pinned disclosure"
        )
    return policy


def slot2_policy_binding() -> dict:
    """The compact policy binding embedded in every downstream artefact."""
    return {
        "file": f"outputs/{SLOT2_POLICY_FILE}",
        "policy_id": SLOT2_POLICY_ID,
        "sha256": SLOT2_POLICY_SHA256,
        "selection_order": list(SLOT2_SELECTION_ORDER),
        "board_submission_order": list(SLOT2_BOARD_SUBMISSION_ORDER),
        "o1_over_b_min_board_gain": SLOT2_O1_MIN_BOARD_GAIN_OVER_B,
    }


def _close(left: float, right: float, tolerance: float = 1e-12) -> bool:
    return math.isclose(
        float(left), float(right), rel_tol=0.0, abs_tol=tolerance
    )


def assert_values_match(
    name: str, candidate: dict, expected: dict, tolerance: float = 1e-12
) -> None:
    """Require a manifest row to agree with its pinned evidence report."""
    for field in ("oof_proxy", "oof_logloss", "oof_auc", "reported_public"):
        if field not in candidate or not _close(
            candidate[field], expected[field], tolerance
        ):
            raise ValueError(
                f"{name}: {field} does not match the pinned evidence report"
            )

    if "local_evidence_vs_B" in expected:
        actual = candidate.get("local_evidence_vs_B")
        if not isinstance(actual, dict):
            raise ValueError(f"{name}: missing local_evidence_vs_B")
        for field, value in expected["local_evidence_vs_B"].items():
            if field not in actual or not _close(actual[field], value, tolerance):
                raise ValueError(
                    f"{name}: local_evidence_vs_B.{field} does not match the "
                    "pinned evidence report"
                )


def assert_data_hashes(actual: dict[str, str]) -> None:
    """Require the competition files to match the pinned external repository."""
    for name, expected in DATA_SHA256.items():
        if actual.get(name) != expected:
            raise ValueError(
                f"{name}: competition-data SHA-256 mismatch; expected "
                f"{expected}, got {actual.get(name)}"
            )


def assert_candidate_provenance(name: str, candidate: dict) -> None:
    """Require source and staged names/hashes to match the pinned contract."""
    expected = {
        "source_file": SOURCE_FILES[name],
        "source_sha256": SOURCE_SHA256[name],
        "staged_file": STAGED_FILES[name],
        "staged_sha256": STAGED_SHA256[name],
    }
    for field, value in expected.items():
        if candidate.get(field) != value:
            raise ValueError(
                f"{name}: {field} does not match the pinned provenance contract"
            )
