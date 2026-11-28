"""
Stage the pinned external public-recipe candidates as October board files.

The source is the public repository ``Izzytech254/Financial-Stress-Prediction``
at commit ``a8c5a355...``.  That repository reproduces the same structural
residual recipe, the published ``drop_m5``/``drop_m5_all`` variants, and a later
set of board-proven blend/calibration candidates.  This script does not tune
anything: it imports four hash-pinned vectors, preserves their raw values in a
committed provenance artefact, clips only at the staging layer exactly as
``code/stage_r11_submissions.py`` does, writes them through the local October
submission writer, and validates them with ``code/check_submission.py``.

Use it when preparing board probes, never after a board reading to search for
new candidates - the candidate set is pre-registered here.  Installation is
copy-backed and journaled so a failed rollback cannot delete the last copy of
an existing staged artefact.

    python code/stage_external_candidates.py --offline
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
import pipeline as P
import ship_gate as SG
from stage_r11_submissions import TAIL_CLIP

REPOSITORY = EV.REPOSITORY
COMMIT = EV.COMMIT
RAW_BASE = EV.RAW_BASE
RAW_DIR = EV.CACHE_ROOT
RAW_ARCHIVE = P.OUT_DIR / EV.RAW_ARCHIVE_FILE
MANIFEST_PATH = P.OUT_DIR / EV.MANIFEST_FILE
CURRENT_FILE = "submission_r11_structural_alone.csv"
CURRENT_METRICS = EV.CURRENT_METRICS_FILE
CURRENT_BOARD_READINGS = EV.CURRENT_BOARD_READINGS_FILE
CURRENT_PUBLIC_SCORE = 0.744623096

PinnedCandidate = dict

CANDIDATES: list[PinnedCandidate] = [
    {
        "name": "drop_m5",
        "source_file": EV.SOURCE_FILES["drop_m5"],
        "source_sha256": EV.SOURCE_SHA256["drop_m5"],
        "staged_file": EV.STAGED_FILES["drop_m5"],
        "mechanism": "published structural residual variant: remove the four "
                     "m5_deposit_* raw columns",
        "evidence_class": "published_recipe",
        "priority": 20,
        "reported_public_alternate": 0.744678,
        "reported_public_status": "repo_inconsistent",
        "private_analogue": {
            "source": "September runner-up: same four-column removal",
            "public_delta": 0.000053,
            "private_delta": 0.000054,
        },
    },
    {
        "name": "drop_m5_all",
        "source_file": EV.SOURCE_FILES["drop_m5_all"],
        "source_sha256": EV.SOURCE_SHA256["drop_m5_all"],
        "staged_file": EV.STAGED_FILES["drop_m5_all"],
        "mechanism": "published robustness variant: remove all 29 m5_* raw "
                     "columns",
        "evidence_class": "published_recipe",
        "priority": 10,
        "reported_public_status": "repo_reported",
        "private_analogue": None,
    },
    {
        "name": "B",
        "source_file": EV.SOURCE_FILES["B"],
        "source_sha256": EV.SOURCE_SHA256["B"],
        "staged_file": EV.STAGED_FILES["B"],
        "mechanism": "hash-verified equal-logit blend of two tuned LightGBM "
                     "runs: the clean fallback blend",
        "evidence_class": "clean_external_blend",
        "priority": 30,
        "reported_public_status": "repo_verified_public_read",
        "private_analogue": None,
    },
    {
        "name": "O1",
        "source_file": EV.SOURCE_FILES["O1"],
        "source_sha256": EV.SOURCE_SHA256["O1"],
        "staged_file": EV.STAGED_FILES["O1"],
        "mechanism": "public-feedback calibrated blend: 0.80 K2 + 0.20 "
                     "expanded logistic-interaction calibration",
        "evidence_class": "public_feedback_blend",
        "priority": 40,
        "reported_public_status": "repo_verified_public_read",
        "private_analogue": None,
    },
]

DENOMINATORS = tuple(SG.DEFAULT_NORMALIZATION_DENOMINATORS)
# Environment-independent decimal precision for the similarity diagnostics.
PEARSON_DECIMALS = 12


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return EV.sha256_file(path)


def _atomic_write(path: Path, payload: bytes) -> None:
    EV.atomic_write(path, payload)


def _fetch_or_read(relative_file: str, expected_sha256: str, destination: Path,
                   offline: bool, label: str) -> bytes:
    """Fetch or read a cached payload, verifying it before it can be cached."""
    if destination.exists():
        payload = destination.read_bytes()
        if sha256_bytes(payload) == expected_sha256:
            return payload
        if offline:
            raise RuntimeError(
                f"{label}: cached file SHA-256 mismatch; expected "
                f"{expected_sha256}, got {sha256_bytes(payload)}"
            )

    if offline:
        raise RuntimeError(f"offline mode requires a cached file: {destination}")

    url = RAW_BASE + relative_file
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
    except urllib.error.URLError as exc:
        raise RuntimeError(f"could not fetch {url}: {exc}") from exc
    digest = sha256_bytes(payload)
    if digest != expected_sha256:
        raise RuntimeError(
            f"{label}: source SHA-256 mismatch; expected {expected_sha256}, "
            f"got {digest}"
        )
    _atomic_write(destination, payload)
    return payload


def _validated_candidate(payload: bytes, sample: pd.DataFrame,
                         name: str) -> np.ndarray:
    """Validate the pinned raw board vector before clipping or staging."""
    frame = pd.read_csv(io.BytesIO(payload))
    if list(frame.columns) != P.SUBMISSION_COLUMNS:
        raise ValueError(
            f"{name}: expected columns {P.SUBMISSION_COLUMNS}, "
            f"got {list(frame.columns)}"
        )
    if len(frame) != len(sample):
        raise ValueError(
            f"{name}: expected {len(sample)} rows, got {len(frame)}"
        )
    if not np.array_equal(frame["ID"].to_numpy(), sample["ID"].to_numpy()):
        raise ValueError(f"{name}: ID order differs from SampleSubmission.csv")
    if frame["ID"].duplicated().any():
        raise ValueError(f"{name}: duplicate IDs")

    target = frame["Target"].to_numpy(dtype=np.float64)
    if not np.isfinite(target).all():
        raise ValueError(f"{name}: non-finite probabilities")
    if not ((target > 0.0).all() and (target < 1.0).all()):
        raise ValueError(f"{name}: probabilities must be strictly inside (0, 1)")
    if float(target.min()) == float(target.max()):
        raise ValueError(f"{name}: degenerate prediction column")
    return target


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=np.float64), TAIL_CLIP, 1.0 - TAIL_CLIP)


def _similarity(candidate: np.ndarray, current: np.ndarray) -> dict:
    # BLAS implementations can differ by one ULP in this correlation, so the
    # diagnostic is rounded to a fixed number of decimals: the committed
    # manifest bytes must be reproducible across Python/BLAS environments.
    return {
        "pearson": float(
            round(float(np.corrcoef(candidate, current)[0, 1]), PEARSON_DECIMALS)
        ),
        "mad": float(np.mean(np.abs(candidate - current))),
        "max_abs": float(np.max(np.abs(candidate - current))),
    }


def _stats(values: np.ndarray) -> dict:
    return {
        "mean": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def _normalized_delta(current: dict, candidate: PinnedCandidate) -> dict:
    """The candidate's OOF gain under every registered platform denominator."""
    return {
        str(denominator): float(
            SG.normalized_board_score(
                candidate["oof_logloss"], candidate["oof_auc"], denominator
            )
            - SG.normalized_board_score(
                current["oof_logloss"], current["oof_auc"], denominator
            )
        )
        for denominator in DENOMINATORS
    }


def _write_transaction_journal(path: Path, payload: dict) -> None:
    EV.atomic_write(path, (json.dumps(payload, indent=2) + "\n").encode())


def _install_transaction(
    files: list[tuple[Path, Path]],
    validate=None,
    *,
    backup_root: Path | None = None,
    journal_path: Path | None = None,
) -> None:
    """Install files transactionally without ever deleting the last backup.

    Existing targets are copied into a persistent backup directory before they
    are replaced, and the journal is written before the first mutation: first
    the backup state, then the installation intent, and only then the rename.
    A failed rollback keeps both the backup directory and journal for manual
    recovery; a backup is removed only after a successful install or after
    every target has been confirmed restored.
    """
    backup_root = Path(backup_root or P.ROOT)
    journal_path = Path(journal_path or EV.TRANSACTION_JOURNAL_PATH)
    if journal_path.exists():
        raise RuntimeError(
            f"unresolved external-candidate transaction journal exists: "
            f"{journal_path}; recover it before staging again"
        )
    backup_root.mkdir(parents=True, exist_ok=True)
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    backup_dir = Path(
        tempfile.mkdtemp(prefix=".external-backup-", dir=backup_root)
    )
    entries: list[dict] = []
    journal = {
        "version": 1,
        "status": "prepared",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "backup_dir": str(backup_dir),
        "journal_path": str(journal_path),
        "entries": entries,
        "recovery": (
            "For every entry with backup_ready=true and an existing backup, "
            "verify the target and replace it with the backup. Entries with "
            "had_existing=false and installed=true were new files and may be "
            "removed."
        ),
    }
    _write_transaction_journal(journal_path, journal)

    try:
        for index, (source, target) in enumerate(files):
            target.parent.mkdir(parents=True, exist_ok=True)
            entry = {
                "source": str(source),
                "target": str(target),
                "had_existing": target.exists(),
                "backup": str(backup_dir / f"{index:04d}-{target.name}"),
                "backup_ready": False,
                "installed": False,
            }
            entries.append(entry)
            journal["status"] = "installing"
            _write_transaction_journal(journal_path, journal)
            if entry["had_existing"]:
                backup = Path(entry["backup"])
                shutil.copy2(target, backup)
                entry["backup_ready"] = True
                _write_transaction_journal(journal_path, journal)
            # Installation intent is journalled *before* the rename.  An
            # interruption between the rename and any later journal write must
            # still roll back: a newly created target is removed because the
            # journal already records installed=True, had_existing=False.
            entry["installed"] = True
            _write_transaction_journal(journal_path, journal)
            os.replace(source, target)
        if validate is not None:
            validate([target for _, target in files])
    except BaseException as original:
        rollback_errors: list[str] = []
        for entry in reversed(entries):
            target = Path(entry["target"])
            backup = Path(entry["backup"])
            if entry["backup_ready"] and backup.exists():
                try:
                    os.replace(backup, target)
                except Exception as exc:
                    rollback_errors.append(
                        f"restore {target} from {backup}: {exc}"
                    )
            elif entry["installed"] and not entry["had_existing"]:
                try:
                    target.unlink(missing_ok=True)
                except Exception as exc:
                    rollback_errors.append(f"remove new target {target}: {exc}")

        journal["status"] = "rollback_failed" if rollback_errors else "rolled_back"
        journal["rollback_errors"] = rollback_errors
        journal["finished_at"] = datetime.now(timezone.utc).isoformat()
        try:
            _write_transaction_journal(journal_path, journal)
        except Exception as exc:
            rollback_errors.append(f"write rollback journal {journal_path}: {exc}")

        if rollback_errors:
            raise RuntimeError(
                "external-candidate transaction failed and rollback was "
                "incomplete; the original files and recovery journal are "
                f"retained under {backup_dir}: " + "; ".join(rollback_errors)
            ) from original

        try:
            shutil.rmtree(backup_dir)
        except Exception as exc:
            journal["status"] = "rolled_back_cleanup_failed"
            journal["cleanup_error"] = str(exc)
            _write_transaction_journal(journal_path, journal)
            raise RuntimeError(
                "external-candidate transaction rolled back, but its backup "
                f"directory could not be removed: {backup_dir}"
            ) from original
        journal_path.unlink(missing_ok=True)
        raise

    journal["status"] = "committed"
    journal["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_transaction_journal(journal_path, journal)
    try:
        shutil.rmtree(backup_dir)
    except Exception as exc:
        journal["status"] = "committed_cleanup_failed"
        journal["cleanup_error"] = str(exc)
        _write_transaction_journal(journal_path, journal)
        raise RuntimeError(
            "external-candidate transaction committed, but its backup directory "
            f"could not be removed: {backup_dir}"
        ) from exc
    journal_path.unlink(missing_ok=True)


def _check_submissions(paths: list[Path]) -> None:
    command = [
        sys.executable,
        str(P.ROOT / "code" / "check_submission.py"),
    ] + [str(path) for path in paths]
    result = subprocess.run(command, cwd=P.ROOT)
    if result.returncode:
        raise RuntimeError("staged submissions failed code/check_submission.py")


def _run() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true",
                    help="do not fetch; use the pinned cached raw files")
    ap.add_argument(
        "--restage-board-binding", action="store_true",
        help="acknowledge that a manifest digest change leaves the committed "
             "external board readings bound to the previous manifest; they "
             "must be regenerated immediately after staging"
    )
    args = ap.parse_args()

    sample = pd.read_csv(P.DATA_DIR / "SampleSubmission.csv")
    if list(sample.columns) != P.SUBMISSION_COLUMNS:
        raise ValueError(
            f"SampleSubmission.csv columns must be {P.SUBMISSION_COLUMNS}"
        )
    if sample["ID"].duplicated().any():
        raise ValueError("SampleSubmission.csv contains duplicate IDs")
    ids = sample["ID"].to_numpy()

    data_identity = {
        name: sha256_file(P.DATA_DIR / file_name)
        for name, file_name in (
            ("train", "Train.csv"),
            ("test", "Test.csv"),
            ("sample", "SampleSubmission.csv"),
        )
    }
    EV.assert_data_hashes(data_identity)

    current_metrics_path = P.OUT_DIR / CURRENT_METRICS
    current_board_path = P.OUT_DIR / CURRENT_BOARD_READINGS
    if not current_metrics_path.exists() or not current_board_path.exists():
        raise FileNotFoundError(
            f"missing current-slot evidence: {current_metrics_path} or "
            f"{current_board_path}"
        )
    current_metrics_sha = sha256_file(current_metrics_path)
    if current_metrics_sha != EV.CURRENT_METRICS_SHA256:
        raise ValueError(
            "current metrics SHA-256 does not match the independently pinned "
            f"value; expected {EV.CURRENT_METRICS_SHA256}, got "
            f"{current_metrics_sha}"
        )
    current_board_sha = sha256_file(current_board_path)
    if current_board_sha != EV.CURRENT_BOARD_READINGS_SHA256:
        raise ValueError(
            "current board-readings SHA-256 does not match the independently "
            f"pinned value; expected {EV.CURRENT_BOARD_READINGS_SHA256}, got "
            f"{current_board_sha}"
        )
    current_metrics = json.loads(current_metrics_path.read_text())
    current_board = json.loads(current_board_path.read_text())
    external_board_path = P.OUT_DIR / EV.BOARD_READINGS_FILE
    if external_board_path.exists():
        external_board_sha = sha256_file(external_board_path)
        if external_board_sha != EV.BOARD_READINGS_SHA256:
            raise ValueError(
                "existing external board readings do not match the pinned "
                "artefact"
            )
        external_board = json.loads(external_board_path.read_text())
        if external_board.get("source_manifest_sha256") != EV.MANIFEST_SHA256:
            # A manifest digest change is legitimate only as a documented
            # bootstrap step; the committed board readings must then be
            # regenerated before the slot-2 gate is run again.
            if not args.restage_board_binding:
                raise ValueError(
                    "existing external board readings are bound to a "
                    "different manifest; regenerate them immediately after "
                    "staging, or pass --restage-board-binding to acknowledge "
                    "that obligation"
                )
            print(
                "note: the committed external board readings still name the "
                "previous manifest; regenerate "
                "code/board_readings_external.py's artefact before the "
                "slot-2 gate is run",
                flush=True,
            )
    current_public = float(
        current_board["readings"]["structural_alone"]["public_score"]
    )
    if current_public != CURRENT_PUBLIC_SCORE:
        raise ValueError(
            f"current slot-1 board score changed: expected "
            f"{CURRENT_PUBLIC_SCORE}, got {current_public}"
        )
    current_file = P.ROOT / CURRENT_FILE
    if not current_file.exists():
        raise FileNotFoundError(f"missing current slot-1 file: {current_file}")
    current_sha256 = sha256_file(current_file)
    current_pred = P.read_submission_targets(current_file)

    current_raw_path = P.OUT_DIR / "cv_struct_lgb_pub_s20.npz"
    if not current_raw_path.exists():
        raise FileNotFoundError(f"missing current raw member artefact: {current_raw_path}")
    with np.load(current_raw_path) as current_raw:
        current_raw_pred = current_raw["test"].astype(float)
    current = {
        "oof_logloss": float(current_metrics["board_logloss"]),
        "oof_auc": float(current_metrics["board_auc"]),
    }

    # Cache and verify the pinned README plus every decision-relevant report.
    _fetch_or_read(
        EV.README_FILE,
        EV.README_SHA256,
        EV.readme_path(),
        args.offline,
        "repository README",
    )
    EV.load_readme()
    reports: dict[str, dict] = {}
    for name in CANDIDATES:
        candidate_name = name["name"]
        _fetch_or_read(
            EV.REPORT_FILES[candidate_name],
            EV.REPORT_SHA256[candidate_name],
            EV.report_path(candidate_name),
            args.offline,
            f"{candidate_name} evidence report",
        )
        reports[candidate_name] = EV.load_report(candidate_name)

    raw_arrays: dict[str, np.ndarray] = {}
    rows: list[dict] = []
    prepared_files: list[tuple[Path, Path]] = []

    with tempfile.TemporaryDirectory(prefix=".external-stage-", dir=P.ROOT) as tmp:
        work = Path(tmp)
        for candidate in CANDIDATES:
            name = candidate["name"]
            payload = _fetch_or_read(
                candidate["source_file"],
                candidate["source_sha256"],
                RAW_DIR / candidate["source_file"],
                args.offline,
                f"{name} source vector",
            )
            raw = _validated_candidate(payload, sample, name)
            staged = np.asarray(raw, dtype=np.float64)
            clipped = _clip(staged)
            clip_counts = {
                "moved": int(np.count_nonzero(clipped != staged)),
                "below": int(np.count_nonzero(staged < TAIL_CLIP)),
                "above": int(np.count_nonzero(staged > 1.0 - TAIL_CLIP)),
            }
            staged_path = work / candidate["staged_file"]
            P.write_submission(ids, clipped, staged_path, sample_ids=ids)
            staged_sha256 = sha256_file(staged_path)
            if staged_sha256 != EV.STAGED_SHA256[name]:
                raise RuntimeError(
                    f"{name}: staged SHA-256 mismatch; expected "
                    f"{EV.STAGED_SHA256[name]}, got {staged_sha256}"
                )
            prepared_files.append((staged_path, P.ROOT / candidate["staged_file"]))
            raw_arrays[name] = raw

            evidence = EV.values_for_candidate(name, reports[name])
            candidate = {**candidate, **evidence}
            row = {
                **candidate,
                "source_url": RAW_BASE + candidate["source_file"],
                "source_digest_confirmed": candidate["source_sha256"],
                "local_evidence_source": EV.report_url(name),
                "evidence_report_sha256": EV.REPORT_SHA256[name],
                "staged_sha256": staged_sha256,
                "raw_stats": _stats(raw),
                "staged_stats": _stats(clipped),
                "clip": clip_counts,
                "similarity_to_current": {
                    "representation": "raw-to-raw",
                    **_similarity(raw, current_raw_pred),
                },
                "similarity_to_current_staged": {
                    "representation": "staged-to-staged",
                    **_similarity(clipped, current_pred),
                },
                "normalized_oof_delta_vs_current": _normalized_delta(
                    current, candidate
                ),
            }
            EV.assert_candidate_provenance(name, row)
            rows.append(row)
            print(
                f"{name}: raw sha {candidate['source_sha256'][:12]} -> staged "
                f"{clip_counts['moved']} tail rows moved; "
                f"clip {clip_counts['below']} low / {clip_counts['above']} high",
                flush=True,
            )

        archive_path = work / RAW_ARCHIVE.name
        np.savez_compressed(
            archive_path,
            source=np.array(f"{REPOSITORY}@{COMMIT}"),
            **{name: raw_arrays[name] for name in sorted(raw_arrays)},
        )
        archive_sha = sha256_file(archive_path)
        if archive_sha != EV.RAW_ARCHIVE_SHA256:
            raise RuntimeError(
                "generated raw archive SHA-256 does not match the pinned value; "
                f"expected {EV.RAW_ARCHIVE_SHA256}, got {archive_sha}"
            )
        prepared_files.append((archive_path, RAW_ARCHIVE))

        manifest = {
            "read_on": "2026-11-27",
            "purpose": "pre-registered external public-recipe board probes",
            "source": {
                "repository": REPOSITORY,
                "commit": COMMIT,
                "raw_base_url": RAW_BASE,
                "data_sha256": data_identity,
                "readme_sha256": EV.README_SHA256,
                "evidence_report_sha256": EV.REPORT_SHA256,
            },
            "current": {
                "file": CURRENT_FILE,
                "sha256": current_sha256,
                "public_score": current_public,
                "oof_logloss": current["oof_logloss"],
                "oof_auc": current["oof_auc"],
                "metrics_file": f"outputs/{CURRENT_METRICS}",
                "metrics_sha256": sha256_file(current_metrics_path),
                "board_readings_file": f"outputs/{CURRENT_BOARD_READINGS}",
            },
            "raw_archive": f"outputs/{RAW_ARCHIVE.name}",
            "raw_archive_sha256": sha256_file(archive_path),
            "candidates": rows,
            "normalized_denominators": list(DENOMINATORS),
            "decision_policy": EV.slot2_policy_binding(),
        }
        manifest_path = work / MANIFEST_PATH.name
        manifest_payload = (json.dumps(manifest, indent=2) + "\n").encode()
        manifest_path.write_bytes(manifest_payload)
        manifest_sha = sha256_file(manifest_path)
        if manifest_sha != EV.MANIFEST_SHA256:
            raise RuntimeError(
                "generated external manifest SHA-256 does not match the pinned "
                f"value; expected {EV.MANIFEST_SHA256}, got {manifest_sha}"
            )
        prepared_files.append((manifest_path, MANIFEST_PATH))

        staged_sources = [
            source for source, target in prepared_files
            if target.name.startswith("submission_external_")
        ]
        _check_submissions(staged_sources)

        # The manifest is installed last.  Until then, a previous manifest plus
        # a replaced candidate is rejected by the gate's hash check.  Validation
        # runs inside the transaction so a failed install restores every file.
        def _validate_installed(targets: list[Path]) -> None:
            installed_staged = [
                path for path in targets
                if path.name.startswith("submission_external_")
            ]
            _check_submissions(installed_staged)
            for candidate in CANDIDATES:
                installed_path = P.ROOT / candidate["staged_file"]
                if sha256_file(installed_path) != EV.STAGED_SHA256[
                    candidate["name"]
                ]:
                    raise RuntimeError(
                        f"{candidate['name']}: installed file SHA-256 mismatch"
                    )

        _install_transaction(prepared_files, validate=_validate_installed)

    print(f"wrote {MANIFEST_PATH}")
    return 0


def main() -> int:
    with EV.artifact_lock(exclusive=True):
        return _run()


if __name__ == "__main__":
    raise SystemExit(main())
