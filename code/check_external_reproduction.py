"""Check the local reproduction of the pinned external reserved variant.

    python code/check_external_reproduction.py

Compares ``outputs/cv_struct_lgb_external_dropm5_s50.npz`` with the pinned raw
``drop_m5`` vector and with the external repository's reported OOF metrics.
The check is a reproducibility gate for ``drop_m5`` only, not a second
model-selection decision and not a reproduction of O1's blend.

Writing is non-destructive.  Regenerate the canonical artefact with the
two-phase workflow: generate a candidate report at an explicit non-canonical
``--out`` path, inspect it, pin its payload digest in
``code/external_candidate_evidence.py``, and rerun with the default path so the
canonical artefact is replaced only by the promoted digest.  A failed or
noncanonical default-path run is redirected to a sibling ``.diagnostic`` file
and never replaces the committed evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
import pipeline as P
import stage_external_candidates as SEC

LOCAL_TAG = "struct_lgb_external_dropm5_s50"
CANDIDATE_NAME = "drop_m5"
DEFAULT_METRIC_TOLERANCE = 1e-8
MAX_VECTOR_MAD = 1e-12
MAX_VECTOR_MAX_ABS = 1e-12
PEARSON_REPORT_DECIMALS = 12
EXPECTED_CONFIG_NAMES = ["base", "leaves", "min_data", "lr01", "lr05"]
REPRODUCTION_SCOPE = (
    "drop_m5_only: this gate reproduces the pinned drop_m5 source vector, "
    "the local structural-residual recipe, and drop_m5 OOF metrics; it does "
    "not reproduce the O1 blend construction or O1's board score"
)
# A non-promotable run never touches the canonical artefact; it lands beside it
# so the failure remains inspectable.
DIAGNOSTIC_SUFFIX = ".diagnostic"
UNPINNED_SHA256 = "0" * 64


def _repo_relative(path: Path) -> str:
    path = Path(path)
    if path.is_relative_to(P.ROOT):
        return str(path.relative_to(P.ROOT))
    return str(path)


def _report_digest(report: dict) -> str:
    return hashlib.sha256(
        (json.dumps(report, indent=2) + "\n").encode()
    ).hexdigest()


def _gate_passed(report: dict) -> bool:
    gate = report.get("gate")
    return isinstance(gate, dict) and gate.get("passed") is True


def _diagnostic_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}{DIAGNOSTIC_SUFFIX}{out.suffix}")


def persist_reproduction_report(
    report: dict,
    out: Path,
    canonical_path: Path | None = None,
    expected_sha256: str = UNPINNED_SHA256,
) -> tuple[Path, str, bool]:
    """Write a reproduction report without ever clobbering canonical evidence.

    Promotion requires both a passing gate and an exact payload digest equal to
    the pinned canonical digest.  Anything else - a failed gate, or a passing
    gate whose payload differs - is a diagnostic run: when the requested output
    path *resolves to* the canonical path, the run is redirected to a sibling
    diagnostic file so the committed artefact is preserved; when the caller
    asked for an explicit non-canonical path, that path is used as given.

    The comparison is on **resolved** paths, never on lexical ``Path`` objects,
    so a relative ``outputs/...`` request still recognises the canonical
    artefact it names.

    Returns ``(written_path, digest, promoted)``.
    """
    out = Path(out).resolve()
    if canonical_path is None:
        canonical = out
    else:
        canonical = Path(canonical_path).resolve()
    payload = (json.dumps(report, indent=2) + "\n").encode()
    digest = hashlib.sha256(payload).hexdigest()
    promotable = bool(_gate_passed(report) and digest == expected_sha256)

    if promotable:
        EV.atomic_write(canonical, payload)
        return canonical, digest, True

    target = _diagnostic_path(canonical) if out == canonical else out
    EV.atomic_write(target, payload)
    return target, digest, False


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"missing {label}: {path}")


def _recipe_checks(local, local_metrics: dict, report: dict) -> dict:
    npz_configs = [str(value) for value in local["configs"].tolist()]
    metric_configs = [str(value) for value in local_metrics["configs"]]
    npz_seeds = [int(value) for value in local["seeds"].tolist()]
    metric_seeds = [int(value) for value in local_metrics["seeds"]]
    npz_rounds = [int(value) for value in local["rounds"].tolist()]
    report_seeds = [int(value) for value in report["seeds"]]
    report_rounds = [int(value) for value in report["final_rounds"]]
    drop_cols = tuple(local_metrics.get("drop_cols", ()))

    checks = {
        "configs_match": (
            npz_configs == EXPECTED_CONFIG_NAMES
            and metric_configs == EXPECTED_CONFIG_NAMES
        ),
        "seeds_match": npz_seeds == report_seeds == metric_seeds,
        "rounds_match": npz_rounds == report_rounds,
        "drop_columns_match": (
            drop_cols == EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS
        ),
        "external_seed_style": local_metrics.get("seed_style") == "external",
        "external_rounds_mode": local_metrics.get("rounds_mode") == "early",
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise ValueError(f"local reproduction recipe mismatch: {failed}")
    return {
        "configs": npz_configs,
        "seeds": npz_seeds,
        "rounds": npz_rounds,
        "drop_cols": list(drop_cols),
    }


def evaluate_reproduction(
    local_npz_path: Path,
    local_metrics_path: Path,
    manifest_path: Path = SEC.MANIFEST_PATH,
    raw_archive_path: Path = SEC.RAW_ARCHIVE,
    raw_root: Path = EV.CACHE_ROOT,
    metric_tolerance: float = DEFAULT_METRIC_TOLERANCE,
) -> dict:
    """Evaluate the reproduction and return a JSON-serialisable report."""
    if metric_tolerance <= 0.0:
        raise ValueError("metric tolerance must be positive")
    _require_file(local_npz_path, "local reproduction NPZ")
    _require_file(local_metrics_path, "local reproduction metrics")
    _require_file(manifest_path, "external manifest")
    _require_file(raw_archive_path, "external raw archive")

    manifest = json.loads(manifest_path.read_text())
    source = manifest.get("source")
    if not isinstance(source, dict):
        raise ValueError("external manifest is missing source provenance")
    manifest_sha = EV.sha256_file(manifest_path)
    if manifest_sha != EV.MANIFEST_SHA256:
        raise ValueError(
            "external manifest SHA-256 does not match the independently pinned "
            f"value; expected {EV.MANIFEST_SHA256}, got {manifest_sha}"
        )
    if source.get("repository") != EV.REPOSITORY:
        raise ValueError("external manifest source repository is not pinned")
    if source.get("commit") != EV.COMMIT:
        raise ValueError("external manifest does not use the pinned source commit")
    rows = {
        row["name"]: row for row in manifest.get("candidates", [])
    }
    if set(rows) != set(EV.CANDIDATE_NAMES):
        raise ValueError(
            "external manifest candidate set differs from the registered set"
        )
    candidate = CANDIDATE_NAME
    if candidate not in rows:
        raise KeyError(f"external manifest has no {candidate!r} candidate")
    row = rows[candidate]
    EV.assert_candidate_provenance(candidate, row)

    expected_archive_file = f"outputs/{EV.RAW_ARCHIVE_FILE}"
    if manifest.get("raw_archive") != expected_archive_file:
        raise ValueError("external manifest raw archive is not canonical")
    actual_archive_sha = EV.sha256_file(raw_archive_path)
    if actual_archive_sha != EV.RAW_ARCHIVE_SHA256:
        raise ValueError(
            "raw archive SHA-256 does not match the independently pinned value; "
            f"expected {EV.RAW_ARCHIVE_SHA256}, got {actual_archive_sha}"
        )
    if manifest.get("raw_archive_sha256") != EV.RAW_ARCHIVE_SHA256:
        raise ValueError(
            "external manifest raw archive SHA-256 does not match the pinned value"
        )

    raw_root = Path(raw_root).resolve()
    source_path = (raw_root / EV.SOURCE_FILES[candidate]).resolve()
    try:
        source_path.relative_to(raw_root)
    except ValueError as exc:
        raise ValueError("pinned source CSV escapes the raw cache") from exc
    _require_file(source_path, f"{candidate} pinned source CSV")
    source_sha = EV.sha256_file(source_path)
    if source_sha != EV.SOURCE_SHA256[candidate]:
        raise ValueError(
            f"{candidate}: pinned source CSV SHA-256 mismatch; expected "
            f"{EV.SOURCE_SHA256[candidate]}, got {source_sha}"
        )
    source_frame = pd.read_csv(source_path)
    if list(source_frame.columns) != P.SUBMISSION_COLUMNS:
        raise ValueError(
            f"{candidate}: pinned source CSV columns are "
            f"{list(source_frame.columns)}, expected {P.SUBMISSION_COLUMNS}"
        )
    source_test = source_frame["Target"].to_numpy(dtype=float)

    local_metrics = json.loads(local_metrics_path.read_text())
    report = EV.load_report(candidate)
    with np.load(local_npz_path) as local:
        required = {"oof", "test", "configs", "seeds", "rounds"}
        missing = sorted(required - set(local.files))
        if missing:
            raise ValueError(f"local reproduction NPZ is missing arrays: {missing}")
        if str(local["source"].item()) != "structural_lgb":
            raise ValueError("local reproduction NPZ source is not structural_lgb")
        local_oof = local["oof"].astype(float)
        local_test = local["test"].astype(float)
        recipe = _recipe_checks(local, local_metrics, report)

    with np.load(raw_archive_path) as raw:
        if "source" not in raw.files or candidate not in raw.files:
            raise KeyError(f"raw archive is missing source or {candidate!r} vector")
        archive_source = str(raw["source"].item())
        external_test = raw[candidate].astype(float)
    if archive_source != f"{EV.REPOSITORY}@{EV.COMMIT}":
        raise ValueError(
            f"raw archive source mismatch: expected "
            f"{EV.REPOSITORY}@{EV.COMMIT}, got {archive_source}"
        )

    archive_source_match = bool(
        len(external_test) == len(source_test)
        and np.array_equal(external_test, source_test)
    )
    vector_delta = external_test - local_test
    similarity = {
        # BLAS implementations can differ by one ULP in this correlation.
        # Canonicalise the diagnostic representation so the committed
        # evidence is byte-reproducible in the pinned environment.
        "pearson": float(
            round(
                float(np.corrcoef(local_test, external_test)[0, 1]),
                PEARSON_REPORT_DECIMALS,
            )
        ),
        "mad": float(np.mean(np.abs(vector_delta))),
        "max_abs": float(np.max(np.abs(vector_delta))),
    }

    y = pd.read_csv(
        P.DATA_DIR / "Train.csv", usecols=[P.TARGET]
    )[P.TARGET].astype(int).to_numpy()
    if len(local_oof) != len(y):
        raise ValueError(
            f"local OOF has {len(local_oof)} rows, expected {len(y)}"
        )
    _, recomputed_logloss, recomputed_auc = P.comp_metric(y, local_oof)
    external_values = EV.values_for_candidate(candidate, report)
    metric_comparison = {
        "logloss": {
            "local_recomputed": float(recomputed_logloss),
            "local_metrics_file": float(local_metrics["board_logloss"]),
            "external": float(external_values["oof_logloss"]),
            "recomputed_vs_file_delta": float(
                recomputed_logloss - local_metrics["board_logloss"]
            ),
            "local_vs_external_delta": float(
                recomputed_logloss - external_values["oof_logloss"]
            ),
        },
        "auc": {
            "local_recomputed": float(recomputed_auc),
            "local_metrics_file": float(local_metrics["board_auc"]),
            "external": float(external_values["oof_auc"]),
            "recomputed_vs_file_delta": float(
                recomputed_auc - local_metrics["board_auc"]
            ),
            "local_vs_external_delta": float(
                recomputed_auc - external_values["oof_auc"]
            ),
        },
    }

    metric_tolerance_ok = all(
        abs(values["recomputed_vs_file_delta"]) <= metric_tolerance
        and abs(values["local_vs_external_delta"]) <= metric_tolerance
        for values in metric_comparison.values()
    )
    vector_tolerance_ok = bool(
        similarity["mad"] <= MAX_VECTOR_MAD
        and similarity["max_abs"] <= MAX_VECTOR_MAX_ABS
    )
    passes = bool(
        archive_source_match and metric_tolerance_ok and vector_tolerance_ok
    )

    return {
        "local_tag": local_metrics["tag"],
        "candidate": candidate,
        "reproduction_scope": REPRODUCTION_SCOPE,
        "source_manifest": (
            str(manifest_path.relative_to(P.ROOT))
            if manifest_path.is_relative_to(P.ROOT)
            else str(manifest_path)
        ),
        "source_manifest_sha256": manifest_sha,
        "source_commit": manifest["source"]["commit"],
        "source_file": EV.SOURCE_FILES[candidate],
        "source_sha256": EV.SOURCE_SHA256[candidate],
        # The reproduction claim authenticates its own inputs: the local NPZ and
        # the local metrics file that were actually read to produce it.
        "local_npz": {
            "file": _repo_relative(local_npz_path),
            "sha256": EV.sha256_file(local_npz_path),
        },
        "local_metrics": {
            "file": _repo_relative(local_metrics_path),
            "sha256": EV.sha256_file(local_metrics_path),
        },
        "raw_archive": (
            str(raw_archive_path.relative_to(P.ROOT))
            if raw_archive_path.is_relative_to(P.ROOT)
            else str(raw_archive_path)
        ),
        "raw_archive_sha256": actual_archive_sha,
        "local_config": recipe,
        "metrics": metric_comparison,
        "test_vector": similarity,
        "checks": {
            "raw_archive_matches_pinned_source_csv": archive_source_match,
            "local_metrics_match_recomputed_npz": metric_tolerance_ok,
            "test_vector_within_strict_tolerance": vector_tolerance_ok,
        },
        "gate": {
            "metric_tolerance": float(metric_tolerance),
            "max_vector_mad": MAX_VECTOR_MAD,
            "max_vector_max_abs": MAX_VECTOR_MAX_ABS,
            "passed": passes,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-tag", default=LOCAL_TAG)
    ap.add_argument("--metric-tolerance", type=float,
                    default=DEFAULT_METRIC_TOLERANCE)
    ap.add_argument(
        "--out",
        default=str(P.OUT_DIR / f"reproduction_{LOCAL_TAG}.json"),
        help="write the report here; the default path is the canonical "
             "artefact, which is replaced only by a passing report whose "
             "payload digest equals the pinned digest",
    )
    args = ap.parse_args()

    metrics_path = P.OUT_DIR / f"metrics_{args.local_tag}.json"
    npz_path = P.OUT_DIR / f"cv_{args.local_tag}.npz"
    report = evaluate_reproduction(
        npz_path,
        metrics_path,
        metric_tolerance=args.metric_tolerance,
    )

    out = Path(args.out).resolve()
    canonical_path = P.OUT_DIR / f"reproduction_{args.local_tag}.json"
    if out != canonical_path:
        EV.assert_not_other_canonical(out, "reproduction")
    written, digest, promoted = persist_reproduction_report(
        report,
        out,
        canonical_path=canonical_path,
        expected_sha256=EV.REPRODUCTION_SHA256,
    )
    for field, values in report["metrics"].items():
        print(
            f"{field}: local recomputed {values['local_recomputed']:.9f}  "
            f"external {values['external']:.9f}  delta "
            f"{values['local_vs_external_delta']:+.9f}"
        )
    vector = report["test_vector"]
    print(
        f"test vector: Pearson {vector['pearson']:.9f}, MAD "
        f"{vector['mad']:.9f}, max |d| {vector['max_abs']:.9f}"
    )
    passed = report["gate"]["passed"]
    print(f"reproduction gate: {'PASSED' if passed else 'FAILED'}")
    print(f"  payload sha256: {digest}")
    print(f"  canonical promoted: {'yes' if promoted else 'no (diagnostic)'}")
    print(f"  -> {written}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
