"""Round-13 recon evidence verifier and index.

Each web-recon target writes a final report plus a ``SHA256SUMS.txt`` manifest
of the raw pages/responses it captured.  This script verifies those digests
before any recon claim is used and writes a small committed index binding the
report, manifest, entry count, and verdict.  It performs no web access.

Run:

    python code/round13_recon_evidence.py
    python code/round13_recon_evidence.py --check
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import external_candidate_evidence as E

INDEX_FILE = "round13_recon_index.json"
ROOT = P.ROOT / "outputs" / "round13_recon"

# Verdict text is copied from the target's final report; the hashes bind the
# exact report and raw-response manifest behind it.  A target is added here only
# after its final report and manifest have been committed.
TARGETS = {
    "A": {
        "verdict": "negative: September winner identity found, no winner artefact",
        "report_sha256": (
            "2c65e9307cac85ec1ddb99b079feea057d6078d4029b9c3fb480d6d8b90dea26"
        ),
        "manifest_sha256": (
            "0e648d95e1dbc722e982869b286ede6103346148ff9de134d41056f895103022"
        ),
        # The 699-file candidate manifest includes many large cloned repository
        # artefacts.  Their digests and source URLs are recorded; only the small
        # decision-relevant subset is duplicated here.
        "raw_responses_committed": False,
    },
    "B": {
        "verdict": "negative: no published July winner or runner-up artefact",
        "report_sha256": (
            "d91ba04544994cd4a267b62287f07d751cd793240b2486eabbec3714b4365a26"
        ),
        "manifest_sha256": (
            "d6bedc3f3ea00ec8435426bbb74d710864fe1b563592ea5d82757767a73410b3"
        ),
        # The manifest hashes 157 files, but most are large repository data and
        # trained model artefacts.  Their digests and source URLs are recorded;
        # the bulky bytes are not duplicated in this repository.
        "raw_responses_committed": False,
    },
    "C": {
        "verdict": "negative: no identity-corroborated leader artefact",
        "report_sha256": (
            "8cb42269e6646963f5b7f6f1462645a2f51a576bf6ef2bb38ab280356254c9e9"
        ),
        "manifest_sha256": (
            "856a3772255e81622b3b6389e7f403f1c63b17635694247ecb95ea1ebb7c93e6"
        ),
        "raw_responses_committed": True,
    },
    "D": {
        "verdict": "negative: no qualifying October recipe or estrato artefact",
        "report_sha256": (
            "2248cbe0a03332180f21f545142648f8ccfaa3f01101c29a649fe76e6ac38be9"
        ),
        "manifest_sha256": (
            "8778ed0406aa6252f346441074e477cfdfd6477226bb135bb602d6705cf9fbe4"
        ),
        "raw_responses_committed": True,
    },
}


def _target_name(target_dir: Path) -> str:
    return target_dir.name.removeprefix("target_")


def _verify_manifest(target_dir: Path, manifest: Path) -> int:
    name = _target_name(target_dir)
    expected_manifest = TARGETS[name]["manifest_sha256"]
    if E.sha256_file(manifest) != expected_manifest:
        raise ValueError(f"{name}: manifest digest mismatch")

    entry_count = sum(
        1 for line in manifest.read_text().splitlines() if line.strip()
    )
    if not TARGETS[name]["raw_responses_committed"]:
        return entry_count

    count = 0
    for raw in manifest.read_text().splitlines():
        if not raw.strip():
            continue
        digest, relative = raw.split("  ", 1)
        path = target_dir / relative.lstrip("./")
        if path.exists():
            actual = E.sha256_file(path)
        else:
            # Two very large API pages are stored gzip-compressed.  The
            # manifest still binds the exact uncompressed bytes.
            compressed = target_dir / f"{relative.lstrip('./')}.gz"
            if not compressed.exists():
                raise FileNotFoundError(f"{name}: missing {relative}")
            actual = hashlib.sha256(
                gzip.decompress(compressed.read_bytes())
            ).hexdigest()
        if actual != digest:
            raise ValueError(f"{name}: raw response changed: {relative}")
        count += 1
    return count


def build_index() -> dict:
    targets = []
    for name in sorted(TARGETS):
        target_dir = ROOT / f"target_{name}"
        report = target_dir / "report.md"
        manifest = target_dir / "SHA256SUMS.txt"
        if not report.exists() or not manifest.exists():
            raise FileNotFoundError(f"missing recon evidence for target {name}")
        expected_report = TARGETS[name]["report_sha256"]
        if E.sha256_file(report) != expected_report:
            raise ValueError(f"{name}: report digest mismatch")
        entries = _verify_manifest(target_dir, manifest)
        targets.append({
            "target": name,
            "verdict": TARGETS[name]["verdict"],
            "report": f"outputs/round13_recon/target_{name}/report.md",
            "report_sha256": expected_report,
            "manifest": f"outputs/round13_recon/target_{name}/SHA256SUMS.txt",
            "manifest_sha256": TARGETS[name]["manifest_sha256"],
            "raw_response_count": entries,
            "raw_responses_committed": TARGETS[name]["raw_responses_committed"],
        })
    return {
        "round": 13,
        "evidence_class": "web_only_recon_with_committed_raw_responses",
        "targets": targets,
        "note": (
            "A target is listed only after its final report and raw-response "
            "manifest are committed and verified here. Targets A and B bind large "
            "candidate corpora (699 and 157 files) but duplicate only the small "
            "decision-relevant subset; raw_responses_committed records that "
            "limitation. No recon source was used for a model, gain, submission, "
            "or slot decision unless a separate provenance pin records that use."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(P.OUT_DIR))
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    path = Path(args.out_dir) / INDEX_FILE
    payload = (json.dumps(build_index(), indent=2) + "\n").encode("utf-8")
    if args.check:
        if not path.exists() or path.read_bytes() != payload:
            print(f"DIFFERS {path}")
            return 1
        print(f"OK {path}")
        return 0
    E.atomic_write(path, payload)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
