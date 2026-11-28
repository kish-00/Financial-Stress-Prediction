"""Contract tests for the round-13 recon evidence index."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
import round13_recon_evidence as R


def test_index_is_reproducible() -> None:
    path = R.P.OUT_DIR / R.INDEX_FILE
    payload = (json.dumps(R.build_index(), indent=2) + "\n").encode("utf-8")
    assert path.exists(), path
    assert path.read_bytes() == payload


def test_index_binds_verified_reports() -> None:
    index = json.loads((R.P.OUT_DIR / R.INDEX_FILE).read_text())
    assert index["evidence_class"] == "web_only_recon_with_committed_raw_responses"
    targets = {row["target"]: row for row in index["targets"]}
    assert set(targets) == set(R.TARGETS)
    for name, row in targets.items():
        assert row["report_sha256"] == R.TARGETS[name]["report_sha256"]
        assert row["manifest_sha256"] == R.TARGETS[name]["manifest_sha256"]
        assert row["raw_response_count"] > 0
        assert row["raw_responses_committed"] is R.TARGETS[name][
            "raw_responses_committed"
        ]
        assert EV.sha256_file(R.P.ROOT / row["report"]) == row["report_sha256"]
        assert EV.sha256_file(R.P.ROOT / row["manifest"]) == row["manifest_sha256"]


def test_changed_report_digest_fails_closed() -> None:
    changed = dict(R.TARGETS)
    changed["C"] = dict(changed["C"])
    changed["C"]["report_sha256"] = "0" * 64
    with mock.patch.object(R, "TARGETS", changed):
        try:
            R.build_index()
        except ValueError:
            pass
        else:
            raise AssertionError("a changed recon report digest was accepted")


def main() -> int:
    test_index_is_reproducible()
    test_index_binds_verified_reports()
    test_changed_report_digest_fails_closed()
    print("round-13 recon evidence tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
