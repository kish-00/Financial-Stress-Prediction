"""Restore the pinned third-party evidence cache on demand (never committed).

The verbatim files from `Izzytech254/Financial-Stress-Prediction@a8c5a35`
are NOT vendored in this public repository: the upstream repository has no
licence.  Reproduction scripts and tests read them from a local cache under
`outputs/external_raw/izzytech254_a8c5a35/`.  This script fetches exactly the
pinned files from the public upstream commit and verifies every SHA-256 before
writing, so no unpinned bytes can enter the working tree.

    python code/fetch_external_cache.py          # fetch any missing files
    python code/fetch_external_cache.py --check  # verify only, no network

See `outputs/external_raw/izzytech254_a8c5a35/PROVENANCE.md` and
`ATTRIBUTION.md` for why the cache is not committed.
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import external_candidate_evidence as EV  # noqa: E402


def pinned_files() -> dict[str, str]:
    """Map every cached relative path to its independently pinned SHA-256."""
    pinned = {EV.README_FILE: EV.README_SHA256}
    for name, rel in EV.REPORT_FILES.items():
        pinned[rel] = EV.REPORT_SHA256[name]
    pinned[EV.ROUND13_FINAL_REPORT_FILE] = EV.ROUND13_FINAL_REPORT_SHA256
    pinned[EV.ROUND13_N_REPORT_FILE] = EV.ROUND13_N_REPORT_SHA256
    for _name, (rel, digest) in EV.ROUND13_TRANSFER_REPORTS.items():
        pinned[rel] = digest
    for name, rel in EV.SOURCE_FILES.items():
        pinned[rel] = EV.SOURCE_SHA256[name]
    return pinned


def check_cache() -> list[str]:
    """Return the relative paths that are missing or do not match their pin."""
    bad = []
    for rel, digest in sorted(pinned_files().items()):
        path = EV.CACHE_ROOT / rel
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def ensure_cache(verbose: bool = True) -> list[str]:
    """Fetch and verify every pinned file that is not already cached."""
    bad = check_cache()
    if not bad:
        if verbose:
            print(f"external cache: {len(pinned_files())} pinned files already verified")
        return []
    fetched = []
    for rel in bad:
        digest = pinned_files()[rel]
        target = EV.CACHE_ROOT / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        url = EV.RAW_BASE + rel
        with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - pinned URL
            payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != digest:
            raise RuntimeError(
                f"SHA-256 mismatch for {rel}: expected {digest}, got {actual}; "
                "refusing to cache unpinned bytes"
            )
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_bytes(payload)
        temp.replace(target)
        fetched.append(rel)
        if verbose:
            print(f"fetched {rel} ({len(payload)} bytes, SHA-256 verified)")
    return fetched


def main() -> int:
    args = set(sys.argv[1:])
    if args - {"--check"}:
        raise SystemExit(f"unknown arguments: {sorted(args - {'--check'})}")
    if "--check" in args:
        bad = check_cache()
        if bad:
            print(f"external cache: {len(bad)} missing or mismatched files", file=sys.stderr)
            for rel in bad:
                print(f"  {rel}", file=sys.stderr)
            return 1
        print(f"external cache: {len(pinned_files())} pinned files verified")
        return 0
    fetched = ensure_cache()
    print(f"external cache ready ({len(fetched)} fetched, "
          f"{len(pinned_files())} pinned files total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
