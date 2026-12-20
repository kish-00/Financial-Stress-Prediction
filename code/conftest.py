"""Shared pytest setup: restore the pinned third-party evidence if needed.

The upstream repository is public but unlicensed, so its verbatim files are
not committed here. Tests that consume them need the local cache; on a fresh
clone this fixture fetches exactly the pinned bytes and verifies their
SHA-256 values before any test runs. No network is used when the cache is
already complete.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_external_cache as F  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def pinned_external_cache() -> None:
    try:
        F.ensure_cache(verbose=False)
    except Exception as exc:  # offline or upstream unavailable
        # The individual tests that need the cache will still fail with a
        # precise FileNotFoundError; make the root cause visible first.
        print(f"WARNING: pinned external cache unavailable: {exc}")
