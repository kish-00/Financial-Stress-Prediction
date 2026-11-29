"""
Stage the pinned author pool as committed evidence, with exact analytic scores.

Why this file
-------------
Round 16 asks a sharper question than round 15 did: not "how much skill is
left" but "is any *public* move left", and the answer depends on the whole pool
of files the pinned author repository published - including the ones the author
never submitted.  Those files live at a pinned commit outside this repository,
so the pool has to be staged locally, hash-pinned, and scored here before it can
carry any weight.

What it stages
--------------
1. every root-level ``*.csv`` blob in the pinned tree (the repo's submission
   family), downloaded once into a cache directory and pinned by sha256;
2. only the files that satisfy the October contract (``ID,Target``, 30,000 rows,
   the SampleSubmission ID order, finite targets) - the rest are recorded with
   the reason they were rejected, never silently dropped;
3. ``outputs/round16_pool_targets.npz`` - the target vectors as float32, keyed
   by file name, so `code/analytic_skill.py` can score them without the CSVs;
4. ``outputs/round16_pool_scores.json`` - the pins plus the exact analytic skill
   of every pool file on the full 30,000 rows and on the 9,000-row working
   public split.

The zip container's own bytes are not stable across runs (zip timestamps), so
the artefact is pinned two ways: per-file sha256 of the source CSV, and a
content digest over the raw ``names`` and ``targets`` buffers, both of which are
deterministic.

Usage
-----
    python code/round16_stage_author_pool.py [--cache-dir DIR]
                                            [--commit SHA]
                                            [--reuse-existing]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import analytic_skill as A
import pipeline as P

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
RAW_DIR = OUT_DIR / "external_raw" / "izzytech254_a8c5a35"
POOL_NPZ = OUT_DIR / "round16_pool_targets.npz"
POOL_JSON = OUT_DIR / "round16_pool_scores.json"

REPO = "Izzytech254/Financial-Stress-Prediction"
PINNED_COMMIT = "a8c5a355c947aab777a029be303b7192a44541f3"
RAW_URL = f"https://raw.githubusercontent.com/{REPO}/{PINNED_COMMIT}/"
TREE_URL = (f"https://api.github.com/repos/{REPO}/git/trees/"
            f"{PINNED_COMMIT}?recursive=1")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _get(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "round16-stage"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _fetch_tree() -> list[dict]:
    tree = json.loads(_get(TREE_URL).decode())
    if tree.get("truncated"):
        raise RuntimeError("the pinned tree is truncated; re-pin with a listing")
    return [entry for entry in tree["tree"]
            if entry["type"] == "blob"
            and entry["path"].count("/") == 0
            and entry["path"].endswith(".csv")]


def _cache_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / name


def _download(name: str, cache_dir: Path) -> bytes:
    path = _cache_path(cache_dir, name)
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()
    data = _get(RAW_URL + name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return data


def _validate(name: str, data: bytes, sample_ids: np.ndarray) -> dict:
    """Accept only files the October board could score, else say why."""
    digest = _sha256_bytes(data)
    try:
        frame = pd.read_csv(io.BytesIO(data))
    except Exception as exc:
        return {"file": name, "sha256": digest, "accepted": False,
                "reason": f"unreadable as CSV: {exc}"}
    if list(frame.columns) != P.SUBMISSION_COLUMNS:
        return {"file": name, "sha256": digest, "accepted": False,
                "reason": f"columns are {list(frame.columns)}, expected "
                          f"{P.SUBMISSION_COLUMNS}"
                          + (" (the sibling edition's rubric)"
                             if list(frame.columns) == P.SIBLING_SUBMISSION_COLUMNS
                             else "")}
    if len(frame) != len(sample_ids):
        return {"file": name, "sha256": digest, "accepted": False,
                "reason": f"{len(frame)} rows, expected {len(sample_ids)}"}
    if not np.array_equal(frame["ID"].to_numpy(), sample_ids):
        return {"file": name, "sha256": digest, "accepted": False,
                "reason": "ID order does not match SampleSubmission"}
    target = pd.to_numeric(frame["Target"], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(target).all():
        return {"file": name, "sha256": digest, "accepted": False,
                "reason": "non-finite or missing Target values"}
    return {"file": name, "sha256": digest, "accepted": True, "target": target}


def _content_digest(names: list[str], targets: np.ndarray) -> str:
    hasher = hashlib.sha256()
    for name in names:
        hasher.update(name.encode())
        hasher.update(b"\x00")
    hasher.update(np.ascontiguousarray(targets, dtype="<f4").tobytes())
    return hasher.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default="/tmp/opencode/pool_r16")
    args = ap.parse_args()
    cache_dir = Path(args.cache_dir)

    print("[1/4] reading the pinned tree ...")
    entries = _fetch_tree()
    print(f"      {len(entries)} root CSVs at {PINNED_COMMIT[:12]}")

    _, _, sample = P.load_raw()
    sample_ids = sample["ID"].to_numpy()

    print("[2/4] downloading and pinning ...")
    records, vectors = [], {}
    for entry in entries:
        name = entry["path"]
        data = _download(name, cache_dir)
        record = _validate(name, data, sample_ids)
        records.append(record)
        status = "ok" if record["accepted"] else f"rejected ({record['reason']})"
        print(f"      {name:52s} {status}")
        if record["accepted"]:
            vectors[name] = record["target"]
    if not vectors:
        raise RuntimeError("no pool file passed the October contract")

    print("[3/4] scoring the pool with the exact estimator ...")
    train, test, _ = P.load_raw()
    post = A.posterior(train, test)
    public = np.arange(len(post.p_star)) < A.PUBLIC_ROWS
    scores = []
    for record in records:
        if not record["accepted"]:
            continue
        target = vectors[record["file"]]
        scores.append({
            "file": record["file"],
            "sha256": record["sha256"],
            "e_board_30k": A.expected_board(target, post),
            "e_board_9k_public": A.expected_board(target, post, mask=public),
            "e_logloss_30k": A.expected_log_loss(target, post),
            "e_auc_30k": A.expected_auc(target, post),
        })
    scores.sort(key=lambda row: -row["e_board_30k"])

    print("[4/4] writing the staged artefacts ...")
    names = [row["file"] for row in scores]
    targets = np.stack([vectors[name] for name in names])
    np.savez_compressed(POOL_NPZ, names=np.array(names),
                        targets=targets.astype(np.float32))

    rejected = [{"file": r["file"], "sha256": r["sha256"], "reason": r["reason"]}
                for r in records if not r["accepted"]]
    payload = {
        "round": 16,
        "purpose": (
            "stage and hash-pin the pinned author repository's submission pool "
            "so the round-16 skill ceiling and the public-lottery arithmetic "
            "are reproducible from committed artefacts"
        ),
        "source": {
            "repo": REPO,
            "commit": PINNED_COMMIT,
            "raw_url_pattern": RAW_URL + "<file>",
            "tree_url": TREE_URL,
        },
        "files_listed": len(records),
        "files_accepted": len(scores),
        "files_rejected": rejected,
        "npz": {
            "path": str(POOL_NPZ.relative_to(ROOT)),
            "npz_sha256": _sha256_bytes(POOL_NPZ.read_bytes()),
            "content_sha256": _content_digest(names, targets),
            "dtype": "float32 (rounding of the pinned CSV values; the CSV "
                     "sha256 is the integrity anchor)",
            "rows": int(targets.shape[0]),
        },
        "scores": scores,
        "generator": {
            "model": "y = 1{L + eps > thr_p}, eps ~ N(0, 0.35^2), "
                     "thr_p = per-period 85th percentile",
            "denominator": A.DENOMINATOR,
            "public_rows": A.PUBLIC_ROWS,
        },
        "artefact_sha256": {
            "code/round16_stage_author_pool.py": _sha256_bytes(
                (ROOT / "code" / "round16_stage_author_pool.py").read_bytes()),
            "code/analytic_skill.py": _sha256_bytes(
                (ROOT / "code" / "analytic_skill.py").read_bytes()),
        },
    }
    POOL_JSON.write_text(json.dumps(payload, indent=1))
    print(f"\nwrote {POOL_JSON.relative_to(ROOT)} and {POOL_NPZ.relative_to(ROOT)}")
    print(f"      {len(scores)} files staged, {len(rejected)} rejected")

    result = subprocess.run(
        [sys.executable, str(ROOT / "code" / "check_submission.py"),
         str(RAW_DIR / "submission_B.csv")], cwd=ROOT)
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())