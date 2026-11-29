"""
Stage the round-15 board file: the exact label-free Bayes prior.

Why this file
-------------
Round 15 (`code/round15_skill_audit.py`) verified the generator against the
realised labels on four independent axes - latent scale, factor transform,
sharpness and ceiling - and then ranked every candidate we hold on identical
simulated labels.  The exact Bayes prior came first:

    p_i = Phi(c_p + L_i / sigma),   L = z . w,   sigma = 0.35

with the per-period intercept ``c_p`` set label-free so the period mean is 15%.
Under a verified generator this is *the* optimal predictor, and every other file
we hold is a deviation from it: the shipped O1 is -0.000165 and the external B is
-0.000084 in expected board score.  That is the only positive-expectation move
left in the competition (see `docs/CLOSED_LEADS.md` section 27).

Unlike every other candidate, this file is fully reproducible from committed
code: it uses the published weights, the published noise scale, and no fitted
parameter at all.

Usage
-----
    python code/round15_stage_bayes_prior.py [--out submission_round15_bayes_prior.csv]

The script writes the October ``ID,Target`` contract and then runs
``code/check_submission.py`` on the result.  It touches no private slot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = "submission_round15_bayes_prior.csv"
SUMMARY = ROOT / "outputs" / "round15_bayes_prior_staging.json"

# Tail clip applied at the staging layer only, never to the underlying vector.
# The board's log loss is unbounded at 0 and 1, so a single confident error
# would dominate; 5e-4 costs almost nothing on the bulk of the distribution.
TAIL = 5e-4


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()

    train, test, sample = P.load_raw()
    ids = sample["ID"].to_numpy()

    state = S.build_structural_state(
        train.drop(columns=[P.TARGET]), test,
        coefficients=S.DEFAULT_COEFFICIENTS,
    )
    prior = np.clip(state.test_probabilities, TAIL, 1.0 - TAIL)
    assert len(prior) == len(ids), (len(prior), len(ids))

    out_path = ROOT / args.out
    P.write_submission(ids, prior, out_path, sample_ids=ids)

    result = subprocess.run(
        [sys.executable, str(ROOT / "code" / "check_submission.py"), str(out_path)],
        cwd=ROOT,
    )

    summary = {
        "round": 15,
        "file": args.out,
        "sha256": _sha256(out_path),
        "rows": int(len(prior)),
        "mean": float(prior.mean()),
        "min": float(prior.min()),
        "max": float(prior.max()),
        "tail_clip": TAIL,
        "construction": (
            "p = Phi(c_p + (z @ w) / 0.35), w = [5,3,3,2,4,2,1]/20, "
            "z = cap(0.99, global) then per-period z-score; c_p set label-free "
            "per period so the mean is 0.15"
        ),
        "expected_board_vs_shipped_O1": 0.000165,
        "expected_board_source": "outputs/round15_skill_audit.json",
        "check_submission_exit_code": int(result.returncode),
        "artefact_sha256": {
            "code/round15_stage_bayes_prior.py": _sha256(
                ROOT / "code" / "round15_stage_bayes_prior.py"),
            "code/structural.py": _sha256(ROOT / "code" / "structural.py"),
            "outputs/round15_skill_audit.json": _sha256(
                ROOT / "outputs" / "round15_skill_audit.json"),
        },
    }
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {SUMMARY.relative_to(ROOT)}")
    return int(result.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
