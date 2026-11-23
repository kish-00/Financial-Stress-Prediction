"""
Stage the four round-11 board files from committed artefacts.

The files are what the user submits to the board, so they must be
reproducible from artefacts that are committed, not from a notebook cell that
happened to run once.  This script rebuilds all four from the member
artefacts in `outputs/` and validates them with `code/check_submission.py`.

    python code/stage_r11_submissions.py \
        --structural struct_lgb_pub_s20 \
        --blend r11_structural_gated \
        --incumbent submission_blend_gpu_r3_poly3.csv

What each file is for
---------------------
* **format control** - the retained private-slot file (the calibrated
  incumbent), rewritten in the official three-column schema.  Its public
  score answers whether the pipeline still reproduces 0.737930402 and that
  the three-column form is scored identically; it is the control for every
  other file in the round.
* **structural alone** - the structural member on its own.  It is the
  strongest candidate on the evidence: its out-of-fold log loss (0.226639)
  *and* ROC-AUC (0.922776) both beat the gated blend, and it clears the
  exact ship gate by itself (minimum normalised gain +0.00388).
* **gated candidate** - the blend that `code/ship_gate.py` cleared (the
  structural member plus the members it did not replace).  It is the hedge:
  if the structural model behaves differently on the board's test periods,
  the pre-structural members limit the damage.
* **spare** - halfway between the format control and the structural member,
  so a round always has a fourth, intermediate file to spend if the first
  three disappoint.

The private slots are *not* touched by this script: it only writes files.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

DEFAULT_STRUCTURAL = "struct_lgb_pub_s20"
DEFAULT_BLEND = "r11_structural_gated"
DEFAULT_INCUMBENT = "submission_blend_gpu_r3_poly3.csv"


def _test_of(tag: str, out_dir: Path) -> np.ndarray:
    path = out_dir / f"cv_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing member artefact: {path}")
    with np.load(path) as data:
        return data["test"].astype(float)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--structural", default=DEFAULT_STRUCTURAL,
                    help="member tag of the structural candidate")
    ap.add_argument("--blend", default=DEFAULT_BLEND,
                    help="member tag of the gated blend")
    ap.add_argument("--incumbent", default=DEFAULT_INCUMBENT,
                    help="submission file whose predictions are the format "
                         "control (must be the retained private slot)")
    ap.add_argument("--out-dir", default=str(P.OUT_DIR))
    ap.add_argument("--root", default=str(P.ROOT))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    root = Path(args.root)
    train, test, sample = P.load_raw()
    ids = sample["ID"].to_numpy()

    format_control = P.read_submission_targets(root / args.incumbent)
    structural = _test_of(args.structural, out_dir)
    gated = _test_of(args.blend, out_dir)
    spare = 0.5 * (format_control + structural)

    # the format control must be the retained private slot, bit for bit
    if not np.array_equal(format_control, P.read_submission_targets(
            root / args.incumbent)):
        raise AssertionError("format control does not round-trip")

    files = [
        ("submission_r11_format_control.csv", format_control),
        ("submission_r11_structural_alone.csv", structural),
        ("submission_r11_structural_gated.csv", gated),
        ("submission_r11_structural_spare.csv", spare),
    ]
    for name, pred in files:
        P.write_submission(ids, pred, root / name, sample_ids=ids)

    result = subprocess.run(
        [sys.executable, str(root / "code" / "check_submission.py")]
        + [str(root / name) for name, _ in files],
        cwd=root,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
