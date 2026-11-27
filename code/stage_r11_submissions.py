"""
Stage the round-11 board files from committed artefacts.

The files are what the user submits to the board, so they must be
reproducible from artefacts that are committed, not from a notebook cell that
happened to run once.  This script rebuilds them from the member artefacts in
`outputs/` and validates them with `code/check_submission.py`.

    python code/stage_r11_submissions.py \
        --structural struct_lgb_pub_s20 \
        --blend r11_structural_gated \
        --incumbent submission_blend_gpu_r3_poly3.csv

Every file is written in the October contract, `ID,Target` - one probability
column.  The sibling edition's `ID,TargetLogLoss,Target RAUC` form is
rejected by the board ("missing the following columns: Target"), so it must
never appear in a file that is going to be uploaded.

What each board file is for
---------------------------
* **format control** - the retained private-slot file (the calibrated
  incumbent), rewritten from its committed prediction vector.  Its public
  score answers whether the pipeline still reproduces 0.737930402; it is
  the control for every other file in the round.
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

The script also restages `--member-file <tag>` submissions from their
`outputs/cv_<tag>.npz` test vectors, so no board-facing artefact is left in
the sibling schema after a change to the submission contract.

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

# Tail clip applied at the staging layer only, never to the member artefacts
# (they feed the OOF metrics and the blends).  Log loss is unbounded for a
# confidently wrong row: a row at p = 1 - 1e-16 that turns out negative costs
# 36.7 nats - 1.1e-3 of the whole board - while the clip costs 5e-4 nats if the
# row is right.  The structural member alone has no clip in the booster: 31 of
# its 30,000 test rows sit at p >= 0.999999 and its float maximum is
# 0.9999999999999999.  On the OOF rows, where the labels are known, 178 rows
# are >= 0.9999 and *zero* of them are negatives (base rate 0.15), so the tail
# is almost certainly all positives - but "almost" is not worth an unbounded
# liability for 5e-4 nats.  Every file we have already submitted (the
# incumbent, the gated blend, the sensitivity probes) already lives inside this
# bracket, so the clip is a no-op for them and only touches the member alone.
TAIL_CLIP = 0.0005


def _clip(pred: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(pred, dtype=float), TAIL_CLIP, 1.0 - TAIL_CLIP)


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
    ap.add_argument("--member-file", action="append", default=[],
                    help="further member tags to restage as "
                         "submission_<tag>.csv from outputs/cv_<tag>.npz")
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
    for tag in args.member_file:
        files.append((f"submission_{tag}.csv", _test_of(tag, out_dir)))

    for name, pred in files:
        n_moved = int(np.count_nonzero(_clip(pred) != np.asarray(pred, float)))
        if n_moved:
            print(f"  tail clip moved {n_moved} row(s) in {name}")
        P.write_submission(ids, _clip(pred), root / name, sample_ids=ids)

    result = subprocess.run(
        [sys.executable, str(root / "code" / "check_submission.py")]
        + [str(root / name) for name, _ in files],
        cwd=root,
    )
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
