"""
Tests for the combiner-selection rule in `blend_rmse.choose_combiner`.

The score is `P.board_score` = -(0.6*LogLoss + 0.4*(1-ROC-AUC)), so *higher
is better* (round 11 reversed the objective: the board is not 1-RMSE).  The
rule must therefore prefer the robust combiner unless a more flexible one
wins by more than the noise floor - and a change of sign in that comparison
silently ships the wrong model, so it is pinned down here rather than left to
inspection.

The margin below is the *legacy* 1-RMSE margin (0.00015) so the recorded
expectations of rounds 4-10 stay reproducible; the production default was
rescaled to 0.003 in board_score units (the same score differences are ~20x
larger there), and `choose_combiner` is exercised with both.

Run:
    python code/test_blend_selection.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blend_rmse import choose_combiner, choose_combiner_for_pipeline

MARGIN = 0.00015
# the production margin after the round-11 objective reversal
BOARD_MARGIN = 0.003


def check(name: str, got: str, want: str) -> None:
    status = "ok  " if got == want else "FAIL"
    print(f"  {status}  {name}: got {got}, want {want}")
    if got != want:
        raise AssertionError(name)


def main() -> int:
    print("choose_combiner:")

    # 1. the robust combiner wins when it is also the best
    check("prob wins when it is best",
          choose_combiner({"prob": 0.73683, "logit": 0.7369,
                           "lin": 0.7369, "gbm": 0.7362}, MARGIN),
          "prob")

    # 2. a more flexible combiner that wins by less than its penalty does not
    #    displace the robust one (0.0002 < 3 * margin)
    check("gbm inside the noise floor does not displace prob",
          choose_combiner({"prob": 0.73683, "logit": 0.7369,
                           "lin": 0.7369, "gbm": 0.73703}, MARGIN),
          "prob")

    # 3. a more flexible combiner that wins by more than its penalty does
    #    (0.00062 > 3 * margin)
    check("gbm beyond the noise floor displaces prob",
          choose_combiner({"prob": 0.73683, "logit": 0.73683,
                           "lin": 0.73687, "gbm": 0.73745}, MARGIN),
          "gbm")

    # 4. logit needs only one step of penalty
    check("logit beyond its own penalty displaces prob",
          choose_combiner({"prob": 0.73683, "logit": 0.73700,
                           "lin": 0.7369, "gbm": 0.7369}, MARGIN),
          "logit")

    # 5. the rule must never prefer a worse score just because it is more
    #    complex - the regression that the old min()-based comparison hid
    scores = {"prob": 0.73683, "logit": 0.7369, "lin": 0.7369, "gbm": 0.7362}
    for name in ("logit", "lin", "gbm"):
        check(f"prob stays preferred over a worse {name}",
              choose_combiner(scores, MARGIN), "prob")

    # 6. a larger margin makes the rule more conservative
    check("a large margin keeps prob",
          choose_combiner({"prob": 0.73683, "logit": 0.73683,
                           "lin": 0.73687, "gbm": 0.73745}, 0.001),
          "prob")

    # 7. the real numbers from the v5 blend: prob is the best raw score and
    #    also the one the rule picks
    check("the v5 blend picks prob",
          choose_combiner({"prob": 0.7368292, "logit": 0.7368277,
                           "lin": 0.7368669, "gbm": 0.7362138}, MARGIN),
          "prob")

    # 7b. the same rule on the post-reversal scale: the production default
    #     margin is 0.003 in board_score units, and a combiner that wins by
    #     less than its penalty still does not displace the robust one
    board = {"prob": -0.169687, "logit": -0.169500, "lin": -0.169480,
             "gbm": -0.169200}
    check("the board-scale margin keeps prob when the gain is inside it",
          choose_combiner(board, BOARD_MARGIN), "prob")
    check("the board-scale margin keeps prob by default",
          choose_combiner(board), "prob")

    # ------------------------------------------------------- pipeline selector
    # The shipped artefact is the *calibrated* pipeline, so a combiner that
    # wins only after calibration must win the production selection.  The old
    # raw-selection bug hid exactly this case.
    raw = {"prob": 0.73720, "logit": 0.73720, "lin": 0.73719, "gbm": 0.73660}
    cal = {"prob": 0.73724, "logit": 0.73727, "lin": 0.73725, "gbm": 0.73695}
    check("calibrated stage picks the calibrated winner",
          choose_combiner_for_pipeline("poly3_mean", "calibrated",
                                       raw, cal, margin=0.00001), "logit")
    check("raw stage keeps the old raw decision",
          choose_combiner_for_pipeline("poly3_mean", "raw",
                                       raw, cal), "prob")

    # The measured round-7a logit gain is real but below the complexity
    # penalty, so the default margin must keep the robust simplex.  A visible
    # calibrated win is not enough to move away from a robust combiner.
    real_raw = {"prob": 0.7371897, "logit": 0.7371764,
                "lin": 0.7371950, "gbm": 0.7365960}
    real_cal = {"prob": 0.7372251, "logit": 0.7372408,
                "lin": 0.7372250, "gbm": 0.7366}
    check("tiny calibrated logit gain stays below the ship margin",
          choose_combiner_for_pipeline("poly3_mean", "calibrated",
                                       real_raw, real_cal), "prob")
    check("no calibration keeps raw selection",
          choose_combiner_for_pipeline("none", "calibrated",
                                       raw, cal), "prob")
    check("an explicit combiner bypasses selection",
          choose_combiner_for_pipeline("poly3_mean", "calibrated",
                                       raw, cal,
                                       combiner="logit"), "logit")

    try:
        choose_combiner_for_pipeline("poly3_mean", "calibrated",
                                     raw, None)
    except ValueError:
        print("  ok    missing calibrated scores raise")
    else:
        print("  FAIL  missing calibrated scores did not raise")
        raise AssertionError("missing calibrated scores must raise")

    print("\nall selection-rule tests passed")
    return 0


# ------------------------------------------------------------------ regression
# Tests for member-pool loading robustness: smoke tests and mismatched runs
# must be excluded instead of crashing downstream (regression for the
# cv_smoke_cat_gpu.npz incident where a 4,000-row smoke test was blended
# against 40,000-row members).

import tempfile
import numpy as np
from select_members import is_artifact, load_pool


def make_run(dirpath: str, tag: str, oof_rows: int, test_rows: int) -> None:
    rng = np.random.default_rng(0)
    np.savez_compressed(Path(dirpath) / f"cv_{tag}.npz",
                        oof=rng.random(oof_rows), test=rng.random(test_rows))


def check(name: str, got, want) -> None:
    status = "ok  " if got == want else "FAIL"
    print(f"  {status}  {name}: got {got!r}, want {want!r}")
    if got != want:
        raise AssertionError(name)


def pool_load_tests() -> int:
    print("\nload_pool:")
    with tempfile.TemporaryDirectory() as d:
        make_run(d, "real_member", 40000, 30000)
        make_run(d, "smoke_cat_gpu", 4000, 300)       # smoke test to exclude
        make_run(d, "bad_rows", 4000, 30000)          # wrong oof length

        # default: artifacts excluded, but row-length not yet enforced
        pool = load_pool([], extra_dirs=[d])
        check("smoke excluded by artifact filter", "smoke_cat_gpu" not in pool,
              True)
        check("real member kept", "real_member" in pool, True)

        # row-length enforcement skips the mismatched member while keeping
        # every legitimate member (pool shrinks by exactly one)
        before = len(load_pool([], extra_dirs=[d]))
        pool = load_pool([], extra_dirs=[d], expected_oof_rows=40000)
        check("bad-rows member skipped by length check", "bad_rows" not in pool,
              True)
        check("real member kept with length check", "real_member" in pool, True)
        check("pool shrank by exactly the bad member", len(pool), before - 1)

    print("all pool-loading tests passed")
    return 0


def artifact_tests() -> int:
    print("\nis_artifact:")
    cases = {
        "cat_tuned_f10": (False, None),     # real member
        "hgb_v3_f10": (False, None),        # real member
        "blend_rmse": (True, None),         # blend artefact
        "v5blend": (True, None),            # blend artefact
        "final_rmse": (True, None),         # final artefact
        "smoke_cat_gpu": (True, None),      # smoke test (regression)
        "smoke_mlpgpu": (True, None),       # smoke test (regression)
        # the source marker wins over the tag: `blend_rmse.py` writes
        # `source="blend_rmse"`, and these tags look exactly like model runs
        # but are blend outputs.  Round 10 caught one such artefact seeding the
        # greedy selection, so the marker is pinned down here.
        "r10_prob_p3m": (True, "blend_rmse"),
        "blend_gpu_r3_poly3": (True, None),  # "blend" in the tag
    }
    for tag, (want, source) in cases.items():
        got = is_artifact(tag, source)
        check(f'is_artifact("{tag}", source={source!r})', got, want)
    print("all artifact-filter tests passed")
    return 0


if __name__ == "__main__":
    rc = main()
    rc += pool_load_tests()
    rc += artifact_tests()
    raise SystemExit(rc)
