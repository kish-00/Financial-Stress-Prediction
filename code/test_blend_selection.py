"""
Tests for the combiner-selection rule in `blend_rmse.choose_combiner`.

The board metric is 1-RMSE, so *higher is better*.  The rule must therefore
prefer the robust combiner unless a more flexible one wins by more than the
noise floor - and a change of sign in that comparison silently ships the
wrong model, so it is pinned down here rather than left to inspection.

Run:
    python code/test_blend_selection.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from blend_rmse import choose_combiner

MARGIN = 0.00015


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

    print("\nall selection-rule tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
