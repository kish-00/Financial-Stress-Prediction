"""Is the member's *test* prediction distribution aligned with its OOF one?

The board reading on 27 Nov put the structural member at 0.744623096, which is
0.0000018 from the published September recipe's public score and 0.002082
above the calibrated OOF-to-public prediction.  One label-free way a model can
lose board points without losing OOF points is a *distribution* shift: the
test-period predictions could be distributed differently from the OOF
predictions (the model is calibrated on the training periods), and a monotone
recalibration (rank / quantile mapping) would then repair it.

This script measures that, in two parts:

1. **Alignment.** The member's prediction quantiles on the 30,000 test rows
   against its quantiles on the 40,000 OOF rows.  If the two distributions
   match, a rank mapping is a no-op by construction.
2. **Leave-one-period-out value.** The only honest way to price such a
   calibration is on held-out periods, where the labels are used only to
   score: for each held-out period, the period's predictions are rank-mapped
   onto the pooled distribution of the *training* periods' predictions (the
   label-free operation that would also be applied to the test rows), and the
   held-out log loss before and after is recorded.

Verdict logic: the lever only exists if the mapping *improves* held-out log
loss beyond noise.  The September recipe's own `mrank` variant is 1.8e-6 from
ours on the public board, i.e. they tried it and it bought nothing - so the
prior here is that this closes.

    python code/rank_calibration.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))

import pipeline as P
import structural as S

OUT = ROOT / "outputs"
TAG = "struct_lgb_pub_s20"
QUANTILES = np.array([0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95,
                      0.99, 0.999])


def rank_map(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Map ``values`` onto the quantiles of ``reference`` (label-free).

    This is the classic rank / quantile calibration: the *rank* of every value
    inside its own population is preserved, and the value is replaced by the
    reference population's quantile at that rank.
    """
    order = np.argsort(np.argsort(values, kind="stable"), kind="stable")
    ranks = (order + 0.5) / len(values)
    return np.quantile(reference, ranks)


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main() -> int:
    train, test, sample = P.load_raw()
    y = train[P.TARGET].to_numpy()
    with np.load(OUT / f"cv_{TAG}.npz") as data:
        oof = data["oof"].astype(float)
        test_pred = data["test"].astype(float)

    periods = S.snapshot_periods(len(train), len(test))
    train_periods = periods[: len(train)]

    # ---- 1. alignment between the test and OOF prediction distributions
    oof_q = np.quantile(oof, QUANTILES)
    test_q = np.quantile(test_pred, QUANTILES)
    alignment = [{
        "quantile": float(q),
        "oof": float(a),
        "test": float(b),
        "abs_diff": float(abs(a - b)),
    } for q, a, b in zip(QUANTILES, oof_q, test_q)]

    # ---- 2. leave-one-period-out value of the rank mapping
    folds = []
    for p in np.unique(train_periods):
        held = train_periods == p
        reference = oof[~held]                      # training periods only
        mapped = rank_map(oof[held], reference)
        before = logloss(y[held], oof[held])
        after = logloss(y[held], mapped)
        folds.append({
            "period": int(p),
            "n": int(held.sum()),
            "logloss_before": before,
            "logloss_after": after,
            "delta": after - before,
        })
    mean_before = float(np.mean([f["logloss_before"] for f in folds]))
    mean_after = float(np.mean([f["logloss_after"] for f in folds]))

    # what the mapping would do to the actual test rows (label-free)
    test_mapped = rank_map(test_pred, oof)
    moved = float(np.max(np.abs(test_mapped - test_pred)))
    mean_shift = float(np.mean(test_mapped) - np.mean(test_pred))

    # the same operation applied to the OOF rows, as a sanity check on the
    # mapping itself: it must not be able to manufacture a gain
    self_mapped = rank_map(oof, oof)
    self_delta = logloss(y, self_mapped) - logloss(y, oof)

    verdict = ("closed: the held-out log loss gets worse under the rank "
               "mapping" if mean_after > mean_before
               else "OPEN: the rank mapping improves held-out log loss")

    artefact = {
        "tag": TAG,
        "question": "does a label-free rank/quantile calibration of the "
                    "member's test predictions repair a distribution shift?",
        "alignment": alignment,
        "max_abs_quantile_diff": float(max(a["abs_diff"] for a in alignment)),
        "lopo": folds,
        "logloss_before": mean_before,
        "logloss_after": mean_after,
        "logloss_delta": mean_after - mean_before,
        "identity_check_delta": self_delta,
        "test_mapping": {
            "max_abs_move": moved,
            "mean_shift": mean_shift,
        },
        "verdict": verdict,
        "context": "the September recipe's own mrank variant lands 1.8e-6 from "
                   "ours on the public board, so the prior was that this is "
                   "closed",
    }
    (OUT / "rank_calibration.json").write_text(json.dumps(artefact, indent=2))

    print("quantile alignment (OOF vs test predictions)")
    for a in alignment:
        print(f"  q={a['quantile']:<6} oof={a['oof']:.6f} test={a['test']:.6f} "
              f"|d|={a['abs_diff']:.6f}")
    print("\nleave-one-period-out")
    for f in folds:
        print(f"  period {f['period']}: {f['logloss_before']:.6f} -> "
              f"{f['logloss_after']:.6f} ({f['delta']:+.6f})")
    print(f"  mean: {mean_before:.6f} -> {mean_after:.6f} "
          f"({mean_after - mean_before:+.6f})")
    print(f"  identity check (mapping the OOF onto itself): {self_delta:+.3e}")
    print(f"\ntest-side effect: max move {moved:.6f}, mean shift {mean_shift:+.6f}")
    print(f"verdict: {verdict}")
    print(f"  -> {OUT / 'rank_calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
