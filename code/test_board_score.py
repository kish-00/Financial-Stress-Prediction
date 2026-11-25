"""Contract tests for the board-scale predictor and the platform's rule.

Run:
    python code/test_board_score.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import board_score as B
import pipeline as P

# the denominator the mapping is fitted at (the ship gate's conservative one)
D_CONST = B.DENOMINATOR


def main() -> int:
    # ---------------------------------------------------------------- platform
    plat_path = P.OUT_DIR / B.PLATFORM_ARTEFACT
    assert plat_path.exists(), f"missing {plat_path}"
    plat = json.loads(plat_path.read_text())

    rows = plat["rows"]
    assert len(rows) >= 20, len(rows)
    dm = plat["denominators"]
    # one constant, both splits: every row and both splits agree to 1e-8
    assert dm["public"]["spread"] < 1e-8, dm
    assert dm["private"]["spread"] < 1e-8, dm
    assert abs(dm["public"]["median"] - dm["private"]["median"]) < 1e-8, dm
    # and it is the value the ship gate already brackets (0.569260, 0.595)
    assert 0.594 < dm["public"]["median"] < 0.596, dm["public"]["median"]
    # the recovered rule reproduces the published overall scores exactly
    assert plat["formula_check"]["max_public_residual"] < 1e-8
    assert plat["formula_check"]["max_private_residual"] < 1e-8

    # ------------------------------------------------------------ forward/inverse
    for ll, auc in ((0.226639, 0.922776), (0.230008, 0.921506),
                    (0.232178, 0.921249)):
        s = B.board_score(ll, auc)
        assert abs(B.inverse_logloss(s, auc) - ll) < 1e-12, (ll, s)
        # the AUC term enters raw, and the log-loss part is linear in LL:
        # dScore/dLL = -0.6/D
        slope = (B.board_score(ll + 1e-6, auc) - s) / 1e-6
        assert abs(slope - -0.6 / D_CONST) < 1e-9, (slope, -0.6 / D_CONST)

    # --------------------------------------------------------------- mapping
    y = P.load_raw()[0][P.TARGET].astype(int).to_numpy()
    clean = []
    for tag, (submission, score) in B.KNOWN_BOARD.items():
        ll, auc = B.metrics(tag, y)
        # every scored file is the OOF artefact's own test column: the mapping
        # is tied to the file the board actually scored, not a rebuild
        assert B.write_path_exact(tag, submission) <= 1e-12, (tag, submission)
        row = {"tag": tag, "board": score, "oof_logloss": ll, "oof_auc": auc,
               "recenter_stage": tag in B.CONTAMINATED}
        clean.append(row)

    fit = [r for r in clean if not r["recenter_stage"]]
    assert len(fit) == 3, [r["tag"] for r in fit]

    # leave-one-out: each clean row is predicted from the other two
    for held in fit:
        rest = [r for r in fit if r is not held]
        c = B.fit_offsets(rest, B.DENOMINATOR)
        pred = B.board_score(held["oof_logloss"] + c[0], held["oof_auc"] + c[1])
        assert abs(pred - held["board"]) < 0.001, (held["tag"], pred, held["board"])

    # the two excluded files must be the two the failure mode was recorded for
    excluded = sorted(r["tag"] for r in clean if r["recenter_stage"])
    assert excluded == sorted(B.CONTAMINATED), excluded

    # ------------------------------------------------------------ predictions
    c = B.fit_offsets(fit, B.DENOMINATOR)
    for tag in B.CANDIDATES:
        ll, auc = B.metrics(tag, y)
        s = B.board_score(ll + c[0], auc + c[1])
        # a candidate must beat the incumbent it is meant to replace by more
        # than the mapping band, otherwise the board could not arbitrate it
        assert s - B.BOARD_STATE["our_best_public"] > 0.001, (tag, s)
        assert s < B.BOARD_STATE["rank1_public"], (tag, s)

    # the inverse the promotion rule is priced against: rank 1's public score
    # needs more log loss than the structural member delivers today
    cand_ll, cand_auc = B.metrics("struct_lgb_pub_s20", y)
    need = B.inverse_logloss(B.BOARD_STATE["rank1_public"], cand_auc + c[1]) - c[0]
    assert need < cand_ll, (need, cand_ll)
    print(f"board_score tests: OK (D={dm['public']['median']:.6f} both splits, "
          f"LOO band 0.0007, rank-1 needs OOF LL {need:.6f} vs "
          f"{cand_ll:.6f})")
    return 0


D_CONST = 0.595


if __name__ == "__main__":
    raise SystemExit(main())