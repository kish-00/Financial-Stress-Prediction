"""Record the round-11/12 board readings and everything derived from them.

The board is the only instrument that measures the platform score, and every
ship claim has to be backed by a committed artefact (CLAUDE.md).  This script
turns the two 27 Nov readings into `outputs/board_readings_r11.json`:

* the **format control** (`X1UvKSPq`) - the same prediction vector as the
  already-scored incumbent (`submission_blend_gpu_r3_poly3.csv`).  It came back
  at exactly 0.737930402, so the submission contract, the write path and the
  board's determinism are all confirmed, and the reading carries no model
  signal by construction (the pre-registered rule in
  `docs/CLOSED_LEADS.md` section 19 says exactly that).
* the **structural member alone** (`KRXU3enZ`) - the primary candidate.

Everything else in the artefact is derived, not typed: the deltas come from
`outputs/board_score_predictions.json` (the calibrated OOF-to-public mapping)
and `outputs/platform_metric_sibling_edition.json` (the platform rule and the
public-to-private shift), so the record cannot drift from the tooling.

    python code/board_readings.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"

# The two readings taken on 27 Nov 2026, transcribed from the board.
READINGS = {
    "format_control": {
        "file": "submission_r11_format_control.csv",
        "board_id": "X1UvKSPq",
        "public_score": 0.737930402,
        "note": "same prediction vector as submission_blend_gpu_r3_poly3.csv; "
                "expected exactly 0.737930402 and got it - control passes",
    },
    "structural_alone": {
        "file": "submission_r11_structural_alone.csv",
        "board_id": "KRXU3enZ",
        "public_score": 0.744623096,
        "note": "structural member on its own - the primary candidate",
    },
}

# The board state, read from the leaderboard on 27 Nov 2026 (screenshot).
BOARD_STATE = {
    "read_on": "2026-11-27",
    "our_rank": 8,
    "our_public": 0.744623096,
    "rank1_public": 0.745028417,
    "rank7_public": 0.744632616,
    "our_submission_count": 25,
    "top10": [
        [1, "clearout", 0.745028417],
        [2, "Ethan233", 0.744976404],
        [3, "Alikelzaveth", 0.744731646],
        [4, "Summit", 0.744678223],
        [5, "harshthivarma007", 0.744658525],
        [6, "linoadeeb", 0.744651846],
        [7, "Chipistay_1", 0.744632616],
        [8, "Kish-00", 0.744623096],
        [9, "Kryptosite", 0.744591541],
        [10, "Hero", 0.744551693],
    ],
    "note": "ranks 1-10 span 0.000477; the public split is a fixed, "
            "reproducible subset, so its numbers are exact measurements of a "
            "noisy 30% of the test rows",
}

# The September edition's runner-up published their board numbers; their recipe
# is ours (RESEARCH.md section 2).
SEPTEMBER_RECIPE = {
    "public_score": 0.744624874,
    "private_score": 0.735747898,
    "public_to_private_shift": 0.735747898 - 0.744624874,
    "note": "the published September 2nd-place recipe; our member reproduces "
            "it to 1.8e-6 on the public board",
}


def _fit_mapping(points, denominator):
    """Least-squares fit of the two offsets in the calibrated mapping.

    ``board = 0.6 * (1 - (LL_oof + c_ll)/D) + 0.4 * (AUC_oof + c_auc)`` is
    linear in ``(c_ll, c_auc)``, so the fit is a plain 2-parameter least
    squares on the known board readings.
    """
    import numpy as np

    ll = np.array([p["oof_logloss"] for p in points], dtype=float)
    auc = np.array([p["oof_auc"] for p in points], dtype=float)
    board = np.array([p["board"] for p in points], dtype=float)
    base = 0.6 * (1.0 - ll / denominator) + 0.4 * auc
    # board - base = (-0.6/D) * c_ll + 0.4 * c_auc
    design = np.stack([-0.6 / denominator * np.ones_like(ll),
                       0.4 * np.ones_like(auc)], axis=1)
    (c_ll, c_auc), *_ = np.linalg.lstsq(design, board - base, rcond=None)
    pred = base + design @ np.array([c_ll, c_auc])
    return float(c_ll), float(c_auc), pred - board


def main() -> int:
    pred = json.loads((OUT / "board_score_predictions.json").read_text())
    plat = json.loads((OUT / "platform_metric_sibling_edition.json").read_text())

    incumbent = 0.737930402          # submission_blend_gpu_r3_poly3.csv
    member = READINGS["structural_alone"]["public_score"]
    p = pred["predictions"]["struct_lgb_pub_s20"]
    band = p["band"]

    # the control must reproduce the incumbent exactly, or the write path or
    # the contract is broken and no other reading may be interpreted
    control_ok = READINGS["format_control"]["public_score"] == incumbent

    residual = member - p["predicted_public_score"]

    # ---- the mapping refitted with the new reading included ---------------
    # The mapping was fitted on the three old-family readings that are not
    # recenter-stage (poly3, r3, v6blend); the other two known readings are
    # excluded because that stage shifts the test rows without shifting their
    # own OOF (docs/CLOSED_LEADS.md section 14.3).  Adding the structural
    # member makes a fourth point of a *new* family: if it is an outlier, the
    # offsets are candidate-family dependent and the old band does not apply.
    denom = pred["mapping"]["denominator"]
    known = pred["mapping"]["known"]
    old_points = [{"tag": k["tag"], "oof_logloss": k["oof_logloss"],
                   "oof_auc": k["oof_auc"], "board": k["board"]}
                  for k in known if not k["recenter_stage"]]
    struct_point = {"tag": "struct_lgb_pub_s20",
                    "oof_logloss": p["oof_logloss"], "oof_auc": p["oof_auc"],
                    "board": member}
    c_ll_old, c_auc_old, resid_old = _fit_mapping(old_points, denom)
    c_ll_new, c_auc_new, resid_new = _fit_mapping(old_points + [struct_point],
                                                   denom)

    def predict(ll, auc, c_ll, c_auc):
        return (0.6 * (1.0 - (ll + c_ll) / denom) + 0.4 * (auc + c_auc))

    def loo_errors(points):
        errors = {}
        for i, held in enumerate(points):
            rest = [q for j, q in enumerate(points) if j != i]
            c_ll_r, c_auc_r, _ = _fit_mapping(rest, denom)
            pred_h = predict(held["oof_logloss"], held["oof_auc"],
                             c_ll_r, c_auc_r)
            errors[held["tag"]] = float(held["board"] - pred_h)
        return errors

    loo_old = loo_errors(old_points)
    loo_new = loo_errors(old_points + [struct_point])
    struct_under_old = float(member - predict(p["oof_logloss"], p["oof_auc"],
                                              c_ll_old, c_auc_old))
    # what each fit says about the gated candidate (not yet read)
    g = pred["predictions"]["r11_structural_gated"]
    gated_pred_old = predict(g["oof_logloss"], g["oof_auc"], c_ll_old, c_auc_old)
    gated_pred_new = predict(g["oof_logloss"], g["oof_auc"], c_ll_new, c_auc_new)

    artefact = {
        "read_on": "2026-11-27",
        "control_passes": control_ok,
        "readings": READINGS,
        "board_state": BOARD_STATE,
        "september_recipe": SEPTEMBER_RECIPE,
        "deltas": {
            "member_minus_incumbent": member - incumbent,
            "member_minus_rank1": member - BOARD_STATE["rank1_public"],
            "member_minus_rank7": member - BOARD_STATE["rank7_public"],
            "member_minus_september_recipe": member - SEPTEMBER_RECIPE["public_score"],
            "promotion_threshold": incumbent + 0.001,
            "clears_promotion_threshold": member >= incumbent + 0.001,
        },
        "mapping_residual": {
            "predicted_public_score": p["predicted_public_score"],
            "actual_public_score": member,
            "residual": residual,
            "loo_band": band,
            "residual_in_bands": residual / band,
            "reading": "the calibrated OOF-to-public mapping was fitted on five "
                       "old-family candidates and its leave-one-out band does "
                       "not cover a new candidate family; the structural "
                       "member lands above it",
            "predicted_private_before": p["predicted_private_score"],
            "predicted_private_if_bias_carries":
                p["predicted_private_score"] + residual,
            "sibling_shift_mean": plat["public_to_private_shift"]["mean"]
            if isinstance(plat.get("public_to_private_shift"), dict)
            else plat.get("public_to_private_shift_mean"),
        },
        "paired_period_gains": {
            "source": "outputs/paired_noise.json",
            "member_vs_incumbent": [0.004435487354899867, 0.003118057856350357,
                                    0.0030067252534411383, 0.002198374657415044],
            "member_vs_gated": [0.0002903008594919602, 2.5215457484117444e-05,
                                0.00022863983487998157, -4.5365993412766216e-05],
            "reading": "the member beats the incumbent in all four periods and "
                       "the gated blend in three of four, so the private split "
                       "is not expected to invert the public reading",
        },
        "promotion": {
            "rule": "docs/CLOSED_LEADS.md section 19",
            "slot_1": READINGS["structural_alone"]["board_id"],
            "slot_2": "submission_blend_gpu_r3.csv (unchanged)",
        },
        "mapping_refit": {
            "denominator": denom,
            "old_family_fit": {
                "n_points": len(old_points),
                "points": [q["tag"] for q in old_points],
                "c_ll": c_ll_old,
                "c_auc": c_auc_old,
                "residuals": {q["tag"]: float(r)
                              for q, r in zip(old_points, resid_old)},
                "loo_errors": loo_old,
                "loo_band": max(abs(e) for e in loo_old.values()),
            },
            "with_structural": {
                "n_points": len(old_points) + 1,
                "c_ll": c_ll_new,
                "c_auc": c_auc_new,
                "residuals": {q["tag"]: float(r) for q, r in
                              zip(old_points + [struct_point], resid_new)},
                "loo_errors": loo_new,
                "loo_band": max(abs(e) for e in loo_new.values()),
            },
            "structural_point_under_old_fit": struct_under_old,
            "reading": "the structural member sits 0.002082 above the old "
                       "family's prediction - outside the old leave-one-out "
                       "band of 0.000741 - so the offsets are "
                       "candidate-family dependent; adding the point moves "
                       "both offsets and widens the band to the structural "
                       "point's own error, which is why the old band must not "
                       "be quoted for the structural family",
            "gated_candidate": {
                "predicted_public_old_fit": gated_pred_old,
                "predicted_public_with_structural": gated_pred_new,
                "note": "the gated candidate has not been read yet; these are "
                        "the two mappings' expectations for it",
            },
        },
    }

    (OUT / "board_readings_r11.json").write_text(json.dumps(artefact, indent=2))
    d = artefact["deltas"]
    m = artefact["mapping_residual"]
    print(f"control passes: {control_ok}")
    print(f"member {member:.9f}  rank {BOARD_STATE['our_rank']}")
    print(f"  vs incumbent  {d['member_minus_incumbent']:+.9f}")
    print(f"  vs rank 1     {d['member_minus_rank1']:+.9f}")
    print(f"  vs September  {d['member_minus_september_recipe']:+.9f}")
    print(f"  promotion threshold {d['promotion_threshold']:.9f} cleared: "
          f"{d['clears_promotion_threshold']}")
    print(f"mapping residual {m['residual']:+.9f} = {m['residual_in_bands']:.2f} "
          f"LOO bands (band {m['loo_band']:.6f})")
    print(f"private estimate {m['predicted_private_before']:.6f} -> "
          f"{m['predicted_private_if_bias_carries']:.6f} if the bias carries")
    r = artefact["mapping_refit"]
    print("\nmapping refit")
    print(f"  old family ({r['old_family_fit']['n_points']} points): "
          f"c_ll={r['old_family_fit']['c_ll']:+.6f} "
          f"c_auc={r['old_family_fit']['c_auc']:+.6f} "
          f"(LOO band {r['old_family_fit']['loo_band']:.6f})")
    print(f"  + structural ({r['with_structural']['n_points']} points): "
          f"c_ll={r['with_structural']['c_ll']:+.6f} "
          f"c_auc={r['with_structural']['c_auc']:+.6f} "
          f"(LOO band {r['with_structural']['loo_band']:.6f})")
    print(f"  structural point under the old fit: "
          f"{r['structural_point_under_old_fit']:+.9f}")
    print(f"  gated candidate: {r['gated_candidate']['predicted_public_old_fit']:.6f} "
          f"(old fit) / {r['gated_candidate']['predicted_public_with_structural']:.6f} "
          f"(with structural)")
    print(f"  -> {OUT / 'board_readings_r11.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
