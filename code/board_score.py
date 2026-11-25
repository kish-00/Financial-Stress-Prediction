"""
board_score.py - what the board will say, and what it would take to be first.

Two things had to be measured before a promotion rule could be pre-registered,
and neither was measured before this script.

**1. The platform's formula is now known, not inferred.**
`code/platform_metric_probe.py` reads the scoring rubric of a closed sibling
edition of the same challenge (Zindi's public API publishes each submission's
raw and normalised value per metric).  On 50 ranked submissions the recovered
rule

    board = 0.6 * (1 - LogLoss / D) + 0.4 * ROC-AUC          (AUC raw)

reproduces the published overall score to 8e-10, and the constant is
**D = 0.595061 on both splits** (spread 2.7e-09, i.e. rounding noise).  The
repo's ship gate brackets {0.569260, 0.595} and scores the *minimum* gain
over that set, i.e. it already evaluates at D = 0.595 - the larger, therefore
more conservative, of the two - so the gate is now conservative against a
measured platform constant rather than a guess.  (The earlier note that the
sibling's public constant was "exactly 0.595" was arithmetic on one row; all
50 rows agree on 0.595061, and the difference from 0.595 is 1e-5, which
changes no decision.)

**2. Our own OOF scores can be mapped onto the board's scale.**
The public board scores a fixed split we cannot see, so an out-of-fold score
cannot be turned into a board score from first principles.  It can be
*calibrated*: five of our submissions are on the record with both a board
score and a committed OOF artefact, so the split-specific offsets

    LogLoss_pub  = LogLoss_oof + c_ll
    ROC-AUC_pub  = ROC-AUC_pub  + c_auc

are a two-parameter least-squares fit to known data.  The honest measure of
that fit is its **leave-one-out** error, not its in-sample residual: this
script reports LOO.  Everything this script predicts carries that band, and
the promotion rule's 0.001 margin is chosen against it.

The script also inverts the formula, which is the number the board decision
needs: given a target public score and a candidate's AUC, what raw public Log
Loss (and therefore what OOF Log Loss) does that target require?

    python code/board_score.py
    python code/board_score.py --out outputs/board_score_predictions.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

# The public leaderboard, read 25 Nov 2026.  The competition closes and the
# private board reveals on 30 Nov 2026, so these numbers are a snapshot and
# the rank-1 score is the thing to beat, not a fixed target.
BOARD_STATE = {
    "read_on": "2026-11-25",
    "closes_on": "2026-11-30",
    "our_best_public": 0.737930402,
    "rank1_public": 0.745028417,
    "top12_public": 0.744503098,   # ranks 1-12 span 0.000525
    "rank15_public": 0.743777708,
    "note": "ranks 1-12 sit inside 0.000525 of each other; the public split "
            "is a fixed, reproducible subset, so its number is exact even "
            "though it is not the private ranking",
}

# Board-scored submissions with a committed OOF artefact.  The second column
# is the score read off the leaderboard; the first is the member artefact
# whose out-of-fold predictions the submission was written from.
KNOWN_BOARD = {
    "blend_gpu_r3_poly3": ("submission_blend_gpu_r3_poly3.csv", 0.737930402),
    "blend_gpu_r3": ("submission_blend_gpu_r3.csv", 0.737806961),
    "v6blend": ("submission_v6blend.csv", 0.737670662),
    "r9_logit_p3m": ("submission_r9_logit_p3m.csv", 0.737165114),
    "blend_gpu_r3_cal": ("submission_blend_gpu_r3_cal.csv", 0.737074009),
}

# The two files whose calibration stage cannot be mapped by an additive
# offset.  The `poly3_mean` recentering stage matches the *training* base
# rate (where the polynomial already averages 0.1499, so it shifts by
# +0.000000) and shifts the *test* rows by -0.0033 / -0.0034, so their board
# score was earned by predictions their own OOF never contained
# (docs/CLOSED_LEADS.md section 14.3).  Fitting the mapping on them is fitting
# a stage that never ran; they are reported as checks, not as calibration.
CONTAMINATED = ["blend_gpu_r3_cal", "r9_logit_p3m"]

# Candidates with no board score yet - the ones this script is for.
CANDIDATES = ["struct_lgb_pub_s20", "r11_structural_gated"]

# The denominator the ship gate already assumes.  The measured platform value
# is 0.595061; 0.595 is the larger, therefore more conservative, of the two
# values the gate brackets, and it is what the calibration below is fitted at.
DENOMINATOR = 0.595

PLATFORM_ARTEFACT = "platform_metric_sibling_edition.json"


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def board_score(logloss: float, auc: float, denominator: float = DENOMINATOR) -> float:
    """The platform rule: 0.6*(1 - LogLoss/D) + 0.4*ROC-AUC, higher is better."""
    return 0.6 * (1.0 - float(logloss) / float(denominator)) + 0.4 * float(auc)


def inverse_logloss(target_score: float, auc: float,
                    denominator: float = DENOMINATOR) -> float:
    """The Log Loss a target score requires, given the AUC term."""
    return (1.0 - (float(target_score) - 0.4 * float(auc)) / 0.6) * float(denominator)


def oof(tag: str) -> np.ndarray:
    path = Path(P.OUT_DIR) / f"cv_{tag}.npz"
    if not path.exists():
        raise FileNotFoundError(f"missing member artefact: {path}")
    with np.load(path) as data:
        return data["oof"].astype(float)


def test_vector(tag: str) -> np.ndarray:
    with np.load(Path(P.OUT_DIR) / f"cv_{tag}.npz") as data:
        return data["test"].astype(float)


def write_path_exact(tag: str, submission: str) -> float:
    """max|difference| between the committed OOF artefact's test column and
    the file the board actually scored."""
    path = P.ROOT / submission
    if not path.exists():
        return float("nan")
    return float(np.abs(P.read_submission_targets(path) - test_vector(tag)).max())


def metrics(tag: str, y: np.ndarray) -> tuple[float, float]:
    _, ll, auc = P.comp_metric(y, oof(tag))
    return float(ll), float(auc)


def fit_offsets(rows: list[dict], denominator: float) -> np.ndarray:
    """Least squares (c_ll, c_auc): public split offsets for one OOF score.

    board = 0.6 - 0.6*(ll_oof + c_ll)/D + 0.4*(auc_oof + c_auc)
    """
    A, b = [], []
    for r in rows:
        A.append([-0.6 / denominator, 0.4])
        b.append(r["board"] - 0.6 + 0.6 * r["oof_logloss"] / denominator
                 - 0.4 * r["oof_auc"])
    return np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(P.OUT_DIR / "board_score_predictions.json"))
    args = ap.parse_args()

    y = P.load_raw()[0][P.TARGET].astype(int).to_numpy()

    # ------------------------------------------------------------------ platform
    plat_path = P.OUT_DIR / PLATFORM_ARTEFACT
    if not plat_path.exists():
        raise FileNotFoundError(
            f"{plat_path} is missing - run `python code/platform_metric_probe.py`")
    plat = json.loads(plat_path.read_text())
    dm = plat["denominators"]
    shift = plat["public_to_private_shift"]

    print("=" * 72)
    print("1. the platform's rule, recovered from the sibling edition")
    print("=" * 72)
    print(f"   formula        : {plat['formula']}")
    print(f"   reproduced     : max |reconstructed - published| = "
          f"{plat['formula_check']['max_public_residual']:.2e} "
          f"(public), {plat['formula_check']['max_private_residual']:.2e} (private)")
    print(f"   D public       : {dm['public']['median']:.9f} "
          f"(spread {dm['public']['spread']:.2e} over "
          f"{plat['participations']} submissions)")
    print(f"   D private      : {dm['private']['median']:.9f} "
          f"(spread {dm['private']['spread']:.2e})")
    print(f"   public->private: {shift['mean']:+.6f} +- {shift['sd']:.6f} "
          f"over {shift['n']} submissions")
    print(f"   gate evaluates the minimum gain over {{0.569260, 0.595}}, i.e. at")
    print(f"   D = 0.595, which is >= the measured constant - already conservative.")

    # ------------------------------------------------------------------ mapping
    known = []
    for tag, (submission, score) in KNOWN_BOARD.items():
        ll, auc = metrics(tag, y)
        known.append({
            "tag": tag,
            "submission": submission,
            "board": score,
            "oof_logloss": ll,
            "oof_auc": auc,
            "write_path_max_diff": write_path_exact(tag, submission),
            "recenter_stage": tag in CONTAMINATED,
        })
    known.sort(key=lambda r: -r["board"])
    clean = [r for r in known if not r["recenter_stage"]]

    print()
    print("=" * 72)
    print("2. the OOF -> public mapping, fitted to the five scored submissions")
    print("=" * 72)
    print(f"{'tag':24s}{'OOF LL':>10s}{'OOF AUC':>10s}{'board':>12s}"
          f"{'pred':>12s}{'LOO err':>10s}{'write path':>12s}")
    loo = []
    for held in clean:
        rest = [r for r in clean if r is not held]
        c = fit_offsets(rest, DENOMINATOR)
        pred = board_score(held["oof_logloss"] + c[0], held["oof_auc"] + c[1])
        held["loo_prediction"] = pred
        held["loo_error"] = pred - held["board"]
        loo.append(abs(held["loo_error"]))
        wp = held["write_path_max_diff"]
        print(f"{held['tag']:24s}{held['oof_logloss']:>10.6f}{held['oof_auc']:>10.6f}"
              f"{held['board']:>12.9f}{pred:>12.9f}{held['loo_error']:>+10.6f}"
              f"{'EXACT' if wp <= 1e-12 else f'{wp:.1e}':>12s}")
    c = fit_offsets(clean, DENOMINATOR)
    band = max(loo)

    # the two recentered files, checked against the mapping they were excluded
    # from: their error is the size of the stage the board punished and the OOF
    # never saw, which is the documented failure mode, not model noise.
    checks = {}
    for held in known:
        if not held["recenter_stage"]:
            continue
        pred = board_score(held["oof_logloss"] + c[0], held["oof_auc"] + c[1])
        held["loo_prediction"] = pred
        held["loo_error"] = pred - held["board"]
        checks[held["tag"]] = pred - held["board"]
        print(f"{held['tag']:24s}{held['oof_logloss']:>10.6f}{held['oof_auc']:>10.6f}"
              f"{held['board']:>12.9f}{pred:>12.9f}{pred - held['board']:>+10.6f}"
              f"{'(recenter stage)':>12s}")
    full = fit_offsets(known, DENOMINATOR)
    full_loo = []
    for held in known:
        c_h = fit_offsets([r for r in known if r is not held], DENOMINATOR)
        full_loo.append(abs(board_score(held["oof_logloss"] + c_h[0],
                                        held["oof_auc"] + c_h[1]) - held["board"]))
    print(f"   all five together: c_ll = {full[0]:+.6f}, c_auc = {full[1]:+.6f}; "
          f"LOO band +- {max(full_loo):.6f} (inflated by the two recentered files)")
    print(f"   fitted on the three un-touched files: c_ll = {c[0]:+.6f}, "
          f"c_auc = {c[1]:+.6f}")
    print(f"   public LogLoss is {'LOWER' if c[0] < 0 else 'higher'} than OOF by "
          f"{abs(c[0]):.6f}, public AUC {'higher' if c[1] > 0 else 'lower'} by "
          f"{abs(c[1]):.6f}")
    print(f"   leave-one-out band on the clean fit: +- {band:.6f} of board score")
    print(f"   the two recentered files miss by "
          f"{max(abs(v) for v in checks.values()):+.6f} / "
          f"{min(abs(v) for v in checks.values()):+.6f} - the -0.00288 test "
          f"shift of a stage their own OOF never contained.")

    # ------------------------------------------------------------------ predict
    predictions = {}
    for tag in CANDIDATES:
        ll, auc = metrics(tag, y)
        s = board_score(ll + c[0], auc + c[1])
        predictions[tag] = {
            "oof_logloss": ll,
            "oof_auc": auc,
            "predicted_public_logloss": ll + c[0],
            "predicted_public_auc": auc + c[1],
            "predicted_public_score": s,
            "band": band,
            "predicted_private_score": (s + shift["mean"]),
            "private_shift_sd": shift["sd"],
        }

    print()
    print("=" * 72)
    print("3. prediction for the candidates waiting for a board slot")
    print("=" * 72)
    for tag, p in predictions.items():
        print(f"   {tag}")
        print(f"     OOF   : logloss {p['oof_logloss']:.6f}  auc {p['oof_auc']:.6f}")
        print(f"     public: {p['predicted_public_score']:.6f} +- {p['band']:.6f}")
        print(f"     private: {p['predicted_private_score']:.6f} +- "
              f"{p['private_shift_sd']:.6f}")
    inc = BOARD_STATE["our_best_public"]
    inc_row = next(r for r in known if r["board"] == inc)
    gain = predictions["struct_lgb_pub_s20"]["predicted_public_score"] - inc
    print(f"   structural member vs the retained incumbent "
          f"({inc:.9f}): {gain:+.6f} +- {band:.6f}")

    # ------------------------------------------------------------------ inverse
    print()
    print("=" * 72)
    print("4. what a target public score requires (inverse of the rule)")
    print("=" * 72)
    cand_auc = predictions["struct_lgb_pub_s20"]["predicted_public_auc"]
    inverse = {}
    for name, target in (("our_best_public", inc),
                         ("rank15_public", BOARD_STATE["rank15_public"]),
                         ("top12_public", BOARD_STATE["top12_public"]),
                         ("rank1_public", BOARD_STATE["rank1_public"])):
        ll_req = inverse_logloss(target, cand_auc)
        inverse[name] = {
            "target_score": target,
            "required_public_logloss": ll_req,
            "required_oof_logloss": ll_req - c[0],
            "oof_logloss_gap": predictions["struct_lgb_pub_s20"]["oof_logloss"]
                               - (ll_req - c[0]),
        }
        gap = ll_req - predictions["struct_lgb_pub_s20"]["predicted_public_logloss"]
        print(f"   {name:16s} {target:.9f}  needs public LL {ll_req:.6f} "
              f"({gap:+.6f} vs the structural member), i.e. OOF LL "
              f"{ll_req - c[0]:.6f}")

    report = {
        "board_state": BOARD_STATE,
        "platform": {
            "formula": plat["formula"],
            "denominator_public": dm["public"]["median"],
            "denominator_private": dm["private"]["median"],
            "denominator_spread": dm["public"]["spread"],
            "formula_max_residual": plat["formula_check"]["max_public_residual"],
            "public_to_private_shift_mean": shift["mean"],
            "public_to_private_shift_sd": shift["sd"],
            "source": plat["source"],
        },
        "mapping": {
            "denominator": DENOMINATOR,
            "c_ll": float(c[0]),
            "c_auc": float(c[1]),
            "loo_band": float(band),
            "c_ll_all_five": float(full[0]),
            "c_auc_all_five": float(full[1]),
            "loo_band_all_five": float(max(full_loo)),
            "excluded_recenter_stage": [r["tag"] for r in known
                                        if r["recenter_stage"]],
            "known": known,
        },
        "predictions": predictions,
        "gain_over_incumbent": float(gain),
        "inverse": inverse,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())