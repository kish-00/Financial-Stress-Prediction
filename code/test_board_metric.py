"""
Regression tests for the round-11 objective reversal.

Rounds 4-10 selected every model, blend weight and calibration stage on
`P.lb_metric` = 1 - RMSE.  Round 11 reversed that: the competition's written
rule is Log Loss (60%) + ROC-AUC (40%), each normalised by the platform
before the weighted average, and the un-normalised form of it lives in
`P.comp_metric` / `P.board_metric` / `P.board_score`.

This file pins down three things:

1. the metric identities - `board_metric` is `comp_metric`, `board_score` is
   `-comp_metric` (higher is better), and `lb_metric` is still exactly
   1 - RMSE (it is kept only so the recorded artefacts of rounds 4-10 stay
   reproducible);

2. the temporal structure - train.csv is customer-major, the period is the row
   index mod 4, and every period holds exactly 10,000 rows and exactly 1,500
   positives.  Random stratified CV averages the per-period differences away,
   and the per-period spread of the shipped pipeline (~0.0071 in comp_metric)
   is larger than the whole gap to the leaderboard leader;

3. the board's metric is not 1-RMSE, and the board score tracks OOF log loss
   1:1.  The level-shift probe family (four board-scored files that differ
   from the shipped submission only by an additive shift) is the evidence:
     * under the literal 1-RMSE reading the family implies mutually
       impossible positive rates on the scored rows;
     * the written LL+AUC rule fits the five board scores ~4x better than any
       affine function of RMSE;
     * the board's response to a pure level shift IS the log-loss response
       (|dScore/dLogLoss| ~ 1 for all three probes, and the AUC part of the
       metric does not move at all).

Run:
    python code/test_board_metric.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.metrics import log_loss, roc_auc_score

import pipeline as P

# --------------------------------------------------------------------------- #
# board data (read off the leaderboard; the files are in the repo root)
# --------------------------------------------------------------------------- #
REFERENCE_FILE = "submission_blend_gpu_r3_poly3.csv"
REFERENCE_SCORE = 0.737930402

# the shift family: every file is the reference plus an additive shift
SHIFT_FAMILY = {
    #  file                                     board score   shift
    "submission_blend_gpu_r3_cal.csv": (0.737074009, None),
    "submission_probe_poly3_p005.csv": (0.737361044, +0.005),
    "submission_probe_poly3_p015.csv": (0.733649667, +0.015),
    "submission_probe_poly3_p030.csv": (0.726385180, +0.030),
}

# the OOF of the shipped pipeline (nested calibrated poly3)
OOF_NPZ = "cv_r10_prob_p3.npz"

# the reference's OOF metrics, for reference in the prints
REF_LL = 0.229829
REF_AUC = 0.920526


def check(name: str, got, want, tol: float = 0.0) -> None:
    if isinstance(want, (tuple, list, bool, str)):
        ok = got == want
        shown = f"{got!r}, want {want!r}"
    else:
        ok = abs(got - want) <= tol
        shown = f"{got:.8f}, want {want:.8f} +/- {tol:g}"
    print(f"  {'ok  ' if ok else 'FAIL'}  {name}: {shown}")
    if not ok:
        raise AssertionError(name)


# --------------------------------------------------------------------------- #
# 1. metric identities
# --------------------------------------------------------------------------- #
def metric_identity_tests() -> None:
    print("metric identities:")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 4000)
    p = np.clip(rng.random(4000), 1e-3, 1 - 1e-3)

    sc, ll, auc = P.comp_metric(y, p)
    check("board_metric == comp_metric", P.board_metric(y, p), (sc, ll, auc))
    check("board_score == -comp_metric", P.board_score(y, p), -sc, 1e-15)

    # the written rule, exactly
    check("comp_metric is 0.6*LL + 0.4*(1-AUC)", sc,
          0.6 * ll + 0.4 * (1.0 - auc), 1e-15)

    # the legacy diagnostic is still exactly 1 - RMSE
    rmse = float(np.sqrt(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2)))
    check("lb_metric is 1 - RMSE", P.lb_metric(y, p), 1.0 - rmse, 1e-15)

    # and the two are NOT the same function - this is the round-11 finding
    check("lb_metric and board_score differ", abs(P.lb_metric(y, p)
                                                   - P.board_score(y, p)) > 1e-3,
          True)

    # a perfect prediction: LL -> 0, AUC -> 1, so comp -> 0 and board_score -> 0
    # (the probabilities are clipped at 1e-7, so LL is ~1e-7, not exactly 0)
    perfect = y.astype(float)
    check("a perfect prediction scores 0 on the board metric",
          P.board_score(y, perfect), 0.0, 1e-6)
    # ... while 1-RMSE still reports 1 - 0 = 1
    check("... and 1 on the legacy diagnostic", P.lb_metric(y, perfect),
          1.0, 1e-12)


# --------------------------------------------------------------------------- #
# 2. temporal structure
# --------------------------------------------------------------------------- #
def period_structure_tests() -> None:
    print("\ntemporal structure:")
    df = pd.read_csv(P.DATA_DIR / "Train.csv")
    y = df[P.TARGET].to_numpy()
    n = len(y)

    per = P.period_index(n)
    check("period_index covers every row", per.shape, (n,))
    counts = np.bincount(per, minlength=P.N_PERIODS)
    check("every period holds 10,000 rows", counts.tolist(),
          [10000] * P.N_PERIODS)

    for k in range(P.N_PERIODS):
        m = per == k
        check(f"period {k + 1} holds exactly 1,500 positives", int(y[m].sum()),
              1500)
        check(f"period {k + 1} base rate is exactly 0.15", float(y[m].mean()),
              0.15, 1e-12)

    # customer-major: arpu is constant inside every consecutive block of 4
    blocks = df["arpu"].to_numpy()[:n].reshape(-1, P.N_PERIODS)
    check("arpu is constant inside every customer block",
          bool((blocks == blocks[:, :1]).all()), True)

    # period_metrics must agree with comp_metric on each period
    oof = np.load(P.OUT_DIR / OOF_NPZ)["oof"]
    rows = P.period_metrics(y, oof)
    check("period_metrics returns one row per period", len(rows), P.N_PERIODS)
    for row in rows:
        m = per == row["period"] - 1
        sc, ll, auc = P.comp_metric(y[m], oof[m])
        check(f"period {row['period']} comp", row["comp"], sc, 1e-12)
        check(f"period {row['period']} logloss", row["logloss"], ll, 1e-12)
        check(f"period {row['period']} auc", row["auc"], auc, 1e-12)
    # the per-period spread is larger than the whole gap to the leader
    spread = max(r["comp"] for r in rows) - min(r["comp"] for r in rows)
    check("per-period spread exceeds the 0.0067 gap to rank 1", spread > 0.0067,
          True)
    print(f"        (per-period comp: "
          f"{', '.join(f'{r['comp']:.6f}' for r in rows)}, spread {spread:.6f})")


# --------------------------------------------------------------------------- #
# 3. the probe algebra - the board is not 1-RMSE
# --------------------------------------------------------------------------- #
def _load_shift_family():
    """(names, board scores, mean shift, mean squared shift, mean prediction)."""
    ref = pd.read_csv(P.ROOT / REFERENCE_FILE)["Target"].to_numpy()
    names, scores, md, m2d = [], [], [], []
    for fname, (score, _shift) in SHIFT_FAMILY.items():
        p = pd.read_csv(P.ROOT / fname)["Target"].to_numpy()
        d = p - ref
        names.append(fname.replace("submission_", "").replace(".csv", ""))
        scores.append(score)
        md.append(float(d.mean()))
        m2d.append(float((d ** 2).mean()))
    return names, np.array(scores), np.array(md), np.array(m2d), float(ref.mean())


def probe_algebra_tests() -> None:
    print("\nprobe algebra (the board is not 1-RMSE):")
    names, scores, md, m2d, m_pred = _load_shift_family()

    # ---------------------------------------------------------------- (a)
    # Under the literal 1-RMSE reading the board score *is* 1 - RMSE, so the
    # board's RMSE is known for every member of the family.  The RMSE
    # identity for a shifted prediction is
    #
    #     RMSE(shift)^2 - RMSE(ref)^2 = 2*mean_R(d*(p_ref - y)) + mean_R(d^2)
    #
    # and with d ~ constant that is 2*mean(d)*(m - b) + mean(d^2), where
    # m = mean_R(p_ref) and b = the positive rate on the scored rows.  So
    # every member of the family implies ITS OWN positive rate, and the
    # hypothesis requires them to be the same number.
    rmse_ref = 1.0 - REFERENCE_SCORE
    m = m_pred
    rates = {}
    for name, score, d_mean, d2_mean in zip(names, scores, md, m2d):
        rmse = 1.0 - score
        c = (rmse ** 2 - rmse_ref ** 2 - d2_mean) / (2.0 * d_mean)
        rates[name] = m - c
    print("        implied positive rate on the scored rows, under 1-RMSE:")
    for name, r in rates.items():
        print(f"          {name:26s} {r:.6f}")
    spread = max(rates.values()) - min(rates.values())
    # the public split is ~6,000 rows, so its positive rate carries a
    # sampling error of about +-0.006; the family implies a spread ~20x that
    check("1-RMSE implies mutually impossible positive rates", spread > 0.10,
          True)
    check("... the spread is far beyond the sampling error of a 6,000-row "
          "split", spread > 10 * 0.006, True)
    for name, want in (("blend_gpu_r3_cal", 0.229566),
                       ("probe_poly3_p005", 0.125427),
                       ("probe_poly3_p015", 0.084145),
                       ("probe_poly3_p030", 0.063313)):
        check(f"implied rate for {name}", rates[name], want, 5e-4)

    # ---------------------------------------------------------------- (b)
    # Fit both candidate metrics to the five board scores of the family (the
    # reference plus the four shifts) and compare the residuals.
    oof = np.load(P.OUT_DIR / OOF_NPZ)["oof"]
    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].to_numpy().astype(int)

    all_names = [REFERENCE_FILE] + list(SHIFT_FAMILY)
    all_scores = np.array([REFERENCE_SCORE] + [s for s, _ in SHIFT_FAMILY.values()])
    all_md = np.array([0.0] + list(md))
    all_m2d = np.array([0.0] + list(m2d))

    # the shift each member applies to the OOF predictions, so the OOF
    # metrics of every member can be computed on the same footing
    ref_file = pd.read_csv(P.ROOT / REFERENCE_FILE)["Target"].to_numpy()
    oof_shift = [0.0]
    for fname in SHIFT_FAMILY:
        d = pd.read_csv(P.ROOT / fname)["Target"].to_numpy() - ref_file
        oof_shift.append(float(d.mean()))

    lls, aucs = [], []
    for sh in oof_shift:
        p = np.clip(oof + sh, 5e-4, 1 - 5e-4)
        lls.append(log_loss(y, p, labels=[0, 1]))
        aucs.append(roc_auc_score(y, p))
    lls, aucs = np.array(lls), np.array(aucs)

    # (i) board = A + B * RMSE, with the board's RMSE of the reference fixed
    #     at its literal 1-RMSE value and the residual mean c free
    def rmse_resid(params):
        A, B, c = params
        return A + B * np.sqrt(rmse_ref ** 2 + 2 * c * all_md + all_m2d) \
            - all_scores

    fit_rmse = least_squares(rmse_resid, [0.75, -1.0, 0.0])
    rms_rmse = float(np.sqrt(np.mean(fit_rmse.fun ** 2)))

    # (ii) board = A + B * LogLoss + C * (1 - ROC-AUC)  (the written rule)
    def ll_resid(params):
        A, B, C = params
        return A + B * lls + C * (1.0 - aucs) - all_scores

    fit_ll = least_squares(ll_resid, [0.0, -1.0, 0.0])
    rms_ll = float(np.sqrt(np.mean(fit_ll.fun ** 2)))

    print(f"        affine-in-RMSE fit: rms residual {rms_rmse:.6f} "
          f"(max {np.abs(fit_rmse.fun).max():.6f})")
    print(f"        LL + AUC fit      : rms residual {rms_ll:.6f} "
          f"(max {np.abs(fit_ll.fun).max():.6f}, "
          f"B={fit_ll.x[1]:.4f} per unit log loss)")
    check("the written metric fits the board scores at least 2.5x better than "
          "any affine function of RMSE", rms_rmse > 2.5 * rms_ll, True)
    check("... and its worst residual is smaller too",
          float(np.abs(fit_rmse.fun).max()) > 2.0 * float(np.abs(fit_ll.fun).max()),
          True)

    # ---------------------------------------------------------------- (c)
    # The board's response to a pure level shift: log loss moves it, RMSE
    # barely does, and ROC-AUC does not move at all (a shift is monotone).
    base_ll = lls[0]
    base_auc = aucs[0]
    for fname, (score, _shift) in SHIFT_FAMILY.items():
        if fname.endswith("cal.csv"):
            continue                     # a downward shift, not a probe
        d = (pd.read_csv(P.ROOT / fname)["Target"].to_numpy() - ref_file).mean()
        p = np.clip(oof + d, 5e-4, 1 - 5e-4)
        ll = log_loss(y, p, labels=[0, 1])
        auc = roc_auc_score(y, p)
        rmse = 1.0 - float(np.sqrt(np.mean((p - y) ** 2)))
        rmse0 = 1.0 - float(np.sqrt(np.mean((oof - y) ** 2)))
        d_score = score - REFERENCE_SCORE
        sens_ll = d_score / (ll - base_ll)
        sens_rmse = d_score / (rmse - rmse0)
        tag = fname.replace("submission_probe_poly3_", "").replace(".csv", "")
        print(f"        {tag}: dScore {d_score:+.6f}  dLL {ll - base_ll:+.6f}  "
              f"dAUC {auc - base_auc:+.6f}  dRMSE {rmse - rmse0:+.6f}")
        check(f"{tag}: the board moves with log loss, ~1 unit per unit",
              sens_ll, -1.0, 0.25)
        check(f"{tag}: ROC-AUC does not move at all", abs(auc - base_auc),
              0.0, 1e-4)
        check(f"{tag}: RMSE moves at least 5x less than the board score",
              abs(sens_rmse) > 5.0, True)

    # the reference's own OOF numbers, for the record
    check("the reference's OOF log loss", float(base_ll), REF_LL, 5e-6)
    check("the reference's OOF ROC-AUC", float(base_auc), REF_AUC, 5e-6)


if __name__ == "__main__":
    metric_identity_tests()
    period_structure_tests()
    probe_algebra_tests()
    print("\nall board-metric tests passed")
