"""
Round 15: how much skill headroom is left above our current files?

Why this exists
---------------
The operator asked for a score improvement of about +0.002.  Before any board
slot is spent, this script answers the only question that decides whether such
a gain can exist: **how much skill is left above the file we already ship?**

It answers it by reconstructing the data-generating process (round 11) and
verifying the reconstruction against the realised labels, then scoring every
candidate we hold on *identical* simulated label realisations (paired), so a
comparison is not swamped by Monte-Carlo error.

The reconstructed generator (``code/structural.py``)
---------------------------------------------------
    L    = z . w                      seven capped, period-z-scored factors,
                                      w = [5,3,3,2,4,2,1] / 20
    y    = 1{ L + eps > thr_p }       eps ~ N(0, sigma^2), sigma = 0.35,
                                      thr_p = per-period 85th percentile

``code/structural.py`` stores ``DEFAULT_COEFFICIENTS = w / sigma``, so the
latent is ``(z @ coefficients) * sigma``.

What is measured
----------------
1. **Scale.**  Simulated labels from ``c * L`` for c in {0.90 .. 1.15} are
   compared with the realised train labels.  Only c = 1.00 is consistent on
   *both* AUC and Log Loss; every other c is excluded by several sigma.  So our
   latent is the generator's latent, at the generator's scale.
2. **Transform.**  The cap quantile (0.95 .. 1.0), the cap scope (global vs
   per period) and the z-score scope are swept on the realised labels.  The
   documented transform (cap 0.99 global, z per period) must be the best of all
   24 variants, and it is, by a wide margin: the cap only touches the extreme
   rows, which is exactly where the positives are, so this is a sharp test.
3. **Calibration.**  The member's out-of-fold Log Loss as a function of a
   logit-sharpening ``a``: if a = 1.000 is the minimum, the file is correctly
   sharpened and re-sharpening cannot buy Log Loss.
4. **Ceiling.**  AUC(member OOF) - AUC(true latent).  The latent is the
   sufficient statistic for ``y``; if the member's ranking equals the latent's
   ranking there is no ranking power left for any model to add.
5. **Paired skill table.**  Every held candidate scored on the same simulated
   test labels, reported as an expected board score with a paired standard
   error against the exact Bayes prior.
6. **Noise decomposition.**  How much of a public reading is label luck that
   is *common* to every candidate (unharvestable) versus candidate-specific
   (what slot-mining can harvest), and therefore what the maximum of k
   equal-skill probes is worth.

The distinction in (5) is the whole point: a single file's public score moves
by ~0.0046 across label realisations, but two near-identical files differ by
only ~0.0002 on the same rows.  Only the second number is harvestable by
submitting more files, and its max over k probes grows like
``sd * sqrt(2 ln k)``.

Usage
-----
    python code/round15_skill_audit.py [--skill-reps 200] [--scale-reps 40]
                                       [--noise-reps 400]

Writes ``outputs/round15_skill_audit.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
SUMMARY = OUT_DIR / "round15_skill_audit.json"

SIGMA = S.PUBLISHED_SIGMA          # 0.35
DENOMINATOR = 0.595                # October's measured normalisation constant
PUBLIC_ROWS = 9_000                # working public split size (round 13)
PRIVATE_ROWS = 30_000 - PUBLIC_ROWS
EPS = 1e-9


# --------------------------------------------------------------------------- #
# metric helpers
# --------------------------------------------------------------------------- #
def comp(ll: float, auc: float) -> float:
    """Un-normalised composite, lower is better: 0.6*LL + 0.4*(1-AUC)."""
    return 0.6 * ll + 0.4 * (1.0 - auc)


def board(ll: float, auc: float, denominator: float = DENOMINATOR) -> float:
    """Board score, higher is better: 0.6*(1-LL/D) + 0.4*AUC."""
    return 0.6 * (1.0 - ll / denominator) + 0.4 * auc


def _metrics(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    q = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    return (float(log_loss(y, q, labels=[0, 1])),
            float(roc_auc_score(y, q)))


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #
def simulate_labels(latent: np.ndarray, periods: np.ndarray, sigma: float,
                    rng: np.random.Generator) -> np.ndarray:
    """y = 1{L + eps > per-period 85th percentile}, eps ~ N(0, sigma^2)."""
    sim = np.asarray(latent, dtype=float) + rng.normal(0.0, sigma, size=len(latent))
    y = np.zeros(len(latent), dtype=int)
    for period in np.unique(periods):
        mask = periods == period
        y[mask] = (sim[mask] > np.quantile(sim[mask], 0.85)).astype(int)
    return y


# --------------------------------------------------------------------------- #
# 1. scale verification on the realised train labels
# --------------------------------------------------------------------------- #
def verify_scale(y: np.ndarray, latent_train: np.ndarray,
                 periods_train: np.ndarray, member_oof: np.ndarray,
                 reps: int) -> dict:
    rng = np.random.default_rng(20261129)
    realised_auc = float(roc_auc_score(y, latent_train))
    realised_ll = float(log_loss(y, np.clip(member_oof, EPS, 1 - EPS),
                                 labels=[0, 1]))
    rows = []
    for c in [0.90, 0.95, 1.00, 1.05, 1.10, 1.15]:
        aucs, lls = [], []
        for _ in range(reps):
            y_sim = simulate_labels(c * latent_train, periods_train, SIGMA, rng)
            aucs.append(roc_auc_score(y_sim, latent_train))
            lls.append(log_loss(y_sim, np.clip(member_oof, EPS, 1 - EPS),
                                labels=[0, 1]))
        auc_m, auc_s = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
        ll_m, ll_s = float(np.mean(lls)), float(np.std(lls, ddof=1))
        rows.append({
            "c": c,
            "sim_auc": auc_m,
            "sim_auc_sd": auc_s,
            "z_auc": (realised_auc - auc_m) / auc_s,
            "sim_logloss": ll_m,
            "sim_logloss_sd": ll_s,
            "z_logloss": (realised_ll - ll_m) / ll_s,
        })
    best = min(rows, key=lambda r: abs(r["z_auc"]) + abs(r["z_logloss"]))
    others = [r for r in rows if r["c"] != best["c"]]
    at_one = next(r for r in rows if r["c"] == 1.0)
    return {
        "realised_auc_latent_vs_y": realised_auc,
        "realised_logloss_member": realised_ll,
        "reps": reps,
        "scan": rows,
        "best_c": best["c"],
        "min_abs_z_of_other_c": float(min(
            min(abs(r["z_auc"]), abs(r["z_logloss"])) for r in others)),
        "all_other_c_excluded_at_3_5_sigma": bool(all(
            abs(r["z_auc"]) > 3.5 and abs(r["z_logloss"]) > 3.5 for r in others)),
        "all_other_c_excluded_at_4_sigma": bool(all(
            abs(r["z_auc"]) > 4.0 and abs(r["z_logloss"]) > 4.0 for r in others)),
        "z_at_c_1": {"z_auc": at_one["z_auc"], "z_logloss": at_one["z_logloss"]},
    }


# --------------------------------------------------------------------------- #
# 2. transform identification: cap quantile, cap scope, z-score scope
# --------------------------------------------------------------------------- #
def _transform_latent(factors: np.ndarray, periods: np.ndarray,
                      cap_quantile: float, cap_scope: str,
                      z_scope: str) -> np.ndarray:
    """The seven-factor transform, with the three structural choices exposed."""
    capped = np.empty_like(factors)
    if cap_scope == "global":
        capped = np.minimum(factors, np.quantile(factors, cap_quantile, axis=0))
    else:
        for period in np.unique(periods):
            mask = periods == period
            caps = np.quantile(factors[mask], cap_quantile, axis=0)
            capped[mask] = np.minimum(factors[mask], caps)
    z = np.empty_like(capped)
    if z_scope == "period":
        for period in np.unique(periods):
            mask = periods == period
            sd = capped[mask].std(axis=0)
            z[mask] = (capped[mask] - capped[mask].mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    else:
        sd = capped.std(axis=0)
        z = (capped - capped.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return z


def verify_transform(y: np.ndarray, factors: np.ndarray, periods: np.ndarray,
                     n_train: int, coefficients: np.ndarray) -> dict:
    """Identify the cap quantile and both scope choices on the realised labels.

    Only the extreme rows are affected by the cap, so this is a sharp test of
    the transform rather than of the model: the generator's own transform
    should fit the realised labels best by a wide margin.
    """
    rows = []
    for cap_scope in ("global", "period"):
        for z_scope in ("period", "global"):
            for cq in (0.95, 0.97, 0.98, 0.99, 0.995, 1.0):
                z = _transform_latent(factors, periods, cq, cap_scope, z_scope)
                linear = z @ coefficients
                p = S.calibrate_probit(linear, periods)
                rows.append({
                    "cap_quantile": cq,
                    "cap_scope": cap_scope,
                    "z_scope": z_scope,
                    "auc_latent": float(roc_auc_score(y, linear[:n_train])),
                    "logloss_prior": float(log_loss(
                        y, np.clip(p[:n_train], EPS, 1 - EPS), labels=[0, 1])),
                })
    best = min(rows, key=lambda r: r["logloss_prior"])
    same = [r for r in rows if r["cap_quantile"] == 0.99
            and r["cap_scope"] == "global" and r["z_scope"] == "period"]
    baseline = same[0] if same else best
    neighbours = [r for r in rows if r is not baseline
                  and r["cap_scope"] == "global" and r["z_scope"] == "period"]
    return {
        "baseline": baseline,
        "best": best,
        "baseline_is_best": bool(best is baseline),
        "largest_neighbour_penalty_logloss": float(max(
            r["logloss_prior"] - baseline["logloss_prior"] for r in neighbours)),
        "scan": rows,
    }


# --------------------------------------------------------------------------- #
# 3. calibration: the sharpness curve on the realised OOF labels
# --------------------------------------------------------------------------- #
def sharpen(p: np.ndarray, a: float, periods: np.ndarray,
            rate: float = S.DEFAULT_RATE) -> np.ndarray:
    """p -> sigmoid(a * logit(p) + b_p), b_p re-matching the period mean."""
    l = logit(np.clip(p, EPS, 1 - EPS))
    out = np.empty_like(l)
    for period in np.unique(periods):
        mask = periods == period
        lo, hi = -40.0, 40.0
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if expit(a * l[mask] + mid).mean() > rate:
                hi = mid
            else:
                lo = mid
        out[mask] = expit(a * l[mask] + 0.5 * (lo + hi))
    return out


def sharpness_curve(y: np.ndarray, member_oof: np.ndarray,
                    periods: np.ndarray) -> dict:
    base_ll = float(log_loss(y, np.clip(member_oof, EPS, 1 - EPS),
                             labels=[0, 1]))
    rows = []
    for a in [0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.20, 1.30]:
        q = member_oof if a == 1.0 else sharpen(member_oof, a, periods)
        ll = float(log_loss(y, np.clip(q, EPS, 1 - EPS), labels=[0, 1]))
        rows.append({
            "a": a,
            "logloss": ll,
            "auc": float(roc_auc_score(y, q)),
            "d_logloss": ll - base_ll,
        })
    best = min(rows, key=lambda r: r["logloss"])
    return {
        "reference_logloss": base_ll,
        "curve": rows,
        "best_a": best["a"],
        "best_logloss": best["logloss"],
        "a_is_one": bool(best["a"] == 1.0),
    }


# --------------------------------------------------------------------------- #
# 4. paired skill table on the test rows
# --------------------------------------------------------------------------- #
def paired_skill(candidates: dict[str, np.ndarray], latent_test: np.ndarray,
                 periods_test: np.ndarray, reps: int,
                 reference: str = "exact_bayes_prior") -> dict:
    rng = np.random.default_rng(20261130)
    names = list(candidates)
    ref = reference if reference in candidates else names[0]
    ll = {n: np.empty(reps) for n in names}
    auc = {n: np.empty(reps) for n in names}
    for i in range(reps):
        y_sim = simulate_labels(latent_test, periods_test, SIGMA, rng)
        for n in names:
            ll[n][i], auc[n][i] = _metrics(y_sim, candidates[n])
    comp_arr = {n: 0.6 * ll[n] + 0.4 * (1.0 - auc[n]) for n in names}
    board_arr = {n: 0.6 * (1.0 - ll[n] / DENOMINATOR) + 0.4 * auc[n]
                 for n in names}
    table = []
    for n in names:
        d_board = board_arr[n] - board_arr[ref]
        d_comp = comp_arr[n] - comp_arr[ref]
        table.append({
            "candidate": n,
            "E_logloss": float(ll[n].mean()),
            "E_auc": float(auc[n].mean()),
            "E_comp": float(comp_arr[n].mean()),
            "E_board": float(board_arr[n].mean()),
            "d_board_vs_prior": float(d_board.mean()),
            "d_board_se": float(d_board.std(ddof=1) / np.sqrt(reps)),
            "d_comp_vs_prior": float(d_comp.mean()),
            "d_comp_se": float(d_comp.std(ddof=1) / np.sqrt(reps)),
        })
    table.sort(key=lambda r: -r["E_board"])
    return {"reference": ref, "reps": reps, "table": table}


# --------------------------------------------------------------------------- #
# 5. noise decomposition
# --------------------------------------------------------------------------- #
def noise_decomposition(latent_test: np.ndarray, periods_test: np.ndarray,
                        prior: np.ndarray, comparators: dict[str, np.ndarray],
                        reps: int) -> dict:
    """Separate common label luck from candidate-specific paired noise.

    The candidate-specific paired SD scales with how different two files are,
    so it is measured against several comparators: a near-identical member, a
    same-family file (O1) and a structurally different model (poly3).  The
    leader's lead should be compared against the *different-file* scale, not
    against the near-identical one.
    """
    rng = np.random.default_rng(20261201)
    n = len(latent_test)
    public = np.arange(n) < PUBLIC_ROWS
    private = ~public
    pub_board, priv_board = [], []
    pair_pub = {name: [] for name in comparators}
    pair_priv = {name: [] for name in comparators}
    for _ in range(reps):
        y_sim = simulate_labels(latent_test, periods_test, SIGMA, rng)
        ll_p, auc_p = _metrics(y_sim[public], prior[public])
        pub_board.append(board(ll_p, auc_p))
        ll_q, auc_q = _metrics(y_sim[private], prior[private])
        priv_board.append(board(ll_q, auc_q))
        for name, cand in comparators.items():
            ll_m, auc_m = _metrics(y_sim[public], cand[public])
            pair_pub[name].append(board(ll_m, auc_m) - board(ll_p, auc_p))
            ll_m2, auc_m2 = _metrics(y_sim[private], cand[private])
            pair_priv[name].append(board(ll_m2, auc_m2) - board(ll_q, auc_q))
    pub_board = np.asarray(pub_board)
    priv_board = np.asarray(priv_board)
    sd_pub = float(pub_board.std(ddof=1))
    sd_priv = float(priv_board.std(ddof=1))

    def _max_of_k(sd: float) -> dict[str, float]:
        return {str(k): sd * float(np.sqrt(2.0 * np.log(k)))
                for k in (2, 6, 10, 20, 50, 100, 200)}

    pairs = {}
    for name, cand in comparators.items():
        p = np.asarray(pair_pub[name])
        q = np.asarray(pair_priv[name])
        sd_p, sd_q = float(p.std(ddof=1)), float(q.std(ddof=1))
        pairs[name] = {
            "probability_mad_vs_prior": float(np.abs(cand - prior).mean()),
            "paired_sd_public": sd_p,
            "paired_sd_private": sd_q,
            "paired_mean_public": float(p.mean()),
            "paired_mean_se_public": sd_p / np.sqrt(reps),
            "expected_max_of_k_equal_skill": _max_of_k(sd_p),
        }
    return {
        "reps": reps,
        "public_rows": int(public.sum()),
        "private_rows": int(private.sum()),
        "single_file_public_sd": sd_pub,
        "single_file_private_sd": sd_priv,
        "pairs": pairs,
        "interpretation": (
            "The single-file SD is label luck common to every candidate and "
            "cannot be harvested by submitting more files. The candidate-"
            "specific paired SD is what slot-mining can harvest; it scales "
            "with how different the files are, and the maximum of k equal-skill "
            "files grows like sd*sqrt(2 ln k). The leader's lead is the max "
            "over ~200 competitors' files, so it must be compared against the "
            "different-file pair scale, not the near-identical one."
        ),
    }


# --------------------------------------------------------------------------- #
def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_candidates(n_train: int, state: S.StructuralState,
                     member_test: np.ndarray) -> dict[str, np.ndarray]:
    candidates: dict[str, np.ndarray] = {
        "exact_bayes_prior": state.test_probabilities,
        "our_member_struct_alone": member_test,
    }
    staged = {
        "staged_O1": "submission_external_O1.csv",
        "staged_B": "submission_external_B.csv",
        "staged_drop_m5_all": "submission_external_drop_m5_all.csv",
        "incumbent_poly3": "submission_blend_gpu_r3_poly3.csv",
    }
    for name, rel in staged.items():
        path = ROOT / rel
        if path.exists():
            candidates[name] = pd.read_csv(path)["Target"].to_numpy()
    raw_path = OUT_DIR / "external_izzytech254_a8c5a35_raw.npz"
    if raw_path.exists():
        raw = np.load(raw_path, allow_pickle=True)
        for key, name in [("O1", "repo_raw_O1"), ("B", "repo_raw_B"),
                          ("drop_m5_all", "repo_raw_drop_m5_all")]:
            if key in raw.keys():
                candidates[name] = raw[key].astype(float)
    return candidates


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--skill-reps", type=int, default=200)
    ap.add_argument("--scale-reps", type=int, default=40)
    ap.add_argument("--noise-reps", type=int, default=400)
    args = ap.parse_args()

    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    n_train = len(train)
    periods_train = np.arange(n_train) % P.N_PERIODS
    periods_test = np.arange(len(test)) % 3

    state = S.build_structural_state(
        train.drop(columns=[P.TARGET]), test,
        coefficients=S.DEFAULT_COEFFICIENTS,
    )
    latent = (state.z_factors @ state.coefficients) * SIGMA
    latent_train, latent_test = latent[:n_train], latent[n_train:]

    member_path = OUT_DIR / "cv_struct_lgb_pub_s20.npz"
    member = np.load(member_path, allow_pickle=True)
    member_oof = member["oof"].astype(float)
    member_test = member["test"].astype(float)

    print("[1/5] verifying the generator scale on the realised train labels ...")
    scale = verify_scale(y, latent_train, periods_train, member_oof,
                         args.scale_reps)
    print(f"      best c = {scale['best_c']}; every other c excluded at "
          f">4 sigma on both metrics: {scale['all_other_c_excluded_at_4_sigma']}")
    for row in scale["scan"]:
        print(f"        c={row['c']:.2f}  z_auc={row['z_auc']:+6.2f}  "
              f"z_logloss={row['z_logloss']:+6.2f}")

    print("[2/5] identifying the factor transform on the realised labels ...")
    transform = verify_transform(y, state.factors, state.periods, n_train,
                                 S.DEFAULT_COEFFICIENTS)
    base = transform["baseline"]
    print(f"      baseline (cap 0.99 global, z per period): "
          f"AUC={base['auc_latent']:.6f} LL={base['logloss_prior']:.6f}")
    print(f"      baseline is the best of {len(transform['scan'])} variants: "
          f"{transform['baseline_is_best']}  "
          f"(largest neighbour penalty {transform['largest_neighbour_penalty_logloss']:+.6f})")
    for row in transform["scan"]:
        if row["cap_scope"] == "global" and row["z_scope"] == "period":
            print(f"        cap={row['cap_quantile']:.3f}  "
                  f"AUC={row['auc_latent']:.6f}  LL={row['logloss_prior']:.6f}")

    print("[3/5] sharpness curve on the realised OOF labels ...")
    calibration = sharpness_curve(y, member_oof, periods_train)
    print(f"      optimum a = {calibration['best_a']:.2f}  "
          f"(a = 1.00 is the optimum: {calibration['a_is_one']})")
    for row in calibration["curve"]:
        print(f"        a={row['a']:.2f}  logloss={row['logloss']:.6f}  "
              f"d={row['d_logloss']:+.6f}")

    ceiling = {
        "auc_latent_realised": float(roc_auc_score(y, latent_train)),
        "auc_member_realised": float(roc_auc_score(y, member_oof)),
        "auc_member_minus_auc_latent": float(
            roc_auc_score(y, member_oof) - roc_auc_score(y, latent_train)),
        "comp_latent_realised": comp(*_metrics(y, state.train_probabilities)),
        "comp_member_realised": comp(*_metrics(y, member_oof)),
        "interpretation": (
            "The latent is the sufficient statistic for y under the verified "
            "generator, so if the member's ranking matches the latent's "
            "ranking there is no ranking power left to add."
        ),
    }
    print(f"[4/5] ceiling: AUC(member) - AUC(latent) = "
          f"{ceiling['auc_member_minus_auc_latent']:+.6f}")

    candidates = _load_candidates(n_train, state, member_test)
    print(f"      {len(candidates)} candidates; paired skill on "
          f"{args.skill_reps} shared label realisations ...")
    skill = paired_skill(candidates, latent_test, periods_test, args.skill_reps)
    print(f"      {'candidate':26s} {'E[LL]':>9} {'E[AUC]':>9} {'E[board]':>10} "
          f"{'d(board) vs prior':>19} {'+/-se':>8}")
    for row in skill["table"]:
        print(f"      {row['candidate']:26s} {row['E_logloss']:9.6f} "
              f"{row['E_auc']:9.6f} {row['E_board']:10.6f} "
              f"{row['d_board_vs_prior']:+19.6f} {row['d_board_se']:8.6f}")

    print(f"[5/5] noise decomposition on {args.noise_reps} label realisations ...")
    comparators = {
        "near_identical_member": member_test,
        "same_family_O1": candidates["staged_O1"],
        "different_model_poly3": candidates["incumbent_poly3"],
    }
    noise = noise_decomposition(latent_test, periods_test,
                                state.test_probabilities, comparators,
                                args.noise_reps)
    print(f"      single-file public SD  {noise['single_file_public_sd']:.6f}")
    print(f"      single-file private SD {noise['single_file_private_sd']:.6f}")
    for name, row in noise["pairs"].items():
        print(f"      {name:24s} MAD={row['probability_mad_vs_prior']:.5f}  "
              f"paired SD public={row['paired_sd_public']:.6f}  "
              f"E[max of 200]={row['expected_max_of_k_equal_skill']['200']:.6f}")

    best = skill["table"][0]
    second = skill["table"][1]
    summary = {
        "round": 15,
        "purpose": (
            "quantify the skill headroom above our shipped files under the "
            "verified generator, and separate harvestable candidate-specific "
            "noise from unharvestable common label luck"
        ),
        "generator": {
            "model": "y = 1{L + eps > thr_p}, eps ~ N(0, 0.35^2), "
                     "thr_p = per-period 85th percentile",
            "latent": "L = z . w over seven capped, period-z-scored factors, "
                      "w = [5,3,3,2,4,2,1]/20",
            "denominator": DENOMINATOR,
        },
        "scale_verification": scale,
        "transform_verification": transform,
        "calibration_verification": calibration,
        "ceiling": ceiling,
        "paired_skill": skill,
        "noise": noise,
        "verdict": {
            "best_candidate": best["candidate"],
            "best_E_board": best["E_board"],
            "second_candidate": second["candidate"],
            "second_E_board": second["E_board"],
            "spread_best_to_worst_E_board": float(
                best["E_board"] - skill["table"][-1]["E_board"]),
            "skill_headroom_over_member": float(
                best["E_board"] - next(
                    r["E_board"] for r in skill["table"]
                    if r["candidate"] == "our_member_struct_alone")),
            "max_headroom_over_any_candidate": float(
                best["E_board"] - second["E_board"]),
            "generator_verified": bool(
                scale["best_c"] == 1.0
                and abs(scale["z_at_c_1"]["z_auc"]) < 1.0
                and abs(scale["z_at_c_1"]["z_logloss"]) < 1.0
                and transform["baseline_is_best"]),
            "transform_identified": bool(transform["baseline_is_best"]),
            "member_at_ceiling": bool(abs(ceiling["auc_member_minus_auc_latent"]) < 0.0005),
            "calibration_optimal": bool(calibration["a_is_one"]),
        },
        "artefact_sha256": {
            "code/round15_skill_audit.py": _sha256(
                ROOT / "code" / "round15_skill_audit.py"),
            "outputs/cv_struct_lgb_pub_s20.npz": _sha256(member_path),
            "submission_external_O1.csv": _sha256(
                ROOT / "submission_external_O1.csv"),
            "submission_external_B.csv": _sha256(
                ROOT / "submission_external_B.csv"),
        },
    }
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(f"\nwrote {SUMMARY.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
