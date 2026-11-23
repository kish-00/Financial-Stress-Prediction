"""
Search the structural model's own space for a better factor set.

Why this is the right place to look now
---------------------------------------
The structural prior is not one more feature family - it is a *model of the
label generator*.  The public September-edition write-up says the labels are

    latent = S + N(0, 0.35^2),   label = top 15% of latent per snapshot month
    S = (5 z0 + 3 z1 + 3 z2 + 2 z3 + 4 z4 + 2 z5 + 1 z6) / 20

with z_i the within-month z-score of seven liquidity factors.  Our
re-implementation reproduces that model *exactly* (LOPO logloss 0.226702 /
AUC 0.922704, identical to the published numbers), which means two things:

1. the seven factor definitions are right, and
2. the residual LightGBM correction on top of it adds almost nothing
   (+0.00002), because there is nothing left to correct.

If the factors are right, the structural model is Bayes-optimal for the
generator and no amount of feature engineering can beat it.  The only way
forward is a *better reconstruction of the generator*: a different window
split, a different smoothing, a different cap, a robust scale, or one more
factor that the published seven left out.

This script searches that space honestly:

* every variant is scored **leave-one-period-out** (the protocol that matches
  the board's task): the probit coefficients are fitted on the other three
  periods, the held-out period is predicted with feature-only calibration,
  and the four periods are pooled;
* a variant only counts as better if it improves the *pooled* score **and**
  does not lose on any single period;
* the fitted coefficients are printed next to the published ratio, because a
  clean integer ratio is the signature of a recovered generator.

Usage:
    python code/structural_search.py --mode variants
    python code/structural_search.py --mode greedy
    python code/structural_search.py --mode both
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

# --------------------------------------------------------------------------- #
# factor construction
# --------------------------------------------------------------------------- #

def _months(df: pd.DataFrame, stem: str) -> np.ndarray:
    cols = [f"m{i}_{stem}" for i in range(1, 7)]
    return df[cols].to_numpy(dtype=np.float64)


def _income(df: pd.DataFrame) -> np.ndarray:
    return (
        _months(df, "received_total_value")
        + _months(df, "deposit_total_value")
        + _months(df, "transfer_from_bank_total_value")
    )


def _spend(df: pd.DataFrame) -> np.ndarray:
    return (
        _months(df, "paybill_total_value")
        + _months(df, "merchantpay_total_value")
    )


def _outflow(df: pd.DataFrame) -> np.ndarray:
    return (
        _months(df, "withdraw_total_value")
        + _spend(df)
        + _months(df, "mm_send_total_value")
    )


def _safe_ratio(num: np.ndarray, den: np.ndarray, eps: float) -> np.ndarray:
    if eps <= 0:
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return (num + eps) / (den + eps)


def _drop(recent: np.ndarray, older: np.ndarray, eps: float,
          clip: bool) -> np.ndarray:
    ratio = _safe_ratio(recent, older, eps)
    out = 1.0 - ratio
    return np.maximum(out, 0.0) if clip else out


def extra_factors(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    """Candidate additional factors, one definition each."""
    bal = _months(df, "daily_avg_bal")
    withdraw = _months(df, "withdraw_total_value")
    income = _income(df)
    spend = _spend(df)
    outflow = _outflow(df)
    deposit = _months(df, "deposit_total_value")
    recent, older = slice(0, 3), slice(3, 6)

    columns = []
    for name in names:
        if name == "withdraw_over_bal":
            columns.append(_safe_ratio(withdraw[:, recent].mean(1),
                                       bal[:, recent].mean(1), 1.0))
        elif name == "net_flow_over_income":
            net = income - outflow
            columns.append(_safe_ratio(net[:, recent].sum(1),
                                       income[:, recent].sum(1), 1.0))
        elif name == "spend_over_income":
            columns.append(_safe_ratio(spend[:, recent].sum(1),
                                       income[:, recent].sum(1), 1.0))
        elif name == "deposit_drop":
            columns.append(_drop(deposit[:, recent].mean(1),
                                 deposit[:, older].mean(1), 1.0, True))
        elif name == "income_volatility":
            columns.append(income.std(axis=1))
        elif name == "withdraw_volatility":
            columns.append(withdraw.std(axis=1))
        elif name == "bal_over_arpu":
            arpu = df["arpu"].to_numpy(dtype=np.float64)
            columns.append(_safe_ratio(bal[:, recent].mean(1), arpu, 1.0))
        elif name == "zero_balance_months":
            columns.append((bal == 0).sum(axis=1).astype(np.float64))
        elif name == "active_months":
            columns.append((bal > 0).sum(axis=1).astype(np.float64))
        elif name == "bal_trend":
            x = np.arange(6.0)
            bal_c = bal - bal.mean(axis=1, keepdims=True)
            slope = (bal_c @ x) / (x @ x)
            columns.append(slope)
        elif name == "withdraw_over_income":
            columns.append(_safe_ratio(withdraw[:, recent].sum(1),
                                       income[:, recent].sum(1), 1.0))
        elif name == "paybill_over_withdraw":
            paybill = _months(df, "paybill_total_value")
            columns.append(_safe_ratio(paybill[:, recent].sum(1),
                                       withdraw[:, recent].sum(1), 1.0))
        else:
            raise ValueError(f"unknown extra factor {name!r}")
    return np.column_stack(columns) if columns else np.empty((len(df), 0))


def build_factors(df: pd.DataFrame, spec: dict) -> np.ndarray:
    """The factor matrix for one variant spec."""
    bal = _months(df, "daily_avg_bal")
    withdraw = _months(df, "withdraw_total_value")
    income = _income(df)
    spend = _spend(df)
    outflow = _outflow(df)

    r0, r1 = spec.get("recent", (0, 3))
    o0, o1 = spec.get("older", (3, 6))
    recent = slice(r0, r1)
    older = slice(o0, o1)
    eps = float(spec.get("eps", 1.0))
    clip = bool(spec.get("clip_drop", True))

    bal_recent, bal_older = bal[:, recent].mean(1), bal[:, older].mean(1)
    inc_recent, inc_older = income[:, recent].mean(1), income[:, older].mean(1)

    if spec.get("vol", "std") == "std":
        volatility = bal.std(axis=1)
    elif spec.get("vol", "std") == "logstd":
        volatility = np.log1p(bal).std(axis=1)
    elif spec.get("vol", "std") == "absdiff":
        volatility = np.abs(np.diff(bal, axis=1)).mean(axis=1)
    else:
        raise ValueError(f"unknown volatility {spec['vol']!r}")

    if spec.get("inactivity", "one_minus") == "one_minus":
        inactivity = 1.0 - df["x_90_d_activity_rate"].to_numpy(dtype=np.float64)
    else:
        inactivity = df["x_90_d_activity_rate"].to_numpy(dtype=np.float64)

    factors = [
        _drop(bal_recent, bal_older, eps, clip),
        _drop(inc_recent, inc_older, eps, clip),
        _safe_ratio(withdraw[:, recent].mean(1), withdraw[:, older].mean(1), eps),
        _safe_ratio(spend[:, recent].mean(1), spend[:, older].mean(1), eps),
        _safe_ratio(outflow[:, recent].sum(1), income[:, recent].sum(1), eps),
        volatility,
        inactivity,
    ]
    extras = spec.get("extra", [])
    if extras:
        factors.extend(extra_factors(df, extras).T)
    return np.column_stack(factors)


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #

def score_variant(factors: np.ndarray, periods: np.ndarray, y: np.ndarray,
                  n_train: int, cap: float = 0.99,
                  robust: bool = False,
                  mode: str = "fit") -> dict:
    """Leave-one-period-out score of one factor matrix.

    `mode` selects how the probit coefficients are obtained:

    * ``fixed``  - the published coefficients (the generator's own weights);
      only valid for a seven-factor matrix in the published order.
    * ``fit``    - every coefficient is fitted on the three training periods.
    * ``extra``  - the seven published coefficients are held fixed and only
      the coefficients of the appended candidate factors are fitted.
    """
    capped, z = S.cap_and_period_z(factors, periods, cap_quantile=cap)
    if robust:
        for period in np.unique(periods):
            mask = periods == period
            med = np.median(capped[mask], axis=0)
            mad = np.median(np.abs(capped[mask] - med), axis=0) * 1.4826
            z[mask] = (capped[mask] - med) / np.where(mad > 0, mad, 1.0)

    n_factors = z.shape[1]
    oof = np.zeros(n_train)
    coefficients = []
    for held in range(P.N_PERIODS):
        fit_mask = periods[:n_train] != held
        if mode == "fixed":
            coef = S.DEFAULT_COEFFICIENTS.copy()
        else:
            if mode == "extra":
                n_fit_periods = len(np.unique(periods[:n_train][fit_mask]))
                init = np.r_[
                    S.DEFAULT_COEFFICIENTS,
                    np.zeros(n_factors - len(S.DEFAULT_COEFFICIENTS)),
                    np.full(n_fit_periods, -1.56),
                ]
                coef = S.fit_probit_coefficients(
                    z[:n_train], y, periods[:n_train], fit_mask=fit_mask,
                    init=init,
                    fixed_coefficients=S.DEFAULT_COEFFICIENTS,
                    fixed_count=len(S.DEFAULT_COEFFICIENTS),
                )
            else:
                coef = S.fit_probit_coefficients(z[:n_train], y,
                                                 periods[:n_train],
                                                 fit_mask=fit_mask)
        coefficients.append(coef)
        prior = S.calibrate_probit(z @ coef, periods)
        val = np.flatnonzero(periods[:n_train] == held)
        oof[val] = prior[val]
    comp, ll, auc = P.comp_metric(y, oof)
    per = P.period_metrics(y, oof)
    return {
        "comp": float(comp),
        "logloss": float(ll),
        "auc": float(auc),
        "periods": per,
        "oof": oof,
        "coefficients": [list(map(float, c)) for c in coefficients],
        "z": z,
    }


def coefficient_summary(coefficients: list[np.ndarray]) -> dict:
    """Median fitted coefficient per factor, rescaled to the published ratio."""
    med = np.median(np.vstack(coefficients), axis=0)
    ratio = med / np.abs(med).max() if np.abs(med).max() > 0 else med
    return {
        "median": [float(v) for v in med],
        "relative": [float(v) for v in ratio],
        "relative_x20": [round(float(v) * 20, 2) for v in ratio],
    }


REFERENCE = {
    "recent": (0, 3),
    "older": (3, 6),
    "eps": 1.0,
    "clip_drop": True,
    "vol": "std",
    "inactivity": "one_minus",
    "cap": 0.99,
    "extra": [],
}

VARIANTS: list[tuple[str, dict]] = [
    ("reference", dict(REFERENCE)),
    # --- window splits ---------------------------------------------------- #
    ("window_r2o4", {**REFERENCE, "recent": (0, 2), "older": (2, 6)}),
    ("window_r2o3", {**REFERENCE, "recent": (0, 2), "older": (3, 6)}),
    ("window_r3o2", {**REFERENCE, "recent": (0, 3), "older": (4, 6)}),
    ("window_r4o2", {**REFERENCE, "recent": (0, 4), "older": (4, 6)}),
    ("window_r1o5", {**REFERENCE, "recent": (0, 1), "older": (1, 6)}),
    ("window_r3o3_slide", {**REFERENCE, "recent": (1, 4), "older": (4, 7)}),
    # --- smoothing -------------------------------------------------------- #
    ("eps_0.1", {**REFERENCE, "eps": 0.1}),
    ("eps_10", {**REFERENCE, "eps": 10.0}),
    ("eps_0", {**REFERENCE, "eps": 0.0}),
    # --- clipping of the two drop factors --------------------------------- #
    ("no_clip_drop", {**REFERENCE, "clip_drop": False}),
    # --- caps ------------------------------------------------------------- #
    ("cap_0.98", {**REFERENCE, "cap": 0.98}),
    ("cap_0.995", {**REFERENCE, "cap": 0.995}),
    ("cap_1.0", {**REFERENCE, "cap": 1.0}),
    # --- volatility / inactivity definitions ------------------------------ #
    ("vol_logstd", {**REFERENCE, "vol": "logstd"}),
    ("vol_absdiff", {**REFERENCE, "vol": "absdiff"}),
    ("inactivity_raw", {**REFERENCE, "inactivity": "raw"}),
    # --- robust scale ----------------------------------------------------- #
    ("robust_mad", {**REFERENCE, "robust": True}),
]

CANDIDATE_EXTRAS = [
    "withdraw_over_bal",
    "net_flow_over_income",
    "spend_over_income",
    "deposit_drop",
    "income_volatility",
    "withdraw_volatility",
    "bal_over_arpu",
    "zero_balance_months",
    "active_months",
    "bal_trend",
    "withdraw_over_income",
    "paybill_over_withdraw",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["variants", "greedy", "both"],
                    default="both")
    ap.add_argument("--out", default="outputs/structural_search.json")
    ap.add_argument("--margin", type=float, default=0.0002,
                    help="minimum pooled improvement that also has to hold "
                         "in every period")
    args = ap.parse_args()

    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_features = train.drop(columns=[P.TARGET])
    both = pd.concat([train_features, test], axis=0, ignore_index=True)
    n_train = len(train)
    periods = S.snapshot_periods(n_train, len(test))

    results = {"reference": None, "variants": [], "greedy": []}
    t0 = time.time()

    def evaluate(spec: dict, mode: str) -> dict:
        """Score one variant; a variant whose calibration cannot be solved is
        reported as failed instead of aborting the search."""
        factors = build_factors(both, spec)
        cap = float(spec.get("cap", 0.99))
        robust = bool(spec.get("robust", False))
        try:
            return score_variant(factors, periods, y, n_train, cap=cap,
                                 robust=robust, mode=mode)
        except (ValueError, RuntimeError) as exc:
            return {"failed": str(exc)}

    print("=== reference (published coefficients) ===", flush=True)
    ref = evaluate(dict(REFERENCE), "fixed")
    ref_fit = evaluate(dict(REFERENCE), "fit")
    results["reference"] = {
        "spec": {k: v for k, v in REFERENCE.items()},
        "comp": ref["comp"], "logloss": ref["logloss"], "auc": ref["auc"],
        "periods": ref["periods"],
        "fitted_comp": ref_fit["comp"],
        "coefficients": coefficient_summary(ref_fit["coefficients"]),
    }
    print(f"reference comp={ref['comp']:.6f} ll={ref['logloss']:.6f} "
          f"auc={ref['auc']:.6f}")
    print(f"  same factors, freely fitted weights: comp={ref_fit['comp']:.6f}")
    print(f"  fitted coefficients (relative x20): "
          f"{results['reference']['coefficients']['relative_x20']}")
    print(f"  per period: {[round(p['comp'], 6) for p in ref['periods']]}")

    if args.mode in ("variants", "both"):
        print("\n=== variants (published coefficients) ===", flush=True)
        for name, spec in VARIANTS:
            if name == "reference":
                continue
            r = evaluate(spec, "fixed")
            r_fit = evaluate(spec, "fit")
            if "failed" in r or "failed" in r_fit:
                print(f"  {name:20s} FAILED: "
                      f"{r.get('failed', r_fit.get('failed'))}", flush=True)
                results["variants"].append({"name": name, "failed": True,
                                            "spec": spec})
                continue
            delta = ref["comp"] - r["comp"]
            per_delta = [ref["periods"][i]["comp"] - r["periods"][i]["comp"]
                         for i in range(P.N_PERIODS)]
            wins = all(d > 0 for d in per_delta)
            row = {
                "name": name,
                "spec": {k: (list(v) if isinstance(v, tuple) else v)
                         for k, v in spec.items()},
                "comp": r["comp"], "logloss": r["logloss"], "auc": r["auc"],
                "fitted_comp": r_fit["comp"],
                "delta": float(delta),
                "period_deltas": [float(d) for d in per_delta],
                "wins_every_period": bool(wins),
                "coefficients": coefficient_summary(r_fit["coefficients"]),
            }
            results["variants"].append(row)
            print(f"  {name:20s} comp={r['comp']:.6f} "
                  f"delta={delta:+.6f} per-period={[round(d, 6) for d in per_delta]} "
                  f"{'BETTER' if wins else ''}", flush=True)

    if args.mode in ("greedy", "both"):
        print("\n=== greedy factor search (published weights fixed) ===", flush=True)
        current = dict(REFERENCE)
        current_extras: list[str] = []
        best = ref["comp"]
        for round_index in range(4):
            round_rows = []
            for candidate in CANDIDATE_EXTRAS:
                if candidate in current_extras:
                    continue
                spec = {**current, "extra": current_extras + [candidate]}
                r = evaluate(spec, "extra")
                if "failed" in r:
                    print(f"  round {round_index} +{candidate:22s} FAILED: "
                          f"{r['failed']}", flush=True)
                    continue
                per_delta = [ref["periods"][i]["comp"] - r["periods"][i]["comp"]
                             for i in range(P.N_PERIODS)]
                delta = best - r["comp"]
                wins = all(d > 0 for d in per_delta)
                round_rows.append({"candidate": candidate, "comp": r["comp"],
                                   "delta": float(delta),
                                   "period_deltas": [float(d) for d in per_delta],
                                   "wins_every_period": bool(wins)})
                print(f"  round {round_index} +{candidate:22s} comp={r['comp']:.6f} "
                      f"delta={delta:+.6f} per-period="
                      f"{[round(d, 6) for d in per_delta]}", flush=True)
            round_rows.sort(key=lambda row: row["comp"])
            if not round_rows:
                print("  -> every candidate failed; stopping")
                break
            winner = round_rows[0]
            if winner["comp"] < best - args.margin and winner["wins_every_period"]:
                current_extras.append(winner["candidate"])
                best = winner["comp"]
                print(f"  -> accepted {winner['candidate']} "
                      f"(comp={best:.6f})", flush=True)
            else:
                print("  -> no candidate clears the margin; stopping")
                break
        results["greedy"] = {
            "accepted": current_extras,
            "final_comp": float(best),
            "final_delta_vs_reference": float(ref["comp"] - best),
        }
        print(f"greedy accepted: {current_extras} "
              f"(comp={best:.6f}, delta={ref['comp'] - best:+.6f})")

    results["seconds"] = round(time.time() - t0, 1)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"\nwrote {args.out} ({results['seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
