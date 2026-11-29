"""
Round 14: a logistic-interaction calibration layer, fitted leave-one-period-out.

Why this exists
---------------
The strongest public recipe on this leaderboard (our `submission_external_O1.csv`,
board 0.744792747) is the September structural member plus one extra layer the
external author called `logistic_ix_all_C3`: a logistic regression on engineered
features, blended onto the structural member near weight 0.5.  Their frozen
repeated-CV selection moved that family monotonically onto the board
(K2 0.744780 -> L2 0.744778 -> N1 0.744783 -> N2 0.744792 -> O1 0.744795), while
their *random-fold-selected* `v8` family inverted (C and D had the best frozen-CV
proxies in their whole report and lost -0.00033 / -0.00037 on the board).

So the mechanism transfers, but their *fit protocol* was random-fold and inverted
once.  This module rebuilds the layer on our own pipeline under the protocol that
matches the board's task - leave-one-period-out, where every held-out period is
predicted by a model fitted only on the other three - and blends it with our own
member (`outputs/cv_struct_lgb_pub_s20.npz`).

What this is not
----------------
Nothing in `docs/CLOSED_LEADS.md` is reopened: the member pool on the existing
feature matrix stays closed (the strength-vs-decorrelation frontier), the
structural prior's own link stays closed (the probit is the Bayes map for the
generator), and the feature families stay closed.  This is a *calibration layer
on the member's own output and on the seven deterministic factors* - the one
mechanism the board has measurably paid for that this repository has never built
itself - fitted under a protocol it has never used.

Label hygiene
-------------
Every feature is either (a) the member's leave-one-period-out prediction, which
by construction was produced without the held-out period's labels, or (b) a
deterministic function of the raw monthly columns.  The logistic regression for a
held-out period is fitted only on the other three periods, and the scaler is
fitted inside that same fold, so no held-out label - and no held-out row - enters
its own prediction.

Usage
-----
    python code/round14_logistic_layer.py                 # sweep + summary
    python code/round14_logistic_layer.py --config ix7l --C 3.0 --w 0.5 --stage
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"

MEMBER_NPZ = OUT_DIR / "cv_struct_lgb_pub_s20.npz"
SUMMARY = OUT_DIR / "round14_layer_summary.json"

# the interaction budget is deliberately moderate: the external repo's
# *high-weight expanded* interaction family inverted on the board (M1-M3),
# while its moderate family transferred monotonically (K/L/N/O).
CONFIGS = {
    "z7": ["member_logit", "z7"],
    "ix7": ["member_logit", "z7", "ix7"],
    "ix7l": ["member_logit", "z7", "ix7", "ix7l"],
}
C_GRID = [0.3, 1.0, 3.0]
W_GRID = [0.3, 0.4, 0.5]

# A candidate must beat the member alone by this much comp_metric (lower is
# better) before it is allowed to consume a board slot.  docs/ROUND14_PLAN.md.
KILL_RULE_COMP_GAIN = 0.0002


def build_layer_features(
    member_logit: np.ndarray, z_factors: np.ndarray, blocks: list[str]
) -> tuple[np.ndarray, list[str]]:
    """Label-free feature matrix for the logistic layer."""
    cols = [("member_logit", member_logit)]
    names = ["member_logit"]
    n_z = z_factors.shape[1]
    if "z7" in blocks:
        for i in range(n_z):
            cols.append((f"z{i}", z_factors[:, i]))
            names.append(f"z{i}")
    if "ix7" in blocks:
        for i, j in combinations(range(n_z), 2):
            cols.append((f"z{i}xz{j}", z_factors[:, i] * z_factors[:, j]))
            names.append(f"z{i}xz{j}")
    if "ix7l" in blocks:
        for i in range(n_z):
            cols.append((f"ml_x_z{i}", member_logit * z_factors[:, i]))
            names.append(f"ml_x_z{i}")
    return np.column_stack([c for _, c in cols]), names


def lopo_layer_predictions(
    x: np.ndarray, y: np.ndarray, periods: np.ndarray, C: float, n_periods: int
) -> tuple[np.ndarray, LogisticRegression]:
    """Leave-one-period-out layer predictions plus the full-data model.

    ``x`` must hold the training rows only (the caller passes
    ``x[:len(y)]``); ``periods`` may be the full train+test array and is
    sliced here.  The held-out period's rows are never seen by the scaler,
    the model, or the early-stopping-free lbfgs fit that predicts them.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y)
    if len(x) != len(y):
        raise ValueError("layer must be fitted on the training rows only")
    periods = np.asarray(periods)[: len(y)]
    oof = np.full(len(y), np.nan)
    for held in range(n_periods):
        train_mask = periods != held
        scaler = StandardScaler().fit(x[train_mask])
        model = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)
        model.fit(scaler.transform(x[train_mask]), y[train_mask])
        oof[periods == held] = model.predict_proba(
            scaler.transform(x[periods == held])
        )[:, 1]
    if not np.isfinite(oof).all():
        raise RuntimeError("leave-one-period-out left rows unpredicted")
    scaler = StandardScaler().fit(x)
    full = LogisticRegression(C=C, solver="lbfgs", max_iter=2000)
    full.fit(scaler.transform(x), y)
    return oof, (full, scaler)


def blend(member: np.ndarray, layer: np.ndarray, w: float) -> np.ndarray:
    """Probability-space blend, the family that transferred onto the board."""
    return (1.0 - w) * member + w * layer


def run(tag: str, stage: bool) -> int:
    member = np.load(MEMBER_NPZ, allow_pickle=True)
    member_oof = member["oof"].astype(float)
    member_test = member["test"].astype(float)
    if np.isnan(member_oof).any() or np.isnan(member_test).any():
        raise RuntimeError("member artefact has missing predictions")

    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    if len(train) != len(member_oof) or len(test) != len(member_test):
        raise RuntimeError("member artefact does not match the competition rows")

    # label-free prior: published coefficients, no labels anywhere
    state = S.build_structural_state(
        train.drop(columns=[P.TARGET]), test, coefficients=S.DEFAULT_COEFFICIENTS
    )
    periods = state.periods
    row_periods = periods[: len(y)]

    member_logit_all = np.r_[
        logit(np.clip(member_oof, 1e-9, 1 - 1e-9)),
        logit(np.clip(member_test, 1e-9, 1 - 1e-9)),
    ]

    base_comp, base_ll, base_auc = P.comp_metric(y, member_oof)
    print(f"[{tag}] member alone: comp={base_comp:.6f} ll={base_ll:.6f} auc={base_auc:.6f}")

    results = []
    for config, blocks in CONFIGS.items():
        x, names = build_layer_features(member_logit_all, state.z_factors, blocks)
        n_train = len(y)
        for C in C_GRID:
            t0 = time.time()
            oof_layer, (full, scaler) = lopo_layer_predictions(
                x[:n_train], y, periods, C, P.N_PERIODS
            )
            test_layer = full.predict_proba(scaler.transform(x[n_train:]))[:, 1]
            layer_comp, layer_ll, layer_auc = P.comp_metric(y, oof_layer)
            print(
                f"[{tag}] layer {config} C={C:g}: comp={layer_comp:.6f} "
                f"ll={layer_ll:.6f} auc={layer_auc:.6f} "
                f"(solo {'better' if layer_comp < base_comp else 'worse'}, "
                f"{time.time() - t0:.0f}s)"
            )
            for w in W_GRID:
                oof_blend = blend(member_oof, oof_layer, w)
                test_blend = blend(member_test, test_layer, w)
                comp, ll, auc = P.comp_metric(y, oof_blend)
                gain = base_comp - comp
                record = {
                    "config": config,
                    "blocks": blocks,
                    "C": C,
                    "w": w,
                    "n_features": len(names),
                    "comp": float(comp),
                    "logloss": float(ll),
                    "auc": float(auc),
                    "comp_gain_vs_member": float(gain),
                    "layer_solo_comp": float(layer_comp),
                    "periods": P.period_metrics(y, oof_blend),
                    "elaborates_slot": bool(gain >= KILL_RULE_COMP_GAIN),
                }
                results.append(record)
                print(
                    f"[{tag}]   blend w={w}: comp={comp:.6f} ll={ll:.6f} "
                    f"auc={auc:.6f} gain={gain:+.6f}"
                    f"{'  <-- clears kill rule' if record['elaborates_slot'] else ''}"
                )
                np.savez_compressed(
                    OUT_DIR / f"cv_round14_layer_{config}_C{C:g}_w{w}.npz",
                    oof=oof_blend,
                    test=test_blend,
                    source=f"round14_layer_{config}_C{C:g}_w{w}",
                    layer_oof=oof_layer,
                    layer_test=test_layer,
                )

    results.sort(key=lambda r: r["comp"])
    summary = {
        "tag": tag,
        "member": {
            "npz": str(MEMBER_NPZ.relative_to(ROOT)),
            "comp": float(base_comp),
            "logloss": float(base_ll),
            "auc": float(base_auc),
        },
        "kill_rule_comp_gain": KILL_RULE_COMP_GAIN,
        "n_configs": len(results),
        "best": results[0],
        "clears_kill_rule": [r for r in results if r["elaborates_slot"]],
        "results": results,
    }
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(f"[{tag}] summary -> {SUMMARY.relative_to(ROOT)}")

    if stage:
        best = results[0]
        if not best["elaborates_slot"]:
            print(f"[{tag}] --stage refused: best gain {best['comp_gain_vs_member']:+.6f}"
                  f" < kill rule {KILL_RULE_COMP_GAIN}")
            return 1
        npz = np.load(
            OUT_DIR / f"cv_round14_layer_{best['config']}_C{best['C']:g}_w{best['w']}.npz"
        )
        _, _, sample = P.load_raw()
        out = sample.copy()
        out["Target"] = np.clip(npz["test"], 5e-4, 1 - 5e-4)
        path = ROOT / f"submission_round14_{best['config']}_C{best['C']:g}_w{best['w']}.csv"
        out.to_csv(path, index=False)
        print(f"[{tag}] staged probe -> {path.name}"
              f" (comp {best['comp']:.6f}, gain {best['comp_gain_vs_member']:+.6f})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="r14_layer")
    ap.add_argument("--stage", action="store_true",
                    help="write a probe CSV for the best config, only if it clears the kill rule")
    args = ap.parse_args()
    return run(args.tag, args.stage)


if __name__ == "__main__":
    raise SystemExit(main())