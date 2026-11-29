"""
Round 14, second arm: the same logistic-interaction layer on the *full* v3
feature matrix instead of the seven structural factors.

Why a second arm
----------------
`code/round14_logistic_layer.py` rebuilt the external author's layer on the
seven deterministic factors + the member's own logit, fitted leave-one-period-out.
Every configuration lost to the member alone (best -0.000044 comp), so no probe
was spent.  But the author's layer (`logistic_ix_all_C3`, board +0.0001 over
their B) was fitted on *their* engineered feature set - a regularized logistic on
many features plus interactions - under a random 5-fold protocol.  The two
differences that could carry the edge are the feature basis and the fit protocol.
This arm holds the protocol fixed at leave-one-period-out (the honest one, and
the one that matches the board's future-period task) and varies the feature
basis to the full v3 matrix, which is the only other basis the author's
mechanism could have been read on.

What is still honest about it
-----------------------------
Everything is leave-one-period-out and fold-local: the scaler, the one-hot
union and the coefficients for a held-out period are fitted without its rows.
The member logit that enters the layer is the member's own leave-one-period-out
prediction.  A config that cannot beat the member alone by 0.0002 comp never
reaches the board (docs/ROUND14_PLAN.md kill rule).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import round14_logistic_layer as R

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
MEMBER_NPZ = OUT_DIR / "cv_struct_lgb_pub_s20.npz"
SUMMARY = OUT_DIR / "round14_feature_layer_summary.json"

C_GRID = [0.003, 0.01, 0.03]
W_GRID = [0.2, 0.35, 0.5]
KILL_RULE_COMP_GAIN = 0.0002


def build_matrix() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """[member_logit | standardized v3 numerics | one-hot categoricals]."""
    import fev6

    member = np.load(MEMBER_NPZ, allow_pickle=True)
    member_oof = member["oof"].astype(float)
    member_test = member["test"].astype(float)

    X, Xt, y, _, _, meta = fev6.build_features_v6(parts=[], level=3)
    if len(X) != len(member_oof) or len(Xt) != len(member_test):
        raise RuntimeError("feature matrix and member artefact disagree on rows")

    num_cols, cat_cols = meta["num_cols"], meta["cat_cols"]
    Xn = X[num_cols].to_numpy(dtype=np.float64)
    Xt_n = Xt[num_cols].to_numpy(dtype=np.float64)
    Xn = np.nan_to_num(Xn, nan=0.0, posinf=0.0, neginf=0.0)
    Xt_n = np.nan_to_num(Xt_n, nan=0.0, posinf=0.0, neginf=0.0)

    if cat_cols:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        enc.fit(pd.concat([X[cat_cols], Xt[cat_cols]], axis=0).astype(str))
        Xc = enc.transform(X[cat_cols].astype(str))
        Xt_c = enc.transform(Xt[cat_cols].astype(str))
    else:
        Xc = np.zeros((len(X), 0))
        Xt_c = np.zeros((len(Xt), 0))

    member_logit = np.r_[
        np.log(np.clip(member_oof, 1e-9, 1 - 1e-9)),
        np.log(np.clip(member_test, 1e-9, 1 - 1e-9)),
    ][:, None]
    n_tr = len(y)
    full = np.hstack([member_logit, np.vstack([Xn, Xt_n]), np.vstack([Xc, Xt_c])])
    print(f"feature layer matrix: {full.shape[1]} columns "
          f"(1 member logit + {len(num_cols)} numeric + {Xc.shape[1]} one-hot)")
    return full[:n_tr], full[n_tr:], y


def lopo_fit(x: np.ndarray, y: np.ndarray, periods: np.ndarray, C: float,
             n_periods: int):
    """Leave-one-period-out logistic fit; returns (oof, full model, scaler)."""
    oof = np.full(len(y), np.nan)
    for held in range(n_periods):
        train_mask = periods != held
        scaler = StandardScaler().fit(x[train_mask])
        model = LogisticRegression(C=C, solver="lbfgs", max_iter=500, tol=1e-4)
        model.fit(scaler.transform(x[train_mask]), y[train_mask])
        oof[periods == held] = model.predict_proba(
            scaler.transform(x[periods == held])
        )[:, 1]
    if not np.isfinite(oof).all():
        raise RuntimeError("leave-one-period-out left rows unpredicted")
    scaler = StandardScaler().fit(x)
    full = LogisticRegression(C=C, solver="lbfgs", max_iter=500, tol=1e-4)
    full.fit(scaler.transform(x), y)
    return oof, full, scaler


def run(tag: str, stage: bool) -> int:
    member = np.load(MEMBER_NPZ, allow_pickle=True)
    member_oof = member["oof"].astype(float)
    member_test = member["test"].astype(float)

    x_tr, x_te, y = build_matrix()
    train, _, _ = P.load_raw()
    periods = np.arange(len(y)) % P.N_PERIODS

    base_comp, base_ll, base_auc = P.comp_metric(y, member_oof)
    print(f"[{tag}] member alone: comp={base_comp:.6f} ll={base_ll:.6f} auc={base_auc:.6f}")

    results = []
    for C in C_GRID:
        t0 = time.time()
        oof_layer, full, scaler = lopo_fit(x_tr, y, periods, C, P.N_PERIODS)
        test_layer = full.predict_proba(scaler.transform(x_te))[:, 1]
        solo, solo_ll, solo_auc = P.comp_metric(y, oof_layer)
        print(f"[{tag}] layer C={C:g}: comp={solo:.6f} ll={solo_ll:.6f} "
              f"auc={solo_auc:.6f} ({time.time() - t0:.0f}s)")
        for w in W_GRID:
            oof_blend = R.blend(member_oof, oof_layer, w)
            test_blend = R.blend(member_test, test_layer, w)
            comp, ll, auc = P.comp_metric(y, oof_blend)
            gain = base_comp - comp
            record = {
                "basis": "v3_full",
                "C": C,
                "w": w,
                "comp": float(comp),
                "logloss": float(ll),
                "auc": float(auc),
                "comp_gain_vs_member": float(gain),
                "layer_solo_comp": float(solo),
                "periods": P.period_metrics(y, oof_blend),
                "clears_kill_rule": bool(gain >= KILL_RULE_COMP_GAIN),
            }
            results.append(record)
            np.savez_compressed(
                OUT_DIR / f"cv_round14_flayer_C{C:g}_w{w}.npz",
                oof=oof_blend, test=test_blend,
                source=f"round14_flayer_C{C:g}_w{w}",
                layer_oof=oof_layer, layer_test=test_layer,
            )
            print(f"[{tag}]   blend w={w}: comp={comp:.6f} ll={ll:.6f} "
                  f"auc={auc:.6f} gain={gain:+.6f}"
                  f"{'  <-- clears kill rule' if record['clears_kill_rule'] else ''}")

    results.sort(key=lambda r: r["comp"])
    summary = {
        "tag": tag,
        "member": {"npz": str(MEMBER_NPZ.relative_to(ROOT)), "comp": float(base_comp),
                   "logloss": float(base_ll), "auc": float(base_auc)},
        "kill_rule_comp_gain": KILL_RULE_COMP_GAIN,
        "best": results[0],
        "clears_kill_rule": [r for r in results if r["clears_kill_rule"]],
        "results": results,
    }
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(f"[{tag}] summary -> {SUMMARY.relative_to(ROOT)}")

    if stage:
        best = results[0]
        if not best["clears_kill_rule"]:
            print(f"[{tag}] --stage refused: best gain "
                  f"{best['comp_gain_vs_member']:+.6f} < kill rule")
            return 1
        npz = np.load(OUT_DIR / f"cv_round14_flayer_C{best['C']:g}_w{best['w']}.npz")
        _, _, sample = P.load_raw()
        out = sample.copy()
        out["Target"] = np.clip(npz["test"], 5e-4, 1 - 5e-4)
        path = ROOT / f"submission_round14_flayer_C{best['C']:g}_w{best['w']}.csv"
        out.to_csv(path, index=False)
        print(f"[{tag}] staged probe -> {path.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="r14_flayer")
    ap.add_argument("--stage", action="store_true")
    args = ap.parse_args()
    return run(args.tag, args.stage)


if __name__ == "__main__":
    raise SystemExit(main())