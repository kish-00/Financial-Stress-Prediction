"""
Round 14, third arm: an MLP layer (the RealMLP family) on the member, LOPO.

Why a third arm
---------------
The round-15 web recon closed negative - no public artefact claims >= 0.74485
and the top of this board is unpublished. The only identity-corroborated top-1
record in this data family (`butterflydrunk`, sibling AI4EAC edition, LogLoss
0.2276) names its stack as LightGBM/CatBoost/**RealMLP** stacking. This
repository has measured RealMLP exactly twice, both as a *blend member on the
v3 matrix* under the pre-structural protocol (round 6: solo weak, residual
correlation 0.969, zero simplex weight). Nobody has ever fitted it as a *layer
on the structural member*, which is the shape the hint describes.

Arm 1 (`code/round14_logistic_layer.py`) put a linear logistic layer with
interactions on the seven factors and lost (-0.000044 at best). An MLP is the
nonlinear version of that hypothesis, so it is the last layer family worth a
fit: if the residual signal has nonlinear structure in the factors, this is
where it would show, and the generator evidence (§17-20: the labels are the top
15% of a *linear-probit* latent plus homoscedastic noise) says it should not.

Protocol
--------
Leave-one-period-out and fold-local: for each held-out period the MLP, its
early-stopping split and the scaler use only the other three periods, and the
member logit entering the features is the member's own LOPO prediction. A
configuration that cannot beat the member alone by 0.0002 comp never reaches
the board (`docs/ROUND14_PLAN.md`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import round14_logistic_layer as R
import structural as S

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
MEMBER_NPZ = OUT_DIR / "cv_struct_lgb_pub_s20.npz"
SUMMARY = OUT_DIR / "round14_mlp_layer_summary.json"

HIDDEN = (32, 16)
ALPHA_GRID = [1e-3, 1e-2, 1e-1]
W_GRID = [0.2, 0.35, 0.5]
KILL_RULE_COMP_GAIN = 0.0002


def mlp_layer(x: np.ndarray, y: np.ndarray, periods: np.ndarray, alpha: float,
              n_periods: int):
    """Leave-one-period-out MLP fit; returns (oof, full model, scaler)."""
    oof = np.full(len(y), np.nan)
    for held in range(n_periods):
        train_mask = periods != held
        x_tr, x_held = x[train_mask], x[~train_mask]
        scaler = StandardScaler().fit(x_tr)
        model = MLPClassifier(
            hidden_layer_sizes=HIDDEN, alpha=alpha, solver="adam",
            learning_rate_init=1e-3, batch_size=512, max_iter=200,
            early_stopping=True, n_iter_no_change=15, validation_fraction=0.1,
            random_state=42,
        )
        model.fit(scaler.transform(x_tr), y[train_mask])
        oof[~train_mask] = model.predict_proba(scaler.transform(x_held))[:, 1]
    if not np.isfinite(oof).all():
        raise RuntimeError("leave-one-period-out left rows unpredicted")
    scaler = StandardScaler().fit(x)
    full = MLPClassifier(
        hidden_layer_sizes=HIDDEN, alpha=alpha, solver="adam",
        learning_rate_init=1e-3, batch_size=512, max_iter=200,
        early_stopping=True, n_iter_no_change=15, validation_fraction=0.1,
        random_state=42,
    )
    full.fit(scaler.transform(x), y)
    return oof, full, scaler


def run(tag: str, stage: bool) -> int:
    member = np.load(MEMBER_NPZ, allow_pickle=True)
    member_oof = member["oof"].astype(float)
    member_test = member["test"].astype(float)

    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    if len(train) != len(member_oof) or len(test) != len(member_test):
        raise RuntimeError("member artefact does not match the competition rows")

    state = S.build_structural_state(
        train.drop(columns=[P.TARGET]), test, coefficients=S.DEFAULT_COEFFICIENTS
    )
    periods = state.periods[: len(y)]
    member_logit = np.r_[
        np.log(np.clip(member_oof, 1e-9, 1 - 1e-9)),
        np.log(np.clip(member_test, 1e-9, 1 - 1e-9)),
    ]
    x, _ = R.build_layer_features(member_logit, state.z_factors, R.CONFIGS["ix7"])
    n_train = len(y)

    base_comp, base_ll, base_auc = P.comp_metric(y, member_oof)
    print(f"[{tag}] member alone: comp={base_comp:.6f} ll={base_ll:.6f} auc={base_auc:.6f}")

    results = []
    for alpha in ALPHA_GRID:
        t0 = time.time()
        oof_layer, full, scaler = mlp_layer(x[:n_train], y, periods, alpha, P.N_PERIODS)
        test_layer = full.predict_proba(scaler.transform(x[n_train:]))[:, 1]
        solo, solo_ll, solo_auc = P.comp_metric(y, oof_layer)
        print(f"[{tag}] layer alpha={alpha:g}: comp={solo:.6f} ll={solo_ll:.6f} "
              f"auc={solo_auc:.6f} ({time.time() - t0:.0f}s)")
        for w in W_GRID:
            oof_blend = R.blend(member_oof, oof_layer, w)
            test_blend = R.blend(member_test, test_layer, w)
            comp, ll, auc = P.comp_metric(y, oof_blend)
            gain = base_comp - comp
            record = {
                "basis": "ix7_factors_mlp",
                "alpha": alpha,
                "hidden": HIDDEN,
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
                OUT_DIR / f"cv_round14_mlp_a{alpha:g}_w{w}.npz",
                oof=oof_blend, test=test_blend,
                source=f"round14_mlp_a{alpha:g}_w{w}",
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
        "provenance": "round-15 recon hint: butterflydrunk @ac062c51 claims a "
                      "top-1 AI4EAC record with a LightGBM/CatBoost/RealMLP "
                      "stack; sibling edition, LogLoss 0.2276, no composite and "
                      "no published code, so it is a method hint only",
    }
    SUMMARY.write_text(json.dumps(summary, indent=1))
    print(f"[{tag}] summary -> {SUMMARY.relative_to(ROOT)}")

    if stage:
        best = results[0]
        if not best["clears_kill_rule"]:
            print(f"[{tag}] --stage refused: best gain "
                  f"{best['comp_gain_vs_member']:+.6f} < kill rule")
            return 1
        npz = np.load(OUT_DIR / f"cv_round14_mlp_a{best['alpha']:g}_w{best['w']}.npz")
        _, _, sample = P.load_raw()
        out = sample.copy()
        out["Target"] = np.clip(npz["test"], 5e-4, 1 - 5e-4)
        path = ROOT / f"submission_round14_mlp_a{best['alpha']:g}_w{best['w']}.csv"
        out.to_csv(path, index=False)
        print(f"[{tag}] staged probe -> {path.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", default="r14_mlp")
    ap.add_argument("--stage", action="store_true")
    args = ap.parse_args()
    return run(args.tag, args.stage)


if __name__ == "__main__":
    raise SystemExit(main())