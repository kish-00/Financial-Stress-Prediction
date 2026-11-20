"""
Exact ship gate for a candidate member set.

The gate is intentionally separate from greedy member selection.  A candidate
must beat the *calibrated incumbent* on every fixed gate seed and on at least
20 fresh seeds by the required margin, while also:

* receiving positive simplex weight in the final blend;
* improving (or at least not regressing) each written component, Log Loss and
  ROC-AUC, on every seed.

Every score is nested: blend weights, the optional polynomial calibrator and
the calibration shift are fitted without the rows on which they are scored.

Usage
-----
    python code/ship_gate.py \\
        --incumbent xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
        --candidate xgb_tuned_gpu_multi_s1337 cat_tuned_f10 cat_tuned_gpu_r3_c6000_s42 \\
                   struct_lgb_lopo_s42 \\
        --out outputs/ship_gate_r11_structural.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import blend_rmse as BR
import pipeline as P

DEFAULT_GATE_SEEDS = [13, 21, 101, 202, 303, 404, 505]
# Zindi normalises Log Loss by a platform constant before averaging it with
# ROC-AUC.  The constant is not published for the current edition.  These are
# the two denominators observed in the official discussion (0.569260...) and
# the September edition's published solution (0.595); the gate must clear
# +0.001 at both, so it does not depend on choosing one silently.
DEFAULT_NORMALIZATION_DENOMINATORS = [0.5692600484645235, 0.595]
DEFAULT_FRESH_SEEDS = [
    1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010,
    2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008, 2009, 2010,
    3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008, 3009, 3010,
]


def _nested_predictions(Pm: np.ndarray, Pt: np.ndarray, y: np.ndarray,
                        seed: int, calibrate: str = "poly3") -> np.ndarray:
    if calibrate == "none":
        from sklearn.model_selection import StratifiedKFold
        oof = np.zeros(len(y), dtype=float)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for train_idx, val_idx in skf.split(Pm, y):
            weights = BR.fit_prob(Pm[train_idx], y[train_idx])
            oof[val_idx] = BR.safe_clip(Pm[val_idx] @ weights)
        return oof
    recenter = calibrate == "poly3_mean"
    return BR.nested_calibrated_oof(
        Pm,
        Pt,
        y,
        seed,
        folds=5,
        recenter=recenter,
        combiner="prob",
        shift_mode="test",
    )


def normalized_board_score(logloss: float, auc: float,
                           denominator: float) -> float:
    """Zindi's normalised 60% Log Loss + 40% ROC-AUC score.

    Higher is better.  The platform's Log Loss normalisation constant is
    edition-specific and is not published for the current competition, so the
    gate evaluates every plausible denominator supplied by the caller.
    """
    return 0.6 * (1.0 - float(logloss) / float(denominator)) + 0.4 * float(auc)


def _seed_result(Pm_inc: np.ndarray, Pt_inc: np.ndarray,
                 Pm_cand: np.ndarray, Pt_cand: np.ndarray,
                 y: np.ndarray, seed: int, calibrate: str,
                 min_gain: float,
                 normalization_denominators: list[float]) -> dict:
    inc_oof = _nested_predictions(Pm_inc, Pt_inc, y, seed, calibrate)
    cand_oof = _nested_predictions(Pm_cand, Pt_cand, y, seed, calibrate)
    inc_comp, inc_ll, inc_auc = P.comp_metric(y, inc_oof)
    cand_comp, cand_ll, cand_auc = P.comp_metric(y, cand_oof)

    # comp_metric is the un-normalised, lower-is-better proxy.
    comp_gain = inc_comp - cand_comp
    normalized_gains = {
        str(denominator): (
            normalized_board_score(cand_ll, cand_auc, denominator)
            - normalized_board_score(inc_ll, inc_auc, denominator)
        )
        for denominator in normalization_denominators
    }
    # The gate must pass under every denominator assumption, not merely the
    # most favourable one.
    board_gain = min(normalized_gains.values())
    ll_gain = inc_ll - cand_ll
    auc_gain = cand_auc - inc_auc
    written_ok = ll_gain >= -1e-12 and auc_gain >= -1e-12
    passed = bool(
        board_gain >= min_gain
        and comp_gain >= 0.0
        and written_ok
    )
    return {
        "seed": seed,
        "incumbent_comp": float(inc_comp),
        "candidate_comp": float(cand_comp),
        "comp_gain": float(comp_gain),
        "normalized_gain_by_denominator": {
            k: float(v) for k, v in normalized_gains.items()
        },
        "board_gain": float(board_gain),
        "logloss_gain": float(ll_gain),
        "auc_gain": float(auc_gain),
        "written_metrics_ok": bool(written_ok),
        "passed": passed,
    }


def evaluate_gate(Pm_inc: np.ndarray, Pt_inc: np.ndarray,
                  Pm_cand: np.ndarray, Pt_cand: np.ndarray,
                  y: np.ndarray, incumbent_tags: list[str],
                  candidate_tags: list[str],
                  gate_seeds: list[int] | None = None,
                  fresh_seeds: list[int] | None = None,
                  calibrate: str = "poly3",
                  min_gain: float = 0.001,
                  normalization_denominators: list[float] | None = None,
                  require_written_non_regression: bool = True) -> dict:
    """Evaluate the exact ship gate and return a JSON-serialisable report."""
    gate_seeds = list(gate_seeds or DEFAULT_GATE_SEEDS)
    fresh_seeds = list(fresh_seeds or DEFAULT_FRESH_SEEDS)
    normalization_denominators = list(
        normalization_denominators or DEFAULT_NORMALIZATION_DENOMINATORS
    )
    if not normalization_denominators or any(
        d <= 0 for d in normalization_denominators
    ):
        raise ValueError("normalization denominators must all be positive")
    if len(set(gate_seeds) & set(fresh_seeds)):
        raise ValueError("gate and fresh seeds must be disjoint")
    if len(fresh_seeds) < 20:
        raise ValueError("the ship protocol requires at least 20 fresh seeds")

    incumbent_set = set(incumbent_tags)
    new_tags = [t for t in candidate_tags if t not in incumbent_set]
    weights = BR.fit_prob(Pm_cand, y)
    new_weight = float(sum(
        w for tag, w in zip(candidate_tags, weights) if tag in new_tags
    ))
    positive_weight = bool(new_weight > 0.0)
    if not new_tags:
        positive_weight = False

    gate_rows = [
        _seed_result(Pm_inc, Pt_inc, Pm_cand, Pt_cand, y, seed,
                     calibrate, min_gain, normalization_denominators)
        for seed in gate_seeds
    ]
    fresh_rows = [
        _seed_result(Pm_inc, Pt_inc, Pm_cand, Pt_cand, y, seed,
                     calibrate, min_gain, normalization_denominators)
        for seed in fresh_seeds
    ]

    written_ok = all(row["written_metrics_ok"] for row in gate_rows + fresh_rows)
    if not require_written_non_regression:
        # Recompute the pass flags without the written-component condition,
        # while preserving the measurements in the report.
        for row in gate_rows + fresh_rows:
            row["passed"] = bool(
                row["board_gain"] >= min_gain and row["comp_gain"] >= 0.0
            )
        written_ok = True

    gate_ok = all(row["passed"] for row in gate_rows)
    fresh_ok = all(row["passed"] for row in fresh_rows)
    passed = bool(gate_ok and fresh_ok and positive_weight and written_ok)
    return {
        "passed": passed,
        "calibrate": calibrate,
        "minimum_board_gain": float(min_gain),
        "normalization_denominators": [
            float(d) for d in normalization_denominators
        ],
        "gate_seeds": gate_seeds,
        "fresh_seeds": fresh_seeds,
        "fresh_seed_count": len(fresh_seeds),
        "incumbent_tags": incumbent_tags,
        "candidate_tags": candidate_tags,
        "new_tags": new_tags,
        "weights": {
            tag: float(weight) for tag, weight in zip(candidate_tags, weights)
        },
        "new_member_weight": new_weight,
        "positive_new_member_weight": positive_weight,
        "written_metrics_non_regression": bool(written_ok),
        "gate_rows": gate_rows,
        "fresh_rows": fresh_rows,
        "minimum_gate_gain": float(min(row["board_gain"] for row in gate_rows)),
        "minimum_fresh_gain": float(min(row["board_gain"] for row in fresh_rows)),
        "mean_gate_gain": float(np.mean([row["board_gain"] for row in gate_rows])),
        "mean_fresh_gain": float(np.mean([row["board_gain"] for row in fresh_rows])),
    }


def _load_pool(tags: list[str], extra_dirs: list[str] | None,
               expected_rows: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pool = {}
    for directory in [str(P.OUT_DIR)] + list(extra_dirs or []):
        path = Path(directory)
        if not path.is_dir():
            continue
        for file in sorted(path.glob("cv_*.npz")):
            tag = file.stem[3:]
            if tag not in tags or tag in pool:
                continue
            with np.load(file) as data:
                oof = data["oof"]
                test = data["test"]
            if len(oof) != expected_rows:
                raise ValueError(
                    f"{tag}: expected {expected_rows} OOF rows, got {len(oof)}"
                )
            pool[tag] = (oof, test)
    missing = [tag for tag in tags if tag not in pool]
    if missing:
        raise FileNotFoundError(f"missing member artefacts: {missing}")
    return pool


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--incumbent", nargs="+", required=True)
    ap.add_argument("--candidate", nargs="+", required=True)
    ap.add_argument("--extra-dir", nargs="*", default=None)
    ap.add_argument("--calibrate", default="poly3",
                    choices=["none", "poly3", "poly3_mean"])
    ap.add_argument("--gate-seeds", nargs="+", type=int,
                    default=DEFAULT_GATE_SEEDS)
    ap.add_argument("--fresh-seeds", nargs="+", type=int,
                    default=DEFAULT_FRESH_SEEDS)
    ap.add_argument("--min-gain", type=float, default=0.001)
    ap.add_argument(
        "--normalization-denominators", nargs="+", type=float,
        default=DEFAULT_NORMALIZATION_DENOMINATORS,
        help="Log Loss normalisation constants to test; the candidate must "
             "clear the margin under every one",
    )
    ap.add_argument("--allow-written-regression", action="store_true",
                    help="diagnostic only; the ship protocol requires both "
                         "written components to be non-regressing")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    y = pd.read_csv(P.DATA_DIR / "Train.csv")[P.TARGET].astype(int).to_numpy()
    all_tags = list(dict.fromkeys(args.incumbent + args.candidate))
    pool = _load_pool(all_tags, args.extra_dir, len(y))
    inc_matrix = np.column_stack([pool[t][0] for t in args.incumbent])
    inc_test = np.column_stack([pool[t][1] for t in args.incumbent])
    cand_matrix = np.column_stack([pool[t][0] for t in args.candidate])
    cand_test = np.column_stack([pool[t][1] for t in args.candidate])

    report = evaluate_gate(
        inc_matrix,
        inc_test,
        cand_matrix,
        cand_test,
        y,
        args.incumbent,
        args.candidate,
        gate_seeds=args.gate_seeds,
        fresh_seeds=args.fresh_seeds,
        calibrate=args.calibrate,
        min_gain=args.min_gain,
        normalization_denominators=args.normalization_denominators,
        require_written_non_regression=not args.allow_written_regression,
    )
    print(f"ship gate: {'PASSED' if report['passed'] else 'NOT PASSED'}")
    print(
        f"  new-member weight: {report['new_member_weight']:.6f} "
        f"({', '.join(report['new_tags']) or 'none'})"
    )
    print(
        f"  normalized gate gain: mean={report['mean_gate_gain']:+.6f}, "
        f"min={report['minimum_gate_gain']:+.6f} "
        f"(denominators: {', '.join(str(d) for d in report['normalization_denominators'])})"
    )
    print(
        f"  fresh gain ({report['fresh_seed_count']} seeds): "
        f"mean={report['mean_fresh_gain']:+.6f}, "
        f"min={report['minimum_fresh_gain']:+.6f}"
    )
    print(f"  written metrics non-regression: {report['written_metrics_non_regression']}")
    for row in report["gate_rows"]:
        print(
            f"    seed {row['seed']:4d}: gain={row['board_gain']:+.6f} "
            f"ll_gain={row['logloss_gain']:+.6f} "
            f"auc_gain={row['auc_gain']:+.6f} "
            f"{'PASS' if row['passed'] else 'FAIL'}"
        )

    if args.out:
        out = Path(args.out)
        out.write_text(json.dumps(report, indent=2))
        print(f"  -> {out}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
