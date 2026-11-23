"""
LightGBM residual correction on the structural liquidity prior.

This is *not* a new standalone model family.  It is the existing LightGBM
family with a label-free structural prior supplied as ``init_score``:

    P0 = calibrated probit(structural risk factors)
    p  = sigmoid(logit(P0) + LightGBM residual)

The outer validation is leave-one-snapshot-period-out.  The probit
coefficients are fitted on the three training periods only, so the held-out
period never contributes to the prior's coefficients.  The final test model
refits the coefficients and LightGBM on all labelled rows.

The five LightGBM configurations and their median tree counts reproduce the
public September-edition residual recipe.  Several seeds are averaged inside
each configuration; this is variance reduction, not extra model diversity.

Usage
-----
    python code/structural_lgb.py --configs base --seeds 42 --write
    python code/structural_lgb.py --seeds 42 1337 2024 --write
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P
import structural as S

BASE_PARAMS = dict(
    objective="binary",
    learning_rate=0.02,
    num_leaves=7,
    max_depth=3,
    min_data_in_leaf=300,
    lambda_l2=50.0,
    feature_fraction=0.7,
    bagging_fraction=0.8,
    bagging_freq=1,
    deterministic=True,
    force_row_wise=True,
    num_threads=4,
    verbose=-1,
)

# The tree counts are the median leave-one-month-out early-stopping points
# published with the September solution.  Keeping them fixed makes every
# outer fold and every seed comparable and avoids spending the outer labels on
# another model-selection decision.
CONFIGS: dict[str, tuple[dict, int]] = {
    "base": ({}, 26),
    "leaves": ({"num_leaves": 15, "max_depth": 4}, 25),
    "min_data": ({"min_data_in_leaf": 100}, 18),
    "lr01": ({"learning_rate": 0.01}, 55),
    "lr05": ({"learning_rate": 0.05}, 14),
}


def build_features(train: pd.DataFrame, test: pd.DataFrame,
                   state: S.StructuralState) -> np.ndarray:
    """Raw/month-scale features used by the residual booster.

    Every numeric raw column is sign-log transformed, the five categorical
    columns are one-hot encoded, and the seven capped structural factors are
    appended.  All columns are then percentile-ranked inside their snapshot
    period.  The transforms are label-free and use train+test together.
    """
    both = pd.concat([train, test], axis=0, ignore_index=True)
    if P.TARGET in both.columns:
        both = both.drop(columns=[P.TARGET])

    numeric = both.drop(columns=["ID"] + S.CATEGORICAL_COLS)
    numeric_values = numeric.to_numpy(dtype=np.float64)
    signed_log = np.sign(numeric_values) * np.log1p(np.abs(numeric_values))
    one_hot = pd.get_dummies(
        both[S.CATEGORICAL_COLS], dtype=np.float64
    ).to_numpy()
    features = np.c_[signed_log, one_hot, state.capped].astype(np.float32)

    # Rank inside each snapshot period.  This removes period-level scale drift
    # without using labels and matches the residual model's inductive bias.
    for period in np.unique(state.periods):
        mask = state.periods == period
        features[mask] = pd.DataFrame(features[mask]).rank(pct=True).to_numpy()
    return features


def _params(config: str, seed: int) -> dict:
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    params = dict(BASE_PARAMS)
    params.update(CONFIGS[config][0])
    params["seed"] = seed
    params["bagging_seed"] = seed + 1
    params["feature_fraction_seed"] = seed + 2
    return params


def _raw_residual(features: np.ndarray, y: np.ndarray, train_idx: np.ndarray,
                  init_train: np.ndarray, predict_idx: np.ndarray,
                  configs: list[str], seeds: list[int]) -> np.ndarray:
    """Average raw LightGBM residual scores over configs and seeds."""
    import lightgbm as lgb

    predictions = []
    for config in configs:
        rounds = CONFIGS[config][1]
        for seed in seeds:
            model = lgb.train(
                _params(config, seed),
                lgb.Dataset(
                    features[train_idx],
                    y[train_idx],
                    init_score=init_train,
                ),
                num_boost_round=rounds,
            )
            predictions.append(
                model.predict(features[predict_idx], raw_score=True)
            )
    return np.mean(predictions, axis=0)


def _calibrated_probability(init: np.ndarray, raw_residual: np.ndarray,
                             periods: np.ndarray) -> np.ndarray:
    """Combine prior and residual, then calibrate each period to 15%.

    LightGBM works on the logit scale.  The resulting probability is mapped
    back to the probit scale before its period intercept is solved, matching
    the structural model's link.
    """
    probability = expit(init + raw_residual)
    eta = ndtri(np.clip(probability, 1e-15, 1.0 - 1e-15))
    return S.calibrate_probit(eta, periods)


def run_lopo(train: pd.DataFrame, test: pd.DataFrame, y: np.ndarray,
             state: S.StructuralState, features: np.ndarray,
             configs: list[str], seeds: list[int],
             prior: str = "published") -> tuple[np.ndarray, dict]:
    """Leave-one-period-out OOF and fold diagnostics.

    `prior` selects how the probit coefficients of the structural prior are
    obtained:

    * ``published`` - the generator's own weights (5:3:3:2:4:2:1 with
      sigma 0.35).  They are a *published constant*, not a fit on this
      edition's labels, so the prior stays completely label-free.  The factor
      search (`code/structural_search.py`) shows the freely fitted weights are
      slightly worse (comp 0.167075 vs 0.166939), because the fitted values
      are noisy estimates of the true ones.
    * ``fitted`` - every coefficient is fitted on the three training periods
      of the fold (honest, but no better).
    """
    n_train = len(train)
    n_total = len(train) + len(test)
    oof = np.zeros(n_train, dtype=np.float64)
    fold_info = []

    for held_period in range(P.N_PERIODS):
        started = time.time()
        val_idx = np.flatnonzero(state.periods[:n_train] == held_period)
        train_idx = np.flatnonzero(state.periods[:n_train] != held_period)

        # Honest prior: the seven probit coefficients use only the other three
        # labelled periods.  Period intercepts are feature-only (mean rate).
        if prior == "published":
            coefficients = S.DEFAULT_COEFFICIENTS.copy()
        else:
            coefficients = S.fit_probit_coefficients(
                state.z_factors[:n_train],
                y,
                state.periods[:n_train],
                fit_mask=state.periods[:n_train] != held_period,
            )
        prior_p = S.calibrate_probit(state.z_factors @ coefficients, state.periods)
        init = logit(prior_p)

        raw = _raw_residual(
            features,
            y,
            train_idx,
            init[train_idx],
            val_idx,
            configs,
            seeds,
        )
        oof[val_idx] = _calibrated_probability(init[val_idx], raw, state.periods[val_idx])
        comp, ll, auc = P.comp_metric(y[val_idx], oof[val_idx])
        fold_info.append({
            "period": held_period + 1,
            "comp": float(comp),
            "logloss": float(ll),
            "auc": float(auc),
            "coefficients": [float(v) for v in coefficients],
            "seconds": round(time.time() - started, 2),
        })
        print(
            f"  period {held_period + 1}: comp={comp:.6f} "
            f"ll={ll:.6f} auc={auc:.6f} ({time.time() - started:.1f}s)",
            flush=True,
        )
    return oof, {"folds": fold_info}


def fit_full_test(train: pd.DataFrame, test: pd.DataFrame, y: np.ndarray,
                  state: S.StructuralState, features: np.ndarray,
                  configs: list[str], seeds: list[int],
                  prior: str = "published") -> tuple[np.ndarray, dict]:
    """Fit the final residual model on all labelled rows and predict test."""
    n_train = len(train)
    n_total = len(train) + len(test)
    if prior == "published":
        coefficients = S.DEFAULT_COEFFICIENTS.copy()
    else:
        coefficients = S.fit_probit_coefficients(
            state.z_factors[:n_train], y, state.periods[:n_train]
        )
    prior_p = S.calibrate_probit(state.z_factors @ coefficients, state.periods)
    init = logit(prior_p)
    train_idx = np.arange(n_train)
    test_idx = np.arange(n_train, n_total)
    raw = _raw_residual(
        features, y, train_idx, init[train_idx], test_idx, configs, seeds
    )
    prediction = _calibrated_probability(init[test_idx], raw, state.periods[test_idx])
    return prediction, {
        "coefficients": [float(v) for v in coefficients],
        "test_period_means": {
            str(period + 1): float(prediction[state.periods[n_train:] == period].mean())
            for period in range(P.N_PERIODS, P.N_PERIODS + 3)
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS),
                    choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1337, 2024])
    ap.add_argument("--prior", choices=["published", "fitted"],
                    default="published",
                    help="'published' keeps the structural prior completely "
                         "label-free (the generator's own weights); 'fitted' "
                         "refits them on the labelled rows")
    ap.add_argument("--tag", default="struct_lgb_lopo")
    ap.add_argument("--out-dir", default=str(P.OUT_DIR))
    ap.add_argument("--write", action="store_true",
                    help="write cv_<tag>.npz, metrics_<tag>.json and a submission")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_features = train.drop(columns=[P.TARGET])

    started = time.time()
    # The fixed representation (caps, within-period z-scores and the feature
    # matrix) is label-free.  The probit coefficients are fitted fold-locally
    # inside run_lopo, and on all labelled rows for the final test model.
    state = S.build_structural_state(
        train_features,
        test,
        coefficients=S.DEFAULT_COEFFICIENTS,
    )
    features = build_features(train_features, test, state)
    print(
        f"features={features.shape} configs={args.configs} seeds={args.seeds}",
        flush=True,
    )

    oof, lopo_info = run_lopo(
        train_features, test, y, state, features, args.configs, args.seeds,
        prior=args.prior,
    )
    test_prediction, full_info = fit_full_test(
        train_features, test, y, state, features, args.configs, args.seeds,
        prior=args.prior,
    )
    comp, ll, auc = P.comp_metric(y, oof)
    periods = P.period_metrics(y, oof)
    print(
        f"[{args.tag}] LOPO comp={comp:.6f} logloss={ll:.6f} auc={auc:.6f} "
        f"({time.time() - started:.1f}s)",
        flush=True,
    )

    if args.write:
        np.savez_compressed(
            out_dir / f"cv_{args.tag}.npz",
            oof=oof,
            test=test_prediction,
            source=np.array("structural_lgb"),
            configs=np.asarray(args.configs),
            seeds=np.asarray(args.seeds),
        )
        metrics = {
            "tag": args.tag,
            "cv": "leave_one_period_out",
            "board_comp": float(comp),
            "board_logloss": float(ll),
            "board_auc": float(auc),
            "periods": periods,
            "configs": args.configs,
            "seeds": args.seeds,
            "prior": args.prior,
            "lopo": lopo_info,
            "full": full_info,
            "test_mean": float(test_prediction.mean()),
            "seconds": round(time.time() - started, 2),
        }
        (out_dir / f"metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2))
        print(f"  -> {out_dir / f'cv_{args.tag}.npz'}")

        submission = P.ROOT / f"submission_{args.tag}.csv"
        P.write_submission(
            test["ID"].to_numpy(),
            test_prediction,
            submission,
            sample_ids=sample["ID"].to_numpy(),
        )
        print(f"  -> {submission}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
