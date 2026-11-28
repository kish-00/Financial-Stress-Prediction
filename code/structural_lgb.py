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

The exact external published variant is the documented set

    python code/structural_lgb.py --drop-m5-deposit \
        --rounds-mode early --seed-style external --seeds external50 --write

It removes the four ``m5_deposit_*`` columns, uses the external seed list and
per-fold early stopping, and median-of-fold tree counts for the final model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

sys.path.insert(0, str(Path(__file__).resolve().parent))

import external_candidate_evidence as EV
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

# The exact external October-edition recipe from the pinned public repository
# `Izzytech254/Financial-Stress-Prediction` at commit a8c5a35.  It is a
# published-recipe variant, not a new search: a fixed feature-drop rule, the
# published early-stopping protocol, and the public seed list.
DROP_M5_DEPOSIT_PREFIX = "m5_deposit"
EXTERNAL_MAX_ROUNDS = 600
EXTERNAL_PATIENCE = 60


def external_seed_list() -> tuple[int, ...]:
    """The public 50-seed list used by the external named variant."""
    return (909, 11, 22, 33, 44) + tuple(range(1001, 1046))


def parse_seed_argument(values: Sequence[str]) -> tuple[list[int], str]:
    """Parse CLI seeds, allowing the named 50-seed external list.

    Returns the parsed seeds and the seed style.  The external style is
    deliberately distinct: the public recipe passes only LightGBM's ``seed``,
    while the local historical runner also pins separate bagging and
    feature-fraction seeds.
    """
    raw = list(values)
    if len(raw) == 1 and raw[0] == "external50":
        return list(external_seed_list()), "external"
    try:
        return [int(value) for value in raw], "local"
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid seed {exc.args[0]!r}; use integers or 'external50'"
        ) from exc


def drop_columns_by_prefix(columns: Sequence[str], prefix: str | None) -> list[str]:
    """The raw columns removed by the named external variant."""
    if not prefix:
        return []
    return [column for column in columns if column.startswith(prefix)]


def validated_external_drop_columns(columns: Sequence[str]) -> list[str]:
    """Return the four pinned removals, rejecting any schema drift."""
    dropped = tuple(drop_columns_by_prefix(columns, DROP_M5_DEPOSIT_PREFIX))
    if dropped != EV.EXPECTED_DROP_M5_DEPOSIT_COLUMNS:
        raise ValueError(
            "external drop_m5_deposit recipe must remove exactly the four "
            f"pinned columns, got {dropped}"
        )
    return list(dropped)


def validate_pinned_recipe_inputs(
    data_identity: dict,
    columns: Sequence[str],
    drop_m5_deposit: bool,
    seed_style: str,
) -> None:
    """Validate the pinned external recipe inputs, always and unconditionally.

    The competition-data identity is checked on *every* structural run, not
    only the external-seed runs, so a locally seeded rerun cannot silently
    claim to reproduce the pinned recipe on different data.  The exact four
    ``m5_deposit_*`` removals are validated whenever the drop flag is used,
    independently of the seed style.
    """
    EV.assert_data_hashes(data_identity)
    if drop_m5_deposit:
        validated_external_drop_columns(columns)
    if seed_style not in {"local", "external"}:
        raise ValueError(f"unknown seed style {seed_style!r}")


def build_features(train: pd.DataFrame, test: pd.DataFrame,
                   state: S.StructuralState,
                   drop_prefix: str | None = None) -> np.ndarray:
    """Raw/month-scale features used by the residual booster.

    Every numeric raw column is sign-log transformed, the five categorical
    columns are one-hot encoded, and the seven capped structural factors are
    appended.  All columns are then percentile-ranked inside their snapshot
    period.  The transforms are label-free and use train+test together.

    ``drop_prefix`` is optional and is used only by the exact published
    variant.  It removes the named raw columns before the one-hot and factor
    blocks; the structural factors are never removed.
    """
    both = pd.concat([train, test], axis=0, ignore_index=True)
    if P.TARGET in both.columns:
        both = both.drop(columns=[P.TARGET])

    dropped = drop_columns_by_prefix(both.columns, drop_prefix)
    numeric = both.drop(columns=["ID"] + S.CATEGORICAL_COLS + dropped)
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


def _params(config: str, seed: int, seed_style: str = "local") -> dict:
    if config not in CONFIGS:
        raise ValueError(f"unknown config {config!r}")
    if seed_style not in {"local", "external"}:
        raise ValueError(f"unknown seed style {seed_style!r}")
    params = dict(BASE_PARAMS)
    params.update(CONFIGS[config][0])
    params["seed"] = seed
    if seed_style == "external":
        # The public recipe only sets LightGBM's main seed.
        return params
    params["bagging_seed"] = seed + 1
    params["feature_fraction_seed"] = seed + 2
    return params


def _raw_residual(features: np.ndarray, y: np.ndarray, train_idx: np.ndarray,
                  init_train: np.ndarray, predict_idx: np.ndarray,
                  configs: list[str], seeds: list[int],
                  rounds: Sequence[int] | None = None,
                  seed_style: str = "local") -> np.ndarray:
    """Average raw LightGBM residual scores over configs and seeds."""
    import lightgbm as lgb

    if rounds is None:
        rounds = [CONFIGS[config][1] for config in configs]
    rounds = [int(value) for value in rounds]
    if len(rounds) != len(configs):
        raise ValueError("one tree count per configuration is required")

    predictions = []
    for config, config_rounds in zip(configs, rounds):
        for seed in seeds:
            model = lgb.train(
                _params(config, seed, seed_style),
                lgb.Dataset(
                    features[train_idx],
                    y[train_idx],
                    init_score=init_train,
                ),
                num_boost_round=config_rounds,
            )
            predictions.append(
                model.predict(features[predict_idx], raw_score=True)
            )
    return np.mean(predictions, axis=0)


def _early_stopping_rounds(features: np.ndarray, y: np.ndarray,
                           fit_idx: np.ndarray, init_fit: np.ndarray,
                           val_idx: np.ndarray, init_val: np.ndarray,
                           config: str, seed_style: str,
                           max_rounds: int, patience: int) -> int:
    """One early-stopping tree count for one outer fold and configuration."""
    import lightgbm as lgb

    train_set = lgb.Dataset(
        features[fit_idx],
        y[fit_idx],
        init_score=init_fit,
        free_raw_data=False,
    )
    val_set = lgb.Dataset(
        features[val_idx],
        y[val_idx],
        init_score=init_val,
        reference=train_set,
    )
    params = _params(config, 909, seed_style)
    booster = lgb.train(
        params,
        train_set,
        num_boost_round=int(max_rounds),
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(int(patience), verbose=False)],
    )
    return max(int(booster.best_iteration), 1)


def _median_rounds(rounds: list[list[int]]) -> list[int]:
    """Per-configuration median of the four outer-fold tree counts."""
    if not rounds or not rounds[0]:
        raise ValueError("no early-stopping tree counts to aggregate")
    return [
        int(round(float(np.median([row[i] for row in rounds]))))
        for i in range(len(rounds[0]))
    ]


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
             prior: str = "published",
             rounds_mode: str = "fixed",
             seed_style: str = "local",
             max_rounds: int = EXTERNAL_MAX_ROUNDS,
             patience: int = EXTERNAL_PATIENCE
             ) -> tuple[np.ndarray, dict, list[list[int] | None]]:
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
    if rounds_mode not in {"fixed", "early"}:
        raise ValueError(f"unknown rounds mode {rounds_mode!r}")
    oof = np.zeros(n_train, dtype=np.float64)
    fold_info = []
    rounds_by_fold: list[list[int] | None] = []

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

        fold_rounds: list[int] | None = None
        if rounds_mode == "early":
            # The public recipe holds out the most recent available training
            # period inside each outer fold, determines each booster's tree
            # count there, and then refits on the three outer-training periods.
            inner_period = [
                period for period in range(P.N_PERIODS)
                if period != held_period
            ][-1]
            inner_fit_idx = np.flatnonzero(
                (state.periods[:n_train] != held_period)
                & (state.periods[:n_train] != inner_period)
            )
            inner_val_idx = np.flatnonzero(
                (state.periods[:n_train] != held_period)
                & (state.periods[:n_train] == inner_period)
            )
            fold_rounds = []
            for config in configs:
                best = _early_stopping_rounds(
                    features,
                    y,
                    inner_fit_idx,
                    init[inner_fit_idx],
                    inner_val_idx,
                    init[inner_val_idx],
                    config,
                    seed_style,
                    max_rounds,
                    patience,
                )
                fold_rounds.append(best)

        raw = _raw_residual(
            features,
            y,
            train_idx,
            init[train_idx],
            val_idx,
            configs,
            seeds,
            rounds=fold_rounds,
            seed_style=seed_style,
        )
        oof[val_idx] = _calibrated_probability(init[val_idx], raw, state.periods[val_idx])
        comp, ll, auc = P.comp_metric(y[val_idx], oof[val_idx])
        fold_row = {
            "period": held_period + 1,
            "comp": float(comp),
            "logloss": float(ll),
            "auc": float(auc),
            "coefficients": [float(v) for v in coefficients],
            "seconds": round(time.time() - started, 2),
        }
        if fold_rounds is not None:
            fold_row["early_rounds"] = [int(value) for value in fold_rounds]
        fold_info.append(fold_row)
        rounds_by_fold.append(fold_rounds)
        if fold_rounds is not None:
            print(f"    early rounds: {fold_rounds}", flush=True)
        print(
            f"  period {held_period + 1}: comp={comp:.6f} "
            f"ll={ll:.6f} auc={auc:.6f} ({time.time() - started:.1f}s)",
            flush=True,
        )
    return oof, {"folds": fold_info}, rounds_by_fold


def fit_full_test(train: pd.DataFrame, test: pd.DataFrame, y: np.ndarray,
                  state: S.StructuralState, features: np.ndarray,
                  configs: list[str], seeds: list[int],
                  prior: str = "published",
                  rounds: Sequence[int] | None = None,
                  seed_style: str = "local") -> tuple[np.ndarray, dict]:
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
        features, y, train_idx, init[train_idx], test_idx, configs, seeds,
        rounds=rounds,
        seed_style=seed_style,
    )
    prediction = _calibrated_probability(init[test_idx], raw, state.periods[test_idx])
    final_rounds = (
        [int(value) for value in rounds] if rounds is not None
        else [CONFIGS[config][1] for config in configs]
    )
    return prediction, {
        "coefficients": [float(v) for v in coefficients],
        "final_rounds": final_rounds,
        "test_period_means": {
            str(period + 1): float(prediction[state.periods[n_train:] == period].mean())
            for period in range(P.N_PERIODS, P.N_PERIODS + 3)
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS),
                    choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", default=["42", "1337", "2024"],
                    help="integer seeds or the named list 'external50'; the "
                         "pinned external provenance contract lives in "
                         "code/external_candidate_evidence.py")
    ap.add_argument("--drop-m5-deposit", action="store_true",
                    help="reproduce the published external variant that "
                         "removes the four m5_deposit_* raw columns")
    ap.add_argument("--rounds-mode", choices=["fixed", "early"],
                    default="fixed",
                    help="'fixed' keeps the historical median tree counts; "
                         "'early' uses the published inner-fold early "
                         "stopping and median-of-outer-fold final counts")
    ap.add_argument("--seed-style", choices=["local", "external"],
                    default="local",
                    help="'local' pins separate bagging/feature seeds; "
                         "'external' passes only LightGBM's main seed")
    ap.add_argument("--max-rounds", type=int, default=EXTERNAL_MAX_ROUNDS)
    ap.add_argument("--patience", type=int, default=EXTERNAL_PATIENCE)
    ap.add_argument("--prior", choices=["published", "fitted"],
                    default="published",
                    help="'published' keeps the structural prior completely "
                         "label-free (the generator's own weights); 'fitted' "
                         "refits them on the labelled rows")
    ap.add_argument("--tag", default="struct_lgb_lopo")
    ap.add_argument("--out-dir", default=str(P.OUT_DIR))
    ap.add_argument("--write", action="store_true",
                    help="write cv_<tag>.npz, metrics_<tag>.json and a "
                         "submission_<tag>.csv; the board-facing submission "
                         "file is written only in local-seed mode - the "
                         "external-seed reproduction writes its artefacts in "
                         "outputs/ and uses code/stage_external_candidates.py "
                         "for the clipped, hash-pinned board file")
    args = ap.parse_args()

    seeds, parsed_seed_style = parse_seed_argument(args.seeds)
    if parsed_seed_style != args.seed_style:
        ap.error(
            "--seed-style must match --seeds (external50 uses external; "
            "integer seeds use local)"
        )
    if args.drop_m5_deposit:
        drop_prefix = DROP_M5_DEPOSIT_PREFIX
    else:
        drop_prefix = None
    if args.rounds_mode == "early" and args.max_rounds <= 0:
        ap.error("--max-rounds must be positive")
    if args.patience <= 0:
        ap.error("--patience must be positive")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_features = train.drop(columns=[P.TARGET])

    data_identity = {
        name: EV.sha256_file(P.DATA_DIR / file_name)
        for name, file_name in (
            ("train", "Train.csv"),
            ("test", "Test.csv"),
            ("sample", "SampleSubmission.csv"),
        )
    }
    # Always-on validation: the pinned data identity is checked on every run,
    # and the exact four m5_deposit_* removals whenever the drop flag is used.
    validate_pinned_recipe_inputs(
        data_identity,
        train_features.columns,
        drop_m5_deposit=args.drop_m5_deposit,
        seed_style=args.seed_style,
    )

    started = time.time()
    # The fixed representation (caps, within-period z-scores and the feature
    # matrix) is label-free.  The published prior uses the generator's fixed
    # coefficients; the optional fitted prior is estimated fold-locally and on
    # all labelled rows for the final test model.
    state = S.build_structural_state(
        train_features,
        test,
        coefficients=S.DEFAULT_COEFFICIENTS,
    )
    features = build_features(
        train_features, test, state, drop_prefix=drop_prefix
    )
    print(
        f"features={features.shape} configs={args.configs} seeds={len(seeds)} "
        f"seed_style={args.seed_style} rounds_mode={args.rounds_mode} "
        f"drop_prefix={drop_prefix!r}",
        flush=True,
    )

    oof, lopo_info, rounds_by_fold = run_lopo(
        train_features, test, y, state, features, args.configs, seeds,
        prior=args.prior,
        rounds_mode=args.rounds_mode,
        seed_style=args.seed_style,
        max_rounds=args.max_rounds,
        patience=args.patience,
    )
    final_rounds = (
        _median_rounds([row for row in rounds_by_fold if row is not None])
        if args.rounds_mode == "early"
        else [CONFIGS[config][1] for config in args.configs]
    )
    test_prediction, full_info = fit_full_test(
        train_features, test, y, state, features, args.configs, seeds,
        prior=args.prior,
        rounds=final_rounds,
        seed_style=args.seed_style,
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
            seeds=np.asarray(seeds),
            rounds=np.asarray(final_rounds),
        )
        dropped = drop_columns_by_prefix(train_features.columns, drop_prefix)
        metrics = {
            "tag": args.tag,
            "cv": "leave_one_period_out",
            "board_comp": float(comp),
            "board_logloss": float(ll),
            "board_auc": float(auc),
            "periods": periods,
            "configs": args.configs,
            "seeds": seeds,
            "prior": args.prior,
            "drop_prefix": drop_prefix,
            "drop_cols": dropped,
            "rounds_mode": args.rounds_mode,
            "seed_style": args.seed_style,
            "lopo": lopo_info,
            "full": full_info,
            "test_mean": float(test_prediction.mean()),
            "seconds": round(time.time() - started, 2),
        }
        (out_dir / f"metrics_{args.tag}.json").write_text(json.dumps(metrics, indent=2))
        print(f"  -> {out_dir / f'cv_{args.tag}.npz'}")

        if args.seed_style == "external":
            print(
                "  external reproduction: board submission not written; use "
                "code/stage_external_candidates.py for the clipped, hash-pinned "
                "board file"
            )
        else:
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
