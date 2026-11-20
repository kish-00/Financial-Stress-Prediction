"""
Round 8: fold-local interaction-feature selection.

The earlier interaction experiments selected the base columns from
``outputs/top_feats.json``, which was built from labels over the whole training
set and then reused in every CV fold.  That is target leakage of the *feature
selection* stage: the validation rows influenced which interaction columns the
model was allowed to see.  It is probably small, because the strongest columns
are stable, but the interaction result is exactly the experiment Round 8 is
about, so it must be measured honestly.

This runner keeps a single CV split but rebuilds the interaction block inside
each fold:

1. a LightGBM importance model is fitted on only the fold's training rows
2. the top columns are ranked from that fit
3. the selected interaction families are generated fresh for that fold
4. the main model trains on those fold-local columns and scores the held-out
   rows

Metric note (round 11)
----------------------
Round 8's conclusion was drawn on 1-RMSE, which the round-11 level probes
falsify as the board metric.  The board is 0.6*LogLoss + 0.4*(1-ROC-AUC).
This runner records BOTH per fold and for the pooled OOF (`score` is the board
metric, `lb` is the legacy 1-RMSE), so the lead can be re-measured under the
true objective without re-running anything.

Usage
-----
    python code/round8_interactions.py --families interact --model cat \
        --folds 5 --seed 42 --tag r8_interact_local

    python code/round8_interactions.py --families interact,interact2
    python code/round8_interactions.py --families interact,interact2,interact3

The paired configs are:

* ``interact``
* ``interact,interact2``
* ``interact,interact2,interact3``

All runs use the same main-model parameters, folds and seed.  The only
difference between paired configs is the interaction block, so the OOF delta is
attributable to the stacking of interaction families.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev4
import models as M
import pipeline as P


DEFAULT_CAT_PARAMS = "outputs/best_params_cat_v3_interact_gpu_refine.json"
DEFAULT_LGB_PARAMS = "outputs/best_params_lgb_v3.json"

# The interaction builders are addressed directly rather than through a dict so
# each one gets the exact top-column count its earlier ablation used.
INTERACTION_PREFIXES = ("b6_", "b10_", "b11_")
FAMILIES = ["interact", "interact2", "interact3"]


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="interact",
                    help="comma-separated interaction families: interact,interact2,interact3")
    ap.add_argument("--model", default="cat", choices=["cat", "lgb"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--params", default=None,
                    help=f"model params JSON (default {DEFAULT_CAT_PARAMS})")
    ap.add_argument("--top-k", type=int, default=40,
                    help="columns ranked by fold-local LightGBM gain")
    ap.add_argument("--selection-estimators", type=int, default=3000)
    ap.add_argument("--max-rows", type=int, default=None,
                    help="subsample smoke test: keep only this many train rows")
    ap.add_argument("--max-test-rows", type=int, default=None,
                    help="subsample smoke test: keep only this many test rows")
    ap.add_argument("--out", default=str(P.OUT_DIR))
    return ap.parse_args()


def load_params(path: str | None, model: str) -> dict:
    if path is None:
        path = DEFAULT_CAT_PARAMS if model == "cat" else DEFAULT_LGB_PARAMS
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def family_slug(families: list[str]) -> str:
    """`interact` -> i1, `interact,interact2` -> i12."""
    return "i" + "".join(str(i + 1) for i, f in enumerate(FAMILIES)
                         if f in families)


def parse_families(spec: str) -> list[str]:
    families = [f.strip() for f in spec.split(",") if f.strip()]
    bad = sorted(set(families) - set(FAMILIES))
    if bad:
        raise ValueError(f"unknown interaction family/families: {bad}")
    return families


def _prepare_top_cols(df: pd.DataFrame, top_cols: list[str],
                      levels: dict[str, list[str]]
                      ) -> tuple[list[str], pd.DataFrame, list[str]]:
    """Map categorical raw columns to aligned integer code columns.

    CatBoost receives the original categorical columns as strings, so a
    selected categorical column must be duplicated as a consistent, row-local
    numeric code before an interaction can be built from it.  Only these exact
    private `_code` input columns are dropped before the main model is trained;
    generated interaction columns whose names happen to end in `_code` are real
    model features and must survive.
    """
    prepared: list[str] = []
    code_cols: list[str] = []
    df = df.copy()
    for c in top_cols:
        if c in levels:
            code = f"{c}_code"
            df[code] = pd.Categorical(
                df[c], categories=levels[c]
            ).codes.astype(np.float64)
            prepared.append(code)
            code_cols.append(code)
        else:
            prepared.append(c)
    return prepared, df, code_cols


def add_interactions(df: pd.DataFrame, families: list[str],
                     ranked_cols: list[str],
                     levels: dict[str, list[str]]) -> pd.DataFrame:
    """Apply the selected interaction families to one fold's feature frame.

    The family order is fixed (`interact`, then `interact2`, then `interact3`)
    and the column lists are sliced inside the builders: 20 for `interact` and
    `interact3`, 40 for `interact2`, matching the previous ablation.
    """
    df = df.copy()
    top_cols, df, private_codes = _prepare_top_cols(df, ranked_cols, levels)

    if "interact" in families:
        df = fev4.fam_interact(df, top_cols=top_cols[:20])
    if "interact2" in families:
        df = fev4.fam_interact2(df, top_cols=top_cols, n_top=40)
    if "interact3" in families:
        df = fev4.fam_interact3(df, top_cols=top_cols[:20], n_top=20)

    # `_code` columns are interaction inputs, not model features.  The model
    # already has the original categorical columns, and CatBoost native
    # categoricals are stronger than integer codes here.  Drop exactly those
    # input columns, not generated interactions with `_code` in their names.
    private = [c for c in df.columns if c in set(private_codes)]
    if private:
        df = df.drop(columns=private)
    return df


def select_top_features(X_tr_num: pd.DataFrame,
                        y_tr: np.ndarray,
                        params: dict,
                        top_k: int,
                        selection_estimators: int,
                        seed: int,
                        cat_cols: list[str] | None = None
                        ) -> tuple[list[str], int]:
    """Rank columns using only the fold's training rows.

    A small inner training holdout provides the importance model's validation
    signal.  The held-out CV rows are never used, so the selection is honest
    with respect to the OOF score the experiment is going to report.

    Categorical columns are passed to LightGBM as categoricals, matching the
    original global `code/importance.py` calculation.  Treating the code
    columns as plain integers would systematically under-rank the strong
    categorical cross-features and bias the interaction block.
    """
    idx = np.arange(len(X_tr_num))
    sel_tr, _ = train_test_split(
        idx, test_size=0.1, stratify=y_tr, random_state=seed
    )
    model = LGBMClassifier(
        n_estimators=selection_estimators,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
        **params,
    )
    fit_kwargs: dict = {}
    if cat_cols:
        cats = [c for c in cat_cols if c in X_tr_num.columns]
        if cats:
            fit_kwargs["categorical_feature"] = cats
    model.fit(
        X_tr_num.iloc[sel_tr], y_tr[sel_tr],
        eval_set=(X_tr_num.drop(X_tr_num.index[sel_tr]),
                  y_tr[np.setdiff1d(idx, sel_tr)]),
        callbacks=[early_stopping(100, verbose=False)],
        **fit_kwargs,
    )
    gains = model.booster_.feature_importance(importance_type="gain")
    order = np.argsort(gains)[::-1]
    ranked = [X_tr_num.columns[i] for i in order[:top_k]]
    return ranked, int(model.best_iteration_)


def make_main_fp(model_name: str, params: dict, cat_cols: list[str],
                 families: list[str], levels: dict[str, list[str]],
                 ranked_cols: list[str], n_int_cols: int,
                 params_seed: int):
    """Build a `pipeline.run_cv` fit_predict with fold-local interactions."""
    if model_name == "cat":
        inner_fp = M.cat_fp(params, cat_cols=cat_cols, seed=params_seed)
    else:
        inner_fp = M.lgb_fp(params, cat_cols=None, seed=params_seed)

    def fp(X_tr, y_tr, X_va, y_va, X_te, fold):
        X_tr_f = add_interactions(X_tr, families, ranked_cols, levels)
        X_va_f = add_interactions(X_va, families, ranked_cols, levels)
        X_te_f = add_interactions(X_te, families, ranked_cols, levels)

        p_va, p_te, info = inner_fp(
            X_tr_f, y_tr, X_va_f, y_va, X_te_f, fold
        )
        info = dict(info)
        info.update({
            "n_base_features": int(len(X_tr.columns)),
            "n_model_features": int(len(X_tr_f.columns)),
            "n_interaction_features": int(n_int_cols),
            "families": families,
            "ranked_columns": ranked_cols,
        })
        return p_va, p_te, info

    return fp


def main() -> int:
    args = parse_args()
    families = parse_families(args.families)

    tag = args.tag or (
        f"r8_{family_slug(families)}_{args.model}_f{args.folds}_s{args.seed}"
    )
    if args.folds is None:  # defensive; argparse supplies an int
        raise ValueError("folds must be an integer")

    params = load_params(args.params, args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, X_test, y, _, _, meta = P.build_features(level=args.level)
    cat_cols = meta["cat_cols"]
    levels = {
        c: sorted(set(X[c].astype(str)) | set(X_test[c].astype(str)))
        for c in cat_cols
    }

    # Smoke tests only: keep the CV protocol intact, but train on a stratified
    # subsample so the runner can be exercised without burning a CPU day.
    if args.max_rows is not None:
        idx = np.arange(len(y))
        idx, _ = train_test_split(
            idx, train_size=args.max_rows, stratify=y, random_state=args.seed
        )
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
        if args.max_test_rows is not None:
            X_test = X_test.iloc[:args.max_test_rows].reset_index(drop=True)

    # A numeric copy is used only for fold-local LightGBM gain ranking.  Make
    # it before CatBoost converts the categorical columns to strings.
    X_num = P.as_numeric(X.copy(), cat_cols)
    X_num_test = P.as_numeric(X_test.copy(), cat_cols)

    if args.model == "cat":
        X = P.as_strings(X, cat_cols)
        X_test = P.as_strings(X_test, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)
        X_test = P.as_numeric(X_test, cat_cols)
        X_num = X.copy()
        X_num_test = X_test.copy()

    selection_params = json.loads(
        (P.OUT_DIR / "best_params_lgb_v3.json").read_text()
    )

    print(f"=== {tag} ===", flush=True)
    print(f"families={families} model={args.model} folds={args.folds} "
           f"seed={args.seed} top_k={args.top_k}", flush=True)
    print(f"features: base={len(X.columns)} cat={len(cat_cols)}", flush=True)
    print(f"params: {params}", flush=True)

    t0 = time.time()
    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_metrics = []
    all_rankings: dict[int, list[str]] = {}

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        ranked, sel_iter = select_top_features(
            X_num.iloc[tr], y[tr], selection_params,
            top_k=args.top_k,
            selection_estimators=args.selection_estimators,
            seed=args.seed + fold,
            cat_cols=cat_cols,
        )
        all_rankings[fold] = ranked

        n_int_cols = sum(
            1 for c in add_interactions(
                X.iloc[tr].head(1), families, ranked, levels
            ).columns if c.startswith(INTERACTION_PREFIXES)
        )
        print(f"  fold {fold + 1}/{args.folds}: selection_iter={sel_iter} "
              f"n_int_cols={n_int_cols} ({time.time() - t0:.0f}s)", flush=True)

        fp = make_main_fp(
            args.model, params, cat_cols, families, levels,
            ranked, n_int_cols, args.seed + fold,
        )
        p_va, p_te, _ = fp(
            X.iloc[tr], y[tr], X.iloc[va], y[va], X_test, fold
        )
        oof[va] = p_va
        test_pred += p_te / args.folds
        sc, ll, auc = P.comp_metric(y[va], p_va)
        lb = P.lb_metric(y[va], p_va)
        fold_metrics.append({
            "fold": fold, "score": sc, "logloss": ll, "auc": auc,
            "lb": lb, "selection_iter": sel_iter,
            "n_int_cols": n_int_cols,
        })
        print(f"    score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
              f"1-rmse={lb:.5f}", flush=True)

    sc, ll, auc = P.comp_metric(y, oof)
    lb = P.lb_metric(y, oof)
    print(f"[{tag}] OOF score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
          f"1-rmse={lb:.5f} ({time.time() - t0:.0f}s)", flush=True)

    np.savez_compressed(out_dir / f"cv_{tag}.npz", oof=oof, test=test_pred)
    with open(out_dir / f"metrics_{tag}.json", "w") as fh:
        json.dump({
            "name": tag, "score": sc, "logloss": ll, "auc": auc,
            "lb": lb, "folds": fold_metrics,
            "n_splits": args.folds, "seed": args.seed,
            "model": args.model, "families": families,
            "top_k": args.top_k, "params": params,
            "selection": "fold_local_lightgbm_gain",
            "selection_estimators": args.selection_estimators,
            "fold_rankings": {str(k): v for k, v in all_rankings.items()},
        }, fh, indent=2)

    config = {
        "tag": tag,
        "families": families,
        "model": args.model,
        "folds": args.folds,
        "seed": args.seed,
        "level": args.level,
        "top_k": args.top_k,
        "params": params,
        "selection": "fold_local_lightgbm_gain",
        "output": str(out_dir),
        "oof_1rmse": lb,
        "oof_logloss": ll,
        "oof_auc": auc,
    }
    (out_dir / f"round8_config_{tag}.json").write_text(
        json.dumps(config, indent=2)
    )
    print(f"  -> {out_dir / f'cv_{tag}.npz'}", flush=True)
    print(f"  -> {out_dir / f'metrics_{tag}.json'}", flush=True)
    print(f"  -> {out_dir / f'round8_config_{tag}.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())