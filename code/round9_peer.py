"""
Round 9: peer-relative and temporal-shape feature sweep.

The v3 matrix is aggregate shaped.  `fev5` adds four families that are absent
from it: peer-relative z-scores (`peerz`), direction-flip flags (`reversal`),
adjacent-month differences (`momdiff`) and temporal shape statistics (`shape`).

Fold locality
-------------
`reversal`, `momdiff` and `shape` are row-wise: each value depends only on that
customer's own six months, so they are built once for the whole matrix and are
identical for every CV fold.  `peerz` is different -- its group mean/std must be
estimated from the fold's **training rows only**.  This runner therefore
pre-allocates the peer columns once and refills them inside each fold:

    fold k:  stats  <- X[train_k]                 (fit frame = train rows only)
             Z[tr]  <- stats applied to train rows
             Z[va]  <- stats applied to held-out rows
             Z[te]  <- stats applied to test rows

so the OOF score never lets a validation row contribute to its own
normalisation.  `fev4.fam_segment` uses train+test concatenated statistics;

Metric note (round 11)
----------------------
Round 9's conclusion was drawn on 1-RMSE, which the round-11 level probes
falsify as the board metric.  The board is 0.6*LogLoss + 0.4*(1-ROC-AUC).
This runner records BOTH per fold and for the pooled OOF (`score` is the board
metric, `lb` is the legacy 1-RMSE), so the external-feature lead can be
re-measured under the true objective without re-running anything.
that is a different (and slightly optimistic) protocol, which is why peer
statistics do not reuse it.

Usage
-----
    # screening: one family against the v3 baseline
    python code/round9_peer.py --families peerz --model lgb --folds 5 --seed 42
    python code/round9_peer.py --families ""     --model lgb --folds 5 --seed 42

    # smoke test
    python code/round9_peer.py --families peerz --folds 3 \
        --max-rows 3000 --max-test-rows 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev5
import models as M
import pipeline as P

DEFAULT_PARAMS = {
    "lgb": "outputs/best_params_lgb_v3.json",
    "cat": "outputs/best_params_cat_v3.json",
}

SHORT = {"peerz": "pz", "reversal": "rev", "momdiff": "mom", "shape": "shp"}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="",
                    help="comma-separated subset of peerz,reversal,momdiff,shape")
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=P.SEED)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--params", default=None,
                    help="model params JSON (default: the v3 tuned params)")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="smoke test: subsample training rows")
    ap.add_argument("--max-test-rows", type=int, default=None,
                    help="smoke test: subsample test rows")
    ap.add_argument("--out", default=str(P.OUT_DIR))
    return ap.parse_args()


def parse_families(spec: str) -> list[str]:
    families = [f.strip() for f in spec.split(",") if f.strip()]
    bad = sorted(set(families) - set(fev5.FAMILIES))
    if bad:
        raise ValueError(f"unknown family/families: {bad}")
    # fixed order keeps column order (and therefore results) reproducible
    return [f for f in fev5.FAMILIES if f in families]


def slug(families: list[str]) -> str:
    return "+".join(SHORT[f] for f in families) if families else "i0"


def load_params(path: str | None, model: str) -> dict:
    p = Path(path) if path else Path(DEFAULT_PARAMS[model])
    if not p.exists():
        raise FileNotFoundError(f"params file not found: {p}")
    return json.loads(p.read_text())


def add_row_wise(df: pd.DataFrame, families: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Apply every row-wise family in place; return the new column names."""
    df = df.copy()
    added: list[str] = []
    for fam in families:
        if fam not in fev5.ROW_WISE_FAMILIES:
            continue
        out = fev5.apply_family(df, fam)
        new = [c for c in out.columns if c not in df.columns]
        for c in new:
            df[c] = out[c].to_numpy()
        added.extend(new)
    return df, added


def main() -> int:
    args = parse_args()
    families = parse_families(args.families)
    tag = args.tag or f"r9_{slug(families)}_{args.model}_f{args.folds}_s{args.seed}"

    params = load_params(args.params, args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    X, X_test, y, _, _, meta = P.build_features(level=args.level)
    cat_cols = meta["cat_cols"]

    # Group keys must be read before `as_numeric` replaces the categorical
    # columns with integer codes.
    peer_on = "peerz" in families
    if peer_on:
        gk_train = fev5.peer_group_keys(X)
        gk_test = fev5.peer_group_keys(X_test)
        X = fev5.prepare_peer_base(X)
        X_test = fev5.prepare_peer_base(X_test)

    # Smoke tests keep the CV protocol but train on a subsample.
    if args.max_rows is not None:
        idx = np.arange(len(y))
        idx, _ = train_test_split(
            idx, train_size=args.max_rows, stratify=y, random_state=args.seed
        )
        X = X.iloc[idx].reset_index(drop=True)
        y = y[idx]
        if peer_on:
            gk_train = {g: v[idx] for g, v in gk_train.items()}
        if args.max_test_rows is not None:
            X_test = X_test.iloc[:args.max_test_rows].reset_index(drop=True)
            if peer_on:
                gk_test = {g: v[:args.max_test_rows] for g, v in gk_test.items()}

    X, row_wise_cols = add_row_wise(X, families)
    X_test, test_row_cols = add_row_wise(X_test, families)
    if test_row_cols != row_wise_cols:
        raise RuntimeError("row-wise families produced different columns "
                           f"on train vs test: {row_wise_cols} vs {test_row_cols}")

    peer_names = fev5.peer_columns() if peer_on else []
    for name in peer_names:  # pre-allocate so the columns never move
        X[name] = 0.0
        X_test[name] = 0.0

    if args.model == "cat":
        X = P.as_strings(X, cat_cols)
        X_test = P.as_strings(X_test, cat_cols)
    else:
        X = P.as_numeric(X, cat_cols)
        X_test = P.as_numeric(X_test, cat_cols)

    base_cols = list(fev5.PEER_BASE_COLS) if peer_on else []
    peer_pos = [X.columns.get_loc(c) for c in peer_names]
    peer_pos_test = [X_test.columns.get_loc(c) for c in peer_names]
    # Extracted once: the per-fold z-scores then need no large frame copies.
    VALS = X[base_cols].to_numpy(dtype=np.float64) if peer_on else None
    VALS_TEST = X_test[base_cols].to_numpy(dtype=np.float64) if peer_on else None

    print(f"=== {tag} ===", flush=True)
    print(f"families={families or 'BASELINE(v3)'} model={args.model} "
          f"folds={args.folds} seed={args.seed}", flush=True)
    print(f"features: base={len(meta['feature_cols']) if 'feature_cols' in meta else '?'} "
          f"row_wise={len(row_wise_cols)} peer={len(peer_names)} "
          f"total={len(X.columns)}", flush=True)
    print(f"params: {params}", flush=True)

    t0 = time.time()
    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_metrics = []

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        if peer_on:
            tr_key = {g: v[tr] for g, v in gk_train.items()}
            fit_frame = pd.DataFrame(VALS[tr], columns=base_cols)
            stats = fev5.fit_peer_stats(fit_frame, tr_key, base_cols)
            X.iloc[tr, peer_pos] = fev5.peer_z_matrix(fit_frame, tr_key,
                                                      base_cols, stats)
            X.iloc[va, peer_pos] = fev5.peer_z_matrix(
                pd.DataFrame(VALS[va], columns=base_cols),
                {g: v[va] for g, v in gk_train.items()}, base_cols, stats,
            )
            X_test.iloc[:, peer_pos_test] = fev5.peer_z_matrix(
                pd.DataFrame(VALS_TEST, columns=base_cols), gk_test,
                base_cols, stats,
            )

        if args.model == "cat":
            fp = M.cat_fp(params, cat_cols=cat_cols, seed=args.seed + fold)
        else:
            fp = M.lgb_fp(params, cat_cols=None, seed=args.seed + fold)

        p_va, p_te, info = fp(
            X.iloc[tr], y[tr], X.iloc[va], y[va], X_test, fold
        )
        oof[va] = p_va
        test_pred += p_te / args.folds
        sc, ll, auc = P.comp_metric(y[va], p_va)
        lb = P.lb_metric(y[va], p_va)
        fold_metrics.append({
            "fold": fold, "score": sc, "logloss": ll, "auc": auc, "lb": lb,
            **{k: v for k, v in info.items() if isinstance(v, (int, float))},
        })
        print(f"  fold {fold + 1}/{args.folds}: score={sc:.5f} ll={ll:.5f} "
              f"auc={auc:.5f} 1-rmse={lb:.5f} ({time.time() - t0:.0f}s)",
              flush=True)

    sc, ll, auc = P.comp_metric(y, oof)
    lb = P.lb_metric(y, oof)
    print(f"[{tag}] OOF score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
          f"1-rmse={lb:.5f} ({time.time() - t0:.0f}s)", flush=True)

    np.savez_compressed(out_dir / f"cv_{tag}.npz", oof=oof, test=test_pred)
    metrics = {
        "name": tag,
        "score": sc, "logloss": ll, "auc": auc, "lb": lb,
        "n_splits": args.folds, "seed": args.seed, "model": args.model,
        "families": families,
        "n_features": int(len(X.columns)),
        "n_row_wise": len(row_wise_cols),
        "n_peer": len(peer_names),
        "peer_stats": "fold_local_train_only" if peer_on else "none",
        "params": params,
        "folds": fold_metrics,
    }
    (out_dir / f"metrics_{tag}.json").write_text(json.dumps(metrics, indent=2))
    config = {k: v for k, v in metrics.items() if k != "folds"}
    config["output"] = str(out_dir)
    (out_dir / f"round9_config_{tag}.json").write_text(json.dumps(config, indent=2))
    print(f"  -> {out_dir / f'cv_{tag}.npz'}", flush=True)
    print(f"  -> {out_dir / f'metrics_{tag}.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
