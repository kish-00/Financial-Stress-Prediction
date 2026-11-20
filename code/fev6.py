"""
v6 - systematic per-series window expansion.

Why this exists
---------------
The feature-level curve (code/feature_level_curve.py, LightGBM proxy, 2 folds)
is the steepest curve in the project:

    v1  (707 cols)  comp 0.2162   auc 0.8791
    v2  (979 cols)  comp 0.1890   auc 0.9053     +0.0272
    v3  (1211 cols) comp 0.1767   auc 0.9157     +0.0123

The only two things that ever moved this project are *systematic per-series
window transforms*: v2 added behavioural dynamics (per-transaction size,
burstiness, volatility, trends, recent3-vs-old3 splits) and v3 added the
3-vs-3 window level/difference/ratio/relative-change for every monthly
series.  Every hand-written liquidity family (runway, shock, recency, regime,
segment, flags, timing) is *negative* under the board metric - the domain
formulas add nothing over the systematic transforms.

v3 only covers two window splits (3-vs-3 and 2-vs-4) and only their means.
This module extends the same pattern systematically, in four independently
testable parts:

    months   x1..x5 individually (the middle months are otherwise invisible:
             v1 exposes m1 and m6 only)
    splits   every remaining window split k-vs-(6-k), k in {1,4,5}, as a
             difference and a ratio, matching v3's r3/o3 and r2/o4 style
    mom      month-over-month differences x_i - x_{i+1} for i = 1..5, the
             *shape* of the trajectory rather than its window averages
    vol      dispersion and extremes of the recent window (std/mean, max,
             min) and of the full window

Every feature is a deterministic function of the row's own monthly columns,
so nothing here can leak the target.  The parts are additive candidates and
must be gated like any other feature change: a part earns its place only if
it beats the same model without it, on both seeds, under the board metric.

Usage:
    python code/fev6.py --parts months splits mom vol
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

PARTS = ["months", "splits", "mom", "vol"]

# monthly series the expansion applies to:
#   * every (category, metric) pair      -> m{i}_{cat}_{met}
#   * the balance series                 -> m{i}_daily_avg_bal
#   * the aggregate flow series          -> m{i}_{inflow,outflow,net_flow,total_value,total_volume}
def _metric_set(cat: str) -> list[str]:
    base = ["volume", "total_value", "highest_amount"]
    counter = {
        "paybill": "companies",
        "merchantpay": "merchants",
        "transfer_from_bank": "banks",
        "mm_send": "recipients",
        "received": "senders",
        "deposit": "agents",
        "withdraw": "agents",
    }
    return base + [counter[cat]]


def series_list() -> list[tuple[str, str]]:
    """[(prefix, month-column template)] for every monthly series."""
    out = []
    for cat in P.CATEGORIES:
        for met in _metric_set(cat):
            out.append((f"{cat}_{met}", "m{i}_" + f"{cat}_{met}"))
    out.append(("bal", "m{i}_daily_avg_bal"))
    for agg in ["inflow_value", "outflow_value", "net_flow_value",
                "total_value", "total_volume"]:
        out.append((agg, "m{i}_" + agg))
    return out


def _arr(df: pd.DataFrame, tmpl: str) -> np.ndarray:
    cols = [tmpl.format(i=i) for i in range(1, 7)]
    return df[cols].to_numpy(dtype=np.float64)


def _safe_div(a: np.ndarray, b: np.ndarray, eps: float = 1.0) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = a / np.where(b == 0, np.nan, b)
    return np.where(np.isfinite(out), out, 0.0)


def add_window_parts(df: pd.DataFrame, parts: list[str] | None = None,
                     eps: float = 1.0) -> pd.DataFrame:
    """Add the v6 window features to a dataframe that still has the m{i}_* columns."""
    parts = [p for p in (PARTS if parts is None else parts) if p in PARTS]
    df = df.copy()
    for prefix, tmpl in series_list():
        x = _arr(df, tmpl)
        if not np.isfinite(x).all():
            x = np.nan_to_num(x, nan=0.0)

        if "months" in parts:
            # the individual months; v1 already exposes m1/m6 for the
            # category x metric series, so only fill in what is missing
            for i in range(1, 6):
                name = f"wx_{prefix}_m{i}"
                if name not in df.columns:
                    df[name] = x[:, i - 1]

        if "splits" in parts:
            for k in (1, 4, 5):
                r = x[:, :k].mean(axis=1)
                o = x[:, k:].mean(axis=1)
                df[f"wx_{prefix}_r{k}_minus_o{6-k}"] = r - o
                df[f"wx_{prefix}_r{k}_over_o{6-k}"] = (r + eps) / (o + eps)

        if "mom" in parts:
            for i in range(1, 6):
                df[f"wx_{prefix}_mom{i}"] = x[:, i - 1] - x[:, i]

        if "vol" in parts:
            r3, o3 = x[:, :3], x[:, 3:]
            df[f"wx_{prefix}_r3_std_over_mean"] = _safe_div(r3.std(axis=1),
                                                            r3.mean(axis=1))
            df[f"wx_{prefix}_o3_std_over_mean"] = _safe_div(o3.std(axis=1),
                                                            o3.mean(axis=1))
            df[f"wx_{prefix}_r3_max"] = r3.max(axis=1)
            df[f"wx_{prefix}_r3_min"] = r3.min(axis=1)
            df[f"wx_{prefix}_all_max_over_min"] = _safe_div(x.max(axis=1),
                                                            x.min(axis=1))
    return df


def build_features_v6(parts: list[str] | None = None, level: int = 3,
                      families: list[str] | None = None,
                      top_cols: list[str] | None = None):
    """v3 (+ optional round-8 families) + the v6 window parts.

    Train and test are concatenated during construction so that feature-only
    statistics are identical for both splits.  The order is deliberate:
    v3 base features -> v4 families (including the interaction families) ->
    v6 window parts.  In particular, the window parts are added even when
    `families` is non-empty; an earlier implementation returned the v4 matrix
    early and silently dropped every v6 feature in that branch.
    """
    parts = [p for p in (PARTS if parts is None else parts) if p in PARTS]
    families = list(families or [])

    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_ids = train["ID"].to_numpy()
    test_ids = test["ID"].to_numpy()
    train = train.drop(columns=[P.TARGET])

    both = pd.concat([train, test], axis=0, ignore_index=True)
    fn = {1: P.add_features_v1, 2: P.add_features_v2,
          3: P.add_features_v3}[level]
    both = fn(both)

    if families:
        import fev4
        both = fev4.apply_families(both, families, top_cols)

    both = add_window_parts(both, parts)

    n_tr = len(train)
    X = both.iloc[:n_tr].reset_index(drop=True)
    Xt = both.iloc[n_tr:].reset_index(drop=True)
    X["ID"] = train_ids
    Xt["ID"] = test_ids

    cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
    feat_cols = [c for c in X.columns if c != "ID" and not c.endswith("_code")]
    X = X[feat_cols].replace([np.inf, -np.inf], np.nan)
    Xt = Xt[feat_cols].replace([np.inf, -np.inf], np.nan)
    num_cols = [c for c in feat_cols if c not in cat_cols]
    X[num_cols] = X[num_cols].fillna(0).astype(np.float32)
    Xt[num_cols] = Xt[num_cols].fillna(0).astype(np.float32)
    for c in cat_cols:
        union = sorted(set(X[c].astype(str)) | set(Xt[c].astype(str)))
        X[c] = pd.Categorical(X[c].astype(str), categories=union)
        Xt[c] = pd.Categorical(Xt[c].astype(str), categories=union)
    meta = {
        "feature_cols": feat_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "n_features": len(feat_cols),
        "level": level,
        "families": families,
        "v6_parts": parts,
    }
    return X, Xt, y, train_ids, test_ids, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=PARTS)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--families", nargs="*", default=[])
    args = ap.parse_args()
    X, Xt, y, _, _, meta = build_features_v6(args.parts, level=args.level,
                                              families=args.families)
    print(json.dumps({k: v for k, v in meta.items()
                      if k not in ("feature_cols", "num_cols")}, indent=2))
    print(f"X={X.shape} Xt={Xt.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
