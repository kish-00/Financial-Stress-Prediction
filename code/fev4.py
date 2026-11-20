"""
v4 feature families, each independently switchable so they can be ablated.

The v3 feature set (1211 columns) is the base.  Each family below is a block
of new columns motivated by the error analysis: the squared error of the
current model is concentrated in the mid/high risk band (deciles 7-9 hold 73%
of the SSE), so the new features describe *liquidity adequacy* and *behaviour
change* rather than more level summaries.

Families
--------
B1  runway   : liquidity runway / coverage / income-normalised cash flow
B2  shock    : drawdowns, bursts, deficit months, consecutive declines
B3  recency  : exponentially decayed windows + alternative split points
B4  regime   : behavioural mix shift (category shares r3 vs o3), activity x flow
B5  segment  : segment-relative normalisation of the strongest ratios
B6  interact : pairwise interactions of the top-N v3 features by importance
B7  flags    : indicators at the observed stress-rate breakpoints

Usage
-----
    from fev4 import build_features_v4
    X, Xt, y, ids, tids, meta = build_features_v4(families=["runway", "shock"])

Everything is built on train+test concatenated so that segment-relative
statistics (family B5) are identical for both splits; no labels are ever used.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import pipeline as P

FAMILIES = ["runway", "shock", "recency", "regime", "segment", "interact", "flags",
            "timing", "custagg", "interact2", "interact3"]

# features used for the segment-relative normalisation (B5)
SEGMENT_KEYS = [
    "bal_r3_over_o3", "inflow_r3_over_outflow_r3", "runway_months_r3",
    "net_r3_over_bal_r3", "funds_cover_r3", "bal_r3_over_arpu",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _safe_div(a, b):
    a_s = isinstance(a, pd.Series)
    b_s = isinstance(b, pd.Series)
    aa = a.to_numpy(dtype=np.float64) if a_s else np.asarray(a, dtype=np.float64)
    bb = b.to_numpy(dtype=np.float64) if b_s else np.asarray(b, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = aa / np.where(bb == 0, np.nan, bb)
    out = np.where(np.isfinite(out), out, 0.0)
    return pd.Series(out, index=a.index if a_s else None) if a_s else out


def _mon(df: pd.DataFrame, name: str) -> np.ndarray:
    """Monthly series M1..M6 as an (n, 6) array."""
    return df[[f"m{i}_{name}" for i in range(1, 7)]].to_numpy(dtype=np.float64)


def _cat_month(df: pd.DataFrame, cat: str, metric: str = "total_value") -> np.ndarray:
    return df[[f"m{i}_{cat}_{metric}" for i in range(1, 7)]].to_numpy(dtype=np.float64)


def _decay_weights(decay: float) -> np.ndarray:
    """Exponentially decaying weights over M1..M6 (M1 heaviest), normalised."""
    w = decay ** np.arange(6, dtype=float)
    return w / w.sum()


# --------------------------------------------------------------------------- #
# family builders  (each takes the concatenated train+test frame)
# --------------------------------------------------------------------------- #
def fam_runway(df: pd.DataFrame) -> pd.DataFrame:
    """B1 - liquidity runway, coverage and income-normalised cash flow."""
    bal = _mon(df, "daily_avg_bal")
    inflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.INFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    outflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.OUTFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    dep = _cat_month(df, "deposit")
    wd = _cat_month(df, "withdraw")

    bal_r3, bal_o3 = bal[:, :3].mean(1), bal[:, 3:].mean(1)
    inf_r3, inf_o3 = inflow[:, :3].mean(1), inflow[:, 3:].mean(1)
    out_r3, out_o3 = outflow[:, :3].mean(1), outflow[:, 3:].mean(1)
    net_r3 = inf_r3 - out_r3
    dep_r3, wd_r3 = dep[:, :3].mean(1), wd[:, :3].mean(1)

    df["b1_bal_over_out_r3"] = _safe_div(bal_r3, out_r3)
    df["b1_bal_over_out_o3"] = _safe_div(bal_o3, out_o3)
    df["b1_runway_change_ratio"] = _safe_div(bal_r3 / np.maximum(out_r3, 1e-6),
                                             bal_o3 / np.maximum(out_o3, 1e-6))
    df["b1_runway_m1"] = _safe_div(bal[:, 0], outflow[:, 0])
    df["b1_runway_m2"] = _safe_div(bal[:, 1], outflow[:, 1])

    arpu = df["arpu"].to_numpy(dtype=np.float64)
    df["b1_inflow_over_arpu_r3"] = _safe_div(inf_r3, arpu)
    df["b1_outflow_over_arpu_r3"] = _safe_div(out_r3, arpu)
    df["b1_net_over_arpu_r3"] = _safe_div(net_r3, arpu)
    df["b1_outflow_over_arpu_o3"] = _safe_div(out_o3, arpu)
    df["b1_net_over_arpu_o3"] = _safe_div(inf_o3 - out_o3, arpu)
    df["b1_dep_over_arpu_r3"] = _safe_div(dep_r3, arpu)
    df["b1_wd_over_arpu_r3"] = _safe_div(wd_r3, arpu)

    gross = inf_r3 + out_r3
    df["b1_net_over_gross_r3"] = _safe_div(net_r3, gross)
    df["b1_net_over_gross_o3"] = _safe_div(inf_o3 - out_o3, inf_o3 + out_o3)
    df["b1_gross_over_bal_r3"] = _safe_div(gross, bal_r3)
    df["b1_gross_over_arpu_r3"] = _safe_div(gross, arpu)
    df["b1_dep_share_of_inflow_r3"] = _safe_div(dep_r3, inf_r3)
    df["b1_dep_share_of_inflow_o3"] = _safe_div(dep[:, 3:].mean(1), inf_o3)
    df["b1_wd_over_dep_r3"] = _safe_div(wd_r3, dep_r3)
    df["b1_wd_over_dep_o3"] = _safe_div(wd[:, 3:].mean(1), dep[:, 3:].mean(1))
    df["b1_funds_cover_change"] = _safe_div(bal_r3 + inf_r3, out_r3) - \
        _safe_div(bal_o3 + inf_o3, out_o3)
    return df


def fam_shock(df: pd.DataFrame) -> pd.DataFrame:
    """B2 - drawdowns, outflow bursts, deficit months, consecutive declines."""
    bal = _mon(df, "daily_avg_bal")
    inflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.INFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    outflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.OUTFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    net = inflow - outflow

    # month-over-month balance drawdowns (M1 is newest, so drops are bal[:,i-1]-bal[:,i])
    drops = bal[:, :-1] - bal[:, 1:]
    df["b2_max_bal_drop"] = drops.max(axis=1)
    df["b2_max_bal_drop_rel"] = _safe_div(drops.max(axis=1), bal[:, 1:].mean(axis=1))
    df["b2_m1_drop_rel"] = _safe_div(bal[:, 0] - bal[:, 1], bal[:, 1])
    df["b2_sum_negative_drops"] = -np.minimum(drops, 0).sum(axis=1)
    df["b2_bal_drop_from_max_r3"] = _safe_div(bal[:, :3].max(axis=1) - bal[:, 0],
                                               bal[:, :3].max(axis=1))
    df["b2_bal_recovery_r3"] = _safe_div(bal[:, 0] - bal[:, :3].min(axis=1),
                                         bal[:, :3].min(axis=1))

    # consecutive declines starting from M1 (M1 < M2 < M3 ...)
    dec = bal[:, :-1] < bal[:, 1:]
    run = np.zeros(len(bal), dtype=np.int32)
    for j in range(5):
        run = np.where(dec[:, j], run + 1, 0)
    df["b2_consecutive_declines"] = run

    # outflow / inflow bursts
    for name, arr in (("outflow", outflow), ("inflow", inflow)):
        df[f"b2_{name}_burst_r3"] = _safe_div(arr[:, :3].max(axis=1), arr[:, :3].mean(axis=1))
        df[f"b2_{name}_burst_o3"] = _safe_div(arr[:, 3:].max(axis=1), arr[:, 3:].mean(axis=1))
        df[f"b2_{name}_spike_m1"] = _safe_div(arr[:, 0], arr.mean(axis=1))
    df["b2_net_vol_r3"] = net[:, :3].std(axis=1)
    df["b2_net_vol_o3"] = net[:, 3:].std(axis=1)
    df["b2_neg_flow_months_r3"] = (net[:, :3] < 0).sum(axis=1)
    df["b2_neg_flow_months_o3"] = (net[:, 3:] < 0).sum(axis=1)
    df["b2_zero_inflow_months_r3"] = (inflow[:, :3] == 0).sum(axis=1)
    df["b2_zero_outflow_months_r3"] = (outflow[:, :3] == 0).sum(axis=1)
    df["b2_bal_cv_r3"] = _safe_div(bal[:, :3].std(axis=1), bal[:, :3].mean(axis=1))
    df["b2_inflow_drop_r3"] = _safe_div(inflow[:, :3].mean(axis=1) - inflow[:, 0],
                                        inflow[:, :3].mean(axis=1))
    df["b2_outflow_rise_r3"] = _safe_div(outflow[:, 0] - outflow[:, :3].mean(axis=1),
                                         outflow[:, :3].mean(axis=1))
    return df


def fam_recency(df: pd.DataFrame) -> pd.DataFrame:
    """B3 - exponentially decayed windows and alternative split points."""
    w = _decay_weights(0.75)
    w2 = _decay_weights(0.85)

    bal = _mon(df, "daily_avg_bal")
    inflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.INFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    outflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.OUTFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    net = inflow - outflow

    for nm, arr in (("bal", bal), ("inflow", inflow), ("outflow", outflow), ("net", net)):
        ew = arr @ w
        ew2 = arr @ w2
        mean6 = arr.mean(axis=1)
        df[f"b3_{nm}_ew"] = ew
        df[f"b3_{nm}_ew_log"] = np.log1p(np.abs(ew))
        df[f"b3_{nm}_ew2_log"] = np.log1p(np.abs(ew2))
        df[f"b3_{nm}_ew_over_mean6"] = _safe_div(ew, mean6)
        df[f"b3_{nm}_ew_over_old"] = _safe_div(ew, arr[:, 3:].mean(axis=1))
        df[f"b3_{nm}_ew_ratio"] = np.log1p(np.abs(ew)) - np.log1p(np.abs(arr[:, 3:].mean(axis=1)))

    # alternative split points: 1-vs-5 and 4-vs-2
    for nm, arr in (("bal", bal), ("inflow", inflow), ("outflow", outflow), ("net", net)):
        df[f"b3_{nm}_m1_over_m2m6"] = _safe_div(arr[:, 0], arr[:, 1:].mean(axis=1))
        df[f"b3_{nm}_r4_over_o2"] = _safe_div(arr[:, :4].mean(axis=1), arr[:, 4:].mean(axis=1))
        df[f"b3_{nm}_m1_minus_m2"] = arr[:, 0] - arr[:, 1]
        df[f"b3_{nm}_m2_minus_m3"] = arr[:, 1] - arr[:, 2]

    # per-category decayed value
    for cat in P.CATEGORIES:
        arr = _cat_month(df, cat)
        ew = arr @ w
        df[f"b3_{cat}_ew_log"] = np.log1p(np.abs(ew))
        df[f"b3_{cat}_ew_over_old"] = _safe_div(ew, arr[:, 3:].mean(axis=1))
    return df


def fam_regime(df: pd.DataFrame) -> pd.DataFrame:
    """B4 - behavioural mix shift and activity x flow interactions."""
    inflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.INFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    outflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.OUTFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    gross = inflow + outflow
    act = df["x_90_d_activity_rate"].to_numpy(dtype=np.float64)
    bal = _mon(df, "daily_avg_bal")

    for cat in P.CATEGORIES:
        arr = _cat_month(df, cat)
        share_r3 = _safe_div(arr[:, :3].sum(axis=1), gross[:, :3].sum(axis=1))
        share_o3 = _safe_div(arr[:, 3:].sum(axis=1), gross[:, 3:].sum(axis=1))
        df[f"b4_{cat}_share_r3"] = share_r3
        df[f"b4_{cat}_share_o3"] = share_o3
        df[f"b4_{cat}_share_shift"] = share_r3 - share_o3
        df[f"b4_{cat}_share_ratio"] = _safe_div(share_r3, share_o3)
        df[f"b4_{cat}_val_growth"] = _safe_div(arr[:, :3].sum(axis=1), arr[:, 3:].sum(axis=1))

    # volume vs value (ticket size) shift
    for cat in P.CATEGORIES:
        vol = _cat_month(df, cat, "volume")
        val = _cat_month(df, cat)
        size_r3 = _safe_div(val[:, :3].sum(axis=1), vol[:, :3].sum(axis=1))
        size_o3 = _safe_div(val[:, 3:].sum(axis=1), vol[:, 3:].sum(axis=1))
        df[f"b4_{cat}_size_ratio"] = _safe_div(size_r3, size_o3)

    net_r3 = inflow[:, :3].sum(axis=1) - outflow[:, :3].sum(axis=1)
    net_o3 = inflow[:, 3:].sum(axis=1) - outflow[:, 3:].sum(axis=1)
    df["b4_act_x_net_r3"] = act * net_r3
    df["b4_act_x_net_o3"] = act * net_o3
    df["b4_act_x_bal_r3"] = act * bal[:, :3].mean(axis=1)
    df["b4_act_x_bal_drop"] = act * (bal[:, 1:].mean(axis=1) - bal[:, :3].mean(axis=1))
    df["b4_act_x_inflow_r3"] = act * inflow[:, :3].sum(axis=1)
    df["b4_act_x_outflow_r3"] = act * outflow[:, :3].sum(axis=1)
    df["b4_p2p_vs_merchant_r3"] = _safe_div(
        _cat_month(df, "mm_send")[:, :3].sum(axis=1) + _cat_month(df, "received")[:, :3].sum(axis=1),
        _cat_month(df, "merchantpay")[:, :3].sum(axis=1),
    )
    return df


def fam_segment(df: pd.DataFrame) -> pd.DataFrame:
    """B5 - segment-relative normalisation of the strongest ratios.

    Within-segment AUCs of `bal_r3/bal_o3` reversed relative to the pooled
    AUC (HVC 0.21, LVC 0.30, MVC 0.26), so the level of a ratio matters
    differently per segment.  We therefore add the ratio divided by its
    segment median and the within-segment percentile.
    """
    seg = df["segment"].astype(str).to_numpy()
    for key in SEGMENT_KEYS:
        if key not in df.columns:
            continue
        v = df[key].to_numpy(dtype=np.float64)
        med = pd.Series(v).groupby(seg).transform("median").to_numpy()
        df[f"b5_{key}_segmed"] = _safe_div(v, med)
        df[f"b5_{key}_segdiff"] = v - med
        # within-segment percentile
        rank = pd.Series(v).groupby(seg).rank(pct=True).to_numpy()
        df[f"b5_{key}_segpct"] = rank
    # segment x key-ratio interactions (one-hot style deltas)
    for key in ("bal_r3_over_o3", "inflow_r3_over_outflow_r3"):
        if key not in df.columns:
            continue
        v = df[key].to_numpy(dtype=np.float64)
        for s in sorted(set(seg)):
            df[f"b5_{key}_x_{s}"] = v * (seg == s)
    return df


def fam_flags(df: pd.DataFrame) -> pd.DataFrame:
    """B7 - indicators at the observed stress-rate breakpoints."""
    def flag(name, cond):
        df[name] = cond.astype(np.int32)

    if "bal_r3_over_o3" in df.columns:
        r = df["bal_r3_over_o3"].to_numpy(float)
        for t in (0.5, 0.7, 0.9, 1.0):
            flag(f"b7_bal_ratio_lt_{t}", r < t)
        flag("b7_bal_ratio_ge_1", r >= 1.0)
    if "inflow_r3_over_outflow_r3" in df.columns:
        r = df["inflow_r3_over_outflow_r3"].to_numpy(float)
        for t in (0.5, 0.8, 1.0):
            flag(f"b7_flow_ratio_lt_{t}", r < t)
    if "runway_months_r3" in df.columns:
        r = df["runway_months_r3"].to_numpy(float)
        for t in (1.0, 2.0, 4.0):
            flag(f"b7_runway_lt_{t}", r < t)
    if "b2_neg_flow_months_r3" in df.columns:
        flag("b7_negflow_any_r3", df["b2_neg_flow_months_r3"].to_numpy() > 0)
        flag("b7_negflow_2plus_r3", df["b2_neg_flow_months_r3"].to_numpy() >= 2)
    if "b2_consecutive_declines" in df.columns:
        flag("b7_decline_2plus", df["b2_consecutive_declines"].to_numpy() >= 2)
    if "b2_zero_inflow_months_r3" in df.columns:
        flag("b7_zero_inflow_any", df["b2_zero_inflow_months_r3"].to_numpy() > 0)
    return df


def fam_interact(df: pd.DataFrame, top_cols: list[str] | None = None) -> pd.DataFrame:
    """B6 - pairwise interactions of the strongest v3 features.

    `top_cols` defaults to the top-20 columns by gain importance, cached in
    outputs/top_feats.json (produced by code/importance.py).
    """
    if top_cols is None:
        f = P.OUT_DIR / "top_feats.json"
        top_cols = json.loads(f.read_text())["top"] if f.exists() else []
    # keep only numeric columns (categorical combos need their integer code)
    cols = []
    for c in top_cols:
        if c not in df.columns:
            continue
        if str(df[c].dtype) == "category":
            code = c + "_code"
            if code in df.columns:
                df[code] = df[code].astype(np.float64)
                cols.append(code)
            continue
        cols.append(c)
    top_cols = cols[:20]
    if len(top_cols) < 2:
        return df
    for i in range(len(top_cols)):
        for j in range(i + 1, len(top_cols)):
            a, b = top_cols[i], top_cols[j]
            va = df[a].to_numpy(dtype=np.float64)
            vb = df[b].to_numpy(dtype=np.float64)
            df[f"b6_{a}_x_{b}"] = va * vb
            # ratio of two non-negative features
            if np.isfinite(va).all() and np.isfinite(vb).all() and va.min() >= 0 and vb.min() >= 0:
                df[f"b6_{a}_r_{b}"] = _safe_div(va + 1.0, vb + 1.0)
    return df


def fam_timing(df: pd.DataFrame) -> pd.DataFrame:
    """B8 - cash-timing mismatch and composite liquidity indices.

    v3 compares *same-window* ratios (inflow vs outflow inside M1-M3).  A
    customer can also be squeezed by a timing mismatch: money arrived during
    M4-M6 and is being spent during M1-M3.  These cross-window features and a
    few composite indices express that directly.
    """
    inflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.INFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    outflow = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in P.OUTFLOW_CATS]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    bal = _mon(df, "daily_avg_bal")
    net = inflow - outflow

    inf_r3, inf_o3 = inflow[:, :3].sum(1), inflow[:, 3:].sum(1)
    out_r3, out_o3 = outflow[:, :3].sum(1), outflow[:, 3:].sum(1)
    bal_r3, bal_o3 = bal[:, :3].mean(1), bal[:, 3:].mean(1)

    df["b8_cum_net_r3_over_bal"] = _safe_div(net[:, :3].sum(1), bal_r3)
    df["b8_cum_net_o3_over_bal"] = _safe_div(net[:, 3:].sum(1), bal_o3)
    df["b8_mismatch_in_old_spend_new"] = _safe_div(inf_o3 - out_r3, bal_r3)
    df["b8_mismatch_in_new_spend_old"] = _safe_div(inf_r3 - out_o3, bal_r3)
    df["b8_inflow_o3_over_outflow_r3"] = _safe_div(inf_o3, out_r3)
    df["b8_inflow_r3_over_outflow_o3"] = _safe_div(inf_r3, out_o3)
    df["b8_net_r3_over_bal_o3"] = _safe_div(net[:, :3].sum(1), bal_o3)
    df["b8_net_o3_over_bal_r3"] = _safe_div(net[:, 3:].sum(1), bal_r3)

    # worst single-month net flow relative to the recent balance
    df["b8_min_net_m1m3_over_bal"] = _safe_div(net[:, :3].min(axis=1), bal_r3)
    df["b8_min_net_m4m6_over_bal"] = _safe_div(net[:, 3:].min(axis=1), bal_r3)

    # composite indices (z-scored, label-free, computed on train+test)
    def z(v):
        v = np.asarray(v, dtype=np.float64)
        s = v.std()
        return (v - v.mean()) / (s if s > 0 else 1.0)

    idx_bal = z(np.log((bal_r3 + 1.0) / (bal_o3 + 1.0)))
    idx_flow = z(np.log((inf_r3 + 1.0) / (out_r3 + 1.0)))
    idx_cover = z(_safe_div(bal_r3 + inf_r3, out_r3))
    df["b8_idx_stress"] = -(idx_bal + idx_flow)
    df["b8_idx_stress_bal"] = -idx_bal
    df["b8_idx_stress_flow"] = -idx_flow
    df["b8_idx_cover"] = idx_cover
    df["b8_idx_stress_mix"] = -(0.5 * idx_bal + 0.5 * idx_flow) + 0.25 * idx_cover
    return df


def fam_custagg(df: pd.DataFrame) -> pd.DataFrame:
    """B9 - customer-level aggregates of the key features (label-free).

    The data is a 10,000-customer panel: every customer contributes 4 train
    and 3 test rows.  A customer's rows are independent draws (labels are
    independent, ICC ~0.007), but they share latent characteristics, so the
    *customer mean* of a noisy row-level quantity is a less noisy estimate of
    that customer's typical behaviour than the single row is.

    These aggregates are computed over train+test together (features only, no
    labels) and are therefore available for every row at prediction time.

    Note this is *not* redundant with the earlier deviation/z-score features:
    a tree cannot reconstruct `mean = value - deviation` by splitting, so the
    aggregate has to be supplied explicitly.
    """
    prof = ["arpu", "age", "gender", "region", "smartphone", "segment",
            "earning_pattern", "x_90_d_activity_rate"]
    key = pd.factorize(pd.util.hash_pandas_object(df[prof], index=False).to_numpy())[0]
    df = df.copy()
    df["_ckey"] = key

    keys = [c for c in [
        "bal_r3_over_o3", "inflow_r3_over_outflow_r3", "runway_months_r3",
        "net_r3_over_bal_r3", "funds_cover_r3", "bal_r3", "bal_r3_over_arpu",
        "bal_r3_pct_change", "inflow_r3_pct_change", "bal_cv", "bal_std6",
        "total_value_6m", "bal_mean6", "inflow_r3", "outflow_r3",
        "b1_net_over_arpu_r3", "b1_gross_over_arpu_r3", "b2_consecutive_declines",
        "x_90_d_activity_rate", "arpu",
    ] if c in df.columns]

    grouped = df.groupby("_ckey")
    for c in keys:
        g = grouped[c]
        df[f"b9_{c}_cmean"] = g.transform("mean")
        df[f"b9_{c}_cmedian"] = g.transform("median")
        df[f"b9_{c}_cmax"] = g.transform("max")
        df[f"b9_{c}_cmin"] = g.transform("min")
        df[f"b9_{c}_cstd"] = g.transform("std").fillna(0.0)
    # customer-level relative position of this row
    for c in keys:
        mu = df[f"b9_{c}_cmean"].to_numpy()
        sd = df[f"b9_{c}_cstd"].to_numpy().copy()
        sd[sd == 0] = np.nan
        df[f"b9_{c}_cz"] = pd.Series(
            ((df[c].to_numpy(dtype=np.float64) - mu) / sd)).fillna(0.0).to_numpy()
    df = df.drop(columns=["_ckey"])
    return df


def fam_interact2(df: pd.DataFrame, top_cols: list[str] | None = None,
                  n_top: int = 40) -> pd.DataFrame:
    """B10 - wider, scale-free interactions.

    Same idea as B6 but with more base features and an `asinh` transform
    before multiplying, so that heavy-tailed monetary features interact on a
    log-like scale instead of raw magnitudes.
    """
    if top_cols is None:
        f = P.OUT_DIR / "top_feats.json"
        top_cols = json.loads(f.read_text())["top"] if f.exists() else []
    cols = []
    for c in top_cols:
        if c not in df.columns:
            continue
        if str(df[c].dtype) == "category":
            code = c + "_code"
            if code in df.columns:
                df[code] = df[code].astype(np.float64)
                cols.append(code)
            continue
        cols.append(c)
    top_cols = cols[:n_top]
    if len(top_cols) < 2:
        return df
    t = {c: np.arcsinh(df[c].to_numpy(dtype=np.float64)) for c in top_cols}
    for i in range(len(top_cols)):
        for j in range(i + 1, len(top_cols)):
            a, b = top_cols[i], top_cols[j]
            df[f"b10_{a}_t_{b}"] = t[a] * t[b]
    return df


def fam_interact3(df: pd.DataFrame, top_cols: list[str] | None = None,
                  n_top: int = 20) -> pd.DataFrame:
    """B11 - interactions of *centered log-ratios*.

    B6 multiplied raw ratios, which mixes scale with direction.  Here each
    strong ratio is first mapped to a signed "distance from normal" value

        d(x) = log(x) for positive ratio-like features,
               asinh(x) for signed features,

    so that the product d(a) * d(b) is positive exactly when both features move
    in the same direction away from their neutral point.  That is the
    "balance drawdown AND cash-flow squeeze together" signal.
    """
    if top_cols is None:
        f = P.OUT_DIR / "top_feats.json"
        top_cols = json.loads(f.read_text())["top"] if f.exists() else []
    cols = []
    for c in top_cols:
        if c not in df.columns:
            continue
        if str(df[c].dtype) == "category":
            code = c + "_code"
            if code in df.columns:
                df[code] = df[code].astype(np.float64)
                cols.append(code)
            continue
        cols.append(c)
    top_cols = cols[:n_top]
    if len(top_cols) < 2:
        return df

    def centered(c):
        v = df[c].to_numpy(dtype=np.float64)
        if v.min() >= 0 and v.max() > 0:
            # ratio-like: distance from 1 in log space
            return np.log(np.clip(v, 1e-6, None))
        return np.arcsinh(v)

    d = {c: centered(c) for c in top_cols}
    for i in range(len(top_cols)):
        for j in range(i + 1, len(top_cols)):
            a, b = top_cols[i], top_cols[j]
            df[f"b11_{a}_d_{b}"] = d[a] * d[b]
    return df


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def apply_families(both: pd.DataFrame, families: list[str],
                   top_cols: list[str] | None = None) -> pd.DataFrame:
    """Apply the selected v4 families to a *concatenated* train+test frame.

    Extracted from `build_features_v4` so that other builders (e.g.
    `fev6.build_features_v6`) can compose the v4 families with their own
    feature families in one pass, in the same order, on the same frame.

    The order is `FAMILIES` order, not the caller's order, so the feature
    matrix is identical no matter who builds it (e.g. `interact` before
    `interact3`, which reads the interaction columns).
    """
    for fam in FAMILIES:
        if fam not in families:
            continue
        if fam == "runway":
            both = fam_runway(both)
        elif fam == "shock":
            both = fam_shock(both)
        elif fam == "recency":
            both = fam_recency(both)
        elif fam == "regime":
            both = fam_regime(both)
        elif fam == "segment":
            both = fam_segment(both)
        elif fam == "flags":
            both = fam_flags(both)
        elif fam == "timing":
            both = fam_timing(both)
        elif fam == "custagg":
            both = fam_custagg(both)
        elif fam == "interact2":
            both = fam_interact2(both)
        elif fam == "interact3":
            both = fam_interact3(both)
        elif fam == "interact":
            both = fam_interact(both, top_cols)
    return both


def build_features_v4(families: list[str] | None = None, level: int = 3,
                      top_cols: list[str] | None = None):
    """Build v3 features plus the selected v4 families.

    Train and test are concatenated during construction (feature-only
    statistics such as segment medians must be identical for both splits) and
    split again at the end.  Returns the same tuple as `pipeline.build_features`.
    """
    families = [f for f in (families or []) if f in FAMILIES]
    train, test, sample = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    train_ids = train["ID"].to_numpy()
    test_ids = test["ID"].to_numpy()
    train = train.drop(columns=[P.TARGET])

    both = pd.concat([train, test], axis=0, ignore_index=True)
    fn = {1: P.add_features_v1, 2: P.add_features_v2, 3: P.add_features_v3}[level]
    both = fn(both)

    both = apply_families(both, families, top_cols)

    n_tr = len(train)
    X = both.iloc[:n_tr].reset_index(drop=True)
    X_test = both.iloc[n_tr:].reset_index(drop=True)

    X["ID"] = train_ids
    X_test["ID"] = test_ids

    cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
    feat_cols = [c for c in X.columns if c != "ID" and not c.endswith("_code")]
    X = X[feat_cols].replace([np.inf, -np.inf], np.nan)
    X_test = X_test[feat_cols].replace([np.inf, -np.inf], np.nan)

    num_cols = [c for c in feat_cols if c not in cat_cols]
    X[num_cols] = X[num_cols].fillna(0).astype(np.float32)
    X_test[num_cols] = X_test[num_cols].fillna(0).astype(np.float32)

    for c in cat_cols:
        union = sorted(set(X[c].astype(str)) | set(X_test[c].astype(str)))
        X[c] = pd.Categorical(X[c].astype(str), categories=union)
        X_test[c] = pd.Categorical(X_test[c].astype(str), categories=union)

    meta = {
        "feature_cols": feat_cols,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "n_features": len(feat_cols),
        "level": level,
        "families": families,
    }
    return X, X_test, y, train_ids, test_ids, meta


if __name__ == "__main__":
    fams = sys.argv[1:] if len(sys.argv) > 1 else FAMILIES
    X, Xt, y, _, _, meta = build_features_v4(fams)
    print(f"families={meta['families']} features={meta['n_features']} "
          f"(cat {len(meta['cat_cols'])}, num {len(meta['num_cols'])})")
