"""
Round 9 feature families: peer-relative context and temporal shape.

Motivation
----------
The v3 feature set (1211 columns) is *aggregate* shaped: per transaction-type
sums/means/slopes/ratios over the six-month window, plus all 174 raw monthly
columns.  An audit of the matrix shows it contains **zero** columns of three
kinds that external competitors in this competition used and reported gains
from:

1. **peer-relative normalisation** -- how a customer compares to other
   customers *in the same peer group* rather than to the population at large.
   `esalimbacyberhub-lgtm/liquidity-stress-prediction` reports +0.004 AUC from
   z-scoring raw mid-month values inside `segment`, `earning_pattern` and
   `segment x earning_pattern` groups, and names `bal_slope_z_by_segment` its
   single most predictive feature.  Our `fev4.fam_segment` normalises only six
   *derived ratios*, by median/percentile, using train+test concatenated
   statistics -- it is not the same lever.
2. **direction reversal flags** -- a customer whose balance started *falling*
   after rising is a different person from one whose rise merely slowed.
   Discrete flags carry information a continuous slope cannot.
3. **temporal shape** -- month-over-month movement, concentration (entropy /
   Gini), acceleration (second difference) and exhaustion.  We have slopes and
   half-window aggregates but none of these.

Two independent external solutions (`taiki34/financial-stress-prediction-study`,
which placed 12th, and the repo above) both use group-relative `_z_by_`
features, so this is the best-supported lever that is genuinely absent here.

Families
--------
b12  peerz    peer-relative z-scores, 14 base columns x 3 peer groups (42)
b13  reversal direction-flip flags + months-below-own-median   (9)
b14  momdiff  adjacent-month differences M1->M2 ... M5->M6      (85)
b15  shape    entropy / Gini / acceleration / exhaustion / ticket size (32)

Fold locality
-------------
`peerz` estimates group mean/std.  Those statistics must come from the fold's
**training rows only**; computing them over train+test (as `fam_segment` does)
or over the whole training set would let the validation rows normalise
themselves and inflate the CV estimate.  `fit_peer_stats` therefore takes the
fit frame and `apply_peer_stats` only *maps* the fitted statistics.  The other
three families are row-wise (each depends only on that customer's own six
months) and are safe to build once for the whole matrix.

No label is ever read anywhere in this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import pipeline as P

FAMILIES = ["peerz", "reversal", "momdiff", "shape"]

# families whose columns depend only on the row itself
ROW_WISE_FAMILIES = ["reversal", "momdiff", "shape"]
# families whose columns depend on statistics fitted on fold-training rows
FOLD_LOCAL_FAMILIES = ["peerz"]

PREFIX = {"peerz": "b12", "reversal": "b13", "momdiff": "b14", "shape": "b15"}

# expected column count per family (contract tests assert these)
EXPECTED_COUNT = {"peerz": 42, "reversal": 9, "momdiff": 85, "shape": 32}

# --------------------------------------------------------------------------- #
# b12 peerz
# --------------------------------------------------------------------------- #
# The 14 base columns of the external recipe, mapped to our column names.
# `b12_bal_m1_minus_m6` is not in v3 (`bal_m1_to_m6` is a *ratio*, m1/m6) so it
# is built in `prepare_peer_base`.
PEER_GROUPS = ["segment", "earning_pattern", "segment__earning_pattern"]
PEER_BASE_COLS = [
    "bal_slope",
    "b12_bal_m1_minus_m6",
    "bal_cv",
    "deposit_value_slope",
    "received_value_slope",
    "withdraw_value_slope",
    "transfer_from_bank_value_slope",
    "m2_daily_avg_bal",
    "m3_daily_avg_bal",
    "m4_daily_avg_bal",
    "m2_deposit_total_value",
    "m3_deposit_total_value",
    "m2_received_total_value",
    "m3_received_total_value",
]


def prepare_peer_base(df: pd.DataFrame) -> pd.DataFrame:
    """Add the base columns the peer block needs that v3 does not already have."""
    df = df.copy()
    if "b12_bal_m1_minus_m6" not in df.columns:
        df["b12_bal_m1_minus_m6"] = (
            df["m1_daily_avg_bal"].to_numpy(dtype=float)
            - df["m6_daily_avg_bal"].to_numpy(dtype=float)
        )
    return df


def peer_columns() -> list[str]:
    """The exact `peerz` column list, in a fixed order."""
    return [
        f"{PREFIX['peerz']}_{c}_z_by_{g}"
        for g in PEER_GROUPS
        for c in PEER_BASE_COLS
    ]


def peer_group_keys(df: pd.DataFrame, groups: list[str] | None = None) -> dict:
    """Row-aligned group keys as python-string arrays (survive `as_numeric`)."""
    groups = PEER_GROUPS if groups is None else groups
    return {
        g: df[g].astype(str).to_numpy(dtype=object) for g in groups
    }


def fit_peer_stats(df: pd.DataFrame, group_keys: dict,
                   base_cols: list[str]) -> dict:
    """Fit within-group mean/std for each base column on `df` rows only.

    `df` must be the fold's training rows.  Returns level-indexed statistics
    plus a pooled (`_pooled`) fallback for group levels that are absent from
    the fit frame.
    """
    vals = np.column_stack([np.asarray(df[c], dtype=np.float64)
                            for c in base_cols])
    stats = {
        "_pooled": (np.nanmean(vals, axis=0), np.nanstd(vals, axis=0)),
        "_base_cols": list(base_cols),
    }
    for g, key in group_keys.items():
        levels, inv = np.unique(key, return_inverse=True)
        n = len(levels)
        means = np.full((n, len(base_cols)), np.nan)
        stds = np.full((n, len(base_cols)), np.nan)
        for k in range(n):
            sub = vals[inv == k]
            if sub.shape[0] == 0:
                continue
            means[k] = np.nanmean(sub, axis=0)
            stds[k] = np.nanstd(sub, axis=0)
        stats[g] = {"levels": levels, "means": means, "stds": stds}
    return stats


def peer_z_matrix(df: pd.DataFrame, group_keys: dict, base_cols: list[str],
                  stats: dict) -> np.ndarray:
    """(n_rows, n_groups * n_base_cols) z-score matrix using fitted stats."""
    vals = np.column_stack([np.asarray(df[c], dtype=np.float64)
                            for c in base_cols])
    pooled_mean, pooled_std = stats["_pooled"]
    blocks = []
    for g, key in group_keys.items():
        st = stats[g]
        pos = {lvl: k for k, lvl in enumerate(st["levels"])}
        idx = np.fromiter((pos.get(k, -1) for k in key), dtype=np.int64,
                          count=len(key))
        unknown = idx < 0
        safe = np.where(unknown, 0, idx)
        means = st["means"][safe]
        stds = st["stds"][safe]
        if unknown.any():  # level never seen in the fit frame -> population
            means[unknown] = pooled_mean
            stds[unknown] = pooled_std
        # A degenerate group (single distinct value) carries no spread: emit
        # exactly 0 rather than an arbitrary (value - mean) / 1.
        ok = stds > 0
        z = np.where(ok, (vals - means) / np.where(ok, stds, 1.0), 0.0)
        blocks.append(z)
    return np.concatenate(blocks, axis=1)


def fam_peerz(df: pd.DataFrame, group_keys: dict, stats: dict) -> np.ndarray:
    """Peer z-score matrix only (the caller writes it into the frame)."""
    return peer_z_matrix(df, group_keys, PEER_BASE_COLS, stats)


# --------------------------------------------------------------------------- #
# b13 reversal
# --------------------------------------------------------------------------- #
def fam_reversal(df: pd.DataFrame) -> pd.DataFrame:
    """Discrete direction-flip flags on the two three-month halves.

    The external recipe is `sign(m1 - m3) != sign(m4 - m6)`.  With genuinely
    sparse transaction types that flags every customer who moved at all in
    M1..M3 while staying flat in M4..M6 as a "reversal", which is not what the
    flag is supposed to mean.  We keep the intent but define the flip as a
    genuine sign change between the halves:

        (recent < 0 and older >= 0) or (recent > 0 and older < 0)

    so flat-then-decline and decline-then-flat are both flagged, and
    flat-then-rise is not.
    """
    df = df.copy()
    bal = _bal(df)
    recent = bal[:, 0] - bal[:, 2]
    older = bal[:, 3] - bal[:, 5]
    df[f"{PREFIX['reversal']}_bal"] = _flip(recent, older)
    row_median = np.median(bal, axis=1, keepdims=True)
    df[f"{PREFIX['reversal']}_bal_months_below_own_median"] = (
        (bal < row_median).sum(axis=1).astype(np.int8)
    )
    for cat in P.CATEGORIES:
        v = _cat(df, cat, "total_value")
        df[f"{PREFIX['reversal']}_{cat}_value"] = _flip(
            v[:, 0] - v[:, 2], v[:, 3] - v[:, 5]
        )
    return df


def _flip(recent: np.ndarray, older: np.ndarray) -> np.ndarray:
    return (((recent < 0) & (older >= 0)) | ((recent > 0) & (older < 0))).astype(
        np.int8
    )


# --------------------------------------------------------------------------- #
# b14 momdiff
# --------------------------------------------------------------------------- #
def fam_momdiff(df: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-month differences: b14_<cat>_value_mom1 = M1 - M2, ... M5 - M6.

    Ordered recent -> old, so a positive value means "was bigger last month".
    v3 has half-window differences (`*_r3_minus_o3`) and slopes but no
    month-over-month steps, which is what the external MoM lever is about.
    """
    df = df.copy()
    bal = _bal(df)
    inflow = _cats(df, P.INFLOW_CATS)
    outflow = _cats(df, P.OUTFLOW_CATS)
    for name, arr in (("bal", bal), ("inflow", inflow), ("outflow", outflow)):
        for j in range(5):
            df[f"{PREFIX['momdiff']}_{name}_mom{j + 1}"] = arr[:, j] - arr[:, j + 1]
    for cat in P.CATEGORIES:
        for metric, short in (("total_value", "value"), ("volume", "vol")):
            v = _cat(df, cat, metric)
            for j in range(5):
                df[f"{PREFIX['momdiff']}_{cat}_{short}_mom{j + 1}"] = (
                    v[:, j] - v[:, j + 1]
                )
    return df


# --------------------------------------------------------------------------- #
# b15 shape
# --------------------------------------------------------------------------- #
def fam_shape(df: pd.DataFrame) -> pd.DataFrame:
    """Temporal shape: entropy, Gini, acceleration, exhaustion, ticket size."""
    df = df.copy()
    bal = _bal(df)
    df[f"{PREFIX['shape']}_bal_accel"] = (bal[:, 0] - bal[:, 1]) - (
        bal[:, 1] - bal[:, 2]
    )
    for cat in P.CATEGORIES:
        val = _cat(df, cat, "total_value")
        vol = _cat(df, cat, "volume")
        df[f"{PREFIX['shape']}_{cat}_value_entropy"] = _entropy(val)
        df[f"{PREFIX['shape']}_{cat}_value_gini"] = _gini(val)
        df[f"{PREFIX['shape']}_{cat}_value_accel"] = (val[:, 0] - val[:, 1]) - (
            val[:, 1] - val[:, 2]
        )
        df[f"{PREFIX['shape']}_{cat}_value_per_volume"] = _mean_ticket(val, vol)
    inflow = _cats(df, P.INFLOW_CATS)
    outflow = _cats(df, P.OUTFLOW_CATS)
    inf_r3, out_r3 = inflow[:, :3].mean(1), outflow[:, :3].mean(1)
    inf_o3, out_o3 = inflow[:, 3:].mean(1), outflow[:, 3:].mean(1)
    ex_r3 = _safe_div(out_r3, inf_r3)
    ex_o3 = _safe_div(out_o3, inf_o3)
    df[f"{PREFIX['shape']}_exhaust_r3"] = ex_r3
    df[f"{PREFIX['shape']}_exhaust_o3"] = ex_o3
    df[f"{PREFIX['shape']}_exhaust_shift"] = ex_r3 - ex_o3
    return df


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rows(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    have = [c for c in names if c in df.columns]
    if len(have) != len(names):
        raise KeyError(f"missing columns: {sorted(set(names) - set(have))}")
    return df[names].to_numpy(dtype=np.float64)


def _bal(df: pd.DataFrame) -> np.ndarray:
    return _rows(df, [f"m{i}_daily_avg_bal" for i in range(1, 7)])


def _cat(df: pd.DataFrame, cat: str, metric: str) -> np.ndarray:
    return _rows(df, [f"m{i}_{cat}_{metric}" for i in range(1, 7)])


def _cats(df: pd.DataFrame, cats: list[str]) -> np.ndarray:
    """(n, 6) total monthly total_value summed across the given categories."""
    out = np.zeros((len(df), 6), dtype=np.float64)
    for i in range(6):
        out[:, i] = (df[[f"m{i + 1}_{c}_total_value" for c in cats]]
                     .sum(axis=1).to_numpy(dtype=np.float64))
    return out


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(b == 0, 0.0, a / b)
    return np.where(np.isfinite(out), out, 0.0)


def _mean_ticket(val: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Average value per transaction, over *active* months only.

    Months with zero volume are excluded rather than counted as zero, so a
    customer who transacted in one month gets that month's ticket size rather
    than a sixth of it.  Customers with no active month get 0.
    """
    ratio = np.where(vol > 0, val / np.where(vol > 0, vol, 1.0), np.nan)
    return _nanmean_all(ratio)


def _nanmean_all(a: np.ndarray) -> np.ndarray:
    n_ok = np.isfinite(a).sum(axis=1)
    total = np.where(np.isfinite(a), a, 0.0).sum(axis=1)
    return np.where(n_ok > 0, total / np.maximum(n_ok, 1), 0.0)


def _entropy(a: np.ndarray) -> np.ndarray:
    """Normalised Shannon entropy of the six-month share vector (0..1)."""
    total = a.sum(axis=1, keepdims=True)
    p = np.divide(a, total, out=np.zeros_like(a), where=(total > 0))
    logp = np.where(p > 0, np.log(np.maximum(p, 1e-12)), 0.0)
    return (-(p * logp).sum(axis=1)) / np.log(a.shape[1])


def _gini(a: np.ndarray) -> np.ndarray:
    """Gini coefficient of the six-month share vector (0..1)."""
    n = a.shape[1]
    asort = np.sort(a, axis=1)
    idx = np.arange(1, n + 1, dtype=np.float64)
    total = a.sum(axis=1)
    raw = (2.0 * (idx * asort).sum(axis=1)) / (n * total) - (n + 1.0) / n
    return np.where(total > 0, raw, 0.0)


# --------------------------------------------------------------------------- #
# build
# --------------------------------------------------------------------------- #
def apply_family(df: pd.DataFrame, family: str, group_keys: dict | None = None,
                 peer_stats: dict | None = None) -> pd.DataFrame:
    """Apply one family to a frame; returns (frame with new columns).

    `group_keys`/`peer_stats` are required for `peerz`.  Row-wise families
    ignore them.
    """
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    if family == "peerz":
        if group_keys is None or peer_stats is None:
            raise ValueError("peerz needs fold-local group_keys and peer_stats")
        z = peer_z_matrix(df, group_keys, PEER_BASE_COLS, peer_stats)
        out = df.copy()
        for j, name in enumerate(peer_columns()):
            out[name] = z[:, j]
        return out
    if family == "reversal":
        return fam_reversal(df)
    if family == "momdiff":
        return fam_momdiff(df)
    return fam_shape(df)


def new_columns(family: str, df: pd.DataFrame | None = None) -> list[str]:
    """The columns a family would add (for counts / pre-allocation)."""
    if family == "peerz":
        return peer_columns()
    probe = pd.DataFrame(0.0, index=[0], columns=_MINIMAL_COLS)
    return [c for c in apply_family(probe, family).columns
            if c not in _MINIMAL_COLS]


# a one-row frame holding every raw column the row-wise families read
_MINIMAL_COLS = (
    [f"m{i}_daily_avg_bal" for i in range(1, 7)]
    + [f"m{i}_{cat}_{metric}" for i in range(1, 7)
       for cat in P.CATEGORIES for metric in ("total_value", "volume")]
)