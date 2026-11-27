"""
Shared pipeline utilities for the Zindi Financial Stress Prediction Challenge
(October Edition).

Contains
--------
* data loading (Data/ folder at repo root)
* feature engineering, v1 (baseline, 707 feats) and v2 (extended)
* the competition metric: 0.6 * LogLoss + 0.4 * (1 - ROC-AUC)
* a generic stratified-CV runner that stores OOF + test predictions

All randomness is seeded (SEED=42 by default).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "Data"
OUT_DIR = ROOT / "outputs"
TARGET = "liquidity_stress_next_30d"
SEED = 42

# The October edition's submission contract is TWO columns: ``ID`` and a single
# ``Target`` probability.  The board rejects any file that lacks ``Target``
# ("Submission is missing the following columns: Target", seen on
# submission IDs oFKHML84 and rRm9yJfW), and the bundled
# ``Data/SampleSubmission.csv`` - the October sample - is exactly ``ID,Target``.
#
# The three-column form ``ID,TargetLogLoss,Target RAUC`` belongs to the *sibling*
# edition (AI4EAC Liquidity Stress Early Warning Challenge, whose API rubric is
# ``error_metric: "multi"`` with metrics ``TargetLogLoss`` 0.6 + ``TargetRAUC``
# 0.4).  It was briefly used here in commit 704d389 and every file written that
# way was rejected by the October board; it survives read-only below so the
# historical files remain auditable.
SUBMISSION_COLUMNS = ["ID", "Target"]
SIBLING_SUBMISSION_COLUMNS = ["ID", "TargetLogLoss", "Target RAUC"]

MONTHS = [f"m{i}" for i in range(1, 7)]
CATEGORIES = [
    "paybill", "merchantpay", "transfer_from_bank", "mm_send",
    "received", "deposit", "withdraw",
]
INFLOW_CATS = ["received", "deposit", "transfer_from_bank"]
OUTFLOW_CATS = ["mm_send", "withdraw", "paybill", "merchantpay"]
CAT_STR_COLS = ["gender", "region", "smartphone", "segment", "earning_pattern"]
CAT_COMBOS = [
    ("region", "segment"),
    ("region", "earning_pattern"),
    ("segment", "earning_pattern"),
    ("gender", "segment"),
    ("region", "smartphone"),
]


# --------------------------------------------------------------------------- #
# metric
# --------------------------------------------------------------------------- #
def comp_metric(y, p) -> tuple[float, float, float]:
    """The board metric: (score, logloss, auc). LOWER score is better.

    The competition is multi-metric -- Log Loss (60%) + ROC-AUC (40%), each
    normalised by the platform before the weighted average.  This is the
    un-normalised written form of it.  The platform's normalisation constants
    are not published, so model *selection* runs on this and a selection gain
    is converted into an expected board delta with the sensitivities measured
    in round 11 (docs/CLOSED_LEADS.md section on the board metric).

    Rounds 4-10 optimised `lb_metric` (1 - RMSE) instead.  That is falsified:
    see `lb_metric` below and `code/test_board_metric.py`.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y)
    ll = log_loss(y, p, labels=[0, 1])
    auc = roc_auc_score(y, p)
    return 0.6 * ll + 0.4 * (1.0 - auc), ll, auc


def board_metric(y, p) -> tuple[float, float, float]:
    """Alias of `comp_metric` - the board metric, lower is better."""
    return comp_metric(y, p)


def board_score(y, p) -> float:
    """The board metric expressed HIGHER IS BETTER: -comp_metric.

    -(0.6*LogLoss + 0.4*(1 - ROC-AUC)).  All the selection machinery
    (`select_members`, `blend_rmse`, the greedy search and the per-seed gate)
    was written for a higher-is-better score, so it consumes this and keeps
    its comparison signs.  Use this in selection code; use `comp_metric` when
    a human-readable (score, logloss, auc) triple is wanted.

    Note the scale change from the legacy `lb_metric`: the whole range of the
    member pool is about 0.170-0.175 here, and the difference between the
    shipped pipeline and the raw blend is ~0.0004 -- roughly 20x the same
    difference expressed in 1-RMSE, because log loss reacts to calibration
    changes that RMSE barely sees.
    """
    return -comp_metric(y, p)[0]


def lb_metric(y, p) -> float:
    """LEGACY diagnostic: 1 - RMSE (higher is better).  DO NOT optimise this.

    Rounds 4-10 selected every model, blend weight and calibration stage on
    this.  It is not the board metric.  The board is the competition's
    multi-metric rule -- Log Loss (60%) + ROC-AUC (40%), each normalised by
    the platform -- and round 11's level-shift probes show why:

    * under the literal 1-RMSE reading the four shift-family files imply
      mutually impossible positive rates on the scored rows (0.2296 for the
      recentred file, 0.1254 / 0.0841 / 0.0633 for the three upward
      shifts) -- a spread of 0.166, where a 6,000-row split carries a
      sampling error of about +-0.006;
    * the board's response to a pure level shift is the *log loss* response:
      dScore/dLogLoss is -0.97 / -1.07 / -1.03 for the three probes, the
      AUC part of the metric does not move at all (a shift is monotone), and
      RMSE moves 5-12x less than the board score does;
    * fitted to the five board scores of the family, the written rule leaves
      an rms residual of 0.00014 where any affine function of RMSE leaves
      0.00044 -- 2.5x worse.

    The written rule was always Log Loss (60%) + ROC-AUC (40%).  The round-4
    "metric re-identification" compared an un-normalised `comp_metric` against
    the board's normalised score, saw a >= 0.015 mismatch and concluded RMSE.
    Kept only so the recorded numbers of rounds 4-10 stay reproducible; the
    falsification test lives in `code/test_board_metric.py`.
    """
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    y = np.asarray(y, dtype=float)
    return 1.0 - float(np.sqrt(np.mean((p - y) ** 2)))


# --------------------------------------------------------------------------- #
# temporal structure
# --------------------------------------------------------------------------- #
N_PERIODS = 4


def period_index(n_rows: int) -> np.ndarray:
    """Which training period each train row belongs to (0-based).

    Train.csv is customer-major: 10,000 customers x 4 consecutive rows, one
    row per period.  `arpu` is constant inside each customer's block, which
    pins the layout, so period = row index mod 4.  Every period holds exactly
    10,000 rows and exactly 1,500 positives (base rate 0.150000).  Test.csv is
    the same 10,000 customers x 3 future rows, so the three test periods are
    the three periods *after* these four -- a leave-one-period-out fold that
    trains on 3 periods and predicts the 4th is structurally the same task as
    the test, which random StratifiedKFold is not.
    """
    return np.arange(int(n_rows)) % N_PERIODS


def period_metrics(y, p, period=None) -> list[dict]:
    """Board metric per period, separately.

    Never reduce this to a pooled number when making a ship decision: the
    per-period spread of the shipped pipeline is ~0.0071 in comp_metric,
    which is larger than the whole gap to the leaderboard leader.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    if period is None:
        period = period_index(len(y))
    period = np.asarray(period)
    out = []
    for k in range(N_PERIODS):
        m = period == k
        if not m.any():
            continue
        sc, ll, auc = comp_metric(y[m], p[m])
        out.append({"period": int(k) + 1, "n": int(m.sum()),
                    "comp": float(sc), "logloss": float(ll),
                    "auc": float(auc)})
    return out


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def load_raw(data_dir: Path | str = DATA_DIR):
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "Train.csv")
    test = pd.read_csv(data_dir / "Test.csv")
    sample = pd.read_csv(data_dir / "SampleSubmission.csv")
    return train, test, sample


def metric_set(cat: str) -> list[str]:
    base = ["volume", "total_value", "highest_amount"]
    if cat == "paybill":
        base.append("companies")
    elif cat == "merchantpay":
        base.append("merchants")
    elif cat == "transfer_from_bank":
        base.append("banks")
    elif cat == "mm_send":
        base.append("recipients")
    elif cat == "received":
        base.append("senders")
    elif cat in ("deposit", "withdraw"):
        base.append("agents")
    return base


def _slope(mat: np.ndarray) -> np.ndarray:
    """OLS slope of each row over 6 months (x = 1..6)."""
    x = np.arange(1, mat.shape[1] + 1, dtype=float)
    x = x - x.mean()
    denom = (x ** 2).sum()
    return (mat - mat.mean(axis=1, keepdims=True)) @ x / denom


def _longest_zero_run(mat: np.ndarray) -> np.ndarray:
    """Longest run of consecutive zeros per row (months ordered M1 -> M6)."""
    is_zero = mat == 0
    best = np.zeros(mat.shape[0], dtype=np.int32)
    run = np.zeros(mat.shape[0], dtype=np.int32)
    for j in range(mat.shape[1]):
        run = np.where(is_zero[:, j], run + 1, 0)
        best = np.maximum(best, run)
    return best


# --------------------------------------------------------------------------- #
# feature engineering
# --------------------------------------------------------------------------- #
def add_features_v1(df: pd.DataFrame) -> pd.DataFrame:
    """Baseline feature set (707 numeric columns) used for the v1/v2 submissions."""
    df = df.copy()

    for c in CAT_STR_COLS:
        df[c] = df[c].astype("category")
        df[c + "_code"] = df[c].cat.codes.astype(np.int32)

    weights = np.array([6, 5, 4, 3, 2, 1], dtype=float)
    weights = weights / weights.sum()
    for cat in CATEGORIES:
        for m in metric_set(cat):
            cols = [f"{mn}_{cat}_{m}" for mn in MONTHS]
            df[f"{cat}_{m}_sum6"] = df[cols].sum(axis=1)
            df[f"{cat}_{m}_mean6"] = df[cols].mean(axis=1)
            df[f"{cat}_{m}_std6"] = df[cols].std(axis=1).fillna(0)
            df[f"{cat}_{m}_max6"] = df[cols].max(axis=1)
            df[f"{cat}_{m}_m1"] = df[cols[0]]
            df[f"{cat}_{m}_m6"] = df[cols[-1]]
            df[f"{cat}_{m}_wma"] = df[cols].values @ weights
            df[f"{cat}_{m}_recent_minus_old"] = df[cols[0]] - df[cols[-1]]
            denom = df[f"{cat}_{m}_sum6"].replace(0, np.nan)
            df[f"{cat}_{m}_m1_share"] = (df[cols[0]] / denom).fillna(0)
            df[f"{cat}_{m}_zero_months"] = (df[cols] == 0).sum(axis=1)

    bal_cols = [f"m{i}_daily_avg_bal" for i in range(1, 7)]
    df["bal_mean6"] = df[bal_cols].mean(axis=1)
    df["bal_std6"] = df[bal_cols].std(axis=1).fillna(0)
    df["bal_min6"] = df[bal_cols].min(axis=1)
    df["bal_max6"] = df[bal_cols].max(axis=1)
    df["bal_recent_minus_old"] = df[bal_cols[0]] - df[bal_cols[-1]]
    df["bal_recent_minus_old_pct"] = (
        (df[bal_cols[0]] - df[bal_cols[-1]]) / df[bal_cols[-1]].replace(0, np.nan)
    ).replace([np.inf, -np.inf], 0).fillna(0)

    for mn in MONTHS:
        df[f"{mn}_total_volume"] = df[[f"{mn}_{c}_volume" for c in CATEGORIES]].sum(axis=1)
        df[f"{mn}_total_value"] = df[[f"{mn}_{c}_total_value" for c in CATEGORIES]].sum(axis=1)
    df["total_volume_6m"] = df[[f"{mn}_total_volume" for mn in MONTHS]].sum(axis=1)
    df["total_value_6m"] = df[[f"{mn}_total_value" for mn in MONTHS]].sum(axis=1)

    for mn in MONTHS:
        df[f"{mn}_inflow_value"] = df[[f"{mn}_{c}_total_value" for c in INFLOW_CATS]].sum(axis=1)
        df[f"{mn}_outflow_value"] = df[[f"{mn}_{c}_total_value" for c in OUTFLOW_CATS]].sum(axis=1)
        df[f"{mn}_net_flow_value"] = df[f"{mn}_inflow_value"] - df[f"{mn}_outflow_value"]
    df["inflow_value_6m"] = df[[f"{mn}_inflow_value" for mn in MONTHS]].sum(axis=1)
    df["outflow_value_6m"] = df[[f"{mn}_outflow_value" for mn in MONTHS]].sum(axis=1)
    df["net_flow_6m"] = df["inflow_value_6m"] - df["outflow_value_6m"]

    log_value_cols = [
        c for c in df.columns
        if c.endswith("_total_value") or c.endswith("_highest_amount")
        or c.endswith("_wma") or c.endswith("_sum6")
        or c.endswith("_mean6") or c.endswith("_max6")
    ]
    for c in log_value_cols:
        if pd.api.types.is_numeric_dtype(df[c]) and df[c].ge(0).all():
            df[c + "_log1p"] = np.log1p(df[c].clip(lower=0))

    return df


def add_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    """
    v1 feature set + richer behavioural dynamics:
      * per-transaction size, burstiness (max/mean), relative volatility (std/mean)
      * linear trend slope (absolute and relative to the 6-month mean)
      * recent-3 vs old-3 window sums / ratios
      * longest run of zero-activity months
      * balance-vs-outflow affordability ratios and balance trend
      * inflow/outflow structure, negative-flow month counts
      * category shares of total turnover
      * profile interactions and categorical cross-combinations
    """
    df = add_features_v1(df)

    def safe_div(a, b):
        return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).fillna(0)

    # ---- per-category dynamics -------------------------------------------- #
    for cat in CATEGORIES:
        vol_cols = [f"{mn}_{cat}_volume" for mn in MONTHS]
        val_cols = [f"{mn}_{cat}_total_value" for mn in MONTHS]
        hi_cols = [f"{mn}_{cat}_highest_amount" for mn in MONTHS]
        vol = df[vol_cols].to_numpy(dtype=np.float64)
        val = df[val_cols].to_numpy(dtype=np.float64)

        # average transaction size
        df[f"{cat}_avg_tx_size"] = safe_div(df[f"{cat}_total_value_sum6"], df[f"{cat}_volume_sum6"])
        df[f"{cat}_avg_tx_size_m1"] = safe_div(df[f"{cat}_total_value_m1"], df[f"{cat}_volume_m1"])
        # burstiness: biggest transaction relative to the 6m average transaction
        df[f"{cat}_max_tx_share"] = safe_div(df[f"{cat}_highest_amount_max6"], df[f"{cat}_total_value_sum6"])
        # relative volatility / burstiness of monthly value
        df[f"{cat}_value_cv"] = safe_div(df[f"{cat}_total_value_std6"], df[f"{cat}_total_value_mean6"])
        df[f"{cat}_value_max_mean_ratio"] = safe_div(df[f"{cat}_total_value_max6"], df[f"{cat}_total_value_mean6"])
        df[f"{cat}_volume_cv"] = safe_div(df[f"{cat}_volume_std6"], df[f"{cat}_volume_mean6"])

        # linear trend of monthly value and volume
        val_slope = _slope(val)
        vol_slope = _slope(vol)
        df[f"{cat}_value_slope"] = val_slope
        df[f"{cat}_value_rel_slope"] = safe_div(val_slope, df[f"{cat}_total_value_mean6"])
        df[f"{cat}_volume_slope"] = vol_slope
        df[f"{cat}_volume_rel_slope"] = safe_div(vol_slope, df[f"{cat}_volume_mean6"])

        # recent 3 months vs oldest 3 months
        for m in ("total_value", "volume"):
            r3 = df[[f"m{i}_{cat}_{m}" for i in (1, 2, 3)]].sum(axis=1)
            o3 = df[[f"m{i}_{cat}_{m}" for i in (4, 5, 6)]].sum(axis=1)
            df[f"{cat}_{m}_r3"] = r3
            df[f"{cat}_{m}_o3"] = o3
            df[f"{cat}_{m}_r3_o3_ratio"] = safe_div(r3, o3)
            df[f"{cat}_{m}_r3_o3_diff"] = r3 - o3

        # longest run of inactive months
        df[f"{cat}_value_zero_run"] = _longest_zero_run(val)
        df[f"{cat}_volume_zero_run"] = _longest_zero_run(vol)

        # share of total turnover
        df[f"{cat}_value_share_6m"] = safe_div(df[f"{cat}_total_value_sum6"], df["total_value_6m"])

        # value per active month
        active_months = (df[vol_cols] > 0).sum(axis=1)
        df[f"{cat}_active_months"] = active_months
        df[f"{cat}_value_per_active_month"] = safe_div(
            df[f"{cat}_total_value_sum6"], active_months.where(active_months > 0, np.nan)
        )

    # counterpart density (unique counterparties per transaction)
    for cat in CATEGORIES:
        cnt_metric = metric_set(cat)[-1]
        df[f"{cat}_counterpart_density"] = safe_div(
            df[f"{cat}_{cnt_metric}_sum6"], df[f"{cat}_volume_sum6"]
        )
        df[f"{cat}_{cnt_metric}_max_mean_ratio"] = safe_div(
            df[f"{cat}_{cnt_metric}_max6"], df[f"{cat}_{cnt_metric}_mean6"]
        )

    # ---- balance dynamics -------------------------------------------------- #
    bal = df[[f"m{i}_daily_avg_bal" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    df["bal_slope"] = _slope(bal)
    df["bal_rel_slope"] = safe_div(df["bal_slope"], df["bal_mean6"])
    df["bal_cv"] = safe_div(df["bal_std6"], df["bal_mean6"])
    df["bal_min_mean_ratio"] = safe_div(df["bal_min6"], df["bal_mean6"])
    df["bal_outflow_cover"] = safe_div(df["bal_mean6"], df["outflow_value_6m"])
    df["bal_outflow_cover_m1"] = safe_div(df["m1_daily_avg_bal"], df["m1_outflow_value"])
    df["bal_arpu_ratio"] = safe_div(df["bal_mean6"], df["arpu"])
    df["bal_m1_to_m6"] = safe_div(df["m1_daily_avg_bal"], df["m6_daily_avg_bal"])
    df["bal_vs_total_value"] = safe_div(df["bal_mean6"], df["total_value_6m"])

    # ---- flow structure ---------------------------------------------------- #
    df["inflow_outflow_ratio"] = safe_div(df["inflow_value_6m"], df["outflow_value_6m"])
    df["net_flow_over_bal"] = safe_div(df["net_flow_6m"], df["bal_mean6"])
    df["net_flow_over_arpu"] = safe_div(df["net_flow_6m"], df["arpu"])
    df["negative_flow_months"] = sum(
        (df[f"m{i}_net_flow_value"] < 0).astype(np.int32) for i in range(1, 7)
    )
    df["net_flow_std"] = df[[f"m{i}_net_flow_value" for i in range(1, 7)]].std(axis=1).fillna(0)
    df["net_flow_slope"] = _slope(df[[f"m{i}_net_flow_value" for i in range(1, 7)]].to_numpy(dtype=np.float64))
    df["r3_outflow_over_o3_outflow"] = safe_div(
        df[[f"m{i}_outflow_value" for i in (1, 2, 3)]].sum(axis=1),
        df[[f"m{i}_outflow_value" for i in (4, 5, 6)]].sum(axis=1),
    )
    df["r3_inflow_over_o3_inflow"] = safe_div(
        df[[f"m{i}_inflow_value" for i in (1, 2, 3)]].sum(axis=1),
        df[[f"m{i}_inflow_value" for i in (4, 5, 6)]].sum(axis=1),
    )
    df["monthly_volume_trend_ratio"] = safe_div(
        df[[f"m{i}_total_volume" for i in (1, 2, 3)]].sum(axis=1),
        df[[f"m{i}_total_volume" for i in (4, 5, 6)]].sum(axis=1),
    )

    # ---- profile interactions --------------------------------------------- #
    df["age_x_activity"] = df["age"] * df["x_90_d_activity_rate"]
    df["arpu_x_activity"] = df["arpu"] * df["x_90_d_activity_rate"]
    df["arpu_per_age"] = safe_div(df["arpu"], df["age"])
    df["arpu_over_total_value"] = safe_div(df["arpu"], df["total_value_6m"])
    df["activity_x_volume"] = df["x_90_d_activity_rate"] * df["total_volume_6m"]
    df["activity_x_bal"] = df["x_90_d_activity_rate"] * df["bal_mean6"]
    df["age_bin"] = pd.cut(df["age"], bins=[0, 18, 25, 35, 45, 55, 65, 120], labels=False).fillna(-1).astype(np.int32)
    df["arpu_bin"] = pd.qcut(df["arpu"], q=20, labels=False, duplicates="drop").fillna(-1).astype(np.int32)

    # ---- categorical combinations ----------------------------------------- #
    for a, b in CAT_COMBOS:
        name = f"{a}__{b}"
        df[name] = df[a].astype(str) + "|" + df[b].astype(str)
        df[name] = df[name].astype("category")
        df[name + "_code"] = df[name].cat.codes.astype(np.int32)

    # ---- log transforms for the new heavy-tailed monetary features -------- #
    new_log = [
        c for c in df.columns
        if c.endswith("_r3") or c.endswith("_o3") or c.endswith("_slope")
        or c.endswith("_net_flow_6m") or c.endswith("_inflow_value_6m")
        or c.endswith("_outflow_value_6m") or c.endswith("_avg_tx_size")
    ]
    for c in new_log:
        if pd.api.types.is_numeric_dtype(df[c]):
            v = df[c].to_numpy(dtype=np.float64)
            df[c + "_log1p"] = np.log1p(np.abs(v))

    return df


def add_features_v3(df: pd.DataFrame) -> pd.DataFrame:
    """
    v2 feature set + systematic 3-vs-3 month window features.

    EDA showed the dominant structure is the split of the 6-month history into
    the most-recent window (M1-M3) and the older window (M4-M6).  For every
    monthly series we add level, difference, ratio and relative change between
    the two windows, plus cash-flow coverage / runway ratios.
    """
    df = add_features_v2(df)

    def safe_div(a, b):
        """Division that maps 0/0 -> 0 and inf -> 0; works for Series and arrays."""
        a_s = isinstance(a, pd.Series)
        b_s = isinstance(b, pd.Series)
        aa = a.to_numpy(dtype=np.float64) if a_s else np.asarray(a, dtype=np.float64)
        bb = b.to_numpy(dtype=np.float64) if b_s else np.asarray(b, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = aa / np.where(bb == 0, np.nan, bb)
        out = np.where(np.isfinite(out), out, 0.0)
        return pd.Series(out, index=df.index) if a_s else out

    def win_feats(prefix: str, arr: np.ndarray, eps: float = 1.0):
        """r3/o3 window features for one monthly series (M1..M6 order)."""
        r3 = arr[:, :3].mean(axis=1)
        o3 = arr[:, 3:].mean(axis=1)
        df[f"{prefix}_r3"] = r3
        df[f"{prefix}_o3"] = o3
        df[f"{prefix}_r3_minus_o3"] = r3 - o3
        df[f"{prefix}_r3_over_o3"] = (r3 + eps) / (o3 + eps)
        df[f"{prefix}_r3_pct_change"] = (r3 - o3) / (o3 + eps)
        # 2-vs-4 split (second best window in the search)
        r2 = arr[:, :2].mean(axis=1)
        o4 = arr[:, 2:].mean(axis=1)
        df[f"{prefix}_r2_minus_o4"] = r2 - o4
        df[f"{prefix}_r2_over_o4"] = (r2 + eps) / (o4 + eps)

    # ---- every category x metric series ---------------------------------- #
    for cat in CATEGORIES:
        for met in metric_set(cat):
            arr = df[[f"m{i}_{cat}_{met}" for i in range(1, 7)]].to_numpy(dtype=np.float64)
            win_feats(f"{cat}_{met}", arr)

    # ---- balance series --------------------------------------------------- #
    bal = df[[f"m{i}_daily_avg_bal" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    win_feats("bal", bal)
    df["bal_r3_min"] = bal[:, :3].min(axis=1)
    df["bal_o3_min"] = bal[:, 3:].min(axis=1)
    df["bal_min_r3_over_o3"] = (df["bal_r3_min"] + 1.0) / (df["bal_o3_min"] + 1.0)
    df["bal_r3_over_o3_log"] = np.log1p(df["bal_r3"]) - np.log1p(df["bal_o3"])

    # ---- aggregate turnover / flow series --------------------------------- #
    tot_vol = np.column_stack([
        df[[f"m{i}_{c}_volume" for c in CATEGORIES]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    tot_val = np.column_stack([
        df[[f"m{i}_{c}_total_value" for c in CATEGORIES]].sum(axis=1).to_numpy(float)
        for i in range(1, 7)
    ])
    inflow = df[[f"m{i}_inflow_value" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    outflow = df[[f"m{i}_outflow_value" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    net = inflow - outflow
    for name, arr in [("total_vol", tot_vol), ("total_val", tot_val),
                      ("inflow", inflow), ("outflow", outflow), ("net_flow", net)]:
        win_feats(name, arr)

    # ---- coverage / runway ratios ----------------------------------------- #
    dep = df[[f"m{i}_deposit_total_value" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    wd = df[[f"m{i}_withdraw_total_value" for i in range(1, 7)]].to_numpy(dtype=np.float64)
    dep_r3, dep_o3 = dep[:, :3].mean(1), dep[:, 3:].mean(1)
    wd_r3, wd_o3 = wd[:, :3].mean(1), wd[:, 3:].mean(1)
    inf_r3, inf_o3 = inflow[:, :3].mean(1), inflow[:, 3:].mean(1)
    out_r3, out_o3 = outflow[:, :3].mean(1), outflow[:, 3:].mean(1)
    net_r3, net_o3 = net[:, :3].mean(1), net[:, 3:].mean(1)
    bal_r3, bal_o3 = df["bal_r3"].to_numpy(float), df["bal_o3"].to_numpy(float)

    df["dep_r3_over_wd_r3"] = (dep_r3 + 1.0) / (wd_r3 + 1.0)
    df["dep_r3_over_wd_o3"] = (dep_r3 + 1.0) / (wd_o3 + 1.0)
    df["inflow_r3_over_outflow_r3"] = (inf_r3 + 1.0) / (out_r3 + 1.0)
    df["inflow_r3_over_outflow_o3"] = (inf_r3 + 1.0) / (out_o3 + 1.0)
    df["net_r3_over_bal_r3"] = safe_div(net_r3, bal_r3)
    df["net_o3_over_bal_o3"] = safe_div(net_o3, bal_o3)
    df["net_r3_minus_o3"] = net_r3 - net_o3
    df["net_r3_over_o3"] = (net_r3 + 1.0) / (net_o3 + 1.0)
    df["runway_months_r3"] = bal_r3 / np.maximum(out_r3 / 3.0, 1e-6)
    df["runway_months_o3"] = bal_o3 / np.maximum(out_o3 / 3.0, 1e-6)
    df["runway_change"] = df["runway_months_r3"] - df["runway_months_o3"]
    df["funds_cover_r3"] = safe_div(bal_r3 + inf_r3, out_r3)
    df["funds_cover_o3"] = safe_div(bal_o3 + inf_o3, out_o3)
    df["dep_r3_over_arpu"] = safe_div(dep_r3, df["arpu"])
    df["wd_r3_over_arpu"] = safe_div(wd_r3, df["arpu"])
    df["bal_r3_over_arpu"] = safe_div(bal_r3, df["arpu"])
    df["bal_r3_minus_dep_r3"] = bal_r3 - dep_r3
    df["bal_r3_minus_wd_r3"] = bal_r3 - wd_r3

    return df


def build_features(level: int = 2, data_dir: Path | str = DATA_DIR):
    """
    Return (X, X_test, y, train_ids, test_ids, meta).

    X keeps the categorical columns as pandas `category` dtype (so LightGBM can
    use native categorical splits and CatBoost can use native categoricals);
    every model wrapper converts them to codes/strings as needed.
    """
    train, test, sample = load_raw(data_dir)
    y = train[TARGET].astype(int).to_numpy()
    train_ids = train["ID"].to_numpy()
    test_ids = test["ID"].to_numpy()
    train = train.drop(columns=[TARGET])

    fn = {1: add_features_v1, 2: add_features_v2, 3: add_features_v3}[level]
    X = fn(train)
    X_test = fn(test)
    assert list(X.columns) == list(X_test.columns)

    cat_cols = [c for c in X.columns if str(X[c].dtype) == "category"]
    # keep native categoricals; drop the redundant integer `_code` duplicates
    feat_cols = [c for c in X.columns if c != "ID" and not c.endswith("_code")]
    X = X[feat_cols].replace([np.inf, -np.inf], np.nan)
    X_test = X_test[feat_cols].replace([np.inf, -np.inf], np.nan)

    num_cols = [c for c in feat_cols if c not in cat_cols]
    X[num_cols] = X[num_cols].fillna(0).astype(np.float32)
    X_test[num_cols] = X_test[num_cols].fillna(0).astype(np.float32)

    # align categorical code spaces between train and test (categories were
    # created independently -> lexicographic order can differ)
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
    }
    return X, X_test, y, train_ids, test_ids, meta


def as_numeric(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Replace categorical columns with integer codes (for LGB/XGB/Sklearn)."""
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].cat.codes.astype(np.int32)
    return out


def as_strings(df: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """Replace categorical columns with strings (for CatBoost)."""
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].astype(str)
    return out


# --------------------------------------------------------------------------- #
# CV runner
# --------------------------------------------------------------------------- #
def run_cv(
    name: str,
    fit_predict,
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    n_splits: int = 5,
    seed: int = SEED,
    save: bool = True,
    out_dir: Path | str = OUT_DIR,
):
    """
    Generic stratified CV.

    `fit_predict` must have signature:
        fit_predict(X_tr, y_tr, X_va, y_va, X_te, fold) -> (p_va, p_te, info)

    Returns dict with oof, test prediction and metrics.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_metrics = []
    infos = []
    t0 = time.time()

    for fold, (tr, va) in enumerate(skf.split(X, y)):
        p_va, p_te, info = fit_predict(
            X.iloc[tr], y[tr], X.iloc[va], y[va], X_test, fold
        )
        oof[va] = p_va
        test_pred += p_te / n_splits
        sc, ll, auc = comp_metric(y[va], p_va)
        lb = lb_metric(y[va], p_va)
        fold_metrics.append({"fold": fold, "score": sc, "logloss": ll, "auc": auc,
                             # "lb" is the legacy 1-RMSE diagnostic, kept so the
                             # recorded artefacts of rounds 4-10 stay comparable.
                             # It is NOT the board metric; see `lb_metric`.
                             "lb": lb, **info})
        infos.append(info)
        print(
            f"  fold {fold + 1}/{n_splits}: score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
            f"legacy-1rmse={lb:.5f} ({time.time() - t0:.0f}s)",
            flush=True,
        )

    sc, ll, auc = comp_metric(y, oof)
    lb = lb_metric(y, oof)
    print(f"[{name}] OOF score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
          f"legacy-1rmse={lb:.5f} ({time.time() - t0:.0f}s)", flush=True)
    for row in period_metrics(y, oof):
        print(f"    period {row['period']}: score={row['comp']:.5f} "
              f"logloss={row['logloss']:.5f} auc={row['auc']:.5f} (n={row['n']})",
              flush=True)

    res = {
        "name": name,
        "oof": oof,
        "test": test_pred,
        "score": sc,
        "logloss": ll,
        "auc": auc,
        "lb": lb,
        "folds": fold_metrics,
        "n_splits": n_splits,
        "seed": seed,
    }
    if save:
        np.savez_compressed(out_dir / f"cv_{name}.npz", oof=oof, test=test_pred)
        with open(out_dir / f"metrics_{name}.json", "w") as fh:
            json.dump(
                {"name": name, "score": sc, "logloss": ll, "auc": auc,
                 "folds": fold_metrics, "n_splits": n_splits, "seed": seed},
                fh, indent=2,
            )
    return res


def run_lopo_cv(
    name: str,
    fit_predict,
    X: pd.DataFrame,
    y: np.ndarray,
    X_test: pd.DataFrame,
    seed: int = SEED,
    save: bool = True,
    out_dir: Path | str = OUT_DIR,
):
    """Leave-one-period-out CV - the structurally correct protocol.

    Train.csv is customer-major: 10,000 customers x 4 consecutive rows, one
    row per period, and Test.csv is the same 10,000 customers x 3 *future*
    rows.  So the test task is "train on the periods before P, predict period
    P".  `run_cv`'s random StratifiedKFold is not that task: it trains on a
    mix of all four periods and predicts held-out rows of the same periods,
    so a model that latches onto period-specific structure scores well there
    and fails on the board.

    This runner holds out one whole period at a time (4 folds), trains on the
    other three, and reports the board metric *per period* - never only the
    pooled number, because the per-period spread of the shipped pipeline
    (~0.0071) is larger than the whole gap to the leaderboard leader.

    The test prediction is the average of the four folds' test predictions.
    That is a different estimator from the random-CV one (each fold sees 3
    periods instead of 80% of the rows), so it is a *candidate* pipeline, not
    a drop-in replacement - it has to be gated like any other candidate.

    `fit_predict` must have signature:
        fit_predict(X_tr, y_tr, X_va, y_va, X_te, fold) -> (p_va, p_te, info)

    Returns dict with oof, test prediction, per-period metrics and the
    pooled board metric.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y)
    per = period_index(len(y))
    oof = np.zeros(len(y), dtype=float)
    test_pred = np.zeros(len(X_test), dtype=float)
    fold_metrics = []
    t0 = time.time()

    for k in range(N_PERIODS):
        va = np.where(per == k)[0]
        tr = np.where(per != k)[0]
        p_va, p_te, info = fit_predict(
            X.iloc[tr], y[tr], X.iloc[va], y[va], X_test, k
        )
        oof[va] = p_va
        test_pred += p_te / N_PERIODS
        sc, ll, auc = comp_metric(y[va], p_va)
        lb = lb_metric(y[va], p_va)
        fold_metrics.append({"period": k + 1, "score": sc, "logloss": ll,
                             "auc": auc, "lb": lb, "n": int(len(va)), **info})
        print(f"  period {k + 1}/{N_PERIODS} held out: score={sc:.5f} "
              f"logloss={ll:.5f} auc={auc:.5f} legacy-1rmse={lb:.5f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    sc, ll, auc = comp_metric(y, oof)
    lb = lb_metric(y, oof)
    periods = period_metrics(y, oof)
    spread = max(r["comp"] for r in periods) - min(r["comp"] for r in periods)
    print(f"[{name}] LOPO score={sc:.5f} logloss={ll:.5f} auc={auc:.5f} "
          f"legacy-1rmse={lb:.5f} ({time.time() - t0:.0f}s)", flush=True)
    for row in periods:
        print(f"    period {row['period']}: score={row['comp']:.5f} "
              f"logloss={row['logloss']:.5f} auc={row['auc']:.5f} (n={row['n']})",
              flush=True)
    print(f"    per-period spread: {spread:.6f}", flush=True)

    res = {
        "name": name,
        "oof": oof,
        "test": test_pred,
        "score": sc,
        "logloss": ll,
        "auc": auc,
        "lb": lb,
        "periods": periods,
        "period_spread": float(spread),
        "folds": fold_metrics,
        "n_splits": N_PERIODS,
        "seed": seed,
        "cv": "lopo",
    }
    if save:
        np.savez_compressed(out_dir / f"cv_{name}.npz", oof=oof, test=test_pred)
        with open(out_dir / f"metrics_{name}.json", "w") as fh:
            json.dump(
                {"name": name, "score": sc, "logloss": ll, "auc": auc,
                 "periods": periods, "period_spread": float(spread),
                 "folds": fold_metrics, "n_splits": N_PERIODS, "seed": seed,
                 "cv": "lopo"},
                fh, indent=2,
            )
    return res


def logit(p, eps=1e-6):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))


def write_submission(ids, pred, path: Path | str, sample_ids=None):
    """Write the official October submission: ``ID,Target``.

    The October edition scores a single probability column (the platform
    computes Log Loss and ROC-AUC from it internally); the board rejects any
    file missing ``Target``.  Do NOT write ``ID,TargetLogLoss,Target RAUC``
    here - that is the sibling edition's multi-target rubric and the October
    board rejects it.

    ``sample_ids`` reorders the rows onto the canonical SampleSubmission ID
    order, which is what the bundled ``Data/SampleSubmission.csv`` (itself
    ``ID,Target``) provides.
    """
    path = Path(path)
    pred = np.asarray(pred, dtype=float)
    sub = pd.DataFrame({
        "ID": np.asarray(ids),
        "Target": pred,
    })
    if sample_ids is not None:
        sample_ids = np.asarray(sample_ids)
        sub = sub.set_index("ID").reindex(sample_ids).reset_index()
        assert sub["Target"].notna().all(), "ID mismatch with SampleSubmission"
    sub.to_csv(path, index=False)
    print(f"  -> {path} ({len(sub)} rows, mean={sub['Target'].mean():.4f})")
    return path


def read_submission_targets(path: Path | str) -> np.ndarray:
    """Read the probability vector from a current or sibling-edition file.

    Current files use the official two-column ``ID,Target`` form.  The
    sibling edition's ``ID,TargetLogLoss,Target RAUC`` form is accepted only so
    the files written in that schema during 20 Nov - 23 Nov remain auditable;
    newly generated files always use the October form.
    """
    df = pd.read_csv(Path(path))
    if list(df.columns) == SUBMISSION_COLUMNS:
        return df["Target"].to_numpy(dtype=float)
    if list(df.columns) == SIBLING_SUBMISSION_COLUMNS:
        ll = df["TargetLogLoss"].to_numpy(dtype=float)
        rauc = df["Target RAUC"].to_numpy(dtype=float)
        if not np.array_equal(ll, rauc):
            raise ValueError(f"{path}: the two target columns are not identical")
        return ll
    raise ValueError(
        f"{path}: expected columns {SUBMISSION_COLUMNS} or "
        f"{SIBLING_SUBMISSION_COLUMNS}, got {list(df.columns)}"
    )
