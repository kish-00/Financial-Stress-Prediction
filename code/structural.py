"""
Structural liquidity-risk prior for the AI4EAC stress task.

The public September-edition solution showed that the labels are generated from
seven compact liquidity factors plus period-level noise.  This module rebuilds
that signal from the *current* competition files and keeps it inside the
existing GBDT family:

* the seven factors are deterministic functions of the six monthly columns;
* every factor is capped at its 99th percentile over train+test and z-scored
  within its snapshot period;
* a probit model supplies a calibrated prior probability;
* `structural_lgb.py` uses that prior as LightGBM's ``init_score``, so the
  booster learns only a residual correction.

No labels enter the feature construction.  The probit coefficients can either
be fixed to the published September values or fitted on the labelled rows;
`structural_lgb.py` fits them inside every outer-training fold, which keeps the
validation protocol honest.

The formulas are an independent implementation of the method documented in
``AbderrahmaneTB/financial-stress-prediction-2nd-place`` (MIT-style public
learning repository).  The October Train/Test files have the same schema and
row layout; the implementation below does not import or depend on that
repository.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr, ndtr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pipeline as P

CATEGORICAL_COLS = ["gender", "region", "smartphone", "segment", "earning_pattern"]
FACTOR_NAMES = [
    "balance_drop",
    "income_drop",
    "withdrawal_ratio",
    "discretionary_spending_ratio",
    "outflow_over_income",
    "balance_volatility",
    "inactivity",
]

# Published coefficients are expressed on the probit-linear scale.  The
# September write-up describes the underlying weights as 5:3:3:2:4:2:1 with
# noise sigma=0.35, hence (weight / 20) / 0.35 here.
PUBLISHED_WEIGHT_RATIO = np.array([5.0, 3.0, 3.0, 2.0, 4.0, 2.0, 1.0])
PUBLISHED_SIGMA = 0.35
DEFAULT_COEFFICIENTS = (PUBLISHED_WEIGHT_RATIO / 20.0) / PUBLISHED_SIGMA
DEFAULT_RATE = 0.15


@dataclass(frozen=True)
class StructuralState:
    """Label-free structural representation of the concatenated train+test rows."""

    periods: np.ndarray
    factors: np.ndarray
    capped: np.ndarray
    z_factors: np.ndarray
    coefficients: np.ndarray
    probabilities: np.ndarray
    n_train: int

    @property
    def train_probabilities(self) -> np.ndarray:
        return self.probabilities[: self.n_train]

    @property
    def test_probabilities(self) -> np.ndarray:
        return self.probabilities[self.n_train :]


def snapshot_periods(n_train: int, n_test: int) -> np.ndarray:
    """Snapshot-period index for every train and test row.

    Train is customer-major: each customer contributes four consecutive rows,
    one in each training period.  Test contributes the next three periods.
    Therefore train period = ``row_index % 4`` and test period =
    ``4 + row_index % 3``.
    """
    train = np.arange(int(n_train), dtype=int) % P.N_PERIODS
    test = P.N_PERIODS + (np.arange(int(n_test), dtype=int) % 3)
    return np.r_[train, test]


def _monthly(df: pd.DataFrame, stem: str) -> np.ndarray:
    cols = [f"m{i}_{stem}" for i in range(1, 7)]
    return df[cols].to_numpy(dtype=np.float64)


def risk_factors(df: pd.DataFrame) -> np.ndarray:
    """Seven liquidity-risk factors, in the published order.

    ``recent`` is M1-M3 (M1 is newest) and ``older`` is M4-M6.  The factors are
    deliberately compact: each is a direct behavioural ratio, not a learned
    transform, so their meaning remains auditable.
    """
    bal = _monthly(df, "daily_avg_bal")
    withdraw = _monthly(df, "withdraw_total_value")
    income = (
        _monthly(df, "received_total_value")
        + _monthly(df, "deposit_total_value")
        + _monthly(df, "transfer_from_bank_total_value")
    )
    spend = (
        _monthly(df, "paybill_total_value")
        + _monthly(df, "merchantpay_total_value")
    )
    outflow = withdraw + spend + _monthly(df, "mm_send_total_value")

    recent, older = slice(0, 3), slice(3, 6)
    out = np.column_stack([
        np.maximum(
            1.0 - (bal[:, recent].mean(1) + 1.0) / (bal[:, older].mean(1) + 1.0),
            0.0,
        ),
        np.maximum(
            1.0 - (income[:, recent].mean(1) + 1.0) / (income[:, older].mean(1) + 1.0),
            0.0,
        ),
        (withdraw[:, recent].mean(1) + 1.0) / (withdraw[:, older].mean(1) + 1.0),
        (spend[:, recent].mean(1) + 1.0) / (spend[:, older].mean(1) + 1.0),
        (outflow[:, recent].sum(1) + 1.0) / (income[:, recent].sum(1) + 1.0),
        bal.std(axis=1),
        1.0 - df["x_90_d_activity_rate"].to_numpy(dtype=np.float64),
    ])
    if not np.isfinite(out).all():
        raise ValueError("structural risk factors contain non-finite values")
    return out


def cap_and_period_z(factors: np.ndarray, periods: np.ndarray,
                     cap_quantile: float = 0.99) -> tuple[np.ndarray, np.ndarray]:
    """Cap at a global quantile, then z-score inside every snapshot period."""
    factors = np.asarray(factors, dtype=np.float64)
    periods = np.asarray(periods)
    caps = np.quantile(factors, cap_quantile, axis=0)
    capped = np.minimum(factors, caps)
    z = np.empty_like(capped)
    for period in np.unique(periods):
        mask = periods == period
        sd = capped[mask].std(axis=0)
        z[mask] = (capped[mask] - capped[mask].mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    return capped, z


def _fit_probit_nll(params: np.ndarray, z: np.ndarray, y: np.ndarray,
                    period_codes: np.ndarray, n_periods: int):
    """Probit negative log-likelihood and gradient."""
    coef = params[: z.shape[1]]
    intercept = params[z.shape[1] :]
    eta = z @ coef + intercept[period_codes]
    log_cdf = log_ndtr(eta)
    log_sf = log_ndtr(-eta)
    log_phi = -0.5 * eta ** 2 - 0.5 * np.log(2.0 * np.pi)
    d_eta = np.where(
        y == 1,
        -np.exp(log_phi - log_cdf),
        np.exp(log_phi - log_sf),
    )
    intercept_grad = np.array([
        d_eta[period_codes == p].sum() for p in range(n_periods)
    ])
    nll = float(-(y * log_cdf + (1.0 - y) * log_sf).sum())
    return nll, np.r_[z.T @ d_eta, intercept_grad]


def fit_probit_coefficients(z: np.ndarray, y: np.ndarray, periods: np.ndarray,
                            fit_mask: np.ndarray | None = None,
                            init: np.ndarray | None = None,
                            fixed_coefficients: np.ndarray | None = None,
                            fixed_count: int = 0) -> np.ndarray:
    """Fit probit coefficients on the selected labelled rows.

    One intercept is fitted per *training* period.  The coefficients are
    invariant to an intercept/scale rescaling, so the fitted values can be
    compared directly with the published coefficients.

    `fixed_coefficients` (with `fixed_count` leading coefficients held at
    their given values) is used by the factor search: the published weights
    are the generator's own, so a candidate *extra* factor is fitted with the
    seven published weights held fixed and only its own coefficient free.
    """
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)
    periods = np.asarray(periods)
    if fit_mask is None:
        fit_mask = np.ones(len(y), dtype=bool)
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if not fit_mask.any():
        raise ValueError("probit fit received no rows")

    fit_periods = np.unique(periods[fit_mask])
    mapping = {p: i for i, p in enumerate(fit_periods)}
    codes = np.array([mapping[p] for p in periods[fit_mask]], dtype=int)
    z_fit = z[fit_mask]
    y_fit = y[fit_mask].astype(float)

    if init is None:
        start = np.r_[DEFAULT_COEFFICIENTS, np.full(len(fit_periods), -1.56)]
    else:
        start = np.asarray(init, dtype=float).copy()
        if len(start) != z.shape[1] + len(fit_periods):
            raise ValueError("probit init has the wrong length")

    if fixed_coefficients is not None:
        fixed = np.asarray(fixed_coefficients, dtype=np.float64)
        if len(fixed) != fixed_count:
            raise ValueError("fixed_coefficients and fixed_count disagree")
        if fixed_count > z.shape[1]:
            raise ValueError("fixed_count exceeds the number of factors")

        def objective(params: np.ndarray):
            """Probit NLL and gradient with the leading coefficients held fixed."""
            coef = params[: z.shape[1]].copy()
            coef[:fixed_count] = fixed
            intercept = params[z.shape[1]:]
            eta = z_fit @ coef + intercept[codes]
            log_cdf = log_ndtr(eta)
            log_sf = log_ndtr(-eta)
            log_phi = -0.5 * eta ** 2 - 0.5 * np.log(2.0 * np.pi)
            d_eta = np.where(
                y_fit == 1,
                -np.exp(log_phi - log_cdf),
                np.exp(log_phi - log_sf),
            )
            intercept_grad = np.array([
                d_eta[codes == p].sum() for p in range(len(fit_periods))
            ])
            coef_grad = z_fit.T @ d_eta
            coef_grad[:fixed_count] = 0.0
            nll = float(-(y_fit * log_cdf + (1.0 - y_fit) * log_sf).sum())
            return nll, np.r_[coef_grad, intercept_grad]
    else:
        objective = lambda params: _fit_probit_nll(  # noqa: E731
            params, z_fit, y_fit, codes, len(fit_periods)
        )

    result = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 10_000},
    )
    if not result.success:
        raise RuntimeError(f"probit fit failed: {result.message}")
    coef = np.asarray(result.x[: z.shape[1]], dtype=np.float64)
    if fixed_coefficients is not None:
        coef[:fixed_count] = fixed
    return coef


def calibrate_probit(linear: np.ndarray, periods: np.ndarray,
                     rate: float = DEFAULT_RATE) -> np.ndarray:
    """Calibrate the probit intercept separately in every snapshot period.

    The intercept is feature-only: it is chosen so the period's mean predicted
    probability is the known period rate.  No row label is used.
    """
    linear = np.asarray(linear, dtype=np.float64)
    periods = np.asarray(periods)
    out = np.empty(len(linear), dtype=np.float64)
    for period in np.unique(periods):
        mask = periods == period
        intercept = brentq(
            lambda c: float(ndtr(c + linear[mask]).mean() - rate),
            -40.0,
            40.0,
            xtol=1e-14,
        )
        out[mask] = ndtr(intercept + linear[mask])
    return np.clip(out, 1e-15, 1.0 - 1e-15)


def build_structural_state(train: pd.DataFrame, test: pd.DataFrame,
                           y: np.ndarray | None = None,
                           fit_mask: np.ndarray | None = None,
                           coefficients: np.ndarray | None = None,
                           rate: float = DEFAULT_RATE,
                           cap_quantile: float = 0.99) -> StructuralState:
    """Build the structural factors and calibrated prior for train+test.

    If ``coefficients`` is omitted and ``y`` is supplied, the probit
    coefficients are fitted on the selected labelled rows.  Otherwise the
    published coefficients are used.
    """
    n_train = len(train)
    n_test = len(test)
    both = pd.concat([train, test], axis=0, ignore_index=True)
    periods = snapshot_periods(n_train, n_test)
    factors = risk_factors(both)
    capped, z = cap_and_period_z(factors, periods, cap_quantile=cap_quantile)

    if coefficients is None and y is not None:
        if fit_mask is None:
            fit_mask = np.ones(n_train, dtype=bool)
        coef = fit_probit_coefficients(z[:n_train], y, periods[:n_train], fit_mask)
    elif coefficients is None:
        coef = DEFAULT_COEFFICIENTS.copy()
    else:
        coef = np.asarray(coefficients, dtype=np.float64)

    probabilities = calibrate_probit(z @ coef, periods, rate=rate)
    return StructuralState(
        periods=periods,
        factors=factors,
        capped=capped,
        z_factors=z,
        coefficients=coef,
        probabilities=probabilities,
        n_train=n_train,
    )


def structural_feature_frame(state: StructuralState) -> pd.DataFrame:
    """Audit-friendly feature view of the structural representation."""
    data = {}
    for i, name in enumerate(FACTOR_NAMES):
        data[f"struct_factor_{name}"] = state.factors[:, i]
    for i, name in enumerate(FACTOR_NAMES):
        data[f"struct_z_{name}"] = state.z_factors[:, i]
    data["struct_probit_score"] = state.z_factors @ state.coefficients
    data["struct_probability"] = state.probabilities
    return pd.DataFrame(data)


def main() -> int:
    train, test, _ = P.load_raw()
    y = train[P.TARGET].astype(int).to_numpy()
    state = build_structural_state(train.drop(columns=[P.TARGET]), test, y=y)
    score, ll, auc = P.comp_metric(y, state.train_probabilities)
    print(f"fixed structural prior: comp={score:.6f} logloss={ll:.6f} auc={auc:.6f}")
    print(f"coefficients: {np.round(state.coefficients, 6).tolist()}")
    for period in range(P.N_PERIODS):
        mask = state.periods[: len(y)] == period
        print(f"  period {period + 1}: mean={state.train_probabilities[mask].mean():.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
