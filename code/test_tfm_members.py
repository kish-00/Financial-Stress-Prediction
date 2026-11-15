"""
API-contract test for the new member families (code/tfm.py).

Fast by design: a small synthetic frame instead of the competition data, so
it runs in a couple of minutes on a CPU box and needs no GPU.  It checks the
things that actually break when a library changes its API:

  * each wrapper returns (p_va, p_te, info) with the right shapes
  * the probabilities are finite and inside (0, 1)
  * the categorical column survives the round trip
  * the regressor variants are exercised as well as the classifiers
  * the fold-local feature ranking keeps the requested number of columns

Run:
    .venv/bin/python code/test_tfm_members.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import tfm as TFM

SEED = 42
N = 300
N_TEST = 80
N_FEATURES = 8


def make_frame(n: int, seed: int = SEED):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, size=n)
    df = pd.DataFrame({
        "x1": rng.normal(size=n),
        "x2": rng.normal(size=n) * (1 + y),
        "x3": rng.lognormal(size=n),
        "x4": rng.integers(0, 5, size=n).astype(float),
        "x5": rng.normal(size=n),
        "x6": rng.normal(size=n),
        "x7": rng.normal(size=n),
        "x8": rng.normal(size=n),
    })
    df["cat"] = pd.Categorical(rng.choice(["a", "b", "c"], size=n))
    return df, y


def check(name: str, fp, X_tr, y_tr, X_va, y_va, X_te):
    p_va, p_te, info = fp(X_tr, y_tr, X_va, y_va, X_te, 0)
    p_va = np.asarray(p_va, dtype=float)
    p_te = np.asarray(p_te, dtype=float)
    assert p_va.shape == (len(X_va),), f"{name}: p_va shape {p_va.shape}"
    assert p_te.shape == (len(X_te),), f"{name}: p_te shape {p_te.shape}"
    assert np.isfinite(p_va).all() and np.isfinite(p_te).all(), f"{name}: non-finite"
    assert (p_va >= 0).all() and (p_va <= 1).all(), f"{name}: p_va out of range"
    assert (p_te >= 0).all() and (p_te <= 1).all(), f"{name}: p_te out of range"
    assert info.get("n_features") == N_FEATURES, \
        f"{name}: kept {info.get('n_features')} columns, expected {N_FEATURES}"
    print(f"  ok  {name:22s} va={p_va.mean():.3f} te={p_te.mean():.3f} "
          f"features={info['n_features']}")


def main() -> int:
    X, y = make_frame(N)
    X_te, _ = make_frame(N_TEST, seed=SEED + 1)
    tr, va = np.arange(0, 220), np.arange(220, N)
    X_tr, y_tr = X.iloc[tr], y[tr]
    X_va, y_va = X.iloc[va], y[va]
    cat_cols = ["cat"]

    print("feature ranking:")
    order = TFM.rank_features(X_tr, y_tr, cat_cols)
    assert len(order) == X.shape[1], "ranking dropped columns"
    print(f"  ok  ranked {len(order)} columns, top: {order[:3]}")

    print("tabicl:")
    check("tabicl/classify",
          TFM.tabicl_fp(n_features=N_FEATURES, n_estimators=2, cat_cols=cat_cols),
          X_tr, y_tr, X_va, y_va, X_te)
    check("tabicl/regress",
          TFM.tabicl_fp(n_features=N_FEATURES, n_estimators=2, task="regress",
                        cat_cols=cat_cols),
          X_tr, y_tr, X_va, y_va, X_te)

    print("tabpfn:")
    if TFM.tabpfn_available():
        check("tabpfn/classify",
              TFM.tabpfn_fp(n_features=N_FEATURES, n_estimators=2, cat_cols=cat_cols),
              X_tr, y_tr, X_va, y_va, X_te)
        check("tabpfn/regress",
              TFM.tabpfn_fp(n_features=N_FEATURES, n_estimators=2, task="regress",
                            cat_cols=cat_cols),
              X_tr, y_tr, X_va, y_va, X_te)
    else:
        # the weights sit behind an account-gated licence, so this family is
        # not used in the competition - the wrapper must say so, not fail
        # deep inside the library
        try:
            TFM.tabpfn_fp(n_features=N_FEATURES, n_estimators=2,
                          cat_cols=cat_cols)(X_tr, y_tr, X_va, y_va, X_te, 0)
            raise AssertionError("tabpfn should refuse to run without a token")
        except RuntimeError as exc:
            assert "available to everyone" in str(exc), str(exc)
            print(f"  ok  tabpfn              skipped: {str(exc)[:60]}...")

    print("tabm:")
    check("tabm/classify",
          TFM.tabm_fp(n_features=N_FEATURES, cat_cols=cat_cols),
          X_tr, y_tr, X_va, y_va, X_te)
    check("tabm/regress",
          TFM.tabm_fp(n_features=N_FEATURES, cat_cols=cat_cols, task="regress"),
          X_tr, y_tr, X_va, y_va, X_te)

    print("all member families ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
