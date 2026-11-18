"""
Fast contract tests for `code/fev5.py` and `code/round9_peer.py`.

Round 9 is about two things that are easy to get silently wrong:

1. **peer statistics must be fold-local** -- the mean/std used to z-score a
   validation row may only come from the fold's training rows.  A test that
   only checks "z-scores look standardised" passes an implementation that
   standardises every row against itself.  These tests therefore hand-compute
   the expected value for a held-out row from the fit rows alone.
2. **the families must be deterministic and complete** -- fixed column counts,
   no NaN/inf, and row-wise families that do not depend on any group state.

No competition data is loaded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fev5
import pipeline as P
from round9_peer import add_row_wise, parse_families, slug


def _synthetic(n: int = 400, seed: int = 0) -> pd.DataFrame:
    """A minimal frame with every column the families read."""
    rng = np.random.default_rng(seed)
    data = {}
    for i in range(1, 7):
        data[f"m{i}_daily_avg_bal"] = rng.normal(100, 40, n)
    for cat in P.CATEGORIES:
        for metric in ("total_value", "volume"):
            for i in range(1, 7):
                data[f"m{i}_{cat}_{metric}"] = np.abs(rng.normal(500, 300, n))
    df = pd.DataFrame({k: np.asarray(v) for k, v in data.items()})
    df["segment"] = rng.choice(["HVC", "MVC", "LVC"], n)
    df["earning_pattern"] = rng.choice(["Monthly", "Weekly", "Irregular"], n)
    df["segment__earning_pattern"] = [
        f"{a}|{b}" for a, b in zip(df["segment"], df["earning_pattern"])
    ]
    return df


def _peer_frame(n: int = 600, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = _synthetic(n, seed)
    for c in ("bal_slope", "bal_cv", "deposit_value_slope", "received_value_slope",
              "withdraw_value_slope", "transfer_from_bank_value_slope",
              "m2_deposit_total_value", "m3_deposit_total_value",
              "m2_received_total_value", "m3_received_total_value"):
        df[c] = rng.normal(0, 1, n)
    df["m2_daily_avg_bal"] = rng.normal(100, 40, n)
    df["m3_daily_avg_bal"] = rng.normal(100, 40, n)
    df["m4_daily_avg_bal"] = rng.normal(100, 40, n)
    return fev5.prepare_peer_base(df)


def main() -> int:
    # ---- 1. fixed column counts -------------------------------------------
    for fam, expected in fev5.EXPECTED_COUNT.items():
        if fam == "peerz":
            assert len(fev5.new_columns("peerz")) == expected, fam
            continue
        got = fev5.new_columns(fam)
        assert len(got) == expected, f"{fam}: {len(got)} != {expected}"
        # the declared count and the actual builder must agree
        probe = pd.DataFrame(1.0, index=[0], columns=fev5._MINIMAL_COLS)
        out = fev5.apply_family(probe, fam)
        assert sorted(c for c in out.columns
                      if c not in fev5._MINIMAL_COLS) == sorted(got), fam

    # ---- 2. no label access anywhere in the module ------------------------
    src = Path(fev5.__file__).read_text()
    for forbidden in ("liquidity_stress_next_30d", "P.TARGET", "[P.TARGET]"):
        assert forbidden not in src, f"feature module references the target: {forbidden}"

    # ---- 3. peer z: standardised within group on the FIT rows ------------
    df = _peer_frame()
    keys = fev5.peer_group_keys(df)
    base = fev5.PEER_BASE_COLS
    stats = fev5.fit_peer_stats(df.iloc[:400], {g: v[:400] for g, v in keys.items()},
                                base)
    Z = fev5.peer_z_matrix(df, keys, base, stats)
    assert Z.shape == (len(df), 42), Z.shape
    assert np.isfinite(Z).all(), "peer z-scores contain NaN/inf"
    pos = base.index("bal_slope")
    for g in ["HVC", "MVC", "LVC"]:
        m = (keys["segment"] == g)
        m[400:] = False  # fit rows only
        v = df["bal_slope"].to_numpy()[m]
        expected = (v - v.mean()) / v.std()
        assert np.allclose(Z[m, pos], expected), f"within-group z wrong for {g}"

    # ---- 4. held-out rows use FIT-row statistics only --------------------
    row = 500
    g = keys["segment"][row]
    fit_mask = keys["segment"] == g
    fit_mask[400:] = False
    fit_vals = df["bal_slope"].to_numpy()[fit_mask]
    expected = (df["bal_slope"].to_numpy()[row] - fit_vals.mean()) / fit_vals.std()
    assert abs(Z[row, pos] - expected) < 1e-12, \
        "a held-out row was standardised with statistics that include itself"

    # ---- 5. unseen group level falls back to the pooled statistics -------
    unseen = {g: np.full(len(df), "NEVER_SEEN", dtype=object) for g in keys}
    pooled_mean, pooled_std = stats["_pooled"]
    expected = (df["bal_slope"].to_numpy() - pooled_mean[pos]) / pooled_std[pos]
    assert np.allclose(fev5.peer_z_matrix(df, unseen, base, stats)[:, pos],
                       expected), "unseen group level did not fall back to pooled stats"

    # ---- 6. degenerate group (zero spread) yields z == 0 -----------------
    const = pd.DataFrame({c: [1.0, 1.0] for c in base})
    const["m1_daily_avg_bal"] = 1.0
    const["m6_daily_avg_bal"] = 1.0
    one_group = {g: np.array(["A", "A"], dtype=object) for g in fev5.PEER_GROUPS}
    zero_stats = fev5.fit_peer_stats(const, one_group, base)
    assert np.all(fev5.peer_z_matrix(const, one_group, base, zero_stats) == 0.0), \
        "a zero-variance peer group must produce exactly 0, not an arbitrary value"

    # ---- 7. row-wise families: semantics, determinism, no NaN/inf --------
    a = fev5.apply_family(df, "momdiff")
    b = fev5.apply_family(df, "momdiff")
    assert np.allclose(a[fev5.PREFIX["momdiff"] + "_bal_mom1"],
                       df["m1_daily_avg_bal"] - df["m2_daily_avg_bal"]), \
        "b14_bal_mom1 must be M1 - M2"
    for fam in fev5.ROW_WISE_FAMILIES:
        x = fev5.apply_family(df, fam)
        y = fev5.apply_family(df, fam)
        new = [c for c in x.columns if c not in df.columns]
        assert list(x.columns) == list(y.columns)
        assert np.array_equal(x[new].to_numpy(), y[new].to_numpy()), \
            f"{fam} is not deterministic"
        assert np.isfinite(x[new].to_numpy()).all(), f"{fam} produced NaN/inf"

    # ---- 8. reversal semantics -------------------------------------------
    rev_frame = df.copy()
    # recent half falling (M1<M3), older half rising (M4>M6)
    rec = fev5.apply_family(rev_frame, "reversal")
    recent = rev_frame["m1_daily_avg_bal"] - rev_frame["m3_daily_avg_bal"]
    older = rev_frame["m4_daily_avg_bal"] - rev_frame["m6_daily_avg_bal"]
    manual = ((recent < 0) & (older >= 0)) | ((recent > 0) & (older < 0))
    assert np.array_equal(rec[fev5.PREFIX["reversal"] + "_bal"].to_numpy(),
                          manual.to_numpy().astype(np.int8)), \
        "reversal flag does not match its documented definition"

    # rise-then-flat must NOT be a reversal (the external sign() formula would
    # wrongly flag it, which is why fev5 deviates)
    flat = df.iloc[:1].copy()
    for c in [c for c in flat.columns if c.startswith("m") and "bal" in c]:
        flat[c] = 10.0
    flat["m1_daily_avg_bal"], flat["m3_daily_avg_bal"] = 20.0, 10.0  # rising
    flat["m4_daily_avg_bal"], flat["m6_daily_avg_bal"] = 10.0, 10.0  # flat
    got = fev5.apply_family(flat, "reversal")
    assert got[fev5.PREFIX["reversal"] + "_bal"].iloc[0] == 0, \
        "rise-then-flat must not be flagged as a reversal"

    # ---- 9. shape bounds -------------------------------------------------
    shp = fev5.apply_family(df, "shape")
    for cat in P.CATEGORIES:
        ent = shp[f"b15_{cat}_value_entropy"].to_numpy()
        gin = shp[f"b15_{cat}_value_gini"].to_numpy()
        assert ((ent >= -1e-9) & (ent <= 1 + 1e-9)).all(), "entropy outside [0,1]"
        assert ((gin >= -1e-9) & (gin <= 1 + 1e-9)).all(), "gini outside [0,1]"

    # ---- 10. all-zero (completely inactive) customer must not blow up ----
    dead = pd.DataFrame(0.0, index=[0], columns=fev5._MINIMAL_COLS)
    for fam in fev5.ROW_WISE_FAMILIES:
        out = fev5.apply_family(dead, fam)
        new = [c for c in out.columns if c not in dead.columns]
        assert np.isfinite(out[new].to_numpy()).all(), \
            f"{fam} produced NaN/inf for an inactive customer"

    # ---- 11. runner plumbing ---------------------------------------------
    assert parse_families("shape,peerz") == ["peerz", "shape"], \
        "family order must be normalised"
    assert slug([]) == "i0" and slug(["peerz"]) == "pz"
    assert slug(["peerz", "momdiff"]) == "pz+mom"
    base_df, added = add_row_wise(_synthetic(20), ["reversal", "shape"])
    assert len(added) == 9 + 32
    assert all(c in base_df.columns for c in added)
    try:
        parse_families("peerz,nope")
    except ValueError:
        pass
    else:
        raise AssertionError("an unknown family must be rejected")

    print("Round 9 feature tests: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
