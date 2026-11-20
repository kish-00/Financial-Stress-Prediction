"""
Write several submission candidates from saved OOF/test runs.

The leaderboard shows a public score and the top competitors have 30-43
submissions each, i.e. they are selecting on the public split.  We therefore
produce a small set of genuinely *different* candidates (different model
families and different combiners) rather than one, and let the board pick.

    python code/candidates.py --runs hgb_inter_f10 cat_tuned_f10 lgb_seedavg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.special import expit
from sklearn.model_selection import StratifiedKFold

import blend_rmse as BR
import pipeline as P


def nested_cv_score(fit_predict, Z, y, n_splits=5, seed=7):
    """Honest score of a combiner: weights are never fitted on the scored row."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, va in skf.split(Z, y):
        oof[va] = fit_predict(tr, va)
    return oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--outdir", default=str(P.ROOT))
    ap.add_argument("--prefix", default="cand")
    ap.add_argument("--combiner", default="prob",
                    choices=["prob", "logit", "lin", "gbm"])
    ap.add_argument("--dir", default=str(P.OUT_DIR),
                    help="directory to read cv_<tag>.npz from (e.g. outputs_gpu)")
    args = ap.parse_args()

    _, _, y, _, _, _ = P.build_features(level=1)
    oofs, tests, names = [], [], []
    for r in args.runs:
        z = np.load(Path(args.dir) / f"cv_{r}.npz")
        oofs.append(z["oof"])
        tests.append(z["test"])
        names.append(r)
        print(f"  {r:20s} board_score={P.board_score(y, z['oof']):.5f}")

    Pm, Pt = np.array(oofs).T, np.array(tests).T
    Zm, Zt = BR.to_logit(Pm), BR.to_logit(Pt)

    _, test, sample = P.load_raw()
    test_ids = test["ID"].to_numpy()
    sample_ids = sample["ID"].to_numpy()

    def fit(tr, va):
        if args.combiner == "prob":
            w = BR.fit_prob(Pm[tr], y[tr])
            return BR.safe_clip(Pm[va] @ w)
        if args.combiner == "logit":
            w, b = BR.fit_logit(Zm[tr], y[tr])
            return expit(Zm[va] @ w + b)
        if args.combiner == "lin":
            w, b = BR.fit_lin(Pm[tr], y[tr])
            return BR.safe_clip(Pm[va] @ w + b)
        m = BR.fit_gbm(Zm[tr], y[tr])
        return BR.safe_clip(m.predict(Zm[va]))

    oof = nested_cv_score(fit, Zm, y)
    score = P.board_score(y, oof)
    print(f"\nblend({args.combiner}) nested board_score={score:.5f}")

    # final fit on all rows -> test predictions
    if args.combiner == "prob":
        w = BR.fit_prob(Pm, y)
        test = BR.safe_clip(Pt @ w)
    elif args.combiner == "logit":
        w, b = BR.fit_logit(Zm, y)
        test = expit(Zt @ w + b)
    elif args.combiner == "lin":
        w, b = BR.fit_lin(Pm, y)
        test = BR.safe_clip(Pt @ w + b)
    else:
        m = BR.fit_gbm(Zm, y)
        test = BR.safe_clip(m.predict(Zt))

    out = Path(args.outdir) / f"{args.prefix}_blend.csv"
    P.write_submission(test_ids, test, out, sample_ids=sample_ids)
    print(f"  -> {out}  (mean={test.mean():.4f})")

    # also emit the individual models as candidates
    for r, t in zip(names, tests):
        out = Path(args.outdir) / f"{args.prefix}_{r}.csv"
        P.write_submission(test_ids, t, out, sample_ids=sample_ids)
        print(f"  -> {out}  (mean={t.mean():.4f})")


if __name__ == "__main__":
    main()
