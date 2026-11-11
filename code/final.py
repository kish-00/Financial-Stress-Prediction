"""
Final ensemble runner: trains several model families x seeds on the level-3
feature set, averages seeds within each family (in logit space), then stacks the
families with a nested logistic regression.

Usage
-----
    python code/final.py --folds 5 --seeds 42 1337 --families lgb cat
    python code/final.py --folds 5 --seeds 42 --families lgb cat xgb hgb --write
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

import blend as B
import models as M
import pipeline as P


def load_json_params(name: str) -> dict:
    f = P.OUT_DIR / name
    if f.exists():
        return json.loads(f.read_text())
    return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=["lgb", "cat"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--tag", default="final")
    args = ap.parse_args()

    X, Xt, y, train_ids, test_ids, meta = P.build_features(level=args.level)
    cat_cols = meta["cat_cols"]
    print(f"features: {meta['n_features']}", flush=True)

    fam_oofs, fam_tests, fam_names = [], [], []
    for fam in args.families:
        seed_oofs, seed_tests = [], []
        for seed in args.seeds:
            tag = f"{fam}_v{args.level}_s{seed}"
            t0 = time.time()
            if fam == "lgb":
                params = load_json_params(f"best_params_lgb_v{args.level}.json")
                fp = M.lgb_fp(params, cat_cols=cat_cols, seed=seed)
                Xf, Xtf = X, Xt
            elif fam == "cat":
                params = load_json_params(f"best_params_cat_v{args.level}.json")
                fp = M.cat_fp(params, cat_cols=cat_cols, seed=seed)
                Xf, Xtf = P.as_strings(X, cat_cols), P.as_strings(Xt, cat_cols)
            elif fam == "xgb":
                fp = M.xgb_fp({}, seed=seed)
                Xf, Xtf = P.as_numeric(X, cat_cols), P.as_numeric(Xt, cat_cols)
            elif fam == "hgb":
                fp = M.hgb_fp({}, seed=seed)
                Xf, Xtf = P.as_numeric(X, cat_cols), P.as_numeric(Xt, cat_cols)
            elif fam == "logreg":
                fp = M.logreg_fp(seed=seed)
                Xf, Xtf = P.as_numeric(X, cat_cols), P.as_numeric(Xt, cat_cols)
            else:
                raise ValueError(fam)

            res = P.run_cv(tag, fp, Xf, y, Xtf, n_splits=args.folds, seed=seed)
            seed_oofs.append(res["oof"])
            seed_tests.append(res["test"])
            print(f"  {tag}: score={res['score']:.5f} ({time.time() - t0:.0f}s)", flush=True)

        # seed-average in logit space
        oof = B.expit(np.mean([B.to_logit(o) for o in seed_oofs], axis=0))
        test = B.expit(np.mean([B.to_logit(t) for t in seed_tests], axis=0))
        sc, ll, auc = P.comp_metric(y, oof)
        print(f"[family {fam}] seed-avg score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}", flush=True)
        np.savez_compressed(P.OUT_DIR / f"cv_{fam}_seedavg.npz", oof=oof, test=test)
        fam_oofs.append(oof)
        fam_tests.append(test)
        fam_names.append(fam)

    if len(fam_names) > 1:
        oofs = np.array(fam_oofs)
        tests = np.array(fam_tests)
        stack_oof, _ = B.nested_stack(oofs, y)
        sc, ll, auc = P.comp_metric(y, stack_oof)
        print(f"[stack] score={sc:.5f} logloss={ll:.5f} auc={auc:.5f}", flush=True)
        Z = B.to_logit(oofs).T
        Zt = B.to_logit(tests).T
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(C=1.0, max_iter=2000).fit(Z, y)
        test_pred = m.predict_proba(Zt)[:, 1]
        print("stack coefs:", dict(zip(fam_names, np.round(m.coef_[0], 4))))
        final_oof = stack_oof
    else:
        test_pred = fam_tests[0]
        final_oof = fam_oofs[0]
        sc, ll, auc = P.comp_metric(y, final_oof)

    np.savez_compressed(P.OUT_DIR / f"cv_{args.tag}.npz", oof=final_oof, test=test_pred)
    with open(P.OUT_DIR / f"metrics_{args.tag}.json", "w") as fh:
        json.dump({"tag": args.tag, "score": sc, "logloss": ll, "auc": auc,
                   "families": fam_names, "seeds": args.seeds, "folds": args.folds},
                  fh, indent=2)

    if args.write:
        _, _, sample = P.load_raw()
        P.write_submission(sample["ID"].to_numpy(), test_pred,
                           P.ROOT / f"submission_{args.tag}.csv",
                           sample_ids=sample["ID"].to_numpy())


if __name__ == "__main__":
    main()
