"""
Stage D - final v4 assembly.

Trains the selected model families x seeds on the selected feature set, averages
the seeds of each family in logit space, then combines the families with the
RMSE-optimal combiners (nested CV) and writes the submission.

    python code/assemble_v4.py --families interact --folds 10 \
        --seeds 42 1337 --models hgb cat --write

Models
------
hgb   HistGB with outputs/best_params_hgb_v3.json
cat   CatBoost with outputs/best_params_cat_v3.json
lgb   LightGBM with outputs/best_params_lgb_v3.json
xgb   XGBoost (default shallow config)
gam   spline GAM on log-ratios
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.special import expit

import blend_rmse as BR
import fev4
import models as M
import pipeline as P


def params_for(fam: str, suffix: str = "") -> dict:
    f = P.OUT_DIR / f"best_params_{fam}_v3{suffix}.json"
    return json.loads(f.read_text()) if f.exists() else {}


def build_model(model: str, seed: int, cat_cols: list[str], suffix: str = ""):
    if model == "hgb":
        return M.hgb_fp(params_for("hgb", suffix), cat_cols=None, seed=seed)
    if model == "cat":
        return M.cat_fp(params_for("cat", suffix), cat_cols=cat_cols, seed=seed)
    if model == "lgb":
        return M.lgb_fp(params_for("lgb", suffix), cat_cols=None, seed=seed)
    if model == "xgb":
        return M.xgb_fp({}, seed=seed)
    if model == "gam":
        return M.gam_fp({}, seed=seed)
    raise ValueError(model)


def prepare(model: str, X, Xt, cat_cols):
    if model == "cat":
        return P.as_strings(X, cat_cols), P.as_strings(Xt, cat_cols)
    return P.as_numeric(X, cat_cols), P.as_numeric(Xt, cat_cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="*", default=["interact"])
    ap.add_argument("--models", nargs="+", default=["hgb", "cat"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--tag", default="v4")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--params-suffix", default="")
    args = ap.parse_args()

    X, Xt, y, _, _, meta = fev4.build_features_v4(args.families, level=args.level)
    cat_cols = meta["cat_cols"]
    print(f"features: {meta['n_features']} families={args.families}", flush=True)

    fam_oofs, fam_tests, fam_names = [], [], []
    for model in args.models:
        Xf, Xtf = prepare(model, X, Xt, cat_cols)
        seed_oofs, seed_tests = [], []
        for seed in args.seeds:
            tag = f"{model}_v4_s{seed}"
            fp = build_model(model, seed, cat_cols, args.params_suffix)
            t0 = time.time()
            res = P.run_cv(tag, fp, Xf, y, Xtf, n_splits=args.folds, seed=seed)
            seed_oofs.append(res["oof"])
            seed_tests.append(res["test"])
            print(f"  [{tag}] legacy-1rmse={res['lb']:.5f} ({time.time() - t0:.0f}s)", flush=True)
        oof = expit(np.mean([BR.to_logit(o) for o in seed_oofs], axis=0))
        test = expit(np.mean([BR.to_logit(t) for t in seed_tests], axis=0))
        print(f"[family {model}] seed-avg board_score={P.board_score(y, oof):.5f}", flush=True)
        np.savez_compressed(P.OUT_DIR / f"cv_{model}_v4.npz", oof=oof, test=test)
        fam_oofs.append(oof)
        fam_tests.append(test)
        fam_names.append(model)

    # combine families
    Pm, Pt = np.array(fam_oofs).T, np.array(fam_tests).T
    Zm, Zt = BR.to_logit(Pm), BR.to_logit(Pt)
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)

    scores = {}
    oofs_by = {}
    for name in ("prob", "logit", "lin", "gbm"):
        oof = np.zeros(len(y))
        for tr, va in skf.split(Pm, y):
            if name == "prob":
                w = BR.fit_prob(Pm[tr], y[tr]); oof[va] = np.clip(Pm[va] @ w, 0, 1)
            elif name == "logit":
                w, b = BR.fit_logit(Zm[tr], y[tr]); oof[va] = expit(Zm[va] @ w + b)
            elif name == "lin":
                w, b = BR.fit_lin(Pm[tr], y[tr]); oof[va] = np.clip(Pm[va] @ w + b, 0, 1)
            else:
                m = BR.fit_gbm(Zm[tr], y[tr]); oof[va] = np.clip(m.predict(Zm[va]), 0, 1)
        scores[name] = P.board_score(y, oof)
        oofs_by[name] = oof
    best = max(scores, key=scores.get)
    print(f"\ncombiner scores: " + "  ".join(f"{k}={v:.5f}" for k, v in scores.items())
          + f"   -> best={best}")

    if best == "prob":
        w = BR.fit_prob(Pm, y); test = np.clip(Pt @ w, 0, 1)
    elif best == "logit":
        w, b = BR.fit_logit(Zm, y); test = expit(Zt @ w + b)
    elif best == "lin":
        w, b = BR.fit_lin(Pm, y); test = np.clip(Pt @ w + b, 0, 1)
    else:
        m = BR.fit_gbm(Zm, y); test = np.clip(m.predict(Zt), 0, 1)

    np.savez_compressed(P.OUT_DIR / f"cv_{args.tag}.npz", oof=oofs_by[best], test=test)
    (P.OUT_DIR / f"metrics_{args.tag}.json").write_text(json.dumps(
        {"tag": args.tag, "families": args.families, "models": args.models,
         "seeds": args.seeds, "folds": args.folds, "combiner": best,
         "board_score": scores[best], "combiner_scores": scores,
         "test_mean": float(test.mean())}, indent=2))

    if args.write:
        _, _, sample = P.load_raw()
        out = P.ROOT / f"submission_{args.tag}.csv"
        P.write_submission(sample["ID"].to_numpy(), test, out,
                           sample_ids=sample["ID"].to_numpy())
        print(f"  -> {out} (mean={test.mean():.4f})")


if __name__ == "__main__":
    main()
