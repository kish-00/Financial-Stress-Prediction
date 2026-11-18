"""
Feature importance on the v3 feature set -> outputs/top_feats.json

Used by family B6 (pairwise interactions of the strongest features).
LightGBM is used because it exposes gain-based importances.

WARNING: this list is *globally target-derived*.  If it is then used to add
columns for a CV experiment, every validation row influenced feature selection.
`code/round8_interactions.py` is the honest fold-local replacement; use this
file only to reproduce the old global-selection experiments.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb
import numpy as np

import pipeline as P


def main(top: int = 60):
    X, Xt, y, _, _, meta = P.build_features(level=3)
    cat_cols = meta["cat_cols"]
    X = P.as_numeric(X, cat_cols)

    params = dict(P.OUT_DIR.joinpath("best_params_lgb_v3.json").read_text()
                  and json.loads(P.OUT_DIR.joinpath("best_params_lgb_v3.json").read_text()))
    params.pop("max_bin", None)  # sklearn API
    model = lgb.LGBMClassifier(**params, n_estimators=3000, random_state=P.SEED,
                               subsample_freq=1, n_jobs=4, verbose=-1)
    from sklearn.model_selection import train_test_split
    idx_tr, idx_va = train_test_split(np.arange(len(y)), test_size=0.1,
                                      stratify=y, random_state=P.SEED)
    model.fit(X.iloc[idx_tr], y[idx_tr], eval_set=[(X.iloc[idx_va], y[idx_va])],
              categorical_feature=cat_cols,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1]
    names = [X.columns[i] for i in order]
    print(f"model best_iter={model.best_iteration_} trees={model.booster_.num_trees()}")
    for n, v in list(zip(names, imp[order]))[:25]:
        print(f"  {v:8d}  {n}")

    out = {"top": names[:top], "gain": {n: int(v) for n, v in zip(names, imp[order])}}
    (P.OUT_DIR / "top_feats.json").write_text(json.dumps(out, indent=2))
    print(f"-> {P.OUT_DIR / 'top_feats.json'}")


if __name__ == "__main__":
    main()
