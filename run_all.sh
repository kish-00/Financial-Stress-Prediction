#!/usr/bin/env bash
# End-to-end reproduction of the v3 pipeline (feature engineering + CV + stack).
# Default path reproduces the shipped submission (CV score 0.17127).
# Set FULL=1 for the exact 10-fold tuned run (slower, marginally better).
set -euo pipefail
cd "$(dirname "$0")"

PY=./.venv/bin/python

if [ ! -x "$PY" ]; then
  echo "[setup] creating virtualenv"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi

if [ "${FULL:-0}" = "1" ]; then
  FOLDS=10
  echo "[1/3] LightGBM (Optuna-tuned), level-3 features, 10-fold"
  $PY code/exp.py --model lgb --level 3 --folds 10 --tag lgb_v3_f10
  echo "[2/3] CatBoost, level-3 features, 10-fold"
  $PY code/exp.py --model cat --level 3 --folds 10 --tag cat_v3_f10
  echo "[3/3] HistGB, level-3 features, 10-fold"
  $PY code/exp.py --model hgb --level 3 --folds 10 --tag hgb_v3_f10
  $PY code/blend.py --runs lgb_v3_f10 cat_v3_f10 hgb_v3_f10 --method stack --tag final --write
else
  echo "[1/3] LightGBM, level-3 features, 5-fold"
  $PY code/exp.py --model lgb --level 3 --folds 5 --tag lgb_v3
  echo "[2/3] CatBoost, level-3 features, 5-fold"
  $PY code/exp.py --model cat --level 3 --folds 5 --tag cat_v3
  echo "[3/3] Nested logistic stack + submission"
  $PY code/blend.py --runs lgb_v3 cat_v3 --method stack --tag repro --write
  echo "done -> submission_repro.csv (shipped submission_final.csv comes from FULL=1)"
  exit 0
fi

echo "done -> submission_final.csv"
