#!/usr/bin/env bash
# End-to-end reproduction of the v3 pipeline (feature engineering + CV + blend).
set -euo pipefail
cd "$(dirname "$0")"

PY=./.venv/bin/python

if [ ! -x "$PY" ]; then
  echo "[setup] creating virtualenv"
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi

echo "[1/4] LightGBM, level-3 features, 5-fold"
$PY code/exp.py --model lgb --level 3 --folds 5 --tag lgb_v3

echo "[2/4] CatBoost, level-3 features, 5-fold"
$PY code/exp.py --model cat --level 3 --folds 5 --tag cat_v3

echo "[3/4] Nested logistic stack"
$PY code/blend.py --runs lgb_v3 cat_v3 --method stack --tag blend_v3

echo "[4/4] Final submission"
$PY code/blend.py --runs lgb_v3 cat_v3 --method stack --tag submission_v4 --write

echo "done -> submission_submission_v4.csv"
