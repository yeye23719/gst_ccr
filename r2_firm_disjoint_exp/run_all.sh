#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/code:${PYTHONPATH:-}"

echo "1/4 prepare masked data + split stats"
python prepare_data.py

echo "2/4 GST-CCR (S1 means + S1_C21)  default seeds=core (42 3407 1024 0)"
python run_r2.py --which gst --seeds "${SEEDS:-core}" "$@"

echo "3/4 sklearn + XGBoost baselines"
python run_r2.py --which ml --seeds "${SEEDS:-core}" "$@"

echo "4/4 pytorch-tabular GATE / TabTransformer / AutoInt"
python run_r2.py --which dl --seeds "${SEEDS:-core}" "$@"

echo "done. results under ./results/"
