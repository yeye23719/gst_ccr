#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="${PWD}/code:${PYTHONPATH:-}"
python scripts/run_shu_cmml_validation.py --text_profile gpt "$@"
