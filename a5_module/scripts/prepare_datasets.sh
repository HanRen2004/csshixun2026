#!/usr/bin/env bash
set -euo pipefail
MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$MODULE_DIR/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"

# MBPP-full-257 is the project-provided sanitized parquet and needs no download.
"$PYTHON_BIN" scripts/prepare_datasets/prepare_gsm8k.py \
  --output datasets/processed/gsm8k/gsm8k_test.jsonl --limit 200
"$PYTHON_BIN" scripts/prepare_datasets/prepare_extended_datasets.py \
  --datasets humaneval_plus,multipl_e_mbpp_java,cruxeval_x_python --limit 100
echo "Prepared all five datasets referenced by the formal experiment suite."

