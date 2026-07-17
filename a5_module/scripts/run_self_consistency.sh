#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

# Qwen3 supplementary row for both IID datasets and all three OOD datasets.
datasets=(mbpp_full257 humaneval_plus_100 gsm8k_200 multipl_e_java_100 cruxeval_x_python_100)
for dataset in "${datasets[@]}"; do
  echo "[SELF-CONSISTENCY] $dataset"
  run_formal_method "$dataset" self_consistency "$MODEL_QWEN3" \
    "$OUTPUT_ROOT/supplementary/self_consistency/qwen3/$dataset"
done

