#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

model="${OOD_MODEL:-$MODEL_QWEN3}"
methods=(direct reflexion best_of_n self_consistency tree_of_thoughts adaptive star_cg_v1 star_cg_v2 star_cg_v21)
for method in "${methods[@]}"; do
  echo "[OOD:GSM8K] $method"
  run_formal_method gsm8k_200 "$method" "$model" "$OUTPUT_ROOT/ood/gsm8k_200/$method"
  echo "[OOD:Java] $method"
  run_formal_method multipl_e_java_100 "$method" "$model" "$OUTPUT_ROOT/ood/multipl_e_java_100/$method"
  echo "[OOD:CRUX] $method"
  run_formal_method cruxeval_x_python_100 "$method" "$model" "$OUTPUT_ROOT/ood/cruxeval_x_python_100/$method"
done
