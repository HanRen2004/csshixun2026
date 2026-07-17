#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

# ToT is intentionally budget-controlled because each node requires generation
# and value scoring before the final candidates are produced.
datasets=(mbpp_full257 humaneval_plus_100 gsm8k_200 multipl_e_java_100 cruxeval_x_python_100)
for dataset in "${datasets[@]}"; do
  echo "[TREE-OF-THOUGHTS] $dataset width=$TREE_WIDTH depth=$TREE_DEPTH branch=$BRANCHING_FACTOR"
  run_formal_method "$dataset" tree_of_thoughts "$MODEL_QWEN3" \
    "$OUTPUT_ROOT/supplementary/tree_of_thoughts/qwen3/$dataset"
done

