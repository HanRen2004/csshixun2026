#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

model="${IID_MODEL:-$MODEL_QWEN3}"
# 两个 Python 代码数据集共用同一模型、方法集合与 evaluator。
methods=(direct reflexion best_of_n self_consistency tree_of_thoughts adaptive star_cg_v1 star_cg_v2 star_cg_v21)
datasets=(mbpp_full257 humaneval_plus_100)
for dataset in "${datasets[@]}"; do
  for method in "${methods[@]}"; do
    echo "[IID] $dataset / $method"
    run_formal_method "$dataset" "$method" "$model" "$OUTPUT_ROOT/iid/$dataset/$method"
  done
done
