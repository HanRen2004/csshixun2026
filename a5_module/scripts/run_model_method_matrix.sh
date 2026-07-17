#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

models=(
  "base:MODEL_BASE" "sft:MODEL_SFT" "dpo:MODEL_DPO" "kto:MODEL_KTO" "simpo:MODEL_SIMPO"
  "gspo:MODEL_GSPO" "grpo:MODEL_GRPO" "dapo:MODEL_DAPO" "qwen3:MODEL_QWEN3"
)
methods=(direct reflexion best_of_n self_consistency tree_of_thoughts star_cg_v1 adaptive star_cg_v2 star_cg_v21)
for pair in "${models[@]}"; do
  alias="${pair%%:*}"; variable="${pair##*:}"; model="${!variable:-}"
  if ! model_is_resolvable "$model"; then
    echo "[MATRIX] skip $alias: $variable is empty or cannot be resolved ($model)" >&2
    continue
  fi
  for method in "${methods[@]}"; do
    echo "[MATRIX] $alias / $method"
    run_formal_method mbpp_full257 "$method" "$model" "$OUTPUT_ROOT/model_method_matrix/$alias/$method"
  done
done
