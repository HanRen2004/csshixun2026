#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

models=(
  "base:MODEL_BASE" "sft:MODEL_SFT" "dpo:MODEL_DPO" "kto:MODEL_KTO" "simpo:MODEL_SIMPO"
  "gspo:MODEL_GSPO" "grpo:MODEL_GRPO" "dapo:MODEL_DAPO" "qwen3:MODEL_QWEN3"
)
for pair in "${models[@]}"; do
  alias="${pair%%:*}"; variable="${pair##*:}"; model="${!variable:-}"
  if ! model_is_resolvable "$model"; then
    echo "[SC/TOT MATRIX] skip $alias: $variable is empty or cannot be resolved ($model)" >&2
    continue
  fi
  for method in self_consistency tree_of_thoughts; do
    run_formal_method mbpp_full257 "$method" "$model" \
      "$OUTPUT_ROOT/supplementary/model_method_matrix/$alias/$method"
  done
done
