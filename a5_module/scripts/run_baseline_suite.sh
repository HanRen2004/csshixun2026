#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

# Course baselines plus the budgeted TTS composition discussed in the report.
python_methods=(direct reflexion best_of_n self_consistency tree_of_thoughts tts_budgeted adaptive)
for method in "${python_methods[@]}"; do
  run_formal_method mbpp_full257 "$method" "$MODEL_QWEN3" "$OUTPUT_ROOT/baselines/mbpp_full257/$method"
done

# CoT and answer-level self-consistency are meaningful on mathematical reasoning.
for method in direct chain_of_thought reflexion best_of_n self_consistency tree_of_thoughts adaptive; do
  dispatch="$method"; [[ "$method" == "chain_of_thought" ]] && dispatch="cot"
  module="$method"; [[ "$method" == "cot" ]] && module="chain_of_thought"
  "$PYTHON_BIN" "a5_module/methods/$module.py" \
    --dataset gsm8k_200 --model_path "$MODEL_QWEN3" --output_dir "$OUTPUT_ROOT/baselines/gsm8k_200/$dispatch" \
    --limit "$LIMIT" --num_candidates "$NUM_CANDIDATES" --tree_width "$TREE_WIDTH" \
    --tree_depth "$TREE_DEPTH" --branching_factor "$BRANCHING_FACTOR" "${dry_args[@]}"
done
