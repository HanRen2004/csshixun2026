#!/usr/bin/env bash
set -euo pipefail
# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

output="$OUTPUT_ROOT/ablation/simpo_star_cg_v2"
mkdir -p "$output"
# 消融由 v2 引擎在同一次模型加载中依次切换 mode，减少重复加载开销。
command=(
  "$PYTHON_BIN" a5_module/src/engines/a5_star_cg_v2_reasoning.py
  --input_file test/sanitized/test-00000-of-00001.parquet
  --model_path "$MODEL_SIMPO" --output_dir "$output" --limit "$LIMIT"
  --batch_size "$BATCH_SIZE" --max_new_tokens "$MAX_NEW_TOKENS"
  --targeted_candidates "$TARGETED_CANDIDATES" --test_timeout "$TEST_TIMEOUT"
  --device_map "$DEVICE_MAP" --run_ablations true
  --ablation_modes full,w/o_template,w/o_hints,w/o_adaptive
)
printf '[ABLATION]'; printf ' %q' "${command[@]}"; printf '\n'
if [[ "$DRY_RUN" != "true" ]]; then "${command[@]}"; fi
