#!/usr/bin/env bash
set -euo pipefail
# 对每个当前可解析的 checkpoint 做一次真实生成，验证模型不止能加载，
# 还兼容 chat template、generate、代码提取和执行评分完整链路。
export LIMIT="${LIMIT:-1}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-a5_module/results/validation/model_smoke}"

# shellcheck source=_common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_common.sh"

models=(
  "base:MODEL_BASE" "sft:MODEL_SFT" "dpo:MODEL_DPO" "kto:MODEL_KTO" "simpo:MODEL_SIMPO"
  "gspo:MODEL_GSPO" "grpo:MODEL_GRPO" "dapo:MODEL_DAPO" "qwen3:MODEL_QWEN3"
)
for pair in "${models[@]}"; do
  alias="${pair%%:*}"; variable="${pair##*:}"; model="${!variable:-}"
  if ! model_is_resolvable "$model"; then
    echo "[MODEL SMOKE] skip $alias: $variable cannot be resolved ($model)"
    continue
  fi
  output="$OUTPUT_ROOT/$alias"
  if [[ -f "$output/metrics.json" && "${FORCE:-false}" != "true" ]]; then
    echo "[MODEL SMOKE] skip completed $alias"
    continue
  fi
  echo "[MODEL SMOKE] $alias -> $model"
  run_formal_method "${SMOKE_DATASET:-mbpp_full257}" direct "$model" "$output"
done

"$PYTHON_BIN" a5_module/src/summarize_results.py --results_root "$OUTPUT_ROOT" --output_dir "$OUTPUT_ROOT/summary"
