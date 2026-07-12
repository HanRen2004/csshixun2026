#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

INPUT_FILE="${INPUT_FILE:-tts/data/mbpp_sanitized_pretest_20_hf_aligned.json}"
MODEL_PATH="${MODEL_PATH:-Qwen3-0.6b}"
OUTPUT_DIR="${OUTPUT_DIR:-tts/outputs/a5_star_cg_v21_pretest20}"
LIMIT="${LIMIT:-20}"
BATCH_SIZE="${BATCH_SIZE:-4}"
TARGETED_CANDIDATES="${TARGETED_CANDIDATES:-3}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEST_TIMEOUT="${TEST_TIMEOUT:-3.0}"
MEMORY_MB="${MEMORY_MB:-1024}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TOP_P="${TOP_P:-0.9}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
ENABLE_TEMPLATES="${ENABLE_TEMPLATES:-true}"
ENABLE_GENERAL_HINTS="${ENABLE_GENERAL_HINTS:-true}"
ENABLE_TASK_SPECIFIC_HINTS="${ENABLE_TASK_SPECIFIC_HINTS:-true}"
ENABLE_HOLDOUT_SPLIT="${ENABLE_HOLDOUT_SPLIT:-false}"
HOLDOUT_MODE="${HOLDOUT_MODE:-none}"
RUN_ABLATIONS="${RUN_ABLATIONS:-false}"
ABLATION_MODES="${ABLATION_MODES:-full,w/o_template,w/o_hints,w/o_adaptive}"
PYTHON_BIN="${PYTHON_BIN:-python}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

mkdir -p "${OUTPUT_DIR}"

echo "[A5 v2.1] project root: ${PROJECT_ROOT}"
echo "[A5 v2.1] model: ${MODEL_PATH}"
echo "[A5 v2.1] input: ${INPUT_FILE}"
echo "[A5 v2.1] output: ${OUTPUT_DIR}"
echo "[A5 v2.1] limit=${LIMIT}; batch_size=${BATCH_SIZE}; targeted_candidates=${TARGETED_CANDIDATES}"
echo "[A5 v2.1] run_ablations=${RUN_ABLATIONS}; holdout=${ENABLE_HOLDOUT_SPLIT}; holdout_mode=${HOLDOUT_MODE}"

"${PYTHON_BIN}" tts/a5_star_cg_v21_reasoning.py \
  --input_file "${INPUT_FILE}" \
  --model_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --limit "${LIMIT}" \
  --batch_size "${BATCH_SIZE}" \
  --targeted_candidates "${TARGETED_CANDIDATES}" \
  --max_new_tokens "${MAX_NEW_TOKENS}" \
  --test_timeout "${TEST_TIMEOUT}" \
  --memory_mb "${MEMORY_MB}" \
  --temperature "${TEMPERATURE}" \
  --top_p "${TOP_P}" \
  --device_map "${DEVICE_MAP}" \
  --enable_templates "${ENABLE_TEMPLATES}" \
  --enable_general_hints "${ENABLE_GENERAL_HINTS}" \
  --enable_task_specific_hints "${ENABLE_TASK_SPECIFIC_HINTS}" \
  --enable_holdout_split "${ENABLE_HOLDOUT_SPLIT}" \
  --holdout_mode "${HOLDOUT_MODE}" \
  --run_ablations "${RUN_ABLATIONS}" \
  --ablation_modes "${ABLATION_MODES}"

echo "[DONE] STAR-CG v2.1"
