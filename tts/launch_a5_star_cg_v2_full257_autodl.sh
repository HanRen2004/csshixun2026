#!/usr/bin/env bash
set -euo pipefail

# Launch STAR-CG v2 on the full 257-row MBPP sanitized test set.
#
# Default mode starts a nohup background job and writes a PID file. Set
# FOREGROUND=true for an interactive run.
#
# Examples:
#   bash tts/launch_a5_star_cg_v2_full257_autodl.sh
#   MODEL_PATH=qwen2.5_05b_code_full_sft bash tts/launch_a5_star_cg_v2_full257_autodl.sh
#   RUN_ABLATIONS=true bash tts/launch_a5_star_cg_v2_full257_autodl.sh
#   ENABLE_HOLDOUT_SPLIT=true HOLDOUT_MODE=last_holdout bash tts/launch_a5_star_cg_v2_full257_autodl.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

ENV_NAME="${ENV_NAME:-${CONDA_DEFAULT_ENV:-a5}}"
USE_CONDA="${USE_CONDA:-true}"
PYTHON_BIN="${PYTHON_BIN:-python}"

INPUT_FILE="${INPUT_FILE:-test/sanitized/test-00000-of-00001.parquet}"
MODEL_PATH="${MODEL_PATH:-qwen2.5_05b_code_full_sft}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tts/outputs/a5_star_cg_v2_full257}"
MODEL_KEY="$(basename "${MODEL_PATH}")"
RUN_NAME="${RUN_NAME:-${MODEL_KEY}}"
OUTPUT_DIR="${OUTPUT_DIR:-${OUTPUT_ROOT}/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${OUTPUT_ROOT}/logs}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/${RUN_NAME}.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/${RUN_NAME}.pid}"

LIMIT="${LIMIT:-0}"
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

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
FOREGROUND="${FOREGROUND:-false}"

export CUDA_VISIBLE_DEVICES
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

mkdir -p "${OUTPUT_DIR}" "${LOG_DIR}"

if [[ ! -f "${INPUT_FILE}" ]]; then
  echo "[ERROR] input file not found: ${INPUT_FILE}" >&2
  exit 1
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[ERROR] model directory not found: ${MODEL_PATH}" >&2
  echo "        Set MODEL_PATH to the local model directory." >&2
  exit 1
fi

if [[ "${USE_CONDA}" == "true" ]] && command -v conda >/dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${ENV_NAME}"
fi

echo "[LAUNCH] project root: ${PROJECT_ROOT}"
echo "[LAUNCH] model: ${MODEL_PATH}"
echo "[LAUNCH] input: ${INPUT_FILE}"
echo "[LAUNCH] output: ${OUTPUT_DIR}"
echo "[LAUNCH] log: ${LOG_FILE}"
echo "[LAUNCH] cuda devices: ${CUDA_VISIBLE_DEVICES}"
echo "[LAUNCH] limit=${LIMIT}; batch_size=${BATCH_SIZE}; targeted_candidates=${TARGETED_CANDIDATES}; max_new_tokens=${MAX_NEW_TOKENS}"
echo "[LAUNCH] run_ablations=${RUN_ABLATIONS}; holdout=${ENABLE_HOLDOUT_SPLIT}; holdout_mode=${HOLDOUT_MODE}"

CMD=(
  "${PYTHON_BIN}" tts/a5_star_cg_v2_reasoning.py
  --input_file "${INPUT_FILE}"
  --model_path "${MODEL_PATH}"
  --output_dir "${OUTPUT_DIR}"
  --limit "${LIMIT}"
  --batch_size "${BATCH_SIZE}"
  --targeted_candidates "${TARGETED_CANDIDATES}"
  --max_new_tokens "${MAX_NEW_TOKENS}"
  --test_timeout "${TEST_TIMEOUT}"
  --memory_mb "${MEMORY_MB}"
  --temperature "${TEMPERATURE}"
  --top_p "${TOP_P}"
  --device_map "${DEVICE_MAP}"
  --enable_templates "${ENABLE_TEMPLATES}"
  --enable_general_hints "${ENABLE_GENERAL_HINTS}"
  --enable_task_specific_hints "${ENABLE_TASK_SPECIFIC_HINTS}"
  --enable_holdout_split "${ENABLE_HOLDOUT_SPLIT}"
  --holdout_mode "${HOLDOUT_MODE}"
  --run_ablations "${RUN_ABLATIONS}"
  --ablation_modes "${ABLATION_MODES}"
)

if [[ "${FOREGROUND}" == "true" ]]; then
  "${CMD[@]}"
else
  nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 &
  echo "$!" > "${PID_FILE}"
  echo "[LAUNCH] started pid $(cat "${PID_FILE}")"
  echo "[LAUNCH] tail log:"
  echo "tail -f ${LOG_FILE}"
fi
