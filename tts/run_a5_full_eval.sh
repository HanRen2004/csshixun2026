#!/usr/bin/env bash
set -euo pipefail

# Run one A5 inference-enhancement method on one model.
#
# Examples:
#   bash tts/run_a5_full_eval.sh qwen2.5_05b_code_full_sft single
#   bash tts/run_a5_full_eval.sh qwen2.5_05b_code_lora_dpo_merged adaptive
#   bash tts/run_a5_full_eval.sh qwen2.5_05b_code_lora_simpo_merged star_cg
#
# Useful overrides:
#   LIMIT=2 bash tts/run_a5_full_eval.sh qwen2.5_05b_code_full_sft single
#   BATCH_SIZE=1 OUTPUT_ROOT=tts/outputs/full257 bash tts/run_a5_full_eval.sh ... ...

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

MODEL_NAME="${1:-qwen2.5_05b_code_full_sft}"
METHOD="${2:-single}"

INPUT_FILE="${INPUT_FILE:-test/sanitized/test-00000-of-00001.parquet}"
OUTPUT_ROOT="${OUTPUT_ROOT:-tts/outputs/full257}"
LIMIT="${LIMIT:-0}"
BATCH_SIZE="${BATCH_SIZE:-1}"
TARGETED_CANDIDATES="${TARGETED_CANDIDATES:-3}"
NUM_CANDIDATES="${NUM_CANDIDATES:-3}"
MAX_REPAIR_ROUNDS="${MAX_REPAIR_ROUNDS:-1}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
REPAIR_MAX_NEW_TOKENS="${REPAIR_MAX_NEW_TOKENS:-1024}"
REGEN_MAX_NEW_TOKENS="${REGEN_MAX_NEW_TOKENS:-1024}"
TIMEOUT="${TIMEOUT:-3.0}"
ADVANCED_STRATEGIES="${ADVANCED_STRATEGIES:-single,bon,repair,bon_repair}"

PYTHON_BIN="${PYTHON_BIN:-python}"

export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export WANDB_DISABLED="${WANDB_DISABLED:-true}"

if [[ ! -d "${MODEL_NAME}" ]]; then
  echo "[ERROR] Model directory not found: ${MODEL_NAME}" >&2
  exit 1
fi

if [[ ! -f "${INPUT_FILE}" ]]; then
  echo "[ERROR] Input file not found: ${INPUT_FILE}" >&2
  exit 1
fi

MODEL_KEY="$(basename "${MODEL_NAME}")"
OUT_DIR="${OUTPUT_ROOT}/${MODEL_KEY}/${METHOD}"
mkdir -p "${OUT_DIR}"

abs_path() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    [A-Za-z]:*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "${PROJECT_ROOT}/$1" ;;
  esac
}

to_python_path() {
  # When this script is launched from WSL but uses Windows python.exe, convert
  # /mnt/c/... paths to C:\... paths. On Linux/Git Bash/native Python this is a no-op.
  if [[ "${PYTHON_BIN}" == *.exe ]] && command -v wslpath >/dev/null 2>&1; then
    wslpath -w "$1"
  else
    printf '%s\n' "$1"
  fi
}

PY_SCRIPT_ADVANCED="$(to_python_path "$(abs_path "tts/a5_advanced_reasoning.py")")"
PY_SCRIPT_ADAPTIVE="$(to_python_path "$(abs_path "tts/a5_adaptive_reasoning.py")")"
PY_SCRIPT_STAR_CG="$(to_python_path "$(abs_path "tts/a5_star_cg_reasoning.py")")"
PY_INPUT_FILE="$(to_python_path "$(abs_path "${INPUT_FILE}")")"
PY_MODEL_NAME="$(to_python_path "$(abs_path "${MODEL_NAME}")")"
PY_OUT_DIR="$(to_python_path "$(abs_path "${OUT_DIR}")")"

echo "[A5] project root: ${PROJECT_ROOT}"
echo "[A5] model: ${MODEL_NAME}"
echo "[A5] method: ${METHOD}"
echo "[A5] input: ${INPUT_FILE}"
echo "[A5] output: ${OUT_DIR}"
echo "[A5] limit: ${LIMIT}; batch_size: ${BATCH_SIZE}"

case "${METHOD}" in
  advanced)
    "${PYTHON_BIN}" "${PY_SCRIPT_ADVANCED}" \
      --input_file "${PY_INPUT_FILE}" \
      --model_path "${PY_MODEL_NAME}" \
      --output_dir "${PY_OUT_DIR}" \
      --limit "${LIMIT}" \
      --strategies "${ADVANCED_STRATEGIES}" \
      --num_candidates "${NUM_CANDIDATES}" \
      --max_repair_rounds "${MAX_REPAIR_ROUNDS}" \
      --batch_size "${BATCH_SIZE}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --repair_max_new_tokens "${REPAIR_MAX_NEW_TOKENS}" \
      --timeout "${TIMEOUT}"
    ;;
  single|bon|repair|bon_repair|self_consistency)
    "${PYTHON_BIN}" "${PY_SCRIPT_ADVANCED}" \
      --input_file "${PY_INPUT_FILE}" \
      --model_path "${PY_MODEL_NAME}" \
      --output_dir "${PY_OUT_DIR}" \
      --limit "${LIMIT}" \
      --strategies "${METHOD}" \
      --num_candidates "${NUM_CANDIDATES}" \
      --max_repair_rounds "${MAX_REPAIR_ROUNDS}" \
      --batch_size "${BATCH_SIZE}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --repair_max_new_tokens "${REPAIR_MAX_NEW_TOKENS}" \
      --timeout "${TIMEOUT}"
    ;;
  adaptive)
    "${PYTHON_BIN}" "${PY_SCRIPT_ADAPTIVE}" \
      --input_file "${PY_INPUT_FILE}" \
      --model_path "${PY_MODEL_NAME}" \
      --output_dir "${PY_OUT_DIR}" \
      --limit "${LIMIT}" \
      --batch_size "${BATCH_SIZE}" \
      --targeted_candidates "${TARGETED_CANDIDATES}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --repair_max_new_tokens "${REPAIR_MAX_NEW_TOKENS}" \
      --regen_max_new_tokens "${REGEN_MAX_NEW_TOKENS}" \
      --timeout "${TIMEOUT}"
    ;;
  star_cg)
    "${PYTHON_BIN}" "${PY_SCRIPT_STAR_CG}" \
      --input_file "${PY_INPUT_FILE}" \
      --model_path "${PY_MODEL_NAME}" \
      --output_dir "${PY_OUT_DIR}" \
      --limit "${LIMIT}" \
      --batch_size "${BATCH_SIZE}" \
      --targeted_candidates "${TARGETED_CANDIDATES}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --repair_max_new_tokens "${REPAIR_MAX_NEW_TOKENS}" \
      --regen_max_new_tokens "${REGEN_MAX_NEW_TOKENS}" \
      --timeout "${TIMEOUT}"
    ;;
  star_cg_no_template)
    "${PYTHON_BIN}" "${PY_SCRIPT_STAR_CG}" \
      --input_file "${PY_INPUT_FILE}" \
      --model_path "${PY_MODEL_NAME}" \
      --output_dir "${PY_OUT_DIR}" \
      --limit "${LIMIT}" \
      --batch_size "${BATCH_SIZE}" \
      --targeted_candidates "${TARGETED_CANDIDATES}" \
      --disable_template_candidates \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --repair_max_new_tokens "${REPAIR_MAX_NEW_TOKENS}" \
      --regen_max_new_tokens "${REGEN_MAX_NEW_TOKENS}" \
      --timeout "${TIMEOUT}"
    ;;
  *)
    echo "[ERROR] Unknown method: ${METHOD}" >&2
    echo "Allowed: advanced, single, bon, repair, bon_repair, adaptive, star_cg, star_cg_no_template" >&2
    exit 1
    ;;
esac

echo "[DONE] ${MODEL_NAME} / ${METHOD}"
