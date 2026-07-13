#!/usr/bin/env bash
set -euo pipefail

# Minimal but meaningful GSM8K-200 matrix:
# - Qwen3-0.6B: baseline_direct, cot, self_consistency-3, math_star_cg_v21
# - SimPO: cot, math_star_cg_v21
#
# Usage:
#   bash scripts/run_gsm8k200_minimal.sh
#
# Useful overrides:
#   LIMIT=20 bash scripts/run_gsm8k200_minimal.sh
#   PYTHON_BIN=python.exe bash scripts/run_gsm8k200_minimal.sh
#   OUTPUT_ROOT=results/gsm8k200_minimal bash scripts/run_gsm8k200_minimal.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
LIMIT="${LIMIT:-200}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/gsm8k200_minimal}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"

DATA_FILE="datasets/processed/gsm8k/gsm8k_test.jsonl"
NEED_PREPARE="false"
if [[ ! -f "${DATA_FILE}" ]]; then
  NEED_PREPARE="true"
else
  EXISTING_ROWS="$(wc -l < "${DATA_FILE}" | tr -d ' ')"
  if [[ "${LIMIT}" -gt 0 && "${EXISTING_ROWS}" -lt "${LIMIT}" ]]; then
    echo "[GSM8K] Existing processed data has ${EXISTING_ROWS} rows, fewer than LIMIT=${LIMIT}."
    NEED_PREPARE="true"
  fi
fi

if [[ "${NEED_PREPARE}" == "true" ]]; then
  echo "[GSM8K] Preparing GSM8K test split with limit=${LIMIT}."
  "${PYTHON_BIN}" scripts/prepare_datasets/prepare_gsm8k.py --split test --limit "${LIMIT}"
fi

run_one() {
  local model="$1"
  local method="$2"
  local extra_name="$3"
  local outdir="${OUTPUT_ROOT}/${extra_name}/${method}"
  local num_samples="0"
  local temperature=""

  if [[ "${method}" == "self_consistency" ]]; then
    num_samples="3"
    temperature="0.7"
  fi

  echo
  echo "================================================================================"
  echo "[GSM8K] model=${model} method=${method} limit=${LIMIT}"
  echo "================================================================================"

  if [[ -n "${temperature}" ]]; then
    "${PYTHON_BIN}" scripts/run_experiment.py \
      --config configs/datasets/gsm8k.yaml \
      --method "${method}" \
      --model_path "${model}" \
      --limit "${LIMIT}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --num_samples "${num_samples}" \
      --temperature "${temperature}" \
      --output_dir "${outdir}"
  else
    "${PYTHON_BIN}" scripts/run_experiment.py \
      --config configs/datasets/gsm8k.yaml \
      --method "${method}" \
      --model_path "${model}" \
      --limit "${LIMIT}" \
      --max_new_tokens "${MAX_NEW_TOKENS}" \
      --output_dir "${outdir}"
  fi
}

run_one "Qwen3-0.6b" "baseline_direct" "qwen3_06b"
run_one "Qwen3-0.6b" "cot" "qwen3_06b"
run_one "Qwen3-0.6b" "self_consistency" "qwen3_06b"
run_one "Qwen3-0.6b" "math_star_cg_v21" "qwen3_06b"

run_one "qwen2.5_05b_code_lora_simpo_merged" "cot" "simpo_merged"
run_one "qwen2.5_05b_code_lora_simpo_merged" "math_star_cg_v21" "simpo_merged"

"${PYTHON_BIN}" scripts/summarize_results.py --results_root "${OUTPUT_ROOT}" --output_dir "${OUTPUT_ROOT}/summary"
echo "[DONE] GSM8K minimal matrix. Summary: ${OUTPUT_ROOT}/summary/all_results.md"
