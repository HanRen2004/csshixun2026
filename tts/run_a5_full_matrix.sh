#!/usr/bin/env bash
set -euo pipefail

# Run a matrix of A5 methods over the three fine-tuned models.
#
# Default is intentionally conservative: it runs single, adaptive, STAR-CG,
# and STAR-CG without template candidates. To include the heavier full
# advanced comparison, set METHODS=advanced,adaptive,star_cg,star_cg_no_template.
#
# Smoke test:
#   LIMIT=2 METHODS=single bash tts/run_a5_full_matrix.sh
#
# Full run:
#   LIMIT=0 METHODS=single,repair,adaptive,star_cg,star_cg_no_template bash tts/run_a5_full_matrix.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODELS_CSV="${MODELS:-qwen2.5_05b_code_full_sft,qwen2.5_05b_code_lora_dpo_merged,qwen2.5_05b_code_lora_simpo_merged}"
METHODS_CSV="${METHODS:-single,adaptive,star_cg,star_cg_no_template}"

IFS=',' read -r -a MODEL_LIST <<< "${MODELS_CSV}"
IFS=',' read -r -a METHOD_LIST <<< "${METHODS_CSV}"

echo "[MATRIX] models: ${MODELS_CSV}"
echo "[MATRIX] methods: ${METHODS_CSV}"
echo "[MATRIX] LIMIT=${LIMIT:-0}; BATCH_SIZE=${BATCH_SIZE:-1}; OUTPUT_ROOT=${OUTPUT_ROOT:-tts/outputs/full257}"

for model in "${MODEL_LIST[@]}"; do
  for method in "${METHOD_LIST[@]}"; do
    echo
    echo "================================================================================"
    echo "[MATRIX] Running ${model} / ${method}"
    echo "================================================================================"
    bash "${SCRIPT_DIR}/run_a5_full_eval.sh" "${model}" "${method}"
  done
done

echo
echo "[DONE] Matrix run finished."
