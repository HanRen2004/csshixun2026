#!/usr/bin/env bash
set -euo pipefail

# Fast sanity check for the full-test scripts.
# This loads each fine-tuned model and runs the quickest method on a few rows.
#
# Default:
#   bash tts/run_a5_full_smoke.sh
#
# More coverage:
#   SMOKE_METHODS=single,adaptive LIMIT=2 bash tts/run_a5_full_smoke.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export LIMIT="${LIMIT:-2}"
export BATCH_SIZE="${BATCH_SIZE:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
export REPAIR_MAX_NEW_TOKENS="${REPAIR_MAX_NEW_TOKENS:-512}"
export REGEN_MAX_NEW_TOKENS="${REGEN_MAX_NEW_TOKENS:-512}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-tts/outputs/full257_smoke}"
export METHODS="${SMOKE_METHODS:-single}"

echo "[SMOKE] LIMIT=${LIMIT}; METHODS=${METHODS}; OUTPUT_ROOT=${OUTPUT_ROOT}"
bash "${SCRIPT_DIR}/run_a5_full_matrix.sh"
