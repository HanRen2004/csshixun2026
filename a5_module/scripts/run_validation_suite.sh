#!/usr/bin/env bash
set -euo pipefail

# Levels:
#   routes         validate every command/data/model route without generation;
#   representative run one real sample for every distinct method and evaluator;
#   cartesian      run LIMIT samples for all currently configured table cells.
LEVEL="${VALIDATION_LEVEL:-representative}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$LEVEL" == "routes" ]]; then
  LOAD_MODELS="${LOAD_MODELS:-false}" bash "$SCRIPT_DIR/check_assets.sh"
  DRY_RUN=true LIMIT="${LIMIT:-1}" bash "$SCRIPT_DIR/run_iid_table.sh"
  DRY_RUN=true LIMIT="${LIMIT:-1}" bash "$SCRIPT_DIR/run_ood_table.sh"
  DRY_RUN=true LIMIT="${LIMIT:-1}" bash "$SCRIPT_DIR/run_model_method_matrix.sh"
  DRY_RUN=true LIMIT="${LIMIT:-1}" bash "$SCRIPT_DIR/run_ablation_table.sh"
  exit 0
fi

if [[ "$LEVEL" == "cartesian" ]]; then
  LOAD_MODELS="${LOAD_MODELS:-false}" bash "$SCRIPT_DIR/check_assets.sh"
  LIMIT="${LIMIT:-1}" bash "$SCRIPT_DIR/run_all_tables.sh"
  exit 0
fi

if [[ "$LEVEL" != "representative" ]]; then
  echo "Unknown VALIDATION_LEVEL=$LEVEL (routes|representative|cartesian)" >&2
  exit 2
fi

export LIMIT="${LIMIT:-1}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-a5_module/results/validation_representative}"
# shellcheck source=_common.sh
source "$SCRIPT_DIR/_common.sh"

LOAD_MODELS="${LOAD_MODELS:-false}" bash "$SCRIPT_DIR/check_assets.sh"

run_checked() {
  local dataset="$1" method="$2" output="$OUTPUT_ROOT/$3"
  if [[ -f "$output/metrics.json" && "${FORCE:-false}" != "true" ]]; then
    echo "[VALIDATION] skip completed $dataset/$method -> $output"
    return
  fi
  echo "[VALIDATION] real generation $dataset/$method"
  run_formal_method "$dataset" "$method" "$MODEL_QWEN3" "$output"
}

# Pairwise coverage: every method is generated at least once, and all three
# evaluators plus all five datasets are exercised without running 130 cells.
run_checked humaneval_plus_100 direct direct_humaneval
run_checked gsm8k_200 cot cot_gsm8k
run_checked mbpp_full257 best_of_n bon_mbpp
run_checked cruxeval_x_python_100 self_consistency sc_crux
run_checked multipl_e_java_100 reflexion reflexion_java
run_checked gsm8k_200 tree_of_thoughts tot_gsm8k
run_checked mbpp_full257 tts_budgeted tts_mbpp
run_checked multipl_e_java_100 adaptive adaptive_java
run_checked mbpp_full257 star_cg_v1 star_v1_mbpp
run_checked humaneval_plus_100 star_cg_v2 star_v2_humaneval
run_checked cruxeval_x_python_100 star_cg_v21 star_v21_crux

"$PYTHON_BIN" a5_module/src/summarize_results.py --results_root "$OUTPUT_ROOT" --output_dir "$OUTPUT_ROOT/summary"

