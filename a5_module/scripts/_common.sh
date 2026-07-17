#!/usr/bin/env bash
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$MODULE_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

MODEL_CONFIG="${MODEL_CONFIG:-$MODULE_DIR/configs/models.env}"
RUNTIME_CONFIG="${RUNTIME_CONFIG:-$MODULE_DIR/configs/runtime.env}"
[[ -f "$MODEL_CONFIG" ]] || MODEL_CONFIG="$MODULE_DIR/configs/models.env.example"
[[ -f "$RUNTIME_CONFIG" ]] || RUNTIME_CONFIG="$MODULE_DIR/configs/runtime.env.example"

set -a
# shellcheck source=/dev/null
source "$MODEL_CONFIG"
# shellcheck source=/dev/null
source "$RUNTIME_CONFIG"
set +a

DRY_RUN="${DRY_RUN:-false}"
dry_args=()
[[ "$DRY_RUN" == "true" ]] && dry_args+=(--dry_run)

run_python_method() {
  local dataset="$1" method="$2" model="$3" output="$4"
  "$PYTHON_BIN" a5_module/src/run_python_method.py \
    --dataset "$dataset" --method "$method" --model_path "$model" --output_dir "$output" \
    --limit "$LIMIT" --batch_size "$BATCH_SIZE" --num_candidates "$NUM_CANDIDATES" \
    --targeted_candidates "$TARGETED_CANDIDATES" --max_new_tokens "$MAX_NEW_TOKENS" \
    --timeout "$TEST_TIMEOUT" --device_map "$DEVICE_MAP" "${dry_args[@]}"
}

run_answer_method() {
  local dataset="$1" method="$2" model="$3" output="$4"
  "$PYTHON_BIN" a5_module/src/run_answer_reasoning.py \
    --dataset "$dataset" --method "$method" --model_path "$model" --output_dir "$output" \
    --limit "$LIMIT" --num_candidates "$NUM_CANDIDATES" --max_new_tokens "${ANSWER_MAX_NEW_TOKENS:-512}" \
    "${dry_args[@]}"
}

run_java_method() {
  local dataset="$1" method="$2" model="$3" output="$4"
  "$PYTHON_BIN" a5_module/src/run_java_method.py \
    --dataset "$dataset" --method "$method" --model_path "$model" --output_dir "$output" \
    --limit "$LIMIT" --num_candidates "$NUM_CANDIDATES" --max_new_tokens "${JAVA_MAX_NEW_TOKENS:-768}" \
    --test_timeout "$TEST_TIMEOUT" --java_classpath "$JAVA_CLASSPATH" "${dry_args[@]}"
}

run_formal_method() {
  local dataset="$1" method="$2" model="$3" output="$4"
  local module="$method"
  [[ "$method" == "cot" ]] && module="chain_of_thought"
  [[ "$method" == "adaptive" ]] && module="adaptive_tts"
  "$PYTHON_BIN" "a5_module/methods/$module.py" \
    --dataset "$dataset" --model_path "$model" --output_dir "$output" --limit "$LIMIT" \
    --batch_size "$BATCH_SIZE" --num_candidates "$NUM_CANDIDATES" \
    --targeted_candidates "$TARGETED_CANDIDATES" --max_new_tokens "$MAX_NEW_TOKENS" \
    --timeout "$TEST_TIMEOUT" --device_map "$DEVICE_MAP" \
    --tree_width "$TREE_WIDTH" --tree_depth "$TREE_DEPTH" --branching_factor "$BRANCHING_FACTOR" \
    --java_classpath "$JAVA_CLASSPATH" "${dry_args[@]}"
}

# A local checkpoint must resolve to an existing directory. A value containing
# '/' is also accepted because HuggingFace loaders can resolve repository IDs.
model_is_resolvable() {
  local model="${1:-}"
  [[ -n "$model" ]] || return 1
  [[ -d "$model" || -d "$PROJECT_ROOT/$model" ]] && return 0
  # Only a simple owner/repository pair is treated as a remote HuggingFace ID;
  # a missing absolute or nested local path must remain an error.
  [[ "$model" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]
}
