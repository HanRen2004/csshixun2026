#!/usr/bin/env bash
set -euo pipefail
MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$MODULE_DIR/.." && pwd)"
cd "$PROJECT_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"

args=(--load_tokenizers)
[[ "${LOAD_MODELS:-false}" == "true" ]] && args+=(--load_models)
[[ "${REQUIRE_ALL_MODELS:-false}" == "true" ]] && args+=(--require_all_models)
"$PYTHON_BIN" a5_module/src/preflight.py "${args[@]}" \
  --output "${PREFLIGHT_OUTPUT:-a5_module/results/preflight/preflight_report.json}"

