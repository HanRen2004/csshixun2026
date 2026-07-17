#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "$SCRIPT_DIR/run_self_consistency.sh"
bash "$SCRIPT_DIR/run_tree_of_thoughts.sh"
bash "$SCRIPT_DIR/run_sc_tot_model_matrix.sh"
