#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 按报告表格顺序执行；任一子实验失败时立即停止，避免生成不完整汇总。
bash "$SCRIPT_DIR/run_iid_table.sh"
bash "$SCRIPT_DIR/run_ood_table.sh"
bash "$SCRIPT_DIR/run_model_method_matrix.sh"
bash "$SCRIPT_DIR/run_ablation_table.sh"
bash "$SCRIPT_DIR/summarize_results.sh"
