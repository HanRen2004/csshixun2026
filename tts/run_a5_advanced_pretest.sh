#!/usr/bin/env bash
set -euo pipefail

cd /home/assignment

python tts/a5_advanced_reasoning.py \
  --input_file tts/data/mbpp_sanitized_pretest_20_hf_aligned.json \
  --model_path Qwen3-0.6b \
  --output_dir tts/outputs/a5_advanced_pretest20 \
  --limit 20 \
  --strategies single,bon,repair,bon_repair \
  --num_candidates 3 \
  --max_repair_rounds 1 \
  --batch_size 4 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024
