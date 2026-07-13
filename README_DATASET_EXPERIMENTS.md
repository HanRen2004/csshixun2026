# A5 Dataset Extension Experiments

This document describes the initial multi-dataset experiment framework for the
A5 reasoning-enhancement project. The goal is to extend the current MBPP-only
workflow into three task families:

- math reasoning;
- MBPP-style code generation;
- code execution reasoning.

The current implementation is intentionally conservative. It keeps the existing
MBPP v1/v2/v2.1 scripts unchanged and adds a separate lightweight wrapper for
dataset preparation, small-scale smoke tests, and result summarization.

## Current Status

Implemented in this initial version:

- unified JSONL format for math reasoning and Python code generation;
- `mbpp_sanitized` conversion from the existing local A5/MBPP files;
- `gsm8k` conversion from local raw files or HuggingFace `datasets`;
- unified runner for:
  - GSM8K-style `baseline_direct`, `cot`, `self_consistency`,
    `math_star_cg_v21`;
  - Python MBPP-style `baseline_direct`, `signature_alignment`,
    `single_round_repair`, `star_cg_v2`, `star_cg_v21`;
- unified result files:
  - `predictions.jsonl`;
  - `metrics.json`;
  - `failed_cases.jsonl`;
  - `run_config.yaml`;
  - `summary.md`;
- result summarizer under `results/summary/`.

Not implemented yet:

- EvalPlus/HumanEval+ execution integration;
- Java/C++ compile-and-test harness for MultiPL-E;
- CRUXEval-X input/output prediction evaluator;
- STAR-CG v2/v2.1 integration for non-Python/non-MBPP datasets.

For full MBPP STAR-CG v2/v2.1 experiments, continue using:

```bash
bash tts/run_a5_star_cg_v2_pretest.sh
bash tts/run_a5_star_cg_v21_pretest.sh
```

For unified small/medium MBPP runs, `scripts/run_experiment.py` also supports
`star_cg_v2` and `star_cg_v21`.

## Directory Layout

```text
datasets/
  raw/
  processed/
configs/
  datasets/
  prompts/
scripts/
  prepare_datasets/
  run_experiment.py
  summarize_results.py
results/
```

`datasets/raw`, `datasets/processed`, and `results` are ignored by git except
for `.gitkeep` placeholders.

## Unified Formats

Math reasoning:

```json
{
  "id": "gsm8k_test_000001",
  "dataset": "gsm8k",
  "split": "test",
  "task_type": "math_reasoning",
  "question": "...",
  "answer": "...",
  "final_answer": "...",
  "metadata": {}
}
```

Python code generation:

```json
{
  "id": "mbpp_sanitized_test_000001",
  "dataset": "mbpp_sanitized",
  "split": "test",
  "task_type": "code_generation",
  "language": "python",
  "prompt": "...",
  "signature": "def foo(arg0):",
  "starter_code": "",
  "reference_solution": "...",
  "tests": ["assert foo(1) == 2"],
  "entry_point": "",
  "metadata": {}
}
```

## Data Preparation

Prepare the local MBPP sanitized data:

```bash
python scripts/prepare_datasets/prepare_mbpp_sanitized.py --limit 20
```

Prepare GSM8K from HuggingFace. This requires `datasets`:

```bash
pip install -r requirements-datasets.txt
python scripts/prepare_datasets/prepare_gsm8k.py --split test --limit 20
```

Prepare from a local GSM8K-style raw file:

```bash
python scripts/prepare_datasets/prepare_gsm8k.py \
  --input datasets/raw/gsm8k/test.jsonl \
  --split test \
  --limit 20
```

Prepare selected implemented datasets:

```bash
python scripts/prepare_datasets/prepare_all.py \
  --datasets mbpp_sanitized,gsm8k \
  --split test \
  --limit 20
```

## Smoke Tests

MBPP sanitized, two Python code-generation methods:

```bash
python scripts/run_experiment.py \
  --config configs/datasets/mbpp_sanitized.yaml \
  --method baseline_direct \
  --model_path Qwen3-0.6b \
  --limit 2 \
  --output_dir results/smoke/mbpp_direct_qwen3_limit2

python scripts/run_experiment.py \
  --config configs/datasets/mbpp_sanitized.yaml \
  --method signature_alignment \
  --model_path Qwen3-0.6b \
  --limit 2 \
  --output_dir results/smoke/mbpp_signature_qwen3_limit2

python scripts/run_experiment.py \
  --config configs/datasets/mbpp_sanitized.yaml \
  --method star_cg_v21 \
  --model_path Qwen3-0.6b \
  --limit 1 \
  --max_new_tokens 256 \
  --targeted_candidates 1 \
  --batch_size 1 \
  --output_dir results/smoke/mbpp_star_cg_v21_qwen3_limit1
```

GSM8K, if data is prepared:

```bash
python scripts/run_experiment.py \
  --config configs/datasets/gsm8k.yaml \
  --method cot \
  --model_path Qwen3-0.6b \
  --limit 2 \
  --output_dir results/smoke/gsm8k_cot_qwen3_limit2

python scripts/run_experiment.py \
  --config configs/datasets/gsm8k.yaml \
  --method math_star_cg_v21 \
  --model_path Qwen3-0.6b \
  --limit 2 \
  --max_new_tokens 256 \
  --output_dir results/smoke/gsm8k_math_star_cg_v21_qwen3_limit2
```

Summarize:

```bash
python scripts/summarize_results.py --results_root results --output_dir results/summary
```

## Medium-Scale Initial Plan

After smoke tests pass, use this controlled scale:

| task | dataset | model | methods | suggested limit |
| --- | --- | --- | --- | ---: |
| math reasoning | GSM8K | Qwen3-0.6B | direct, cot, self_consistency | 200 |
| Python code generation | MBPP sanitized | Qwen3-0.6B, SimPO | direct, signature, repair, STAR-CG v2/v2.1 | 257 |
| Python code generation | HumanEval+ | Qwen3-0.6B, SimPO | direct, signature | 164 |
| Java code generation | MultiPL-E MBPP Java | Qwen3-0.6B | direct, signature | 100 |
| C++ code generation | MultiPL-E MBPP C++ | Qwen3-0.6B | direct, signature | 100 |
| code execution reasoning | CRUXEval-X Python | Qwen3-0.6B | direct, step-by-step, variable-trace | 200 |

## GSM8K-200 Minimal Matrix

The recommended first non-toy GSM8K experiment is:

| model | methods |
| --- | --- |
| `Qwen3-0.6b` | `baseline_direct`, `cot`, `self_consistency`, `math_star_cg_v21` |
| `qwen2.5_05b_code_lora_simpo_merged` | `cot`, `math_star_cg_v21` |

Run:

```bash
LIMIT=200 OUTPUT_ROOT=results/gsm8k200_minimal \
bash scripts/run_gsm8k200_minimal.sh
```

`math_star_cg_v21` is a math-specific STAR-CG variant, not the MBPP code
execution STAR-CG runner. It uses:

1. CoT initial answer;
2. verifier correction without seeing the gold answer;
3. independent regeneration;
4. majority/fallback selector over extracted final answers.

### GSM8K-200 Result

| model | method | accuracy | correct/200 | avg tokens | avg time |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | baseline_direct | 0.130 | 26 | 27.99 | 4.67s |
| Qwen3-0.6B | cot | 0.430 | 86 | 111.43 | 10.31s |
| Qwen3-0.6B | self_consistency-3 | 0.450 | 90 | 401.07 | 13.31s |
| Qwen3-0.6B | math_star_cg_v21 | 0.445 | 89 | 158.99 | 13.98s |
| qwen2.5 SimPO merged | cot | 0.305 | 61 | 184.92 | 11.11s |
| qwen2.5 SimPO merged | math_star_cg_v21 | 0.300 | 60 | 230.74 | 13.91s |

The main conclusion is that CoT provides the largest gain on GSM8K. For Qwen3,
`math_star_cg_v21` is close to `self_consistency-3` while using fewer generated
tokens. For SimPO, `math_star_cg_v21` does not improve over CoT.

## Notes

- Visible-test code-generation metrics are not hidden-test generalization.
- Reference solutions are preserved only for offline analysis and should not be
  used in prompts.
- Java/C++ support should be added only after a reliable compile/test sandbox is
  available on the target machine.
- CRUXEval-X should be reported with accuracy/exact match, not Pass@1.
