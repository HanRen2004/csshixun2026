# A5 Python Code Generation Reasoning Experiments

This repository contains the A5 inference-enhancement module for MBPP-style
Python code generation. The project focuses on test-time reasoning strategies:
fair signature alignment from visible tests, execution feedback, repair,
targeted regeneration, candidate selection, and STAR-CG counterexample-guided
reasoning.

## Main Files

- `tts/a5_advanced_reasoning.py`: single, BoN, repair, and BoN+repair baselines.
- `tts/a5_adaptive_reasoning.py`: adaptive repair/regeneration routing.
- `tts/a5_star_cg_reasoning.py`: STAR-CG v1.
- `tts/a5_star_cg_v2_reasoning.py`: STAR-CG v2 with structured failure analysis,
  generalized hints, confidence-aware routing, robust selector, holdout split,
  and ablation support.
- `tts/a5_star_cg_v21_reasoning.py`: STAR-CG v2.1 experimental runner with
  refined failure classes, minimal-preservation repair prompts, selector audit
  output, and stage token-cost reporting.
- `tts/run_a5_full_matrix.sh`: full v1 method matrix runner.
- `tts/run_a5_star_cg_v2_pretest.sh`: STAR-CG v2 runner.
- `tts/run_a5_star_cg_v21_pretest.sh`: STAR-CG v2.1 runner.
- `tts/launch_a5_star_cg_v2_full257_autodl.sh`: AutoDL/server full-257 launcher.
- `scripts/setup_a5_autodl_env.sh`: AutoDL/server environment setup helper.
- `scripts/summarize_a5_full_results.py`: v1 full-result summarizer.

Large model weights, full raw outputs, logs, and LlamaFactory are intentionally
excluded by `.gitignore`.

## Results

The consolidated v1/v2 experiment report is here:

- [A5_EXPERIMENT_RESULTS_V2.md](A5_EXPERIMENT_RESULTS_V2.md)
- [README_DATASET_EXPERIMENTS.md](README_DATASET_EXPERIMENTS.md)
- [A5_GSM8K200_RESULTS.md](A5_GSM8K200_RESULTS.md)
- [A5_DATASET_EXTENSION_SMOKE_RESULTS.md](A5_DATASET_EXTENSION_SMOKE_RESULTS.md)

Short summary on MBPP-full-257:

| model | method | pass@1 | avg test pass | passed tests | regression |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | STAR-CG v2 full | 0.5019 | 0.5670 | 440/776 | 0 |
| qwen2.5-0.5B-code full_sft | STAR-CG v2 full | 0.4241 | 0.4871 | 378/776 | 0 |
| qwen2.5-0.5B-code DPO merged | STAR-CG v2 full | 0.2374 | 0.2706 | 210/776 | 0 |
| qwen2.5-0.5B-code SimPO merged | STAR-CG v2 full | 0.4086 | 0.4832 | 375/776 | 0 |
| qwen2.5-0.5B-code SimPO merged | STAR-CG v2.1 full | 0.4241 | 0.4948 | 384/776 | 0 |

The most useful v2 follow-up result is SimPO holdout:

| model | adaptation pass@1 | adaptation avg pass | holdout pass rate | regression |
| --- | ---: | ---: | ---: | ---: |
| qwen2.5-0.5B-code SimPO merged | 0.4202 | 0.4663 | 0.4669 | 0 |

The holdout split reserves one visible test per task for final reporting. It is
a stronger sanity check than pure visible-test selection, but it is not a hidden
test evaluation.

STAR-CG v2.1 is an experimental refinement rather than a replacement for v2. On
SimPO full-257 it improves v2 from `0.4086` to `0.4241` pass@1 and from
`375/776` to `384/776` passed visible tests, while keeping `regression = 0`.

GSM8K-200 minimal matrix:

| model | method | accuracy | correct/200 | avg tokens |
| --- | --- | ---: | ---: | ---: |
| Qwen3-0.6B | baseline_direct | 0.130 | 26 | 28.0 |
| Qwen3-0.6B | cot | 0.430 | 86 | 111.4 |
| Qwen3-0.6B | self_consistency-3 | 0.450 | 90 | 401.1 |
| Qwen3-0.6B | math_star_cg_v21 | 0.445 | 89 | 159.0 |
| qwen2.5 SimPO merged | cot | 0.305 | 61 | 184.9 |
| qwen2.5 SimPO merged | math_star_cg_v21 | 0.300 | 60 | 230.7 |

## Quick Run

Smoke test:

```bash
LIMIT=2 BATCH_SIZE=1 TARGETED_CANDIDATES=1 MAX_NEW_TOKENS=256 \
bash tts/run_a5_star_cg_v2_pretest.sh
```

Full-257 STAR-CG v2:

```bash
INPUT_FILE=test/sanitized/test-00000-of-00001.parquet \
MODEL_PATH=qwen2.5_05b_code_lora_simpo_merged \
LIMIT=0 \
BATCH_SIZE=4 \
TARGETED_CANDIDATES=3 \
MAX_NEW_TOKENS=1024 \
OUTPUT_DIR=tts/outputs/a5_star_cg_v2_full257_simpo \
bash tts/run_a5_star_cg_v2_pretest.sh
```

Holdout run:

```bash
ENABLE_HOLDOUT_SPLIT=true \
HOLDOUT_MODE=last_holdout \
INPUT_FILE=test/sanitized/test-00000-of-00001.parquet \
MODEL_PATH=qwen2.5_05b_code_lora_simpo_merged \
OUTPUT_DIR=tts/outputs/a5_star_cg_v2_holdout_simpo \
bash tts/run_a5_star_cg_v2_pretest.sh
```

Ablation run:

```bash
RUN_ABLATIONS=true \
INPUT_FILE=test/sanitized/test-00000-of-00001.parquet \
MODEL_PATH=qwen2.5_05b_code_lora_simpo_merged \
OUTPUT_DIR=tts/outputs/a5_star_cg_v2_ablation_simpo \
bash tts/run_a5_star_cg_v2_pretest.sh
```

STAR-CG v2.1 run:

```bash
INPUT_FILE=test/sanitized/test-00000-of-00001.parquet \
MODEL_PATH=qwen2.5_05b_code_lora_simpo_merged \
OUTPUT_DIR=tts/outputs/a5_star_cg_v21_full257_simpo \
bash tts/run_a5_star_cg_v21_pretest.sh
```

## Fairness Notes

- Qwen thinking mode is disabled through `/no_think` and
  `enable_thinking=False` where supported.
- Reference code is not used in prompts, repair, routing, pattern candidates, or
  candidate selection. It is only used for offline token-F1 logging when present.
- Visible tests are used for feedback and candidate selection, so visible-test
  results should be interpreted as test-time adaptation results.
- Pattern/template candidates are useful but have closed-set overfitting risk;
  hidden tests or OOD datasets are needed for stronger generalization claims.
