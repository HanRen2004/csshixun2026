# A5 Experiment Result Matrix For Report

This file is a report-oriented result matrix. It is intentionally wide and
coverage-focused: combinations that were run contain numbers, and combinations
that were not run are marked with `-`.

## Metric Legend

- MBPP/code-generation cells use `pass@1 / avg-test-pass / passed-tests`.
- GSM8K/math cells use `accuracy / correct / avg-tokens`.
- Holdout cells use `adapt-pass@1 / adapt-avg / holdout-pass`.
- `reg=0` means no initially-passed task regressed after test-time enhancement.

## Model Legend

| short name | model path / meaning |
| --- | --- |
| Qwen3 | `Qwen3-0.6b` |
| full_sft | `qwen2.5_05b_code_full_sft` |
| DPO | `qwen2.5_05b_code_lora_dpo_merged` |
| SimPO | `qwen2.5_05b_code_lora_simpo_merged` |

## Dataset And Method Coverage

| dataset | task type | methods covered |
| --- | --- | --- |
| MBPP-20 | Python code generation pretest | single, repair, adaptive, STAR-CG v1, STAR-CG v1 no-template |
| MBPP-full-257 | Python code generation full visible-test evaluation | single, repair, adaptive, STAR-CG v1, STAR-CG v1 no-template, STAR-CG v2, STAR-CG v2.1, holdout, ablation |
| GSM8K-200 | math reasoning | baseline_direct, cot, self_consistency-3, math_star_cg_v21 |
| smoke tests | framework validation | GSM8K toy, MBPP tiny direct/signature/repair/STAR-CG |

## 1. MBPP-20 Pretest Matrix

Primary metric format: `pass@1 / avg-test-pass / passed-tests`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| single | 0.6500 / 0.7541 / 46/61 | - | - | - |
| repair | 0.6500 / 0.7869 / 48/61 | - | - | - |
| adaptive | 0.6500 / 0.7705 / 47/61 | - | - | - |
| STAR-CG v1 | 0.9500 / 0.9836 / 60/61 | - | - | - |
| STAR-CG v1 no-template | - | - | - | - |
| STAR-CG v2 | - | - | - | - |
| STAR-CG v2.1 | - | - | - | - |
| baseline_direct | - | - | - | - |
| cot | - | - | - | - |
| self_consistency-3 | - | - | - | - |
| math_star_cg_v21 | - | - | - | - |

## 2. MBPP-Full-257 Main Matrix

Primary metric format: `pass@1 / avg-test-pass / passed-tests`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| single | 0.4591 / 0.5348 / 415/776 | 0.1051 / 0.1482 / 115/776 | 0.0272 / 0.0284 / 22/776 | - |
| repair | 0.4630 / 0.5451 / 423/776 | 0.1167 / 0.1598 / 124/776 | 0.0389 / 0.0399 / 31/776 | - |
| adaptive | 0.4708 / 0.5541 / 430/776 | 0.1323 / 0.1804 / 140/776 | 0.0467 / 0.0515 / 40/776 | - |
| STAR-CG v1 | 0.4903 / 0.5528 / 429/776 | 0.1479 / 0.1959 / 152/776 | 0.0661 / 0.0722 / 56/776 | - |
| STAR-CG v1 no-template | - | 0.1167 / 0.1675 / 130/776 | - | - |
| STAR-CG v2 full | 0.5019 / 0.5670 / 440/776 | 0.4241 / 0.4871 / 378/776 | 0.2374 / 0.2706 / 210/776 | 0.4086 / 0.4832 / 375/776 |
| STAR-CG v2.1 full | - | - | - | 0.4241 / 0.4948 / 384/776 |
| baseline_direct | - | - | - | - |
| cot | - | - | - | - |
| self_consistency-3 | - | - | - | - |
| math_star_cg_v21 | - | - | - | - |

## 3. MBPP-Full-257 Cost And Regression Matrix

Cell format: `tokens / elapsed / regression`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| single | 36,858 / 548s / reg=0 | 16,822 / 305s / reg=0 | 93,885 / 1,152s / reg=0 | - |
| repair | 59,197 / 1,564s / reg=0 | 49,484 / 709s / reg=0 | 200,689 / 2,482s / reg=0 | - |
| adaptive | 81,785 / 2,325s / reg=0 | 100,434 / 1,444s / reg=0 | 408,728 / 5,016s / reg=0 | - |
| STAR-CG v1 | 78,469 / 2,063s / reg=0 | 119,750 / 1,749s / reg=0 | 347,968 / 4,192s / reg=0 | - |
| STAR-CG v1 no-template | - | 121,865 / 1,798s / reg=0 | - | - |
| STAR-CG v2 full | 76,416 / 29.3m / reg=0 | 156,306 / 49.4m / reg=0 | 608,809 / 139.0m / reg=0 | 166,683 / 32.1m / reg=0 |
| STAR-CG v2.1 full | - | - | - | 158,619 / 65.9m / reg=0 |

## 4. MBPP-Full-257 Holdout Matrix

Holdout uses one visible test per task for final reporting. Cell format:
`adapt-pass@1 / adapt-avg / holdout-pass`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| STAR-CG v2 last_holdout | 0.5058 / 0.5511 / 0.5175 | 0.4241 / 0.4721 / 0.4475 | - | 0.4202 / 0.4663 / 0.4669 |
| STAR-CG v2 first_holdout | - | - | - | 0.3891 / 0.4220 / 0.4202 |
| STAR-CG v2.1 holdout | - | - | - | - |

## 5. MBPP-Full-257 STAR-CG v2 Ablation Matrix

Primary metric format: `pass@1 / avg-test-pass / passed-tests`.

| ablation mode | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| full | 0.5019 / 0.5670 / 440/776 | - | - | 0.4086 / 0.4832 / 375/776 |
| w/o_template | 0.4903 / 0.5580 / 433/776 | - | - | 0.3969 / 0.4742 / 368/776 |
| w/o_hints | 0.5019 / 0.5657 / 439/776 | - | - | 0.3930 / 0.4536 / 352/776 |
| w/o_adaptive | 0.4903 / 0.5554 / 431/776 | - | - | 0.3385 / 0.3943 / 306/776 |

## 6. GSM8K-200 Matrix

Primary metric format: `accuracy / correct / avg-tokens`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| baseline_direct | 0.130 / 26/200 / 28.0 | - | - | - |
| cot | 0.430 / 86/200 / 111.4 | - | - | 0.305 / 61/200 / 184.9 |
| self_consistency-3 | 0.450 / 90/200 / 401.1 | - | - | - |
| math_star_cg_v21 | 0.445 / 89/200 / 159.0 | - | - | 0.300 / 60/200 / 230.7 |
| single | - | - | - | - |
| repair | - | - | - | - |
| adaptive | - | - | - | - |
| STAR-CG v1 | - | - | - | - |
| STAR-CG v2 | - | - | - | - |
| STAR-CG v2.1 | - | - | - | - |

## 7. GSM8K-200 Cost Matrix

Cell format: `avg-tokens / avg-time`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| baseline_direct | 28.0 / 4.67s | - | - | - |
| cot | 111.4 / 10.31s | - | - | 184.9 / 11.11s |
| self_consistency-3 | 401.1 / 13.31s | - | - | - |
| math_star_cg_v21 | 159.0 / 13.98s | - | - | 230.7 / 13.91s |

## 8. GSM8K-200 STAR-CG Delta Against CoT

| model | CoT correct | math_star_cg_v21 correct | improved | regressed | net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 86 | 89 | 3 | 0 | +3 |
| SimPO | 61 | 60 | 0 | 1 | -1 |
| full_sft | - | - | - | - | - |
| DPO | - | - | - | - | - |

## 9. GSM8K-100 Extension Matrix

Primary metric format: `accuracy / correct / avg-tokens`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| baseline_direct | 0.130 / 13/100 / 28.8 | - | - | 0.080 / 8/100 / 33.0 |
| cot | 0.390 / 39/100 / 106.5 | - | - | 0.320 / 32/100 / 183.5 |
| self_consistency-3 | 0.440 / 44/100 / 398.6 | - | - | 0.300 / 30/100 / 694.3 |
| math_star_cg_v21 | 0.410 / 41/100 / 156.0 | - | - | 0.310 / 31/100 / 218.7 |
| single | - | - | - | - |
| repair | - | - | - | - |
| adaptive | - | - | - | - |
| STAR-CG v1 | - | - | - | - |
| STAR-CG v2 | - | - | - | - |
| STAR-CG v2.1 | - | - | - | - |

## 10. GSM8K-100 Cost Matrix

Cell format: `avg-tokens / avg-time`.

| method | Qwen3 | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| baseline_direct | 28.8 / 2.64s | - | - | 33.0 / 2.13s |
| cot | 106.5 / 8.23s | - | - | 183.5 / 12.01s |
| self_consistency-3 | 398.6 / 12.67s | - | - | 694.3 / 16.03s |
| math_star_cg_v21 | 156.0 / 13.82s | - | - | 218.7 / 14.12s |

## 11. GSM8K-100 STAR-CG Delta Against CoT

| model | CoT correct | math_star_cg_v21 correct | verifier changed | selector changed | net |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 | 39 | 41 | 5 | 5 | +2 |
| SimPO | 32 | 31 | 5 | 3 | -1 |
| full_sft | - | - | - | - | - |
| DPO | - | - | - | - | - |

## 12. Extension Dataset Engineering Status

| dataset | rows | direct generation | repair / STAR-CG | evaluator status |
| --- | ---: | --- | --- | --- |
| GSM8K-100 | 100 | complete | math_STAR-CG v2.1 complete | answer exact-match available |
| HumanEval+-100 | 100 | smoke complete | blocked by overlong repair prompt / OOM | visible-test runner available; compact failure summary needed |
| MultiPL-E MBPP Java-100 | 100 | prepared | not run | Java compile/test evaluator needed |
| MultiPL-E MBPP C++-100 | 100 | prepared | not run | C++ compile/test evaluator needed |
| CRUXEval-X Python-100 | 100 | prepared | not run | exact-match code-execution runner needed |

## 13. Smoke Test Matrix

These smoke tests validate the extension runner and are not benchmark results.

| dataset | model | method | limit | primary metric | avg tokens | avg time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| GSM8K toy | Qwen3 | cot | 2 | acc=1.0000 | 55.5 | 4.81s |
| GSM8K toy | Qwen3 | math_star_cg_v21 | 2 | acc=1.0000 | 79.5 | 12.63s |
| MBPP tiny | Qwen3 | baseline_direct | 1 | pass@1=0.0000 | 77.0 | 8.13s |
| MBPP tiny | Qwen3 | signature_alignment | 2 | pass@1=0.5000 | 49.0 | 6.56s |
| MBPP tiny | Qwen3 | single_round_repair | 1 | pass@1=0.0000 | 96.0 | 11.04s |
| MBPP tiny | Qwen3 | STAR-CG v2 | 1 | pass@1=1.0000 | 144.0 | 27.09s |
| MBPP tiny | Qwen3 | STAR-CG v2.1 | 1 | pass@1=1.0000 | 144.0 | 18.02s |
| HumanEval+-100 | Qwen3 | baseline_direct | 1 | pass@1=0.0000 | - | - |

## 14. Report-Level Takeaways

1. The project covers both code generation and math reasoning, with unified
   dataset preparation, runner, metrics, and summary outputs.
2. On MBPP-full-257, STAR-CG v2/v2.1 consistently improves visible-test pass
   rates while keeping regression count at zero in reported runs.
3. On GSM8K-200, CoT is the main gain over direct answering; self-consistency
   is strongest but expensive; math STAR-CG v2.1 is close to self-consistency
   on Qwen3 with lower token cost.
4. SimPO is strong for code-generation adaptation but does not transfer as well
   to GSM8K math reasoning.
5. The new GSM8K-100 run reproduces the same trend as GSM8K-200: Qwen3 benefits
   from CoT and modest STAR-style selection, while SimPO remains weak on math.
6. HumanEval+ reveals an important architecture boundary: repair/STAR-CG needs
   compact test and failure summaries before scaling to long EvalPlus prompts.
