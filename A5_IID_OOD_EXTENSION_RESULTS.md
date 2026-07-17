# A5 IID/OOD Extension Results

This file records the first completed extension experiment batch after adding
GSM8K, HumanEval+, MultiPL-E MBPP Java, MultiPL-E MBPP C++, and CRUXEval-X
dataset adapters.

## 1. Dataset Access Status

| Dataset | Task | IID/OOD Position | Sample File | Rows | Current Status |
| --- | --- | --- | --- | ---: | --- |
| GSM8K | math reasoning | OOD | `datasets/processed/gsm8k/gsm8k_test_100.jsonl` | 100 | downloaded and benchmarked |
| HumanEval+ | Python code generation | Python transfer / near-domain | `datasets/processed/python_code/humaneval_plus_test_100.jsonl` | 100 | downloaded; direct smoke works; repair needs prompt compression |
| MultiPL-E MBPP Java | Java code generation | OOD | `datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl` | 100 | downloaded; needs Java evaluator |
| MultiPL-E MBPP C++ | C++ code generation | OOD | `datasets/processed/cpp_code/multipl_e_mbpp_cpp_test_100.jsonl` | 100 | downloaded; needs C++ evaluator |
| CRUXEval-X Python | code execution reasoning | OOD | `datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl` | 100 | downloaded; needs exact-match runner |

## 2. GSM8K-100 Main Results

Cell format: `accuracy / correct / avg tokens / avg time`.

| Model | baseline_direct | CoT | self_consistency-3 | math_STAR-CG v2.1 |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 13.00% / 13/100 / 28.80 / 2.64s | 39.00% / 39/100 / 106.54 / 8.23s | 44.00% / 44/100 / 398.55 / 12.67s | 41.00% / 41/100 / 156.04 / 13.82s |
| SimPO | 8.00% / 8/100 / 33.04 / 2.13s | 32.00% / 32/100 / 183.52 / 12.01s | 30.00% / 30/100 / 694.26 / 16.03s | 31.00% / 31/100 / 218.68 / 14.12s |
| full_sft | - | - | - | - |
| DPO | - | - | - | - |

## 3. GSM8K STAR-CG Internal Metrics

| Model | initial accuracy | verified accuracy | regen accuracy | changed by verifier | changed by selector | consensus rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 39.00% | 41.00% | 41.00% | 5 | 5 | 99.00% |
| SimPO | 32.00% | 31.00% | 31.00% | 5 | 3 | 100.00% |

## 4. GSM8K-100 vs GSM8K-200 Alignment

| Model | Method | GSM8K-100 | GSM8K-200 | Trend |
| --- | --- | ---: | ---: | --- |
| Qwen3-0.6B | baseline_direct | 13.00% | 13.00% | aligned |
| Qwen3-0.6B | CoT | 39.00% | 43.00% | aligned; 100-sample subset is slightly harder |
| Qwen3-0.6B | self_consistency-3 | 44.00% | 45.00% | aligned |
| Qwen3-0.6B | math_STAR-CG v2.1 | 41.00% | 44.50% | aligned |
| SimPO | CoT | 32.00% | 30.50% | aligned |
| SimPO | math_STAR-CG v2.1 | 31.00% | 30.00% | aligned |

## 5. HumanEval+ Engineering Smoke

| Dataset | Model | Method | Limit | Result | Notes |
| --- | --- | --- | ---: | --- | --- |
| HumanEval+-100 | Qwen3-0.6B | baseline_direct | 1 | runner connected; pass@1=0.00%; syntax=100.00% | visible-test smoke only, not official EvalPlus sandbox |
| HumanEval+-100 | Qwen3-0.6B | single_round_repair | 1 | blocked by OOM | EvalPlus test payload produced an overlong repair prompt; failure feedback must be compressed before repair/STAR-CG |

## 6. Report-Level Conclusions

1. GSM8K confirms that CoT is the main source of math reasoning gain over
   direct answering.
2. On Qwen3-0.6B, math_STAR-CG v2.1 improves over CoT by 2 correct cases on
   GSM8K-100, while self_consistency-3 remains the strongest method by 3 cases.
3. math_STAR-CG v2.1 is more token-efficient than self_consistency-3 on Qwen3:
   156.04 vs 398.55 average generated tokens.
4. SimPO does not show reliable math-domain transfer. Its CoT result is 32%,
   math_STAR-CG v2.1 is 31%, and self_consistency-3 is 30%.
5. HumanEval+ exposes a cross-dataset architecture boundary: direct generation
   can run, but repair and STAR-CG require compact test/failure summarization to
   avoid oversized prompts.

## 7. Next Engineering Steps

| Priority | Step | Target Dataset | Purpose |
| ---: | --- | --- | --- |
| 1 | Add compact visible-test/failure summarizer | HumanEval+ | unblock repair and STAR-CG on long EvalPlus tests |
| 2 | Add exact-match answer runner | CRUXEval-X Python | enable code execution reasoning OOD table |
| 3 | Add Java compile/test evaluator | MultiPL-E MBPP Java | enable cross-language code generation table |
| 4 | Add C++ compile/test evaluator | MultiPL-E MBPP C++ | enable cross-language code generation table |
