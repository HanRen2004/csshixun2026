# A5 Dataset Extension Smoke Results

This file records the first smoke test of the dataset-extension framework. Raw
outputs are under `results/smoke/` and are intentionally ignored by git.

Environment:

- model: `Qwen3-0.6b`
- local machine run
- max new tokens: `256`
- generated result root: `results/smoke/`

## Smoke Summary

| dataset | task type | method | limit | main metric | avg tokens | avg time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| GSM8K-style local smoke | math_reasoning | cot | 2 | accuracy 1.0000 | 55.5000 | 4.8096s |
| GSM8K-style local smoke | math_reasoning | math_star_cg_v21 | 2 | accuracy 1.0000 | 79.5000 | 12.6290s |
| MBPP sanitized | code_generation | baseline_direct | 1 | pass@1 0.0000 | 77.0000 | 8.1345s |
| MBPP sanitized | code_generation | signature_alignment | 2 | pass@1 0.5000 | 49.0000 | 6.5587s |
| MBPP sanitized | code_generation | single_round_repair | 1 | pass@1 0.0000 | 96.0000 | 11.0391s |
| MBPP sanitized | code_generation | star_cg_v2 | 1 | pass@1 1.0000 | 144.0000 | 27.0894s |
| MBPP sanitized | code_generation | star_cg_v21 | 1 | pass@1 1.0000 | 144.0000 | 18.0244s |

## What This Confirms

- MBPP sanitized can be converted into the unified JSONL format.
- The new runner can load the local Qwen model and save the unified result
  files: `predictions.jsonl`, `metrics.json`, `failed_cases.jsonl`,
  `run_config.yaml`, and `summary.md`.
- The Python code-generation evaluator can execute visible tests and report
  pass@1, syntax pass rate, test pass rate, runtime error rate, average tokens,
  and average time.
- The unified runner can now dispatch MBPP-style Python rows into STAR-CG v2
  and STAR-CG v2.1, reusing the existing `tts/` implementation.
- The GSM8K-style math evaluator can extract `Final answer:` and compute exact
  match accuracy.
- The math-specific `math_star_cg_v21` method can run CoT initial answer,
  verifier correction, independent regeneration, and answer selection without
  using the gold answer.
- The summarizer can merge math and code-generation runs into Markdown/CSV
  files under `results/summary/`.

## Boundary

These are smoke tests only. The GSM8K rows were local toy examples used to
validate the math pipeline, not benchmark data. MBPP results use tiny limits and
should not be interpreted as model performance.
