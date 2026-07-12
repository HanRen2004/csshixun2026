# A5 STAR-CG v2

STAR-CG v2 is a robustness upgrade over STAR-CG v1 for test-time reasoning.
It does not update model parameters. It uses visible tests to generate
execution feedback, structured failure analysis, counterexample-guided hints,
routed repair/regeneration candidates, optional pattern candidates, and a
robust visible-test selector.

## Key Changes

- Structured Failure Analyzer: classifies syntax, signature, type, runtime,
  formula, occurrence-handling, sorting, boundary, timeout, and unknown failures.
- Generalized Counterexample-Guided Hints: separates general failure hints from
  optional task-specific hints.
- Confidence-aware Adaptive Routing: chooses accept, repair, regeneration, or
  pattern candidate actions according to pass rate, severity, and confidence.
- Pattern Candidate Generator: keeps rule-based templates as candidates in the
  pool rather than final answers.
- Robust Test-Based Selector: prefers higher visible score, syntax safety,
  non-regression versus the initial candidate, lower risk, and shorter code.
- Optional visible-holdout split: reserves first or last visible test only for
  final reporting.
- Ablation study support: `full`, `w/o_template`, `w/o_hints`, `w/o_adaptive`.

## Fairness Boundary

Reference code is not used for generation, repair, routing, pattern candidates,
or candidate selection. It is only used for offline token-F1 logging when the
dataset provides it.

Visible tests are used for feedback and selection, so default results are
visible-test adaptation results. Hidden-test generalization needs held-out tests,
external hidden tests, or OOD datasets. Task-specific pattern candidates are a
proof of concept and may overfit closed-set task patterns.

## Basic Run

```bash
bash tts/run_a5_star_cg_v2_pretest.sh
```

Useful smoke test:

```bash
LIMIT=2 BATCH_SIZE=1 TARGETED_CANDIDATES=1 MAX_NEW_TOKENS=256 \
bash tts/run_a5_star_cg_v2_pretest.sh
```

## Ablation Run

```bash
RUN_ABLATIONS=true \
OUTPUT_DIR=tts/outputs/a5_star_cg_v2_ablation_pretest20 \
bash tts/run_a5_star_cg_v2_pretest.sh
```

## Holdout Run

```bash
ENABLE_HOLDOUT_SPLIT=true \
HOLDOUT_MODE=last_holdout \
OUTPUT_DIR=tts/outputs/a5_star_cg_v2_holdout_pretest20 \
bash tts/run_a5_star_cg_v2_pretest.sh
```

## Outputs

- `star_cg_v2_metrics.json`: aggregate metrics and configuration.
- `star_cg_v2_cases.jsonl`: one JSON object per case, including signature,
  failure analysis, hints, route actions, candidates, and final selection.
- `star_cg_v2_summary_table.md`: compact metric table.
- `star_cg_v2_ablation_table.md`: ablation-style summary table.
- `star_cg_v2_failure_stats.json`: primary failure-class counts.

## v2.1 Experimental Variant

`tts/a5_star_cg_v21_reasoning.py` is a conservative experimental branch over
v2. It keeps the v2 routing/selection framework and adds refined failure
classes, a minimal-preservation repair prompt, selector audit fields, and stage
token-cost reporting.

On SimPO full-257, v2.1 improves over v2 while keeping zero regression:

| method | pass@1 | avg test pass | passed tests | improved | regression |
| --- | ---: | ---: | ---: | ---: | ---: |
| STAR-CG v2 SimPO | 0.4086 | 0.4832 | 375/776 | 61 | 0 |
| STAR-CG v2.1 SimPO | 0.4241 | 0.4948 | 384/776 | 64 | 0 |

Run v2.1:

```bash
INPUT_FILE=test/sanitized/test-00000-of-00001.parquet \
MODEL_PATH=qwen2.5_05b_code_lora_simpo_merged \
OUTPUT_DIR=tts/outputs/a5_star_cg_v21_full257_simpo \
bash tts/run_a5_star_cg_v21_pretest.sh
```
