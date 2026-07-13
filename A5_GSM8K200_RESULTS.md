# A5 GSM8K-200 Results

This document records the first GSM8K-200 extension experiment for the A5
reasoning-enhancement project. Raw outputs are under
`results/gsm8k200_minimal/` and are intentionally ignored by git.

## Setup

- dataset: GSM8K test split, first 200 examples
- task type: math reasoning
- metric: exact-match accuracy after final-answer extraction
- models:
  - `Qwen3-0.6b`
  - `qwen2.5_05b_code_lora_simpo_merged`
- command:

```bash
LIMIT=200 OUTPUT_ROOT=results/gsm8k200_minimal \
bash scripts/run_gsm8k200_minimal.sh
```

## Results

| model | method | accuracy | correct/200 | avg tokens | avg time |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | baseline_direct | 0.130 | 26 | 27.99 | 4.67s |
| Qwen3-0.6B | cot | 0.430 | 86 | 111.43 | 10.31s |
| Qwen3-0.6B | self_consistency-3 | 0.450 | 90 | 401.07 | 13.31s |
| Qwen3-0.6B | math_star_cg_v21 | 0.445 | 89 | 158.99 | 13.98s |
| qwen2.5 SimPO merged | cot | 0.305 | 61 | 184.92 | 11.11s |
| qwen2.5 SimPO merged | math_star_cg_v21 | 0.300 | 60 | 230.74 | 13.91s |

## STAR-CG Delta

Compared with CoT:

| model | improved | regressed | net |
| --- | ---: | ---: | ---: |
| Qwen3-0.6B | 3 | 0 | +3 |
| qwen2.5 SimPO merged | 0 | 1 | -1 |

For Qwen3, `math_star_cg_v21` is slightly below `self_consistency-3` by one
problem while using much fewer generated tokens. For SimPO, the math STAR-CG
variant does not improve over CoT.

## Interpretation

1. CoT is the main improvement on GSM8K: Qwen3 rises from `13.0%` direct to
   `43.0%` CoT.
2. `self_consistency-3` is strongest in absolute accuracy, but it is token
   expensive.
3. `math_star_cg_v21` is competitive for Qwen3: `44.5%` accuracy, close to
   self-consistency, with lower token cost.
4. The code-tuned SimPO model transfers poorly to GSM8K compared with Qwen3.
5. The current math STAR-CG selector is conservative: it changes relatively few
   answers, which prevents regressions on Qwen3 but limits upside.
