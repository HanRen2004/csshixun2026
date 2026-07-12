# A5 v1/v2 Experiment Results

This document consolidates the current v1 and STAR-CG v2 results. Metrics:

- `pass@1`: task-level rate where all visible tests pass.
- `avg test pass`: test-level pass rate.
- `passed tests`: number of passed visible tests.
- `regression`: tasks that were initially passed but failed after enhancement.

Important boundary: the default results are visible-test adaptation results.
Holdout results use a split of visible tests (`last_holdout`), not hidden tests.

## v1 Pretest And Full-257 Results

### MBPP-20, Qwen3-0.6B

| method | passed tests | pass@1 | avg test pass |
| --- | ---: | ---: | ---: |
| single | 46/61 | 0.6500 | 0.7541 |
| repair | 48/61 | 0.6500 | 0.7869 |
| adaptive | 47/61 | 0.6500 | 0.7705 |
| STAR-CG v1 | 60/61 | 0.9500 | 0.9836 |

### MBPP-full-257, qwen2.5-0.5B-code Full SFT

| method | pass@1 | avg test pass | passed tests | token count | elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| single | 0.1051 | 0.1482 | 115/776 | 16,822 | 305s |
| repair | 0.1167 | 0.1598 | 124/776 | 49,484 | 709s |
| adaptive | 0.1323 | 0.1804 | 140/776 | 100,434 | 1,444s |
| STAR-CG v1 | 0.1479 | 0.1959 | 152/776 | 119,750 | 1,749s |
| STAR-CG v1 no-template | 0.1167 | 0.1675 | 130/776 | 121,865 | 1,798s |

### MBPP-full-257, qwen2.5-0.5B-code DPO Merged

| method | pass@1 | avg test pass | passed tests | token count | elapsed |
| --- | ---: | ---: | ---: | ---: | ---: |
| single | 0.0272 | 0.0284 | 22/776 | 93,885 | 1,152s |
| repair | 0.0389 | 0.0399 | 31/776 | 200,689 | 2,482s |
| adaptive | 0.0467 | 0.0515 | 40/776 | 408,728 | 5,016s |
| STAR-CG v1 | 0.0661 | 0.0722 | 56/776 | 347,968 | 4,192s |

## STAR-CG v2 Full-257 Results

STAR-CG v2 adds structured failure analysis, generalized counterexample hints,
confidence-aware adaptive routing, a robust selector, visible-holdout support,
and ablation support.

| model | initial pass@1 | final pass@1 | delta | initial avg | final avg | passed tests | improved | regression | elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.4786 | 0.5019 | +0.0233 | 0.5387 | 0.5670 | 418 -> 440 | 10 | 0 | 29.3m |
| qwen2.5 full_sft | 0.3813 | 0.4241 | +0.0428 | 0.4420 | 0.4871 | 343 -> 378 | 13 | 0 | 49.4m |
| qwen2.5 DPO merged | 0.0661 | 0.2374 | +0.1712 | 0.0722 | 0.2706 | 56 -> 210 | 58 | 0 | 139.0m |
| qwen2.5 SimPO merged | 0.2335 | 0.4086 | +0.1751 | 0.2758 | 0.4832 | 214 -> 375 | 61 | 0 | 32.1m |

Notes:

- All v2 full runs had `regression_count = 0`.
- SimPO is the strongest candidate for further validation: large gain, strong
  final score, and relatively low runtime.
- DPO has the largest relative gain but remains weaker in absolute final score
  and is much more expensive in generated tokens.

## STAR-CG v2 Holdout Results

Holdout uses `last_holdout`: one visible test per task is reserved for final
holdout reporting and is not used for adaptation or selection.

| model | final adaptation pass@1 | final adaptation avg | holdout pass rate | holdout tests | improved | regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.5058 | 0.5511 | 0.5175 | 133/257 | 9 | 0 |
| qwen2.5 SimPO merged | 0.4202 | 0.4663 | 0.4669 | 120/257 | 56 | 0 |
| qwen2.5 full_sft | 0.4241 | 0.4721 | 0.4475 | 115/257 | 5 | 0 |

Interpretation:

- SimPO's holdout pass rate is almost identical to its adaptation average, so
  the large gain is not obviously just overfitting the adaptation tests.
- full_sft remains slightly higher on adaptation pass@1, but SimPO has better
  holdout pass rate in this split.
- The split is still based on visible tests and should not be treated as a
  hidden-test benchmark.

## STAR-CG v2 Ablation Results

### Qwen3-0.6B

| mode | pass@1 | avg test pass | passed tasks | passed tests | tokens | regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.5019 | 0.5670 | 129 | 440/776 | 76,416 | 0 |
| w/o_template | 0.4903 | 0.5580 | 126 | 433/776 | 76,400 | 0 |
| w/o_hints | 0.5019 | 0.5657 | 129 | 439/776 | 76,068 | 0 |
| w/o_adaptive | 0.4903 | 0.5554 | 126 | 431/776 | 51,914 | 0 |

### qwen2.5 SimPO Merged

| mode | pass@1 | avg test pass | passed tasks | passed tests | tokens | regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 0.4086 | 0.4832 | 105 | 375/776 | 166,683 | 0 |
| w/o_template | 0.3969 | 0.4742 | 102 | 368/776 | 167,015 | 0 |
| w/o_hints | 0.3930 | 0.4536 | 101 | 352/776 | 180,223 | 0 |
| w/o_adaptive | 0.3385 | 0.3943 | 87 | 306/776 | 91,423 | 0 |

Interpretation:

- Adaptive routing is the most important v2 component for SimPO: removing it
  drops from 105 to 87 passed tasks.
- Hints are also meaningful for SimPO: removing hints drops 23 passed tests.
- Templates provide small but stable gains. They remain proof-of-concept
  closed-set pattern candidates and should be validated with held-out/OOD data.

## STAR-CG v2.1 Experimental Result

STAR-CG v2.1 keeps the v2 routing framework and adds three conservative
diagnostic upgrades:

- refined failure classes for common code-generation artifacts such as missing
  entry functions and extra demo/print code;
- a minimal-preservation repair prompt that asks the model to keep correct
  behavior and only repair the observed failure;
- selector audit and stage token-cost fields for later case analysis.

### SimPO full-257: v2 vs v2.1

| metric | STAR-CG v2 SimPO | STAR-CG v2.1 SimPO |
| --- | ---: | ---: |
| initial pass@1 | 0.2335 | 0.2335 |
| final pass@1 | 0.4086 | 0.4241 |
| delta pass@1 | +0.1751 | +0.1907 |
| final avg test pass | 0.4832 | 0.4948 |
| passed tasks | 105/257 | 109/257 |
| passed tests | 375/776 | 384/776 |
| improved tasks | 61 | 64 |
| regression | 0 | 0 |
| repair attempted | 100 | 77 |
| regeneration attempted | 173 | 173 |
| candidates scored | 880 | 857 |
| generated tokens | 166,683 | 158,619 |
| elapsed | 32.1m | 65.9m |

Interpretation:

- v2.1 gives a small but clean improvement over v2 on SimPO: +4 fully passed
  tasks and +9 passed visible tests, with no regression.
- The gain is consistent with the intended change: better repair targeting and
  cleaner failure labels reduce repair attempts and total candidate scoring.
- Wall-clock time was longer in this local run even though generated tokens were
  lower, so v2.1 should be treated as a quality-oriented experimental branch,
  not yet a speed optimization.

### v2.1 case analysis summary

The case-analysis script found 257 selector-audited cases. Refined failure
labels were common: `extra_demo_code = 62` and `missing_entry_function = 18`.

Final selected candidate types:

| selected type | cases | improved cases | passed-test delta |
| --- | ---: | ---: | ---: |
| initial | 163 | 0 | 0 |
| targeted_regeneration | 61 | 39 | +104 |
| minimal_repair | 25 | 18 | +49 |
| pattern_candidate | 4 | 4 | +12 |
| hint_guided_repair | 4 | 3 | +5 |

Main improved failure classes:

| failure class | improved tasks |
| --- | ---: |
| syntax_error | 27 |
| missing_entry_function | 11 |
| extra_demo_code | 8 |
| boundary_error | 5 |
| assertion_error | 4 |
| wrong_formula | 2 |
| signature_mismatch | 2 |
| type_error | 2 |

This supports the v2.1 hypothesis: the improvement mostly comes from better
handling of concrete failure modes and targeted regeneration, while pattern
candidates remain high precision but low coverage.

## Main Conclusions

1. STAR-CG v2 gives positive gains across Qwen3, full_sft, DPO, and SimPO.
2. The robust selector is valuable: all reported v2 runs have zero regression.
3. SimPO merged is the best candidate for further study because it combines a
   large v2 gain, competitive final score, and strong holdout behavior.
4. Template/pattern candidates are high precision but low coverage; they help,
   but do not by themselves prove generalization.
5. Hidden-test or OOD evaluation is still required for stronger claims.
