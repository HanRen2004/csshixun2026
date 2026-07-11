# A5 Proposal Asset Index

This file lists generated figures and diagram sources for `A5_proposal_final_draft.md`.

## Result Figures

| Figure | Path | Meaning |
|---|---|---|
| pass@1 comparison | `figures/a5_pass_at_1_comparison.png` | Compares v3/v4/single/BoN/repair/adaptive/STAR-CG on 20-sample closed-set pretest |
| passed tests comparison | `figures/a5_passed_tests_comparison.png` | Compares visible-test pass counts out of 61 |
| cost effectiveness | `figures/a5_cost_effectiveness.png` | Shows total candidates scored vs passed tests |
| token cost effectiveness | `figures/a5_token_cost_effectiveness.png` | Shows generated tokens vs passed tests |
| STAR-CG delta | `figures/a5_star_cg_delta.png` | Shows STAR-CG initial-to-final improvement |
| avg test pass rate comparison | `figures/a5_avg_test_pass_rate_comparison.png` | Compares average visible-test pass rate |

## Diagram Sources

| Diagram | Mermaid source | Rendered output if mmdc exists |
|---|---|---|
| three-stage pipeline | `diagrams/a5_three_stage_pipeline.mmd` | `diagrams/a5_three_stage_pipeline.svg` |
| adaptive pipeline | `diagrams/a5_adaptive_pipeline.mmd` | `diagrams/a5_adaptive_pipeline.svg` |
| STAR-CG pipeline | `diagrams/a5_star_cg_pipeline.mmd` | `diagrams/a5_star_cg_pipeline.svg` |
| STAR-CG risk boundary | `diagrams/a5_star_cg_risk_boundary.mmd` | `diagrams/a5_star_cg_risk_boundary.svg` |
| validation plan | `diagrams/a5_validation_plan.mmd` | `diagrams/a5_validation_plan.svg` |

## Markdown Insert Snippets

```markdown
![A5 pass@1 comparison](figures/a5_pass_at_1_comparison.png)

![A5 passed tests comparison](figures/a5_passed_tests_comparison.png)

![A5 cost-effectiveness](figures/a5_cost_effectiveness.png)

![STAR-CG improvement](figures/a5_star_cg_delta.png)
```

For Mermaid diagrams, either paste the `.mmd` content into a Markdown Mermaid code block or render SVG/PNG and insert:

```markdown
![STAR-CG pipeline](diagrams/a5_star_cg_pipeline.svg)
```

## Re-run

```bash
cd /home/assignment
bash run_a5_proposal_assets.sh
```
