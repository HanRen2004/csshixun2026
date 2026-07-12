# A5 推理增强阶段报告分析

本文整理当前 A5 模块的阶段性实验结论，重点比较 STAR-CG v1 与 STAR-CG v2，并给出后续验证路径。

## 1. 实验目标

A5 模块面向 MBPP 风格 Python 代码生成任务。当前工作不继续训练模型，而是在推理阶段使用 visible tests 提供的约束和执行反馈，尝试提升生成代码的可执行性和测试通过率。

主要方法包括：

- `single`：单次生成。
- `repair`：基于执行失败反馈进行修复。
- `adaptive`：根据失败情况路由到 repair 或 regeneration。
- `STAR-CG v1`：加入 counterexample-guided hints、template candidate 与 visible-test selector。
- `STAR-CG v2`：在 v1 基础上升级为结构化失败分析、泛化 hints、置信度路由、稳健 selector、holdout split 与 ablation 支持。

所有实验均遵循公平性边界：`reference code` 不进入 prompt、repair、routing、template/pattern candidate 或 candidate selection，只用于离线 token-F1 统计。

## 2. v1 结论：STAR-CG 有效，但 template 依赖明显

在 MBPP-20 预实验中，STAR-CG v1 从 single 的 `46/61` visible tests 提升到 `60/61`，表现非常强。但在 full-257 上，结果更保守，也更能反映方法边界。

### qwen2.5 full_sft, MBPP-full-257

| method | pass@1 | avg test pass | passed tests |
| --- | ---: | ---: | ---: |
| single | 0.1051 | 0.1482 | 115/776 |
| repair | 0.1167 | 0.1598 | 124/776 |
| adaptive | 0.1323 | 0.1804 | 140/776 |
| STAR-CG v1 | 0.1479 | 0.1959 | 152/776 |
| STAR-CG v1 no-template | 0.1167 | 0.1675 | 130/776 |

v1 的核心观察是：STAR-CG v1 优于 single/repair/adaptive，但 no-template 后明显下降。这说明 template/pattern candidate 对 v1 的收益贡献很大，也支持 proposal 附录 B 中关于泛化边界的担心：template 对闭集任务模式很有效，但不能直接证明 hidden/OOD 泛化。

## 3. v2 设计定位：从模板增强转向稳健 test-time control

STAR-CG v2 的目标不是继续增加模板数量，而是让推理增强过程更可解释、更稳健、更可消融。

v2 的关键变化：

- Structured Failure Analyzer：把失败归类为 syntax、signature、type、assertion、formula、occurrence handling、boundary 等类型。
- Generalized Counterexample-Guided Hints：区分 general hints 和 task-specific hints。
- Confidence-aware Adaptive Routing：按 pass rate、failure class 与 pattern confidence 路由到 repair、regen 或 pattern candidate。
- Pattern Candidate Generator：模板只是候选池中的一个候选，不直接成为最终答案。
- Robust Test-Based Selector：以 visible score 为主，同时执行 syntax、runtime、regression control 与简单复杂度惩罚。
- Optional Visible-Holdout Split：将一条 visible test 留出，仅用于最终报告。

## 4. v2 full-257 总体结果

| model | initial pass@1 | final pass@1 | delta | initial avg | final avg | passed tests | improved | regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.4786 | 0.5019 | +0.0233 | 0.5387 | 0.5670 | 418 -> 440 | 10 | 0 |
| qwen2.5 full_sft | 0.3813 | 0.4241 | +0.0428 | 0.4420 | 0.4871 | 343 -> 378 | 13 | 0 |
| qwen2.5 DPO merged | 0.0661 | 0.2374 | +0.1712 | 0.0722 | 0.2706 | 56 -> 210 | 58 | 0 |
| qwen2.5 SimPO merged | 0.2335 | 0.4086 | +0.1751 | 0.2758 | 0.4832 | 214 -> 375 | 61 | 0 |

主要结论：

1. v2 在四个模型上都带来正收益。
2. 所有 v2 full 实验均为 `regression_count = 0`，说明 robust selector 的防回退机制有效。
3. Qwen3-0.6B 初始能力最强，v2 边际收益较小，但最终 pass@1 最高。
4. SimPO merged 是最值得重点展示的 qwen2.5 微调模型：提升大、最终分数接近 full_sft、运行成本较低。
5. DPO merged 相对提升大，但初始质量低、最终绝对分数仍低，并且生成 token 成本最高。

## 5. Holdout 验证：SimPO 的收益较稳定

holdout 实验使用 `last_holdout`：每题最后一条 visible test 不参与 adaptation、hints、repair、regeneration 或 selection，只用于最终统计。

| model | final adaptation pass@1 | final adaptation avg | holdout pass rate | holdout tests | improved | regression |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-0.6B | 0.5058 | 0.5511 | 0.5175 | 133/257 | 9 | 0 |
| qwen2.5 SimPO merged | 0.4202 | 0.4663 | 0.4669 | 120/257 | 56 | 0 |
| qwen2.5 SimPO merged, first-holdout | 0.3891 | 0.4220 | 0.4202 | 108/257 | 37 | 0 |
| qwen2.5 full_sft | 0.4241 | 0.4721 | 0.4475 | 115/257 | 5 | 0 |

SimPO 的 holdout pass rate `0.4669` 与 adaptation avg `0.4663` 几乎一致，说明其提升并不明显依赖于适配测试的过拟合。full_sft 的 adaptation pass@1 略高，但 holdout pass rate 低于 SimPO。

补充的 SimPO `first_holdout` 结果为：adaptation pass@1 `0.3891`、adaptation avg `0.4220`、holdout pass rate `0.4202`。它低于 `last_holdout`，说明不同留出位置的测试难度可能不同；但 holdout 与 adaptation avg 仍然接近，继续支持“收益不是明显只贴合 adaptation tests”的判断。

需要强调的是：这里的 holdout 仍来自 visible tests，并不是隐藏测试。因此它只能作为过拟合风险的缓解验证，不能替代 hidden-test 或 OOD 评估。

## 6. Ablation：adaptive routing 是 SimPO 上的关键组件

### qwen2.5 SimPO merged

| mode | pass@1 | avg test pass | passed tasks | passed tests | regression |
| --- | ---: | ---: | ---: | ---: | ---: |
| full | 0.4086 | 0.4832 | 105 | 375/776 | 0 |
| w/o_template | 0.3969 | 0.4742 | 102 | 368/776 | 0 |
| w/o_hints | 0.3930 | 0.4536 | 101 | 352/776 | 0 |
| w/o_adaptive | 0.3385 | 0.3943 | 87 | 306/776 | 0 |

解释：

- 去掉 adaptive 后下降最大，说明 v2 的核心收益来自失败类型驱动的动作选择，而不是简单多生成。
- 去掉 hints 后也明显下降，说明结构化 counterexample hints 对 SimPO 有实质贡献。
- 去掉 template 后只小幅下降，说明 v2 相比 v1 更不依赖模板。
- 所有 ablation 仍然保持 0 regression，selector 稳定性较好。

## 7. 总体结论

当前结果支持以下报告叙事：

1. v1 证明了 STAR-CG 的有效性，但 template 依赖明显，泛化边界需要谨慎。
2. v2 针对 v1 的可信边界问题，将方法从 template-heavy 的闭集增强升级为结构化、可解释、可消融的 test-time reasoning pipeline。
3. v2 在 Qwen3、full_sft、DPO、SimPO 上均有提升，且没有回退。
4. SimPO merged 是 v2 最值得重点展示的模型：full 提升大，holdout 稳定，ablation 能清晰显示 adaptive/hints/template 的贡献层次。
5. 当前实验仍主要是 visible-test adaptation。后续若要做更强结论，应继续推进 first-holdout、leave-one-out、hidden tests 或 OOD task set。

## 8. 下一步

短期建议：

1. 跑 SimPO `first_holdout`，验证 `last_holdout` 结论是否稳定。
2. 增加 case analysis，统计 improved/not improved 的 failure class、final candidate type、route actions、template/hints/regen 贡献。
3. 在完成 case analysis 后，再决定是否进入 v2.1，不急于继续堆新逻辑。

## 9. Case Analysis 初步结论

已新增 `scripts/analyze_a5_v2_cases.py`，并对 Qwen3 full、SimPO full、SimPO last-holdout 与 SimPO ablation-full 的 `cases.jsonl` 做了统计。输出位于：

```text
tts/outputs/a5_v2_case_analysis/a5_v2_case_analysis.md
tts/outputs/a5_v2_case_analysis/a5_v2_case_analysis.json
```

### SimPO full 的 improved cases

SimPO full 中共有 `61` 个 improved cases，主要失败类型为：

| failure class | improved count |
| --- | ---: |
| syntax_error | 32 |
| signature_mismatch | 8 |
| boundary_error | 6 |
| runtime_error | 3 |
| assertion_error | 3 |

最终被选中的候选类型为：

| selected candidate type | improved count |
| --- | ---: |
| targeted_regeneration | 39 |
| minimal_repair | 17 |
| pattern_candidate | 4 |
| hint_guided_repair | 1 |

按 passed-test delta 统计，SimPO full 的主要贡献来自：

| selected candidate type | passed-test delta |
| --- | ---: |
| targeted_regeneration | +100 |
| minimal_repair | +47 |
| pattern_candidate | +12 |
| hint_guided_repair | +2 |

这说明 SimPO 上 v2 的收益主要不是 template，而是 structured failure routing 后触发的 regeneration 与 minimal repair。template 仍然高精度，但覆盖很低。

### SimPO first-holdout 的 improved cases

SimPO `first_holdout` 共有 `37` 个 improved cases，主要失败类型仍集中在 syntax 和 signature：

| failure class | improved count |
| --- | ---: |
| syntax_error | 20 |
| signature_mismatch | 6 |
| boundary_error | 3 |
| assertion_error | 3 |
| wrong_formula | 2 |

最终被选中的候选类型为：

| selected candidate type | improved count |
| --- | ---: |
| targeted_regeneration | 17 |
| minimal_repair | 17 |
| pattern_candidate | 3 |

按 passed-test delta 统计：

| selected candidate type | passed-test delta |
| --- | ---: |
| targeted_regeneration | +33 |
| minimal_repair | +32 |
| pattern_candidate | +5 |

first-holdout 与 last-holdout 在绝对分数上不同，但贡献结构一致：主要来自 regeneration 和 minimal repair，template 贡献小而稳定。

### Qwen3 full 的 improved cases

Qwen3 full 只有 `10` 个 improved cases，候选贡献更分散：

| selected candidate type | improved count |
| --- | ---: |
| targeted_regeneration | 4 |
| pattern_candidate | 3 |
| hint_guided_repair | 3 |

这与 Qwen3 初始能力更强、v2 边际收益较小的总体结果一致。

### 与 ablation 的对应关系

case analysis 与 ablation 互相印证：

- SimPO `w/o_adaptive` 从 `105` passed tasks 降到 `87`，因为大量改进来自 adaptive routing 触发的 regen/repair。
- SimPO `w/o_template` 只从 `105` 降到 `102`，对应 case analysis 中 pattern candidate 只选中了 `4` 个 improved cases。
- SimPO `w/o_hints` 从 `105` 降到 `101`，说明 hints 对 repair/regen 的质量有帮助，但不是唯一来源。

因此，v2 的主结论应表述为：**模板不是核心解释变量；结构化失败识别、路由、修复/重生成和防回退 selector 的组合才是主要收益来源。**

## 10. STAR-CG v2.1 实验结果

v2.1 是在 v2 基础上的保守实验分支，不改变整体路线，只加入三类诊断增强：更细的失败类别、minimal-preservation repair prompt、selector audit 与阶段 token 统计。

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

结论上，v2.1 在 SimPO full-257 上比 v2 多通过 4 个任务、9 个 visible tests，并保持 regression=0。这个提升幅度不算巨大，但方向干净，说明更细失败分类和更克制的 repair prompt 是有效的。

### v2.1 case analysis

case analysis 中共有 257 个带 selector audit 的样例。主要 refined failure labels 为 `extra_demo_code = 62`、`missing_entry_function = 18`。最终候选来源如下：

| selected type | cases | improved cases | passed-test delta |
| --- | ---: | ---: | ---: |
| initial | 163 | 0 | 0 |
| targeted_regeneration | 61 | 39 | +104 |
| minimal_repair | 25 | 18 | +49 |
| pattern_candidate | 4 | 4 | +12 |
| hint_guided_repair | 4 | 3 | +5 |

主要改进失败类别包括 `syntax_error` 27 个、`missing_entry_function` 11 个、`extra_demo_code` 8 个、`boundary_error` 5 个、`assertion_error` 4 个。由此看，v2.1 的收益主要来自 targeted regeneration 和 minimal repair 对具体错误形态的修复，而 template/pattern candidate 依旧是低覆盖、高精度的补充项。
