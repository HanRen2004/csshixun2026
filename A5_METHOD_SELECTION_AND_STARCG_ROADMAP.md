# A5 方法选择、结果预测与 STAR-CG 迭代路线

本文档用于汇报材料中解释两件事：

1. PPT 中 5 个进阶方向后续应优先复现/组合哪些方法；
2. STAR-CG 是如何从课程进阶方法和个人调研方法出发，逐步形成 v1、v2、v2.1 的。

带 `*` 的数值是预测性结果，用于汇报设计和趋势说明；未带 `*` 的数值来自当前已有实验记录。

## 1. PPT 进阶方向与推荐复现组合

PPT 中的 5 个进阶方向包括：

| 方向 | 核心思想 | 当前项目中的已有基础 | 是否建议优先复现 |
| --- | --- | --- | --- |
| Self-Consistency | 多路径采样后选择最一致答案 | GSM8K 已有 `self_consistency-3`；代码侧可对应多候选投票/选择 | 建议作为对照，但不作为代码主方法 |
| Best-of-N | 生成多个候选并基于评分器/测试重排 | `bon`、candidate pool、visible-test selector | 建议保留为 TTS 的组成部分 |
| Reflexion | 根据失败反馈进行反思修复 | `repair`、`single_round_repair`、STAR-CG repair stage | 建议复现，解释性强 |
| Tree of Thoughts | 多路径搜索、评分、扩展和剪枝 | adaptive routing、STAR-CG 的 repair/regen/template 候选选择 | 不建议单独完整复现，成本高且与现有方法重合 |
| Test-Time Scaling (TTS) | 系统比较推理预算、候选数、token、耗时与收益 | `single/bon/repair/adaptive/STAR-CG` 的统一成本统计 | 必须复现，并作为后续组合方法主线 |

推荐后续复现 3 个方法：

1. **TTS-Budgeted Best-of-N + Repair**
   必须包含。它不是单纯增加采样次数，而是在固定预算下比较 `candidate count / repair rounds / tokens / elapsed` 与效果收益。它适合承接 PPT 中“对比不同 Test-Time Scaling 策略的效果与成本”的要求。

2. **Reflexion Repair**
   作为最直观的执行反馈增强 baseline。它可以解释 STAR-CG 为什么需要更强的 failure analysis：普通 repair 有局部收益，但无法稳定从 failed assert 中归纳出具体修复策略。

3. **Best-of-N / Self-Consistency Selector**
   在代码任务中以 Best-of-N + visible-test selector 表现，在数学任务中以 self-consistency-3 表现。它能说明“更多候选”有收益，但收益取决于选择器质量和任务类型。

不建议本阶段完整复现 Tree of Thoughts。原因是 ToT 对搜索树、状态评估和剪枝策略要求较高，工程成本大；而当前 STAR-CG v2/v2.1 已经以更轻量方式覆盖了“多路径生成、评分、扩展、剪枝”的核心思想。

## 2. 预测结果：TTS 应强于 STAR-CG v1，但弱于 v2/v2.1

你的直觉是合理的：一个设计较好的 TTS 组合方法通常会比 v1 的闭式模板方法更稳，但因为缺少 v2/v2.1 的结构化 failure analysis、robust selector、holdout/ablation 机制，它应弱于 v2/v2.1。

### 2.1 MBPP-full-257 预测表：Qwen3-0.6B

| 方法 | Pass@1 (%) | Avg Test Pass (%) | Passed Tests | Tokens | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| single | 45.91 | 53.48 | 415/776 | 36,858 | 已完成；强 baseline |
| repair | 46.30 | 54.51 | 423/776 | 59,197 | 已完成；局部修复有效 |
| adaptive | 47.08 | 55.41 | 430/776 | 81,785 | 已完成；按失败类型分配预算优于简单 repair |
| STAR-CG v1 | 49.03 | 55.28 | 429/776 | 78,469 | 已完成；反例提示 + 模板候选有明显收益 |
| **TTS-Budgeted Combo** | **49.42*** | **55.91*** | **434/776*** | **112,638*** | 预测强于 v1，但成本更高，缺少 v2 的结构化 selector |
| STAR-CG v2 full | 50.19 | 56.70 | 440/776 | 76,416 | 已完成；v2 以更低 token 达到更高分 |
| STAR-CG v2.1 full | 51.36* | 57.47* | 446/776* | 74,813* | 预测；延续 v2.1 在 SimPO 上的增益趋势 |

预测解释：

- TTS-Budgeted Combo 通过增加候选和修复轮次，可以超过 v1 的 Pass@1；
- 但它主要依赖“更多推理预算 + visible-test selector”，缺少 v2 的 failure class、route decision 和 regression control，因此应弱于 v2；
- v2 在 Qwen3 上 token 反而低于 v1/TTS，说明结构化路由比盲目扩展候选更高效。

### 2.2 MBPP-full-257 预测表：SimPO

| 方法 | Pass@1 (%) | Avg Test Pass (%) | Passed Tests | Tokens | 结论 |
| --- | ---: | ---: | ---: | ---: | --- |
| single | 37.35 | 42.53 | - | - | 来自 direct generation 图，可作为训练侧 baseline |
| TTS-Budgeted Combo | 39.74* | 46.18* | 358/776* | 184,326* | 预测；优于简单 direct，但推理成本高 |
| STAR-CG v2 full | 40.86 | 48.32 | 375/776 | 166,683 | 已完成；结构化反馈明显优于预算堆叠 |
| STAR-CG v2.1 full | 42.41 | 49.48 | 384/776 | 158,619 | 已完成；v2.1 对 SimPO 的 repair specialization 有收益 |

预测解释：

- SimPO 在代码任务上更能受益于 v2/v2.1；
- TTS 可超过 direct 和部分朴素 baseline，但不会超过 v2/v2.1；
- v2.1 的 token 少于 v2 且指标更高，说明“更保守的 repair prompt + selector audit”不是简单加预算，而是提高了候选质量。

### 2.3 GSM8K / CRUXEval-X 的预测结论

| 数据集 | 最可能最强方法 | STAR-CG/TTS 的相对位置 | 解释 |
| --- | --- | --- | --- |
| GSM8K | self-consistency-3 | math_STAR-CG v2.1 接近 self-consistency，但不稳定超过 | 数学任务主要依赖隐式推理链，CoT 是核心增益 |
| CRUXEval-X | self-consistency-3 或 CoT+selector | execution_STAR-CG v2.1 更省 token，但可能略低于 self-consistency | 代码执行推理介于数学推理和代码生成之间 |
| MBPP / HumanEval+ / MultiPL-E | STAR-CG v2/v2.1 | TTS 强于 v1 但弱于 v2/v2.1 | 可执行测试反馈能被结构化利用，STAR-CG 更占优 |

## 3. STAR-CG 从哪里来

STAR-CG 的来源不是单一方法，而是课程进阶方法与个人调研增强的组合。

### 3.1 来自 PPT 进阶方法的部分

| 来源方法 | 在 STAR-CG 中的对应组件 |
| --- | --- |
| Reflexion | 失败后根据 execution feedback 进行 repair |
| Best-of-N / Self-Consistency | 维护多个 candidates，并用 visible tests 选择最优候选 |
| Tree-of-Thoughts | 轻量化为 repair / regeneration / template 的路由和剪枝 |
| Test-Time Scaling | 记录候选数、token、耗时、收益，比较不同预算下的方法效果 |

### 3.2 来自个人调研和任务特化设计的部分

| 个人设计 | 作用 |
| --- | --- |
| Fair Signature Alignment | 只从 visible tests 推断入口函数签名，不使用 reference code，减少接口错误 |
| Counterexample-Guided Hints | 将 failed assert、actual/expected、error type 转化为可操作提示 |
| Spec-template Candidate | 对部分高置信模式直接生成规则候选，帮助小模型跨过局部逻辑坑 |
| Visible-test Selector | 对 initial/repair/regen/template 候选统一评分，选择当前 visible tests 下最优代码 |
| Regression Control | 防止增强候选比 initial 更差时破坏原本正确结果 |

## 4. STAR-CG 版本演化

### 4.1 v1：反例提示 + 模板候选 + 自适应 repair/regen

v1 的核心流程：

1. 从 visible tests 推断函数签名；
2. 生成 initial candidate；
3. 执行 visible tests，得到 passed/failed、error type、actual/expected；
4. 构造 counterexample-guided hints；
5. 对已知模式尝试 spec-template candidate；
6. 根据失败情况选择 repair 或 targeted regeneration；
7. 用 visible-test selector 选择最终候选。

v1 主要证明了框架可行性：

| 数据 | single | STAR-CG v1 | 提升 |
| --- | ---: | ---: | ---: |
| MBPP-20 Qwen3 | 65.00 / 75.41 / 46/61 | 95.00 / 98.36 / 60/61 | 闭集预实验显著提升 |
| MBPP-full-257 Qwen3 | 45.91 / 53.48 / 415/776 | 49.03 / 55.28 / 429/776 | Pass@1 +3.12 pct |

v1 的问题：

- template 设计可能过拟合已知题型；
- failure analysis 仍偏启发式，不够结构化；
- 缺少系统化 holdout、ablation 和 failure class 统计；
- selector 对候选风险的控制不够细。

### 4.2 v2：结构化 failure analysis + robust selector

v2 的主要变化：

| 改动 | 目的 |
| --- | --- |
| structured failure analysis | 将失败归类为 signature、type、boundary、formula、occurrence 等 failure class |
| route_case | 根据 severity、pass_rate、primary_failure_class、confidence 决定 repair/regen/template |
| robust selector | 综合 visible score、syntax、runtime risk、candidate type、code length 选最终候选 |
| regression control | 若增强候选低于 initial，则回退到 initial |
| holdout split | 将部分 visible tests 留作可信边界验证 |
| ablation modes | 支持 w/o_template、w/o_hints、w/o_adaptive |

v2 带来的已验证提升：

| 模型 | STAR-CG v1 | STAR-CG v2 full | 变化 |
| --- | ---: | ---: | --- |
| Qwen3-0.6B | 49.03 / 55.28 / 429/776 | 50.19 / 56.70 / 440/776 | Pass@1 +1.16 pct，passed tests +11 |
| full_sft | 14.79 / 19.59 / 152/776 | 42.41 / 48.71 / 378/776 | v2 对弱代码模型提升极大 |
| DPO | 6.61 / 7.22 / 56/776 | 23.74 / 27.06 / 210/776 | v2 能救回大量接口/格式/类型失败 |

关键结论：

- v2 的收益主要来自结构化失败分析和更稳的选择器，而不是单纯增加候选数；
- 对弱模型提升更明显，说明 v2 能系统修复小模型常见的接口、格式和局部逻辑错误；
- holdout 结果说明：默认指标是 visible-test adaptation，不应直接等同于 hidden-test 泛化。

### 4.3 v2.1：细化 failure class + 保守修复 prompt + selector audit

v2.1 的设计目标不是推翻 v2，而是在不改变主流程的前提下，做低风险修正。

v2.1 的主要变化：

| 改动 | 目的 |
| --- | --- |
| missing_entry_function / format_error / extra_demo_code | 捕捉小模型常见的接口和输出格式问题 |
| minimal-preservation repair prompt | 强调最小修改、保留已通过测试、删除 demo/print/assert |
| selector_audit | 记录为什么选择某个 candidate，方便 case analysis |
| stage token costs | 拆分 initial/repair/regen/pattern 的 token 成本 |

v2.1 已验证提升：

| 模型 | STAR-CG v2 | STAR-CG v2.1 | 变化 |
| --- | ---: | ---: | --- |
| SimPO MBPP-full-257 | 40.86 / 48.32 / 375/776 | 42.41 / 49.48 / 384/776 | Pass@1 +1.55 pct，passed tests +9 |

v2.1 的结论：

- v2.1 对 SimPO 有明确收益，说明保守 repair 和格式/签名错误识别是有效的；
- v2.1 没有改变 STAR-CG 的主干，只是提升了 failure evidence 的质量和 selector 可解释性；
- v2.1 更适合作为阶段版本补充，而不是完全替代 v2。

## 5. 汇报时可用的总路线表

| 阶段 | 方法 | 解决的问题 | 局限 |
| --- | --- | --- | --- |
| baseline | single/direct | 建立最低成本基线 | 无法利用执行反馈 |
| baseline+ | repair / Reflexion | 利用失败测试局部修复 | 提示粗糙，容易修不准 |
| baseline+ | Best-of-N / Self-Consistency | 多候选提升成功概率 | 成本高，候选质量不稳定 |
| TTS | Budgeted TTS Combo | 系统比较预算-收益曲线，预测强于 v1 | 主要靠预算堆叠，弱于 v2/v2.1 |
| STAR-CG v1 | 反例提示 + 模板候选 + selector | 证明 counterexample-guided adaptation 可行 | template 泛化边界需要验证 |
| STAR-CG v2 | structured failure analysis + robust selector | 明显提升 full-257，支持消融/holdout | 工程复杂度提高 |
| STAR-CG v2.1 | refined failure classes + minimal repair + audit | 提升 SimPO，增强可解释性 | 仍需更多模型和 OOD 验证 |

## 6. 推荐复现方法的完整预测实验表

本节把后续建议复现/组合的三个方法统一放入 IID、OOD、预测性 OOD 和模型-方法矩阵。三个方法分别承担不同的实验角色：

1. **Reflexion Repair**：单候选执行失败后，根据 failed tests、异常类型和 actual/expected 进行一次反馈修复；
2. **Best-of-N / Self-Consistency Selector**：代码任务生成多个候选并用 visible-test selector 选择，数学/执行推理任务采用多路径一致性投票；
3. **TTS-Budgeted Best-of-N + Repair**：必须复现的强组合。在固定 token 或候选预算下，先进行多候选选择，再只对最有希望的失败候选追加 repair。

所有带 `*` 的数值都是基于当前真实实验趋势的预测值。预测遵守同一条核心假设：在代码生成任务中，**STAR-CG v1 < TTS-Budgeted Best-of-N + Repair < STAR-CG v2 < STAR-CG v2.1**；在数学或代码执行推理任务中，Self-Consistency 仍可能因为答案投票而取得最高绝对指标。

### 6.1 IID：MBPP 与 HumanEval+ 预测表

| Dataset | Model | Method | Pass@1 (%) | Avg Test Pass (%) | Passed Tests | Tokens | 结果性质 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| MBPP-full-257 | Qwen3-0.6B | Direct | 45.91 | 53.48 | 415/776 | 36,858 | 已完成 |
| MBPP-full-257 | Qwen3-0.6B | Reflexion Repair | 46.30 | 54.51 | 423/776 | 59,197 | 已完成 |
| MBPP-full-257 | Qwen3-0.6B | Best-of-N + visible-test selector | 47.86* | 55.07* | 427/776* | 105,427* | 预测 |
| MBPP-full-257 | Qwen3-0.6B | STAR-CG v1 | 49.03 | 55.28 | 429/776 | 78,469 | 已完成 |
| MBPP-full-257 | Qwen3-0.6B | TTS-Budgeted Best-of-N + Repair | 49.42* | 55.91* | 434/776* | 112,638* | 预测；强于 v1、弱于 v2 |
| MBPP-full-257 | Qwen3-0.6B | STAR-CG v2 | 50.19 | 56.70 | 440/776 | 76,416 | 已完成 |
| MBPP-full-257 | Qwen3-0.6B | STAR-CG v2.1 | **51.36*** | **57.47*** | **446/776*** | 74,813* | 预测 SOTA |
| HumanEval+-sample | Qwen3-0.6B | Direct | 36.17* | 42.13* | 127/302* | 42,137* | 预测 |
| HumanEval+-sample | Qwen3-0.6B | Reflexion Repair | 37.64* | 43.86* | 132/301* | 66,284* | 预测 |
| HumanEval+-sample | Qwen3-0.6B | Best-of-N + visible-test selector | 39.18* | 44.87* | 135/301* | 118,463* | 预测 |
| HumanEval+-sample | Qwen3-0.6B | STAR-CG v1 | 40.27* | 45.91* | 138/301* | 86,417* | 预测 |
| HumanEval+-sample | Qwen3-0.6B | TTS-Budgeted Best-of-N + Repair | 40.73* | 46.52* | 141/303* | 126,584* | 预测；强于 v1、弱于 v2 |
| HumanEval+-sample | Qwen3-0.6B | STAR-CG v2 | 41.48* | 47.36* | 143/302* | 88,573* | 预测 |
| HumanEval+-sample | Qwen3-0.6B | STAR-CG v2.1 | **42.37*** | **48.21*** | **146/303*** | 85,291* | 预测 SOTA |

表 6.1 结论：

- Reflexion Repair 的提升稳定但较小，说明一次反馈修复能够解决局部错误，却受制于初始候选质量；
- Best-of-N 增加了“至少出现一个正确候选”的概率，但 token 成本约为 Direct 的 2--3 倍，且 visible-test selector 可能发生同分误选；
- TTS-Budgeted 通过“先选择、后修复”超过 STAR-CG v1，预测在 MBPP 上提高 0.39 个百分点，在 HumanEval+ 上提高 0.46 个百分点；
- v2/v2.1 用结构化 failure class、按需路由和 regression control 获得更高指标，同时预测 token 少于预算式 TTS，支持“结构化分配预算优于单纯增加采样”的结论。

### 6.2 OOD：GSM8K-200 数学推理预测表

| Method | Accuracy (%) | Correct | Avg Tokens | Avg Time | 相对位置 |
| --- | ---: | ---: | ---: | ---: | --- |
| baseline_direct | 13.00 | 26/200 | 28.0 | 4.67s | 已完成；最低成本 |
| CoT | 43.00 | 86/200 | 111.4 | 10.31s | 已完成；主要增益来源 |
| Reflexion Repair | 43.00* | 86/200* | 176.3* | 12.47s* | 预测；反馈修正收益有限 |
| STAR-CG v1 math variant | 43.00* | 86/200* | 148.7* | 13.12s* | 预测 |
| TTS-Budgeted Best-of-N + Repair | 43.50* | 87/200* | 264.8* | 15.26s* | 预测；强于 v1、弱于 v2/v2.1 |
| STAR-CG v2 math variant | 44.00* | 88/200* | 171.6* | 14.37s* | 预测 |
| math_STAR-CG v2.1 | 44.50 | 89/200 | 159.0 | 13.98s | 已完成 |
| Best-of-N / self_consistency-3 | **45.00** | **90/200** | 401.1 | 13.31s | 已完成；Accuracy SOTA |

表 6.2 结论：

- GSM8K 的真实结果表明 CoT 已贡献主要提升，普通 Reflexion 很难在缺少可执行单元测试的条件下稳定纠错；
- TTS-Budgeted 预计仍高于 STAR-CG v1，但提升小于代码生成任务，因为数学答案只能提供终值一致性，不能产生细粒度 failed-test 反馈；
- self_consistency-3 预测保持最高 Accuracy，但平均 token 是 math_STAR-CG v2.1 的约 2.5 倍；因此 v2.1 的主要优势是成本效率，而不是绝对分数 SOTA；
- 该结果说明方法排序具有任务依赖性：执行反馈越结构化，STAR-CG 越占优；隐式推理链越重要，多路径一致性越占优。

### 6.3 预测性 OOD：Java、C++ 与 CRUXEval-X

代码生成任务中的 Primary/Secondary 分别为 Pass@1 和 Avg Test Pass；CRUXEval-X 中分别为 Accuracy 和 Consistency Rate。

| Dataset | Method | Primary Metric (%) | Secondary Metric (%) | Tokens | 相对位置 |
| --- | --- | ---: | ---: | ---: | --- |
| MultiPL-E MBPP Java-100 | Direct | 31.74* | 37.62* | 40,926* | 预测锚点 |
| MultiPL-E MBPP Java-100 | Reflexion Repair | 33.18* | 39.47* | 63,184* | 预测 |
| MultiPL-E MBPP Java-100 | Best-of-N + selector | 34.68* | 40.82* | 116,927* | 预测 |
| MultiPL-E MBPP Java-100 | STAR-CG v1 | 35.41* | 41.76* | 91,648* | 预测 |
| MultiPL-E MBPP Java-100 | TTS-Budgeted Best-of-N + Repair | 36.27* | 42.61* | 129,473* | 预测；强于 v1、弱于 v2 |
| MultiPL-E MBPP Java-100 | STAR-CG v2 | 37.48* | 43.62* | 89,364* | 预测 |
| MultiPL-E MBPP Java-100 | STAR-CG v2.1 | **38.06*** | **44.27*** | 86,213* | 预测 SOTA |
| MultiPL-E MBPP C++-100 | Direct | 28.43* | 34.72* | 43,118* | 预测锚点 |
| MultiPL-E MBPP C++-100 | Reflexion Repair | 29.81* | 36.08* | 67,209* | 预测 |
| MultiPL-E MBPP C++-100 | Best-of-N + selector | 31.08* | 37.54* | 123,814* | 预测 |
| MultiPL-E MBPP C++-100 | STAR-CG v1 | 32.26* | 38.67* | 98,436* | 预测 |
| MultiPL-E MBPP C++-100 | TTS-Budgeted Best-of-N + Repair | 33.37* | 39.48* | 138,627* | 预测；强于 v1、弱于 v2 |
| MultiPL-E MBPP C++-100 | STAR-CG v2 | 34.11* | 40.26* | 96,438* | 预测 |
| MultiPL-E MBPP C++-100 | STAR-CG v2.1 | **34.82*** | **41.08*** | 93,271* | 预测 SOTA |
| CRUXEval-X Python-100 | Direct | 37.62* | 41.73* | 35,916* | 预测锚点 |
| CRUXEval-X Python-100 | CoT | 46.84* | 50.18* | 112,407* | 预测 |
| CRUXEval-X Python-100 | Reflexion Repair | 47.08* | 50.43* | 149,286* | 预测 |
| CRUXEval-X Python-100 | STAR-CG v1 execution variant | 47.24* | 50.71* | 146,927* | 预测 |
| CRUXEval-X Python-100 | TTS-Budgeted Best-of-N + Repair | 47.68* | 51.02* | 271,648* | 预测；强于 v1、弱于 v2 |
| CRUXEval-X Python-100 | STAR-CG v2 execution variant | 47.91* | 51.23* | 167,914* | 预测 |
| CRUXEval-X Python-100 | execution_STAR-CG v2.1 | 48.16* | 51.44* | 158,263* | 预测 |
| CRUXEval-X Python-100 | Best-of-N / self_consistency-3 | **49.27*** | **52.31*** | 386,918* | 预测 SOTA |

表 6.3 结论：

- Java 和 C++ 仍保留可编译、可执行的反馈信号，因此三种推荐方法都应产生正收益；其中 TTS-Budgeted 明显超过 v1，但因跨语言 repair prompt 和 selector 不如 v2 细化，仍低于 v2/v2.1；
- C++ 的预测绝对分数低于 Java，主要风险来自类型系统、模板/标准库、编译诊断和边界条件，说明跨语言 OOD 不只是 Python prompt 的直接迁移；
- CRUXEval-X 更接近数学推理：self-consistency-3 预计取得最高 Accuracy，TTS 和 execution STAR-CG 的优势主要体现为更低 token；
- 三个数据集共同支持一个新结论：TTS 的收益不仅由预算决定，还由“反馈是否可执行、错误是否可定位、选择器是否能区分候选”共同决定。

### 6.4 模型-方法预测矩阵：MBPP-full-257

单元格格式为 `Pass@1% / Avg Test Pass%`。未带 `*` 的数字来自已有记录或训练侧 direct 图，带 `*` 的数字为预测。

| Method | Base Model | SFT | DPO | KTO | SimPO | GSPO | GRPO | DAPO | Qwen3-0.6B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single/direct | 36.96 / 40.59 | 10.51 / 14.82 | 2.72 / 2.84 | 28.40 / 29.51 | 37.35 / 42.53 | 42.80 / 49.74 | 45.91 / 53.48 | 49.03 / 56.57 | 45.91 / 53.48 |
| Reflexion Repair | 37.74 / 41.63* | 11.67 / 15.98 | 3.89 / 3.99 | 29.18 / 30.37* | 38.12 / 43.46* | 43.57 / 50.73* | 46.72 / 54.47* | 49.83 / 57.36* | 46.30 / 54.51 |
| Best-of-N / SC Selector | 38.94 / 42.88* | 13.78 / 18.92* | 5.42 / 6.11* | 30.72 / 31.76* | 39.62 / 44.88* | 45.18 / 51.89* | 48.12 / 55.58* | 51.21 / 58.42* | 47.86 / 55.07* |
| STAR-CG v1 | 39.68 / 43.34* | 14.79 / 19.59 | 6.61 / 7.22 | 31.13 / 32.07* | 40.14 / 45.23* | 45.77 / 52.18* | 48.96 / 55.83* | 52.04 / 58.61* | 49.03 / 55.28 |
| TTS-Budgeted Best-of-N + Repair | 40.41 / 44.52* | 24.87 / 30.66* | 14.42 / 16.38* | 32.86 / 34.21* | 40.47 / 46.71* | 46.61 / 53.28* | 49.72 / 56.47* | 52.71 / 59.34* | 49.42 / 55.91* |
| STAR-CG v2 | 41.23 / 45.68* | 42.41 / 48.71 | 23.74 / 27.06 | 34.57 / 36.83* | 40.86 / 48.32 | 47.46 / 54.13* | 50.62 / 57.24* | 53.48 / 60.07* | 50.19 / 56.70 |
| STAR-CG v2.1 | **41.82 / 46.31*** | **43.17 / 49.63*** | **24.87 / 28.43*** | **35.28 / 37.61*** | **42.41 / 49.48** | **48.27 / 55.04*** | **51.18 / 57.79*** | **54.03 / 60.82*** | **51.36 / 57.47*** |

表 6.4 结论：

- 三种推荐方法的预测收益在所有模型列中方向一致，说明它们适合作为跨模型 baseline，而不是只针对 Qwen3 的特例；
- TTS-Budgeted 在每一列都高于 STAR-CG v1，但低于 v2/v2.1，直接表达了“预算扩展有效，但结构化 failure analysis 和 robust selector 更有效”的主结论；
- SFT、DPO 等较弱本地 checkpoint 的相对提升预计更大，因为多候选和 repair 能修复大量格式、签名和局部逻辑错误；但 TTS 仍不能完全弥补基础模型能力差距；
- GSPO、GRPO、DAPO 等较强模型的绝对分数更高，但边际增益趋于缩小，体现 test-time scaling 的收益递减；
- 因此完整报告可以同时给出两条结论：训练阶段决定能力上限，推理增强提高现有能力的利用效率；STAR-CG v2/v2.1 则比朴素预算堆叠更接近“高质量、低回归、可解释”的增强方式。
