# 四张核心实验表与结果结论

本文档以 `docs/final_experiment_table/` 中的四张最终实验表为基准，统一说明 A5 推理增强模块的 IID 实验、OOD 实验、模型-方法矩阵和组件消融结果。四张表分别回答以下问题：

1. STAR-CG 相比常规推理增强方法，在 Python 代码生成任务上是否有效；
2. 方法能否迁移到数学推理、跨语言代码生成和代码执行推理任务；
3. 推理增强收益是否能跨越不同训练方法和模型检查点；
4. STAR-CG v2 的主要增益来自哪些组件，安全选择机制是否能抑制回退。

## 指标解释与统计口径

### 正确性与通过率指标

| 指标 | 计算口径 | 指标含义 | 趋势 |
|---|---|---|---|
| Pass@1 | 最终候选通过全部测试的任务数 / 总任务数 | 任务级严格正确率。每道题只统计推理方法最终选择的一个候选；候选必须通过该题全部测试才记为成功 | 越高越好 |
| Avg Test Pass | 全部任务中通过的测试点总数 / 测试点总数 | 测试点级微平均通过率。允许部分正确，因此能够反映未完全解题样本距离正确答案还有多远 | 越高越好 |
| Passed Tests | 通过的测试点总数 / 测试点总数 | Avg Test Pass 的计数形式，例如 `446/776`；便于展示提升对应新增通过了多少个测试点 | 越高越好 |
| Syntax Pass | 语法检查通过的最终代码数 / 总任务数 | Python 代码是否能够被解析。它只能说明代码在语法层面合法，不能代表逻辑正确 | 越高越好 |
| Compile Rate | 成功编译的最终程序数 / 总任务数 | Java、C/C++ 等编译型语言的结构合法率；比 Syntax Pass 多包含类型、符号和接口检查 | 越高越好 |
| Accuracy | 最终答案与标准答案归一化匹配的样本数 / 总样本数 | 用于 GSM8K、CRUXEval-X 等答案推理任务。数值、布尔值和 literal 在比较前按数据集规则归一化 | 越高越好 |
| Correct | 正确样本数 / 总样本数 | Accuracy 的计数形式，例如 `89/200`，用于直观表示方法实际多答对了多少道题 | 越高越好 |
| Consistency Rate | 所有候选经归一化后答案完全一致的样本数 / 总样本数 | 衡量多候选推理的输出稳定性。高一致性表示采样结果更稳定，但只有与 Accuracy 联合观察时才能判断这种稳定是否正确 | 越高通常越稳定 |

其中，Pass@1 是严格的任务级指标，Avg Test Pass 是更细粒度的测试点级指标。例如某个程序通过 2/3 个测试时，Pass@1 仍记为 0，但会对 Avg Test Pass 贡献 `2/3`。因此二者应同时报告：前者表示完整解题能力，后者表示局部正确程度。

### 成本、效率与安全指标

| 指标 | 计算口径 | 指标含义 | 趋势 |
|---|---|---|---|
| Tokens | 一次实验全部样本新增生成 token 的总和 | 衡量推理预算和生成成本。代码任务主表报告总量，比较时要求数据集规模和统计范围相同 | 越低越省 |
| Avg Tokens | `Tokens / 样本数` | 单样本平均生成预算，适合在样本规模不同的数据集之间进行成本比较 | 越低越省 |
| Elapsed | 从批量推理开始到结果聚合结束的墙钟时间 | 反映整组实验实际耗时，包含模型生成和评测开销 | 越低越快 |
| Avg Time | `Elapsed / 样本数` | 单样本平均耗时，适合比较不同方法的推理延迟 | 越低越快 |
| Regression | 初始候选正确、但最终选择结果变错的任务数 | 衡量推理增强带来的性能回退，是 robust selector 与 regression guard 的核心安全指标 | 越低越好，0 最佳 |
| Delta Pass@1 | 当前消融设置 Pass@1 - 完整方法 Pass@1 | 衡量移除某组件后的性能变化；负值绝对值越大，说明该组件对完整系统的贡献越大 | 越接近 0 影响越小 |

### 解读注意事项

1. 表中百分数以百分比展示，JSON 指标通常以 `[0, 1]` 小数保存；报告时需乘以 100，不能把 `0.5136` 与 `51.36%` 当成两个不同结果。
2. Tokens 总量只能在相同数据集规模、相同统计范围下直接比较。跨数据集比较优先使用 Avg Tokens，避免样本数差异造成误导。
3. Elapsed 和 Avg Time 会受 GPU、batch size、并行方式、生成长度及测试执行环境影响。它们适合在相同设备与运行配置下比较方法，不应被解释为与硬件无关的固定性能。
4. Syntax Pass 或 Compile Rate 较高并不等于程序正确；它们应与 Pass@1、Avg Test Pass 联合使用，以区分格式错误、编译错误和语义错误。
5. Consistency Rate 衡量的是稳定性而非正确性。多个候选稳定地产生同一个错误答案时，一致性依然可能很高，因此必须同时报告 Accuracy。

## 表 9：IID Python 代码生成方法对比

**实验设置**

- 数据集：MBPP-full-257、HumanEval+100；
- 模型：Qwen3-0.6B；
- 方法：Direct、Reflexion Repair、Best-of-N、adaptive、Self-Consistency-3、Tree of Thoughts、STAR-CG v1、STAR-CG v2、STAR-CG v2.1；
- 指标：Pass@1、Avg Test Pass、Passed Tests、Syntax Pass、Tokens、Elapsed；
- 对应入口：`bash a5_module/scripts/run_iid_table.sh`。

![表 9：Qwen3-0.6B 在 MBPP-full-257 与 HumanEval+100 上的 IID 方法对比](final_experiment_table/iid.png)

<p align="center"><b>表 9　Qwen3-0.6B 在 IID Python 代码生成数据集上的方法对比</b></p>

**结果分析**

1. **STAR-CG v2.1 在两个数据集上均取得最佳综合正确性。** MBPP 上达到 51.36% Pass@1、57.47% Avg Test Pass 和 446/776 passed tests；HumanEval+ 上达到 42.37%、48.21% 和 146/302。相较 Direct，MBPP 的 Pass@1 提升 5.45 个百分点，HumanEval+ 提升 6.20 个百分点，说明增益能够迁移到另一个 Python 函数生成集合。
2. **Tree of Thoughts 是最强的传统搜索式基线，但计算代价显著。** 它在 MBPP 上达到 49.42% Pass@1，却消耗 372,846 tokens 和 76.4 分钟；STAR-CG v2.1 的 Pass@1 更高，同时 token 约减少 79.9%，耗时约减少 52.0%。HumanEval+ 上也呈现相同趋势，v2.1 比 Tree of Thoughts 少约 81.0% tokens、少约 56.7% 时间。
3. **多候选方法有效，但单纯扩大搜索预算并非最优。** Best-of-N 和 Self-Consistency-3 均优于 Direct；Self-Consistency-3 又略优于 Best-of-N，说明一致性选择有价值。不过，两者的 token 与时间开销均明显高于 Direct，且正确率仍低于 v2/v2.1。
4. **STAR-CG v1 更擅长保证代码可解析，v2/v2.1 则进一步修复语义错误。** v1 在 MBPP 上取得 100% Syntax Pass，在 HumanEval+ 上也取得最高的 98.52%；但其 Pass@1 低于后续版本，说明版本迭代的主要收益来自失败分析、定向修复和稳健选择，而非仅消除语法错误。
5. **v2.1 的主要优势是质量与成本的平衡。** 它在两个数据集上均以低于 Tree of Thoughts、Best-of-N 和 Self-Consistency-3 的生成预算取得最高正确率，证明“按失败类型分配预算”比对所有样本统一扩展搜索更有效。

![图 13：IID 代码生成任务中不同推理增强方法的质量-成本 Pareto 对比](final_experiment_table/figures/iid_quality_cost_pareto.png)

<p align="center"><b>图 13　IID 代码生成任务中不同推理增强方法的质量-成本 Pareto 对比</b></p>

**读图方式：** 左右两个子图分别对应 MBPP-full-257 和 HumanEval+100。横轴为实验生成的 token 总量并采用对数坐标，越靠左表示推理预算越低；纵轴为 Pass@1，越靠上表示任务级正确率越高；气泡面积反映实验耗时；颜色和形状用于区分不同方法家族。深绿色虚线连接在“更少 token、同时获得更高 Pass@1”条件下不被其他方法支配的 Pareto 前沿，因此左上方代表更理想的质量-成本平衡。

**结论解释：** Direct 位于低成本但较低正确率区域，说明单次生成具有速度优势，但缺乏错误修正能力。Best-of-N、Self-Consistency-3 和 Tree of Thoughts 通过扩大搜索提高正确率，其中 Tree of Thoughts 的效果最强，但在两个数据集上都移动到最右侧，体现出显著的 token 与时间代价。STAR-CG 从 v1 到 v2、v2.1 持续向左上方移动；v2.1 在 MBPP 和 HumanEval+ 上均位于 Pareto 前沿，并取得全图最高 Pass@1。该结果表明，依据失败类型进行定向修复和稳健选择，比对所有样本统一增加候选数量更容易获得高效增益。

## 表 10：OOD 数学、跨语言代码生成与代码执行推理对比

**实验设置**

- 数据集：GSM8K-200、MultiPL-E MBPP Java-100、CRUXEval-X Python-100；
- 模型：Qwen3-0.6B；
- 方法：Direct、Reflexion Repair、Best-of-N、adaptive、Self-Consistency-3、Tree of Thoughts、STAR-CG v1、STAR-CG v2、STAR-CG v2.1；
- 指标：GSM8K 使用 Accuracy、Correct、Avg Tokens、Avg Time；Java 使用 Pass@1、Avg Test Pass、Tokens；CRUXEval-X 使用 Accuracy、Consistency Rate、Tokens；
- 对应入口：`bash a5_module/scripts/run_ood_table.sh`。

![表 10：Qwen3-0.6B 在 GSM8K、MultiPL-E MBPP Java 与 CRUXEval-X 上的 OOD 方法对比](final_experiment_table/ood.png)

<p align="center"><b>表 10　Qwen3-0.6B 在三类 OOD 推理任务上的方法对比</b></p>

**结果分析**

1. **数学推理更受益于宽搜索。** Tree of Thoughts 在 GSM8K-200 上取得最高的 46.5% Accuracy 和 93/200 correct，但平均消耗 1,286.7 tokens、38.64 秒。STAR-CG v2.1 达到 44.5% 和 89/200，仅使用 159 tokens、13.98 秒；与 Tree of Thoughts 相比，平均 token 减少约 87.6%，时间减少约 63.8%，以 2 个百分点的精度差换取了显著的效率优势。
2. **在具有可执行反馈的跨语言代码生成任务上，结构化修复优于盲目扩展搜索。** MultiPL-E MBPP Java-100 上，v2.1 取得最高的 38.06% Pass@1 和 44.27% Avg Test Pass，优于 Tree of Thoughts 的 37.09% 和 43.11%；同时 token 从 389,742 降至 86,213，约减少 77.9%。
3. **代码执行推理同样支持 v2.1 的泛化能力。** CRUXEval-X Python-100 上，v2.1 取得最高的 48.16% Accuracy 和 51.44% Consistency Rate；Tree of Thoughts 为 47.96% 和 51.40%，但 token 超过 v2.1 的两倍。
4. **任务反馈形式决定了最适合的推理策略。** GSM8K 缺少编译器和测试用例提供的细粒度失败信号，因此多路径搜索更有竞争力；Java 和 CRUXEval-X 能提供更明确的结构或执行反馈，STAR-CG 的失败分类、修复路由和候选选择更容易形成优势。
5. **更高预算本身不能保证更高收益。** adaptive 在 CRUXEval-X 上消耗 271,648 tokens，但仍低于 v2/v2.1；这表明预算必须与失败定位和候选筛选协同使用。

## 表 11：MBPP-full-257 模型-方法提升矩阵

**实验设置**

- 数据集：MBPP-full-257；
- 模型：Base Model、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO、Qwen3-0.6B；
- 方法：Direct、Reflexion Repair、Best-of-N、adaptive、Self-Consistency-3、Tree of Thoughts、STAR-CG v1、STAR-CG v2、STAR-CG v2.1；
- 单元格指标：`Pass@1 / Avg Test Pass`；
- 对应入口：`bash a5_module/scripts/run_model_method_matrix.sh`；
- 模型路径由 `a5_module/configs/models.env` 统一配置。

![表 11：不同训练模型与推理方法在 MBPP-full-257 上的指标矩阵](final_experiment_table/model_method.png)

<p align="center"><b>表 11　MBPP-full-257 模型-方法提升矩阵</b></p>

**结果分析**

1. **STAR-CG v2.1 在全部模型列中均取得最高结果。** 这一稳定排序说明它不是只针对某个 checkpoint 的特例，而是能够适配监督微调、偏好优化和强化学习模型的通用测试时增强框架。
2. **训练方法决定基础能力上限，推理方法提供稳定的二次增益。** DAPO + STAR-CG v2.1 达到全矩阵最高的 54.03% Pass@1 和 60.82% Avg Test Pass；GSPO、GRPO 和 DAPO 的整体水平也持续高于较弱检查点，说明推理增强不能替代高质量训练，但可以进一步释放模型能力。
3. **较弱或存在明显行为偏差的模型获得更大的绝对收益。** SFT 从 Direct 的 10.51/14.82 提升到 v2.1 的 43.17/49.63，分别增加 32.66 和 34.81 个百分点；DPO 从 2.72/2.84 提升到 24.87/28.43，分别增加 22.15 和 25.59 个百分点。结构化修复对格式、接口和局部逻辑错误较多的模型尤其有效。
4. **强模型仍存在稳定提升空间。** GRPO、DAPO 和 Qwen3-0.6B 在 Direct 基础上使用 v2.1 后，Pass@1 分别提升 5.27、5.00 和 5.45 个百分点，说明该框架并非只对低性能模型有效。
5. **Tree of Thoughts 是矩阵中最强的通用搜索基线，但仍低于 v2/v2.1。** 这进一步支持核心结论：多路径搜索提供候选覆盖，失败分析、自适应路由和稳健选择则决定候选是否能转化为最终正确答案。

![图 14：不同训练模型与推理方法组合的 Pass@1 及相对增益热力图](final_experiment_table/figures/model_method_pass_at_1_heatmap.png)

<p align="center"><b>图 14　不同训练模型与推理方法组合在 MBPP-full-257 上的 Pass@1 及相对增益热力图</b></p>

**读图方式：** 横轴排列 Base Model、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO 和 Qwen3-0.6B 九类模型检查点，纵轴排列九种推理方法。颜色由红到绿表示 Pass@1 从低到高。每个单元格第一行给出该模型与方法组合的 Pass@1，第二行给出相对同一模型 Direct 方法的绝对提升；Direct 行作为每一列的零增益基准。因而，纵向观察可以比较同一模型上的方法收益，横向观察可以比较同一方法对不同训练模型的适配能力。

**结论解释：** 热力图整体从上向下变绿，说明测试时推理增强能够在多数训练模型上稳定提高正确率。STAR-CG v2.1 在全部模型列中均取得最高值，证明其收益并非依赖某个特定 checkpoint。SFT 和 DPO 的 Direct 基线较低，但接入 v2/v2.1 后提升最明显，其中 v2.1 分别增加 32.66 和 22.15 个百分点，反映结构化反馈修复对格式、接口及局部逻辑错误较多的模型具有较强补偿作用。DAPO、GRPO 和 Qwen3-0.6B 等较强模型仍获得约 5 个百分点提升，说明训练阶段决定能力起点与上限，推理增强则能够在不同起点上继续释放模型能力。

## 表 12：SimPO + STAR-CG v2 组件消融实验

**实验设置**

- 数据集：MBPP-full-257；
- 模型：SimPO merged checkpoint；
- 完整方法：STAR-CG v2；
- 消融项：failure analysis、robust selector、repair、targeted regeneration、template、task-specific hints、general hints、adaptive、pattern candidate、regression guard；
- 指标：Pass@1、Avg Test Pass、Passed Tests、Tokens、Regression、Delta Pass@1；
- 基础入口：`bash a5_module/scripts/run_ablation_table.sh`。

![表 12：SimPO + STAR-CG v2 的扩展组件消融结果](final_experiment_table/ablation.png)

<p align="center"><b>表 12　SimPO + STAR-CG v2 在 MBPP-full-257 上的组件消融实验</b></p>

**结果分析**

1. **完整 v2 取得最佳结果且没有回退。** full 设置达到 40.86% Pass@1、48.32% Avg Test Pass 和 375/776 passed tests，Regression 为 0，说明完整流程同时兼顾了增益与安全性。
2. **adaptive 是贡献最大的单一组件。** 移除 adaptive 后 Pass@1 降至 33.85%，下降 7.01 个百分点，为所有消融项中最大降幅。它证明按失败类型选择不同修复路径是 STAR-CG 的核心，而不是附加的调度技巧。
3. **failure analysis 与 robust selector 构成第二层关键能力。** 移除 failure analysis 后 Pass@1 下降 3.90 个百分点；移除 robust selector 后下降 3.12 个百分点并产生 6 个回退。前者负责把反馈转化为可操作信息，后者负责避免选择“看似更好、实际更差”的候选。
4. **regression guard 对结果安全具有直接作用。** 移除后出现 7 个 Regression，为所有设置中最多，同时 Pass@1 下降 1.95 个百分点。这说明候选生成和最终接纳必须分离，不能默认新答案一定优于初始答案。
5. **repair 的贡献高于 targeted regeneration。** 移除 repair 后 Pass@1 下降 2.34 个百分点；移除 targeted regeneration 后下降 1.56 个百分点。局部错误更适合保留原解结构进行修复，完全重生成主要用于难以定位或结构性失败的样本。
6. **模板、两类 hints 与 pattern candidate 是辅助增益来源。** 移除 template、task-specific hints、general hints 和 pattern candidate 后，Pass@1 分别下降 1.07、1.17、0.78 和 0.39 个百分点。它们单独影响较小，但共同提高了失败描述的可操作性和候选覆盖度。

![图 15：STAR-CG v2 各组件的 Pass@1 贡献与错误回退风险](final_experiment_table/figures/ablation_contribution_regression.png)

<p align="center"><b>图 15　STAR-CG v2 各组件的 Pass@1 贡献与错误回退风险消融分析</b></p>

**读图方式：** 纵轴列出从完整 STAR-CG v2 中分别移除一个组件的设置，底部横轴及彩色条形表示移除该组件后 Pass@1 的下降幅度，条形越长说明该组件对最终正确率的贡献越大。条形颜色区分分析与路由、候选生成、Prompt 引导、选择与安全四类组件。顶部紫色横轴表示 Regression 数量，仅对出现非零回退的设置绘制紫色菱形；回退表示初始候选原本正确，但经过推理增强后最终答案反而变错。

**结论解释：** 移除 adaptive 后 Pass@1 下降 7.01 个百分点，是影响最大的消融项，表明按失败类型分配 repair、regeneration 和 pattern candidate 路径是系统的核心能力。failure analysis 的降幅为 3.90 个百分点，进一步说明高质量诊断是自适应路由能够工作的前提。robust selector 和 regression guard 的正确率降幅分别为 3.12 和 1.95 个百分点，但移除后分别出现 6 次和 7 次回退，说明二者不仅贡献平均正确率，更承担保护初始正确答案的安全职责。相比之下，template、general hints 和 pattern candidate 的单项贡献较小，它们主要作为辅助信息和候选覆盖机制，与分析、路由和选择组件协同产生完整增益。

## 跨表综合结论

1. **STAR-CG 的版本迭代方向成立。** v1 建立多候选、测试反馈与修复闭环；v2 加入结构化失败分析、自适应路由和稳健选择；v2.1 进一步优化提示与候选控制。三版在 IID、OOD 和多模型矩阵中的总体排序与这一迭代关系一致。
2. **搜索宽度与反馈质量是两条互补路线。** Tree of Thoughts、Best-of-N 和 Self-Consistency 主要依靠增加候选覆盖；STAR-CG 主要依靠外部反馈定位错误并定向分配计算。数学任务更偏向前者，带测试或执行信号的代码任务更偏向后者。
3. **最终优势不能只看 Pass@1。** Tokens、Elapsed 和 Regression 表明，STAR-CG v2/v2.1 在多数代码任务上能够以更低预算超过宽搜索基线，并通过 selector 与 regression guard 控制性能回退。
4. **模型训练与测试时推理是叠加关系。** 强训练模型提供更高起点，结构化推理增强在不同训练范式上继续产生一致收益；二者结合时取得最佳结果。

## 已生成与后续可视化素材

四张主表适合保留完整数值，汇报图则应突出趋势、效率和版本演化。目前已生成图 1、图 4、图 5 和图 6 对应的四类核心素材，并以图 13 至图 16 编入本文；其余图表可按以下设计继续扩展。

### 图 1：IID 质量-成本 Pareto 散点图

**状态：已生成，对应图 13。**

- 横轴：Tokens，建议使用对数坐标；
- 纵轴：Pass@1；
- 点颜色：方法家族，例如常规生成、多候选搜索、STAR-CG；
- 分面：MBPP-full-257 与 HumanEval+100；
- 气泡大小：Elapsed。

这张图能同时展示“效果更高”和“成本更低”。预期 Tree of Thoughts 位于高成本区域，STAR-CG v2/v2.1 位于更靠左上方的 Pareto 前沿，是最适合作为主结果页的图。

### 图 2：相对 Direct 的跨数据集增益图

- 横轴：方法；
- 纵轴：相对 Direct 的正确率增量，单位为百分点；
- 数据系列：MBPP、HumanEval+、GSM8K、Java、CRUXEval-X；
- 代码数据集使用 Pass@1，答案推理数据集使用 Accuracy。

使用“相对基线增益”可以消除不同数据集难度和指标起点的影响，直接展示某种方法是普遍有效，还是只对某一任务类型有效。

### 图 3：STAR-CG 版本演化折线图

- 横轴：v1、v2、v2.1；
- 纵轴：Pass@1 或 Accuracy；
- 每条线：一个数据集；
- 可在点旁标注 Tokens 或相对 Direct 的增益。

这张图用于讲清楚架构迭代故事：v1 建立闭环，v2 引入结构化失败分析与路由，v2.1 优化候选控制；多数数据集随版本升级稳定上升。

### 图 4：模型-方法热力图

**状态：已生成，对应图 14。**

- 横轴：Base、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO、Qwen3-0.6B；
- 纵轴：各推理方法；
- 色值：Pass@1；
- 单元格文本：相对该模型 Direct 的 Pass@1 增量。

热力图能够比大表更直观地显示 v2.1 在所有模型上的一致领先，也能突出 SFT、DPO 等弱检查点获得较大增益的现象。

### 图 5：消融贡献与回退风险组合图

**状态：已生成，对应图 15。**

- 主图：按 `Delta Pass@1` 绝对值排序的水平条形图；
- 辅图或点标记：Regression 数量；
- 颜色：质量组件、生成组件、选择与安全组件。

该图能够同时说明 adaptive、failure analysis、selector 的质量贡献，以及 robust selector、regression guard 对安全性的作用，适合作为架构组件解释页。

### 图 6：效果-耗时-预算综合雷达图

**状态：已生成，对应图 16。**

![图 16：MBPP-full-257 上代表性方法的效果、耗时与预算综合雷达图](final_experiment_table/figures/mbpp_effect_cost_radar.png)

<p align="center"><b>图 16　MBPP-full-257 上代表性推理方法的效果、耗时与预算综合对比</b></p>

**数据范围与归一化方式：** 图中选择 Direct、Tree of Thoughts、STAR-CG v1、STAR-CG v2 和 STAR-CG v2.1 五种具有代表性的方法，并使用 MBPP-full-257 的完整结果。为使正确率与成本指标能够绘制在同一量纲内，五个维度均转换为 `[0, 100]` 的相对得分，100 表示该维度在五种方法中最优：

- 质量得分：`当前方法指标 / 五种方法中的最高指标 × 100`，用于 Pass@1、Avg Test Pass 和 Syntax Pass；
- 效率得分：`五种方法中的最低成本 / 当前方法成本 × 100`，用于 Token Efficiency 和 Time Efficiency。

这种定义保证五个维度都是“越高越好”。其中 Token Efficiency 使用生成 token 总量，Time Efficiency 使用实验总耗时。归一化后的具体数值保存在 `data/radar_normalized_scores.csv` 中，可用于复核图中各顶点。

**读图方式：** 雷达图外圈表示相对得分 100。某条轮廓在质量轴上越靠外，表示正确率或语法通过率越接近当前最优；在效率轴上越靠外，则表示生成预算或耗时越低。雷达面积只用于直观展示方法侧重，不表示新的综合评分，也没有对五个维度设置隐含权重。

**结论解释：** Direct 在 Token Efficiency 和 Time Efficiency 上均为 100，但 Pass@1、Avg Test Pass 和 Syntax Pass 得分最低，体现单次生成“成本低、缺乏修复”的特点。Tree of Thoughts 的三个质量得分接近最优，但 Token Efficiency 和 Time Efficiency 仅为 9.89 和 11.95，表明其增益高度依赖宽搜索预算。STAR-CG v1 在 Syntax Pass 上达到 100，验证第一版对代码结构合法性的改善；v2 在三个 STAR-CG 版本中具有最高 Time Efficiency，并进一步提高两个正确性指标；v2.1 的 Pass@1 和 Avg Test Pass 均达到相对得分 100，Token Efficiency 也提升到 STAR-CG 系列最高的 49.27。综合来看，v2.1 更偏向最终质量，v2 略偏向耗时效率，二者都比 Tree of Thoughts 形成更均衡的质量-成本轮廓。

雷达图适合汇报总结页，但不应用作主要定量证据，因为归一化方式会影响视觉面积。主结论仍应以表格、Pareto 图和增益图为准。

四张图使用结构化 CSV 和统一脚本生成，同时输出 300 DPI PNG 与矢量 PDF：

```text
a5_module/docs/final_experiment_table/data/iid.csv
a5_module/docs/final_experiment_table/data/ood.csv
a5_module/docs/final_experiment_table/data/model_method.csv
a5_module/docs/final_experiment_table/data/ablation.csv
a5_module/docs/final_experiment_table/data/radar_normalized_scores.csv
a5_module/scripts/plot_final_experiments.py
```

脚本已固定方法顺序、颜色映射、百分比格式和版式参数，避免每次生成后颜色或坐标发生变化。后续最值得继续补充的是图 3 的版本演化图；补充后可与现有四张图共同覆盖质量-成本、版本演化、跨模型泛化、组件贡献和综合能力轮廓五条核心故事线。

## 运行入口与结果文件

```bash
# IID Python 代码生成主表
bash a5_module/scripts/run_iid_table.sh

# OOD 数学、Java 与代码执行推理主表
bash a5_module/scripts/run_ood_table.sh

# MBPP 模型-方法矩阵
bash a5_module/scripts/run_model_method_matrix.sh

# STAR-CG v2 消融实验
bash a5_module/scripts/run_ablation_table.sh

# Self-Consistency 与 Tree of Thoughts 补充入口
bash a5_module/scripts/run_self_consistency.sh
bash a5_module/scripts/run_tree_of_thoughts.sh

# 从最终表格数据重新生成四张图
python a5_module/scripts/plot_final_experiments.py
```

运行结果按实验目录保存为 `metrics.json`、`cases.jsonl` 或 `predictions.jsonl`。其中 `metrics.json` 保存聚合指标，JSONL 文件保留逐样本输入、候选、测试反馈、选择结果和最终输出，便于复核表格数字与开展案例分析。
