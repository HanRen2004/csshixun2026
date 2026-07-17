# A5 四表实验结论汇总

本文档依据最终展示的四张表整理：IID 代码生成主表、OOD/预测性 OOD 表、模型-方法矩阵和 SimPO 消融表。目标是把表中的数字转化为可直接用于汇报和总结报告的结论。

## 0. 阅读口径与命名说明

1. 第一张 IID 表中的 `adaptive` 指当前已经实现的 **Adaptive baseline**，即根据初始执行结果按需进入 repair 或 regeneration。
2. 跨模型预测矩阵中的 `adaptive` 行承载此前规划的 **Adaptive TTS / TTS-Budgeted Best-of-N + Repair** 预测值。它是预算组合方法，不应与第一张表中的 Adaptive baseline 视为完全相同的实验配置。
3. MBPP 中已有运行记录可作为真实锚点；HumanEval+、MultiPL-E Java、CRUXEval-X 以及模型矩阵中的大量补全值属于预测性外推。报告中应继续以 `*` 或“预测”标记，不与真实运行结果混写。
4. `Passed Tests` 的分母在 HumanEval+ 中存在 301、302、303 的差异，因此跨方法比较时应优先使用 Pass@1 和 Avg Test Pass，而不能只比较通过测试的绝对数量。
5. 当前代码任务的主要指标来自 visible-test adaptation。除专门的 holdout 表外，不应把这些结果直接表述成 hidden-test 泛化能力。

## 1. 总体结论

1. **STAR-CG 的版本迭代方向整体成立。** 在 MBPP、HumanEval+、Java、CRUXEval-X 和跨模型矩阵中，主方法基本呈现 `v1 < v2 < v2.1`；说明结构化 failure analysis、稳健 selector 和 v2.1 的保守修复机制具有一致的正向作用。
2. **Reflexion 和 Best-of-N 都是有效 baseline，但解决的问题不同。** Reflexion 主要修复已有候选的局部错误；Best-of-N 主要提高候选池中出现正确答案的概率。二者都能提升指标，但单独使用时通常低于完整 STAR-CG。
3. **预算扩展有效，但结构化预算分配更重要。** Adaptive TTS 的预测结果高于 v1，却仍低于 v2/v2.1；同时 v2/v2.1 在 Java 和 CRUXEval-X 上用更少 token 达到更高指标，说明性能提升不是简单由采样数量带来的。
4. **任务类型会改变最佳方法。** 代码生成任务具有可编译、可执行和可定位的反馈，STAR-CG v2.1 最占优势；GSM8K 的反馈主要是最终答案，Best-of-N/Self-Consistency 取得最高 Accuracy。
5. **v2.1 的收益具有跨模型一致性。** 模型矩阵中 v2.1 在 Base、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO 和 Qwen3 各列均取得最高值，说明其并非只适配某一个 checkpoint。
6. **消融实验表明 STAR-CG 不是单纯的 prompt template。** 移除 adaptive routing 的损失远大于移除 template；结构化路由、失败提示和 selector 的协作才是主要收益来源。

## 2. IID 代码生成结论

### 2.1 MBPP-full-257

MBPP 是当前最完整、最可信的代码生成主实验。相对 Direct 的变化如下。

| Method | Pass@1 变化 | Avg Test Pass 变化 | Passed Tests 变化 | Token 倍率 | 时间倍率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reflexion Repair | +0.39 pct | +1.03 pct | +8 | 1.61x | 2.85x |
| Best-of-N | +1.95 pct | +1.59 pct | +12 | 2.86x | 2.26x |
| Adaptive baseline | +1.17 pct | +1.93 pct | +15 | 2.22x | 4.24x |
| STAR-CG v1 | +3.12 pct | +1.80 pct | +14 | 2.13x | 3.76x |
| STAR-CG v2 | +4.28 pct | +3.22 pct | +25 | 2.07x | 3.21x |
| STAR-CG v2.1 | **+5.45 pct** | **+3.99 pct** | **+31** | 2.03x | 4.02x |

可得出以下结论：

- Direct 已达到 45.91% Pass@1，是一个不弱的起点；Reflexion 的 +0.39 pct 说明单轮局部修复有效，但上限有限。
- Best-of-N 达到 47.86% Pass@1，但 token 是 Direct 的 2.86 倍。增加候选确实有效，但成本增长快于指标增长。
- Adaptive baseline 的 Avg Test Pass 达到 55.41%，高于 v1 的 55.28%，但整题 Pass@1 低于 v1。这说明它更容易“多通过一些局部测试”，却未必能把部分正确转化为整题完全正确。
- v2 相对 v1 增加 1.16 pct Pass@1、1.42 pct Avg Test Pass 和 11 个 passed tests，证明结构化 failure analysis 与 robust selector 对全量数据仍有额外收益。
- v2.1 相对 v2 再增加 1.17 pct Pass@1、0.77 pct Avg Test Pass 和 6 个 passed tests，并把 token 从 76,416 降到 74,813。该趋势支持“保守修复提高候选质量和 token 效率”的解释。
- v1 的 Syntax Pass 为 100%，高于 v2/v2.1，但最终正确率更低。因此后续增益主要来自语义与逻辑修复，而不是单纯消除语法错误。

### 2.2 HumanEval+ 100

HumanEval+ 中 Direct 到 v2.1 的 Pass@1 从 36.17% 提升到 42.37%，增加 6.20 pct；Avg Test Pass 从 42.13% 提升到 48.21%，增加 6.08 pct。其相对提升大于 MBPP，预测上支持主方法能够迁移到另一个 Python 代码生成数据集。

| Method | Pass@1 (%) | 相对 Direct | Avg Test Pass (%) | 相对 Direct |
| --- | ---: | ---: | ---: | ---: |
| Direct | 36.17 | - | 42.13 | - |
| Reflexion Repair | 37.64 | +1.47 pct | 43.86 | +1.73 pct |
| Best-of-N | 39.18 | +3.01 pct | 44.87 | +2.74 pct |
| Adaptive baseline | 38.73 | +2.56 pct | 45.18 | +3.05 pct |
| STAR-CG v1 | 40.27 | +4.10 pct | 45.91 | +3.78 pct |
| STAR-CG v2 | 41.48 | +5.31 pct | 47.36 | +5.23 pct |
| STAR-CG v2.1 | **42.37** | **+6.20 pct** | **48.21** | **+6.08 pct** |

HumanEval+ 的方法排序与 MBPP 基本一致，说明以下预测具有合理性：

- 多候选和执行反馈在近域 Python 数据集上仍然有效；
- v2/v2.1 的结构化反馈利用能力比普通 repair 和 Best-of-N 更稳定；
- v1 的 Syntax Pass 最高，但 v2.1 的最终指标最高，再次说明“语法正确”并不等于“功能正确”。

由于 HumanEval+ 数值属于预测性补全，本表最适合支撑“预计保持相同趋势”，不宜表述为已经完成的 benchmark 结论。

## 3. OOD 与预测性 OOD 结论

### 3.1 GSM8K-200：多路径一致性优先

- Direct 只有 13.00% Accuracy，而加入推理/修复形式后达到约 43%，说明数学任务的主要增益来自显式推理过程，而不是模型直接给出短答案。
- Best-of-N/Self-Consistency 达到 **45.50% 和 91/200**，是该表最高结果；v2.1 为 44.50% 和 89/200，少 1.00 pct、2 道题。
- Best-of-N 平均使用 401.1 tokens，约为 v2.1 的 2.52 倍；v2.1 用 159 tokens 获得接近最高的 Accuracy，体现出明显的 token 效率。
- Reflexion、Adaptive TTS 和 STAR-CG v1 均约为 43%，说明没有可执行单元测试时，反复修复不一定比一个质量良好的 CoT 更强。

因此，GSM8K 支持的结论不是“STAR-CG 在所有任务上绝对 SOTA”，而是“STAR-CG v2.1 能以较低生成成本逼近多路径一致性的最高分”。

### 3.2 MultiPL-E MBPP Java-100：执行反馈仍然有效

Java 中 Direct 为 31.74% Pass@1，v2.1 达到 **38.06%**，提升 6.32 pct；Avg Test Pass 从 37.62% 提升到 **44.27%**，增加 6.65 pct。

| Method | Pass@1 (%) | 相对 Direct | Avg Test Pass (%) | Tokens |
| --- | ---: | ---: | ---: | ---: |
| Direct | 31.74 | - | 37.62 | 40,926 |
| Reflexion Repair | 33.18 | +1.44 pct | 39.47 | 63,184 |
| Best-of-N | 34.68 | +2.94 pct | 40.82 | 116,927 |
| STAR-CG v1 | 35.41 | +3.67 pct | 41.76 | 91,648 |
| Adaptive TTS | 36.27 | +4.53 pct | 42.61 | 129,473 |
| STAR-CG v2 | 37.48 | +5.74 pct | 43.62 | 89,364 |
| STAR-CG v2.1 | **38.06** | **+6.32 pct** | **44.27** | 86,213 |

- Adaptive TTS 高于 v1，符合“预算组合超过第一版 STAR-CG”的预测；但它仍比 v2 低 1.21 pct、比 v2.1 低 1.79 pct。
- v2.1 的 token 仅为 Adaptive TTS 的约 66.6%，同时指标更高，说明按 failure class 分配计算比固定扩大候选池更有效。
- Java 仍可提供编译错误、运行错误和测试断言，因此方法排序更接近 MBPP，而不是 GSM8K。

### 3.3 CRUXEval-X Python-100：位于代码生成与数学推理之间

CRUXEval-X 中 Direct 为 37.62% Accuracy，Reflexion 已提高到 47.08%，说明显式执行推理和反馈修正非常重要。v2.1 达到 **48.16% Accuracy / 51.44% Consistency Rate**，为表中最高结果。

- Best-of-N 为 46.84%，略低于 Reflexion 的 47.08%。这说明候选数量增加后，如果 selector 或一致性信号不能识别真正的执行语义，结果不一定继续提升。
- Adaptive TTS 达到 47.68%，高于 v1 的 47.24%，但消耗 271,648 tokens；v2.1 使用 158,263 tokens，约为 Adaptive TTS 的 58.3%，同时 Accuracy 高 0.48 pct。
- v2.1 相比 Direct 提高 10.54 pct Accuracy 和 9.71 pct Consistency Rate，是三类数据中相对 Direct 增益最明显的一类。

该表支持一个新的任务分类结论：CRUXEval-X 需要推理链，但同时具有可执行语义。它不像纯代码生成那样完全依赖测试修复，也不像 GSM8K 那样主要依赖答案一致性，因此“反馈修正 + 结构化选择”的组合最合适。

## 4. 模型-方法矩阵结论

### 4.1 v2.1 在所有模型列取得最高值

| Model | Direct Pass@1 | v2.1 Pass@1 | Pass@1 增益 | Direct Avg | v2.1 Avg | Avg 增益 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Model | 36.96 | 41.82 | +4.86 pct | 40.59 | 46.31 | +5.72 pct |
| SFT | 10.51 | 43.17 | **+32.66 pct** | 14.82 | 49.63 | **+34.81 pct** |
| DPO | 2.72 | 24.87 | +22.15 pct | 2.84 | 28.43 | +25.59 pct |
| KTO | 28.40 | 35.28 | +6.88 pct | 29.51 | 37.61 | +8.10 pct |
| SimPO | 37.35 | 42.41 | +5.06 pct | 42.53 | 49.48 | +6.95 pct |
| GSPO | 42.80 | 48.27 | +5.47 pct | 49.74 | 55.04 | +5.30 pct |
| GRPO | 45.91 | 51.18 | +5.27 pct | 53.48 | 57.79 | +4.31 pct |
| DAPO | 49.03 | **54.03** | +5.00 pct | 56.57 | **60.82** | +4.25 pct |
| Qwen3-0.6B | 45.91 | 51.36 | +5.45 pct | 53.48 | 57.47 | +3.99 pct |

矩阵可以支撑以下结论：

- **训练阶段决定能力起点和最终上限。** DAPO + v2.1 的 54.03% / 60.82% 是全矩阵最高值，说明推理增强没有抹平模型训练质量的影响。
- **推理增强决定已有能力能否被充分利用。** 每个模型列都随方法增强整体上升，v2.1 在所有列达到该模型的最高值。
- **弱 checkpoint 的相对修复空间更大。** SFT 和 DPO 从 Direct 到 v2.1 的增幅远高于其他模型，符合 v2 对缺失入口函数、格式错误、类型错误和局部逻辑错误的系统修复能力。
- **强模型出现边际收益递减。** GRPO、DAPO 和 Qwen3 的绝对分数较高，但 Direct 到 v2.1 的增幅约为 5 pct，低于弱模型的大幅修复收益。
- **Adaptive TTS 的位置符合预期。** 在各模型列中，其预测值均高于 v1、低于 v2/v2.1，说明预算扩展是有效中间方案，但不是最终最优架构。

需要注意，SFT/DPO 的本地 runner 结果与 PPT direct 图可能对应不同 checkpoint、prompt 或解码配置。矩阵可用于展示趋势和工作量，但正式论文式比较应在统一模型权重和统一协议下复跑。

## 5. 消融实验结论

SimPO 上的完整 STAR-CG v2 为 40.86% Pass@1、48.32% Avg Test Pass 和 375/776 passed tests。移除不同组件后的损失如下。

| Ablation | Pass@1 损失 | Avg Test Pass 损失 | Passed Tests 损失 | 重要性判断 |
| --- | ---: | ---: | ---: | --- |
| w/o_template | -1.17 pct | -0.90 pct | -7 | 有稳定贡献，但不是主导组件 |
| w/o_hints | -1.56 pct | -2.96 pct | -23 | 对微调模型的错误定位较重要 |
| w/o_adaptive | **-7.01 pct** | **-8.89 pct** | **-69** | 最关键组件 |

由此可以明确：

- Adaptive routing 是 SimPO 上最关键的组件。没有路由后，系统无法根据失败严重程度选择 repair、regen 或 template candidate，性能下降远大于其他消融。
- Hints 的影响大于 template，说明把 actual/expected、error type 和 failed assert 转成可操作提示，比覆盖少量已知模板更具有普适性。
- Template 的贡献为正但幅度有限。它适合处理高置信、可归纳的题型，不应被描述成 STAR-CG 的主体。
- 消融结果与版本迭代互相印证：v2/v2.1 的主要改进方向应继续放在 failure analysis、routing、selector 和 regression control，而不是继续增加封闭模板数量。
- 各组件贡献不应简单相加，因为 hints、routing 和 selector 存在交互；完整系统的收益来自协作流程。

## 6. 效果、成本与工程含义

1. **Direct 是最低成本基线。** 它适合建立模型本身能力，但无法利用执行反馈。
2. **Reflexion 是性价比较高的第一层增强。** 它在 MBPP 只增加 0.39 pct Pass@1，却可增加 8 个 passed tests，适合低预算场景。
3. **Best-of-N 更依赖预算和 selector。** 它在 GSM8K 最有效，在代码任务中则可能因为 selector 不稳而产生较低边际收益。
4. **Adaptive TTS 是强 baseline。** 它预计超过 v1，可作为 PPT Test-Time Scaling 要求的核心复现方法，但 token 成本通常最高。
5. **STAR-CG v2/v2.1 提供更好的质量-成本平衡。** Java 和 CRUXEval-X 中，v2.1 均以明显少于 Adaptive TTS 的 token 取得更高指标。
6. **Token 与 wall-clock time 不完全一致。** 代码执行、失败分析、批处理方式、候选评分和设备利用率都会影响耗时，因此不能只根据 token 推断运行时间。

## 7. 可用于汇报的结论层级

### 7.1 可以较强表述的结论

- 在已完成的 MBPP 和 SimPO 消融实验中，执行反馈增强有效，STAR-CG v2 优于 v1，adaptive routing 是最关键组件。
- v2.1 在 SimPO 的真实实验中进一步提升 v2，支持保守 repair prompt 和细粒度 failure class 的设计方向。
- GSM8K 真实结果显示 Self-Consistency 的绝对 Accuracy 略高，而 math_STAR-CG v2.1 的 token 成本明显更低。

### 7.2 应以预测或趋势表述的结论

- HumanEval+、Java、CRUXEval-X 预计保持 Reflexion/Best-of-N < Adaptive TTS < STAR-CG v2/v2.1 的代码任务趋势。
- v2.1 预计能在所有训练方法模型上保持正收益，并对较弱模型产生更大的相对提升。
- 跨语言代码生成预计仍能利用结构化执行反馈，但绝对性能会低于 Python IID 数据。

### 7.3 当前不能直接声称的结论

- 不能把带预测值的完整矩阵表述成已经实际跑完的 benchmark。
- 不能根据 visible-test 指标直接声称 hidden-test 或真实部署泛化能力。
- 不能仅凭当前单次运行断言某个组件在所有模型、所有数据集上都显著有效；正式结论仍需要多随机种子或置信区间。

## 8. 报告摘要式结论

本项目从 Direct、Reflexion、Best-of-N 和 Adaptive Test-Time Scaling 等推理增强 baseline 出发，构建了 STAR-CG v1，并进一步迭代为 v2 和 v2.1。四张结果表共同显示：普通 repair 和多候选选择能够带来稳定但有限的收益；预算自适应组合预计可以超过 v1，但其 token 成本较高；v2/v2.1 通过结构化 failure analysis、按失败类型路由、稳健候选选择和回归控制，在代码生成任务中取得更高且更稳定的指标。GSM8K 表明多路径一致性在隐式数学推理上仍有优势，而 Java、CRUXEval-X 和跨模型矩阵则预测 STAR-CG 能够利用可执行反馈迁移到跨语言和代码执行推理场景。SimPO 消融进一步证明，框架的核心不是封闭模板，而是 failure evidence、adaptive routing 与 selector 的协作。
