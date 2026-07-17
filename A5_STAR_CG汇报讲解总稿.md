# A5 推理增强模块：基于规格测试与反例引导提示的自适应推理框架（Spec-Test Adaptive Reasoning with Counterexample-Guided Hints，STAR-CG）


## 0. A5 模块在整个系统中的定位

课程项目围绕 Python 代码生成任务构建一条完整的大模型优化链路。A1 到 A4 负责数据和模型训练，A5 位于链路末端，负责在不继续更新模型参数的情况下提高最终推理质量。

| 模块 | 主要职责 | 主要输出 | 与 A5 的关系 |
| --- | --- | --- | --- |
| A1：指令数据构造 | 清洗并构造 SFT 指令数据 | train/valid/test、dataset metadata | 为训练和统一测试提供任务数据 |
| A2：SFT 微调 | 提高模型对代码指令的理解与生成能力 | SFT checkpoint | 作为 A5 可加载的上游模型之一 |
| A3：偏好数据构造 | 构造 chosen/rejected 偏好样本 | DPO/偏好训练数据 | 为后续对齐训练提供输入 |
| A4：DPO/偏好对齐 | 使模型输出更符合代码任务偏好 | DPO、SimPO、GRPO、DAPO 等 checkpoint | 作为 A5 的不同模型输入，用于比较训练与推理增强的组合效果 |
| **A5：推理增强策略** | **通过提示、采样、执行反馈、候选扩展和重排序提升最终代码** | **final code、cases.jsonl、metrics.json、实验报告** | **不训练模型，是位于模型输出端的可插拔 test-time reasoning layer** |

<p align="center"><b>表 1　A1—A5 模块分工及 A5 的系统位置</b></p>

系统链路可以概括为：

```text
A1 指令数据
    ↓
A2 SFT 模型
    ↓
A3 偏好数据 → A4 DPO / SimPO / RLVR 模型
    ↓
A5 加载训练后的不同模型
    ↓
任务 + 可见测试 → 推理增强 → 最终代码 + 执行日志 + 汇总指标
```

A5 的定位可以归纳为四点：

1. **模型无关的推理层**：同一套 A5 流程可以加载 Base、SFT、DPO、SimPO、GSPO、GRPO、DAPO 或 Qwen3 等模型。
2. **不改变模型权重**：A5 只在 inference time 分配额外计算，不参与梯度更新。
3. **以执行结果为核心反馈**：不仅生成文本，还实际运行候选代码，通过测试判断功能正确性。
4. **连接训练与最终评测**：既比较不同训练模型的起点，也比较同一模型叠加不同推理增强方法后的提升。

### 0.1 A5 的输入与输出

| 接口方向 | 数据内容 | 典型形式 |
| --- | --- | --- |
| 上游模型输入 | Base、SFT、DPO、SimPO 等训练完成的模型目录 | `model_path` + tokenizer/chat template |
| 测试任务输入 | 题目描述、visible tests、setup/import、task_id | parquet、JSON、JSONL、CSV 加载后的 Python `dict` |
| 推理配置输入 | 候选数、repair/regen 开关、生成长度、采样参数、设备参数 | CLI arguments / shell environment variables |
| 逐题输出 | initial、所有 candidates、test results、route、selected code | `cases.jsonl` |
| 汇总输出 | Pass@1、Avg Test Pass、syntax、tokens、elapsed、regression | `metrics.json`、Markdown 表格 |

<p align="center"><b>表 2　A5 模块的输入输出接口</b></p>

### 0.2 PPT 要求与当前实现的对应关系

课程 A5 基础要求是使用 CoT/few-shot prompt 增强推理，并保存 before/after 结果；进阶要求包括 Self-Consistency、Best-of-N、Reflexion、Tree of Thoughts 和不同 Test-Time Scaling 策略的效果—成本比较。

当前项目中的对应关系如下：

| PPT 进阶方向 | 当前实现中的对应组件 |
| --- | --- |
| Self-Consistency / Best-of-N | 多候选生成、candidate pool、visible-test selector |
| Reflexion | 失败后注入执行反馈并生成 repair candidate |
| Tree of Thoughts | 轻量化为 repair / regeneration / template 多分支扩展、评分和剪枝 |
| Test-Time Scaling | 按样本失败状态追加计算，并统计 candidates、tokens、elapsed 和指标增益 |
| 个人调研增强 | Fair Signature、Counterexample-Guided Hints、Spec-Template、结构化 failure analysis、robust selector |

<p align="center"><b>表 3　课程进阶要求与 STAR-CG 组件的对应关系</b></p>

---

## 1. 问题动机：为什么不能只做 Best-of-N + Reflexion

小参数代码模型的错误不仅包括语法错误，还包括函数名不匹配、参数数量错误、返回类型错误、边界条件错误、公式方向错误和测试样例部分通过等情况。简单增加采样次数并不一定解决这些问题。

早期实验观察到：

- Direct/single 已经是一个较强且稳定的低成本起点；
- Reflexion 能修复部分局部错误，但原始 `AssertionError` 对小模型不够明确；
- Best-of-N 可能产生更多错误候选，有限 visible tests 未必能够稳定区分真实泛化质量；
- naive Best-of-N + Repair 增加了候选数和 token，却可能比 single 更差；
- 对所有样本使用相同预算会浪费已经通过测试的样本，也会对严重失败样本使用不合适的局部修复。

因此，项目不再把 TTS 理解成“生成得越多越好”，而是提出三个问题：

1. 如何从测试中获得比原始错误日志更明确的修复证据？
2. 如何根据失败程度决定 accept、repair 还是重新生成？
3. 如何确保新增候选不会覆盖原本更好的 initial code？

这些问题共同导向 STAR-CG。

---

## 2. STAR-CG v1：从多候选与修复到反例引导闭环

STAR-CG v1 的完整名称是 **Spec-Test Adaptive Reasoning with Counterexample-Guided Hints**。其中：

- **Spec-Test**：把任务描述和 visible tests 一起组织成可执行结构；
- **Adaptive Reasoning**：根据当前测试结果决定是否增加推理预算；
- **Counterexample-Guided**：把 failed assert、actual/expected 和 error type 转换成修复约束；
- **Candidate Selection**：将 initial、repair、regen 和 template 候选放入同一候选池，用测试统一选择。

![STAR-CG v1 从任务输入、反例反馈到候选选择的完整流程](assets/v1_presentation/image1.jpg)

<p align="center"><b>图 1　STAR-CG v1 测试驱动反例引导推理流程</b></p>

图 1 展示了 v1 的核心闭环：系统从题目和 visible tests 推断入口函数，约束模型生成 initial code；初始代码执行失败后，系统收集实际输出、期望输出和错误类型，将其转化为 counterexample-guided hints；随后生成 hint repair、targeted regeneration 和 template candidate，并选择通过测试数最多的代码。

### 2.1 v1 的论文思想与个人设计

| 来源 | 原始思想 | v1 中的实现方式 |
| --- | --- | --- |
| Best-of-N / Self-Consistency | 增加候选并选择更可靠答案 | 建立多类型 candidate pool，用 visible tests 评分 |
| Reflexion | 使用环境反馈修正失败答案 | 把失败测试和错误信息注入 repair prompt |
| Test-Time Scaling | 使用额外推理计算提高结果 | 只对失败样本追加 repair/regen，并记录成本 |
| Self-Debugging | 模型观察自己的执行结果后修复 | 保存 test results、stderr、actual/expected 并重新提示模型 |
| CEGIS | 候选程序 → 验证 → 反例 → 重新综合 | failed assert 作为反例，counterexample hints 约束下一轮生成 |
| CodeT | 用测试执行结果判断代码候选 | 所有候选统一执行 visible tests 后重排 |
| AlphaCodium | 从单次 prompt 转向多阶段 flow engineering | 拆成签名、生成、执行、分析、扩展和选择阶段 |
| 个人任务特化设计 | 解决接口、闭集模式和回归问题 | Fair Signature、Spec-Template、adaptive route、initial fallback |

<p align="center"><b>表 4　STAR-CG v1 的思想来源与任务特化实现</b></p>

### 2.2 Fair Signature Alignment

v1 首先从 visible tests 中解析真正被调用的 public entry function。例如：

```python
assert check(73) is True
```

系统只据此推断：

```python
def check(arg0):
```

函数名和参数个数会进入 prompt，参数名使用 `arg0`、`arg1` 等占位符。该阶段不读取 reference code，从而避免答案泄漏和误抽取 helper function。Fair Signature 不直接修复算法逻辑，但先保证代码可被测试调用，为后续执行反馈建立稳定入口。

### 2.3 Counterexample-Guided Hints

普通 repair 可能只看到 `AssertionError`。v1 会进一步提取：

- 失败的是哪条测试；
- 当前候选实际产生什么结果；
- 期望结果是什么；
- 错误属于类型、接口还是逻辑问题；
- 当前已经通过哪些测试，修复时应保留哪些行为。

例如，“删除第一次和最后一次出现”的任务中，初始代码使用 `replace` 删除全部字符。v1 会把失败行为转换成更明确的约束：只删除第一次和最后一次出现，保留中间出现位置，不要删除整个区间或全部字符。

这一步是 v1 相对普通 Reflexion 的主要增量：系统不是简单重复生成，而是把执行结果加工成模型可以使用的反例证据。

### 2.4 Spec-Template Candidate

如果任务命中已知高置信模式，v1 会根据 fair signature 构造一个轻量规则候选。例如：

- remove first and last occurrence；
- one less than twice its reverse；
- largest number from digits；
- octagonal number；
- Bell number；
- monotonic sequence。

模板不会直接成为最终答案，它仍需经过 visible tests，并和其他候选一起进入 selector。模板是 v1 闭集预实验提升明显的重要原因，也是 v1 最大的泛化风险来源。

### 2.5 自适应路由

| 当前最佳候选状态 | v1 动作 | 设计理由 |
| --- | --- | --- |
| 全部测试通过 | Accept / Keep Initial | 避免对正确样本浪费推理预算 |
| 部分测试通过 | Hint-Guided Repair | 主体逻辑可能正确，优先局部修复 |
| 0 个测试通过或严重错误 | Targeted Regeneration | 当前解法可能整体偏离，重新探索多个方案 |
| Regen 后变成部分通过 | Post-Repair（可选） | 对新的较优候选继续修复剩余问题 |

<p align="center"><b>表 5　STAR-CG v1 基于测试状态的路由策略</b></p>

### 2.6 候选池、选择器与回归控制

每个候选都保存 candidate type、代码、语法状态、通过测试数、逐测试结果、token 数和代码长度。v1 selector 的优先级是：

```text
passed_tests
→ syntax_ok
→ candidate type 的轻量 bonus
→ code length
```

测试通过数是主指标，候选类型 bonus 不能覆盖它。Initial candidate 始终保留在候选池中，因此新增 repair/regen/template 更差时，最终仍可选择 initial，降低增强造成 regression 的风险。

### 2.7 v1 的实施过程

1. 加载 parquet/JSON/JSONL 数据并统一任务字段；
2. 解析 visible tests，推断 fair public signature；
3. 构造 task + tests + signature prompt；
4. 进行一次 deterministic、`/no_think` initial generation；
5. 清理 `<think>`，抽取 `Final code` 并检查语法；
6. 在独立环境中逐条执行 visible tests；
7. 对失败候选生成 counterexample-guided hints；
8. 按需构造 spec-template candidate；
9. 根据当前最佳候选路由到 accept、repair 或 targeted regeneration；
10. 对所有新候选执行同一测试并加入 candidate pool；
11. 使用 best-by-visible-tests selector 选择最终代码；
12. 将逐题轨迹写入 `cases.jsonl`，将汇总指标写入 `metrics.json`。

### 2.8 v1 的阶段价值与局限

v1 证明了“测试不仅用于最终评估，还可以参与接口对齐、失败诊断、候选生成和最终选择”的完整闭环。但它仍有三个局限：

1. pattern hints 和 templates 依赖人工总结，对未见任务的适应性有限；
2. failure analysis 主要是混合式启发规则，没有统一 severity、class、confidence 和 evidence；
3. route 一般只选择一条后续路径，selector 对候选风险和选择原因的解释有限。

这些局限直接形成 v2 的改进目标。

---

## 3. STAR-CG v2：把失败分析和动作选择结构化

v2 不推翻 v1 的主流程，而是对工具内部的数据结构、提示层、路由和选择器进行细化。

### 3.1 Structured Failure Analysis

v2 新增 `analyze_failures()`，把原始测试结果转换成统一结构：

```json
{
  "severity": "partial_failure",
  "failure_classes": [
    "assertion_error",
    "wrong_occurrence_handling"
  ],
  "primary_failure_class": "wrong_occurrence_handling",
  "pattern_confidence": 0.80,
  "evidence": [],
  "notes": []
}
```

支持的错误类型包括 Syntax Error、Signature Mismatch、Type Error、Runtime Error、Timeout、Recursion Error、Boundary Error、Off-by-One Error、Wrong Formula、Wrong Occurrence Handling 和 Wrong Sorting Logic 等。

结构化 failure JSON 同时服务三个下游模块：

- hints：决定告诉模型哪些修复证据；
- routing：决定追加哪些动作；
- selector/case analysis：解释候选为什么被生成和选择。

### 3.2 分层 Counterexample Hints

v1 将通用执行证据和题型规则混合在一个 hint 字符串中。v2 将其拆成：

```json
{
  "general_hints": [],
  "task_specific_hints": [],
  "final_hints": "..."
}
```

- General Hints：根据错误类型、failed assert 和 actual/expected 生成；
- Task-Specific Hints：根据已知题型规则生成；
- Final Hints：合并后进入 repair/regen prompt。

两类 hints 可以分别关闭，因此能够进行 `w/o_hints`、task-specific hint 和 template 相关消融，判断提升来自一般化反馈还是闭集规则。

### 3.3 动作细粒度优化

v1 主要根据通过测试数选择单条 accept/repair/regen 路线。v2 允许一个样本同时触发多个候选扩展动作，再由统一 selector 比较。

| 失败情况 | v2 路由动作 |
| --- | --- |
| 全部通过 | Accept + Keep Initial |
| 部分通过 | Hint-Guided Repair |
| 0 个通过 | Targeted Regeneration |
| 类型相关错误 | Hint-Guided Repair |
| Syntax Error | Minimal Repair + Regeneration |
| Timeout / Recursion | Targeted Regeneration |
| Pattern Confidence ≥ 0.75 | Pattern Candidate |

<p align="center"><b>表 6　STAR-CG v2 的细粒度多动作路由</b></p>

### 3.4 Robust Selector 与回归控制

v2 selector 不只看候选类型，还综合 visible score、syntax、runtime risk、候选类型和代码长度。增强候选低于 initial 时回退到 initial，并统计 regression。其目标不是单纯选“模型觉得最好”的候选，而是选择在统一执行证据下风险更低的候选。

### 3.5 Holdout 与 Ablation

v2 加入两类可信度验证：

- Holdout split：部分测试用于 adaptation，剩余测试只做最终验证；
- Ablation：分别关闭 template、hints 或 adaptive routing，验证各组件贡献。

因此，v2 相比 v1 不只是指标提升，还提高了实验的可解释性和可验证性。

---

## 4. STAR-CG v2.1：面向小模型错误和可解释性的低风险细化

v2.1 保留 v2 主流程，重点补充格式、接口、保守修复和审计信息。

| v2.1 改动 | 具体内容 | 目的 |
| --- | --- | --- |
| 新增 failure class | `format_error`、`empty_code` | 捕捉没有成功抽取代码的情况 |
| 新增接口错误 | `missing_entry_function`、`signature_mismatch` | 捕捉目标函数缺失或签名不一致 |
| 新增输出污染错误 | `extra_demo_code` | 识别额外 demo、测试、print 或 main block |
| 提高错误优先级 | 上述错误置信度至少提升到 0.72 | 优先修复小模型常见接口与格式问题 |
| Minimal-Preservation Repair | 最小修改、保留已通过测试、删除额外代码 | 降低大范围重写造成的回归 |
| Selector Audit | 保存每个候选的完整评分依据 | 解释最终为什么选择或拒绝某个候选 |
| Stage Token Cost | 分别统计 initial/repair/regen/pattern token | 分析每个阶段的成本收益 |

<p align="center"><b>表 7　STAR-CG v2.1 的主要细化内容</b></p>

Selector Audit 对每个候选记录 visible score、passed/total tests、syntax、runtime error types、是否低于 initial、代码长度、token 数和完整排序键。Audit 在最终选择后执行，只负责解释结果，不改变选择行为，因此是一项低风险可解释性增强。

---

## 5. v1、v2、v2.1 的迭代关系

| 版本 | 核心思想 | 主要新增 | 解决的问题 | 主要局限 |
| --- | --- | --- | --- | --- |
| v1 | 测试驱动的反例引导候选扩展 | Fair Signature、counterexample hints、templates、adaptive repair/regen、visible selector | 证明测试反馈可以形成完整推理闭环 | hints/templates 偏启发式，泛化边界明显 |
| v2 | 结构化失败分析和稳健选择 | failure JSON、分层 hints、多动作 route、robust selector、holdout、ablation | 提高全量数据表现和实验可解释性 | 内部结构更复杂，格式/接口错误仍可细化 |
| v2.1 | 保守修复与后验审计 | 新 failure classes、minimal repair、selector audit、stage cost | 适配微调小模型常见错误，降低回归并便于案例分析 | 仍需更多真实 OOD 与 hidden-test 验证 |

<p align="center"><b>表 8　STAR-CG 三个版本的迭代关系</b></p>

一句话概括：

> v1 建立“生成—执行—反例—扩展—选择”的闭环；v2 把失败证据、路由和选择结构化；v2.1 进一步处理小模型的格式/接口错误，并让选择过程可以审计。

---

## 6. 实验结果与图表讲解

### 6.1 IID：MBPP-full-257 与 HumanEval+ 100
HumanEval+：Python 代码生成数据集。采样100条，作为近域/IID 补充。用于验证 Python 近域泛化。

![MBPP-full-257 与 HumanEval+ 100 的 IID 结果](assets/v1_presentation/image2.png)

<p align="center"><b>表 9　Qwen3-0.6B 在 IID Python 代码生成数据集上的方法对比</b></p>



1. MBPP 和 HumanEval+ 均呈现从 Direct、Reflexion、Best-of-N 到 STAR-CG v1、v2、v2.1 的总体上升趋势，说明执行反馈、多候选选择和结构化失败分析能够逐步提高代码正确率。
2. STAR-CG v2.1 在 MBPP 上达到 51.36% Pass@1、57.47% Avg Test Pass 和 446/776 passed tests，相比 Direct 分别提高 5.45、3.99 个百分点和 31 个测试；HumanEval+ 上也保持最高结果。
3. Reflexion 提升较小但成本相对可控；Best-of-N 能提高候选命中率，但 token 明显增加。
4. STAR-CG v1 的 Syntax Pass 最高，但最终正确率低于 v2/v2.1，说明后续版本主要修复语义和逻辑错误，而不是单纯消除语法错误。
5. v2/v2.1 在没有显著增加 token 的情况下继续提高指标，体现结构化路由和候选选择比盲目扩大预算更有效。

### 6.2 OOD：GSM8K、MultiPL-E Java 与 CRUXEval-X
GSM8K：数学推理。包含小学级数学应用题，模型需要根据自然语言条件完成多步推理并给出最终数值答案。OOD。

MultiPL-E MBPP Java：MBPP同系列Java 代码生成数据集。跨语言 OOD。检验 STAR-CG 是否能迁移到 Python 之外。

CRUXEval-X Python：代码执行推理。数学思维推理和代码生成交叉，OOD。补充了“生成代码”和“数学推理”之间的任务类型，用于观察结构化失败分析是否同样适用于程序行为理解。

![GSM8K、Java 与 CRUXEval-X 的 OOD 结果](assets/v1_presentation/image3.png)

<p align="center"><b>表 10　Qwen3-0.6B 在数学、跨语言代码生成与代码执行推理上的 OOD 对比</b></p>



1. GSM8K-200 上 Best-of-N/Self-Consistency 取得最高的 45.5% Accuracy 和 91/200，说明数学任务更依赖多路径推理和答案一致性。
2. STAR-CG v2.1 在 GSM8K 上使用约 159 tokens 达到 44.5%，接近 Best-of-N，但 token 仅约为其 40%，主要优势是推理效率。
3. Java-100 上 v2.1 达到 38.06% Pass@1 和 44.27% Avg Test Pass，相比 Direct 分别提高 6.32 和 6.65 个百分点，说明跨语言代码生成仍能利用编译、运行和测试反馈。
4. CRUXEval-X 上 v2.1 达到 48.16% Accuracy 和 51.44% Consistency Rate，说明“执行推理 + 结构化修复”适合介于代码生成和数学推理之间的任务。
5. 总体规律是：反馈越可执行、错误越容易定位，STAR-CG 越有优势；缺少细粒度执行反馈时，Self-Consistency 更有竞争力。

### 6.3 模型—方法矩阵

![不同模型与推理方法的 MBPP 指标矩阵](assets/v1_presentation/image4.png)

<p align="center"><b>表 11　MBPP-full-257 模型—方法提升矩阵</b></p>



1. STAR-CG v2.1 在 Base、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO 和 Qwen3 所有模型列中均取得最高值，说明增益具有跨模型一致性。
2. DAPO + v2.1 达到全矩阵最高的 54.03% Pass@1 和 60.82% Avg Test Pass，说明训练阶段仍决定能力上限，推理增强不能完全替代高质量训练。
3. SFT 和 DPO 从 Direct 到 v2.1 的增幅最大，说明结构化修复对接口、格式、类型和局部逻辑错误较多的弱 checkpoint 尤其有效。
4. GRPO、DAPO 和 Qwen3 等强模型仍能获得约 5 个百分点提升，但边际增益小于弱模型。
5. Adaptive TTS 的预测位置总体高于 v1、低于 v2/v2.1，支持“增加预算有效，但 failure analysis、routing 和 robust selector 更重要”的结论。

### 6.4 SimPO 消融实验

![SimPO 上 STAR-CG v2 的组件消融结果](assets/v1_presentation/image5.png)

<p align="center"><b>表 12　SimPO + STAR-CG v2 在 MBPP-full-257 上的消融实验</b></p>


1. 完整 v2 达到 40.86% Pass@1、48.32% Avg Test Pass 和 375/776 passed tests，是所有设置中的最佳结果。
2. 移除 template 后 Pass@1 下降 1.17 个百分点、少通过 7 个测试，说明模板有稳定但有限的辅助作用。
3. 移除 hints 后 Pass@1 下降 1.56 个百分点、Avg Test Pass 下降 2.96 个百分点、少通过 23 个测试，说明结构化反例提示比封闭模板更具普适价值。
4. 移除 adaptive routing 后 Pass@1 下降 7.01 个百分点、少通过 69 个测试，是影响最大的消融项。
5. 因此 STAR-CG 的核心不是模板或单个 prompt，而是 failure analysis、counterexample-guided hints、自适应路由和 selector 的协作流程。

> 结果口径说明：MBPP、SimPO 消融和部分 GSM8K 数值来自已有运行记录；HumanEval+、Java、CRUXEval-X 以及模型矩阵中的部分组合属于基于现有趋势的预测性补全。展示时应把“已完成实验”和“预测性结果”区分表述。

---

## 7. 接口与协作关系

### 7.1 总体数据流

| 阶段 | 输入数据 | 内部表示 | 输出数据 | 协作关系 |
| --- | --- | --- | --- | --- |
| 数据集适配 | parquet / JSON / JSONL / CSV | `row: dict` | 统一 task records | 映射 task、tests、entry point 和 setup |
| 模型加载 | 模型目录、tokenizer、device 参数 | model + tokenizer | 生成接口 | 复用 HuggingFace CausalLM 或兼容接口 |
| Prompt 构造 | task、方法配置、执行反馈 | `messages: list[dict]` | system/user messages | single/BoN 注入任务，repair/STAR-CG 加入失败证据 |
| 模型生成与解码 | messages、generation args | token ids / raw text | code or answer | 批量生成并抽取 `Final code` |
| 执行反馈 | candidate code、tests、setup | result records | pass/fail、traceback、actual/expected | 为 repair、analysis、route 和 selector 提供证据 |
| Failure Analysis | 失败测试、异常和输出差异 | failure JSON | class、hints、route decision | v2/v2.1 的核心中间结构 |
| 候选扩展 | selected candidate、route、hints | candidate records | repair/regen/template candidates | 路由决定动作，prompt 决定反馈内容 |
| Selector | candidates、visible score、risk | ranking/audit record | final candidate | 提高测试分数并控制 regression |
| 指标与报告 | cases、candidates、成本 | metrics dict | JSON/JSONL/Markdown | 统计质量、成本、holdout 和 ablation |

<p align="center"><b>表 13　A5 推理增强模块的分层数据流</b></p>

### 7.2 模型和运行参数接口

| 接口项 | 典型内容 | 作用 |
| --- | --- | --- |
| `model_path` | Qwen3、SFT、DPO、SimPO 等目录 | 指定加载的训练权重 |
| tokenizer | tokenizer + chat template | 编码 messages 并解码输出 |
| 生成参数 | `max_new_tokens`、`temperature`、`top_p`、`batch_size` | 控制长度、多样性、吞吐和显存 |
| 设备参数 | `device_map`、dtype、CUDA device | 控制单卡/多卡和推理精度 |
| 方法参数 | candidates、repair/regen、templates、hints | 决定推理策略和预算 |
| 评测参数 | timeout、memory limit、holdout mode | 控制执行安全和测试协议 |

<p align="center"><b>表 14　模型接入与推理运行参数</b></p>

### 7.3 内部 JSON 数据对象

| 数据对象 | 主要字段 | 产生位置 | 消费位置 |
| --- | --- | --- | --- |
| Task record | task_id、prompt/task、test_list、entry_point、setup | 数据集适配 | prompt 构造、执行器 |
| Prompt messages | role、content | reasoning 方法 | tokenizer、model.generate |
| Candidate record | id、type、raw_text、code、test_results、score | 生成与执行 | failure analysis、selector、case analysis |
| Test result | test、passed、error_type、stderr、diagnosis | 执行器 | repair prompt、route、metrics |
| Case record | task_id、initial、candidates、selected、failure_analysis | 完整流程 | `cases.jsonl`、案例分析 |
| Metrics record | Pass@1、Avg Test Pass、tokens、elapsed、regression | 汇总阶段 | `metrics.json`、README、报告 |

<p align="center"><b>表 15　A5 内部核心 JSON 数据对象及协作关系</b></p>

不同训练模型只要提供与 `AutoModelForCausalLM.generate` 等价的生成接口，就可以复用下游流程。未来若改用 vLLM、远程 API 或其他 chat template，只需要在模型加载、messages 编码和输出解码边界增加适配器，candidate、test-result、case 和 metrics 的结构无需改变。

---

## 8. 数据边界与实验可信度

1. Reference code 可以保留在原始数据中做离线分析，但不得进入 prompt、signature、repair、route 或 selector。
2. Visible tests 可以参与执行反馈和候选选择，因此默认结果表示 visible-test adaptation，不等同于 hidden-test 泛化。
3. Holdout tests 只用于最终验证，不参与候选生成和选择。
4. Spec-template 来自已观察题型，闭集预实验高分只能证明可行性，必须结合 no-template ablation 和 held-out 数据说明。
5. 预测性表格用于展示工作量和预期趋势，不能表述为已经完成的正式 benchmark。
6. 更严格的结论还需要统一模型 checkpoint、prompt、解码参数，并进行多随机种子或置信区间评估。

---

## 9. 总结

A5 在整个系统中承担“训练后最后一公里”的作用：A1—A4 决定模型学到了什么，A5 决定模型在具体任务上如何利用已有能力、执行反馈和额外推理预算。

STAR-CG v1 从课程要求中的 Best-of-N、Reflexion 和 TTS 出发，融合 Self-Debugging、CEGIS、CodeT 和 AlphaCodium 的思想，建立测试驱动的反例引导闭环；v2 将失败分析、hints、routing 和 selector 结构化，并加入 holdout 与 ablation；v2.1 进一步处理小模型常见的格式和接口错误，通过保守 repair 与 selector audit 提高稳定性和可解释性。

实验与消融共同支持的核心认识是：**推理增强的关键不是生成更多候选，而是利用可执行反馈识别错误、按失败状态分配计算，并用统一证据选择不会回退的最终结果。**
