# STAR-CG v1 思想与实施过程补充

> 本文件只补充 `V1.docx` 中缺少的 STAR-CG v1 思想与实施过程说明，不改动、删减或重写原 Word 文档中的其他文字。

## 一、v1 的设计动机

STAR-CG v1 的完整名称是 **Spec-Test Adaptive Reasoning with Counterexample-Guided Hints**。这一版本要解决的核心问题是：在小参数代码模型上，单纯增加候选数量或把错误日志重新交给模型，并不能稳定提高代码正确率。早期实验中，Best-of-N 能够增加候选数量，Reflexion 能够对失败代码进行一次修复，但 naive Best-of-N + Repair 会同时增加错误候选和推理成本，最终结果不一定优于单次生成。

因此，v1 不再把 Test-Time Scaling 理解为“对所有题目无差别地生成更多答案”，而是把任务描述、可见测试和执行反馈组织成一条测试驱动的自适应推理流程：先进行一次低成本生成，再根据测试结果决定是否继续计算；如果需要增强，则把失败测试转化为更具体的反例提示，并在修复、定向重生成和规则候选之间选择合适的候选扩展方式。

v1 的基础搜索框架沿用了课程进阶要求中的 Best-of-N、Reflexion 和 Test-Time Scaling。个人调研带来的主要增量是借鉴 Self-Debugging、CEGIS、CodeT 和 AlphaCodium 的思想，把原始执行错误进一步转化为结构化、可操作的修复证据，并将一次性 prompt 调用改造成“生成—执行—分析—扩展—选择”的流程化推理。

## 二、v1 的核心思想

### 1. 将 visible tests 视为可执行规格

v1 不只把题目自然语言作为模型输入，还把 `test_list` 中的可见测试看作任务规格的一部分。测试既用于判断候选是否正确，也用于推断外部调用接口、产生执行反馈和选择最终候选。与只比较生成文本和 reference code 相似度的方法相比，可执行测试能够更直接地反映代码是否满足函数行为。

在这一过程中，reference code 只保留为离线分析字段，不参与 prompt 构造、签名推断、候选生成、路由或最终选择，从而避免标准答案信息泄漏到推理阶段。

### 2. Fair Signature Alignment

代码生成首先要保证输出能够被外部测试调用。v1 会解析 visible tests 中的函数调用，从中统计真正被测试的 public entry function 及其参数个数，并构造类似 `def check(arg0):` 的公平签名约束。参数名使用 `arg0`、`arg1` 等占位符，模型只能获得函数名和参数数量，不能获得 reference code 中的语义化参数名或函数体。

该设计先解决函数名错误、参数数量错误和只实现 helper function 等接口问题，为后续执行测试、修复和候选比较建立统一入口。它也是 v1 与普通 Best-of-N/Reflexion baseline 的一个重要区别：所有候选必须先满足相同的外部调用协议。

### 3. Counterexample-Guided Hints

普通 Reflexion 往往只把 `AssertionError`、stderr 或失败测试原样交给模型，小模型未必能从原始日志中归纳出正确修改方向。v1 会进一步解析失败结果，把 failed assert、error type、actual value 和 expected value 转换成自然语言反例约束。

例如，当当前代码在某个测试中产生 `bc`、预期结果为 `bac` 时，系统不仅告诉模型“测试失败”，还会明确说明当前输出和目标输出的差异。对于能够识别的题型，系统还会补充更具体的任务约束，例如“只删除第一次和最后一次出现，保留中间出现位置”。

这一过程对应 CEGIS 式思想：先生成候选程序，再通过测试寻找反例，随后利用反例缩小修复方向。它把执行反馈从被动的错误记录转化为下一轮生成可以直接利用的约束。

### 4. Spec-Template Candidate

对于 v1 中已经能够高置信识别的任务模式，系统会构造一个轻量的 spec-template candidate。例如，识别到“删除第一次和最后一次出现”“判断 monotonic”“计算 octagonal number”等模式后，系统可以根据 fair signature 生成一个满足对应规则的候选实现。

模板候选不会直接覆盖模型输出，而是作为 candidate pool 中的一个额外候选，与 initial、repair 和 regeneration 候选一起接受同一组 visible tests 的评分。只有当模板候选通过更多测试时，它才可能被最终 selector 选中。

Spec-template 是 v1 在闭集预实验中提升明显的重要原因，但它也具有最清楚的泛化边界：模板来自已观察到的失败模式，对未覆盖题型可能没有作用。因此，v1 的模板应理解为 proof-of-concept 组件，而不是能够覆盖任意代码问题的通用规则库。

### 5. Adaptive Repair / Regeneration Routing

v1 根据当前最佳候选的测试状态选择后续动作，而不是对所有样本执行相同数量的生成：

- 全部 visible tests 通过：直接 `accept`，不再增加推理成本；
- 部分测试通过：说明主体逻辑可能接近正确，优先进行 hint-guided repair；
- 0 个测试通过或出现严重错误：说明整体理解可能偏离题意，触发 targeted regeneration；
- regeneration 后出现部分正确候选：可以再执行一次 post-repair，尝试修正剩余局部问题。

这种路由体现了 v1 对 Test-Time Scaling 的理解：推理预算应由失败状态驱动。已经正确的样本不再重复推理，部分正确的样本优先局部修改，完全失败的样本才重新探索解法。

### 6. Candidate Pool 与 Visible-Test Selector

v1 将初始代码、模板代码、修复代码和定向重生成代码统一保存为 candidate records。每个候选都记录候选类型、代码文本、语法状态、通过测试数、总测试数、逐测试执行结果、生成 token 数和代码长度。

最终选择器不采用模型自评，而是使用可执行测试作为主要依据。v1 的候选排序首先比较 `passed_tests`，其次检查语法是否正确，再对 template、repair、regeneration 等候选类型给予轻量优先级，最后使用代码长度作为同分条件。候选类型 bonus 不能覆盖测试通过数这个主指标。

由于 initial candidate 始终保留在候选池中，如果增强候选表现更差，selector 可以继续选择 initial，从而降低 repair 或 regeneration 导致性能回退的风险。

## 三、v1 的实施流程

### 阶段 1：数据加载与字段统一

运行脚本读取 MBPP 风格的 JSON、JSONL 或 parquet 数据，将不同来源字段统一为任务描述、`test_list`、`test_imports/setup`、`task_id` 和可选的 reference code。只有带可执行测试的数据才能进入完整的 STAR-CG 流程；缺少测试时不能进行反例分析和执行选择。

### 阶段 2：构造公平任务输入

系统读取题目描述和 visible tests，通过 AST 解析测试中的函数调用，推断 public entry function。随后把任务描述、可见测试和 fair signature 组合成统一任务文本。该阶段不读取 reference code。

### 阶段 3：初始代码生成

每个样本首先执行一次 deterministic initial generation。Prompt 使用 system/user 两段结构，要求模型关闭 thinking、只在 `Final code` 下输出一个完整代码块，并禁止输出 demo、assert、print 和 main block。这样可以减少小模型输出中的解释、测试代码和格式噪声。

### 阶段 4：代码抽取与 visible-test execution

系统从模型回复中清理 `<think>`，提取最终 Python 代码并进行语法检查。语法正确的代码会与 setup、test imports 和每一条 visible test 组合，在独立临时环境中执行。执行器记录：

- `syntax_ok`；
- `passed_tests / total_tests`；
- 每条测试是否通过；
- `error_type` 和 stderr；
- 可解析时的 actual/expected diagnosis。

初始代码及其执行结果被保存为第一个 candidate record。

### 阶段 5：构造反例提示和模板候选

对于未完全通过的样本，系统调用 `counterexample_hints()`，合并题型提示、类型错误提示和 actual/expected 反例，生成本题的修复约束。随后调用 `template_candidate()` 检查任务是否命中已知高置信模式；若命中，则构造 template candidate 并立即执行测试，把结果加入候选池。

### 阶段 6：根据当前最佳候选进行路由

系统先用 v1 selector 找到当前通过测试数最多的候选，再根据该候选的状态决定下一步：

- 已全部通过：停止增强；
- 部分通过：构造 repair prompt；
- 完全失败：按配置生成多个 targeted regeneration prompts。

Repair prompt 同时包含原任务、当前代码、已经通过的测试、失败测试和 counterexample-guided hints，要求模型在保留正确行为的基础上进行修改。Regeneration prompt 则要求模型不要复制失败代码，重新推导完整方案，并通过不同 candidate style 形成候选差异。

### 阶段 7：扩展候选并重新执行

模型批量生成 repair 或 regeneration 结果。每个新结果都经过与 initial 相同的代码抽取、语法检查和 visible-test execution，并作为新的 candidate record 加入对应样本的 candidate pool。系统同时记录候选来源和修改前后的通过测试数，用于后续分析 repair 或 regeneration 是否真正产生增益。

如果启用了 `repair_after_regen`，系统会再次检查 regeneration 后的当前最佳候选；当它已经部分通过但仍未完全正确时，再进行一次局部 repair。

### 阶段 8：最终候选选择与回归控制

所有候选生成完成后，系统再次使用统一排序键选择最终候选。最终结果可能来自 initial、template、repair、targeted regeneration 或 post-repair。因为 initial 始终参与最终比较，所以新增候选只有在 visible-test 评分更好，或同分条件更优时才会替换原结果。

### 阶段 9：结果落盘与指标统计

逐题输出保存到 `cases.jsonl`，其中包含任务信息、fair signature、所有候选、执行反馈、counterexample hints、路由动作和最终候选类型。整体指标保存到 `metrics.json`，主要包括：

- initial/final Pass@1；
- initial/final Avg Test Pass；
- initial/final passed tests；
- improved、worsened 和 regression 数量；
- template、repair、regeneration 的尝试与成功数量；
- 总候选数、生成 token 数和运行时间。

## 四、v1 的完整数据流

```text
任务记录 + visible tests
        ↓
Fair Signature Alignment
        ↓
Task + Tests + Signature Prompt
        ↓
Single no_think Initial Generation
        ↓
代码抽取 + 语法检查 + Visible-Test Execution
        ↓
是否全部通过？ ── 是 ──> Accept Initial
        │
        否
        ↓
Failed Assert + Error Type + Actual/Expected
        ↓
Counterexample-Guided Hints
        ↓
Spec-Template Candidate（可选）
        ↓
根据当前最佳候选路由
        ├── 部分通过：Hint-Guided Repair
        └── 完全失败：Targeted Regeneration
        ↓
所有候选重新执行 Visible Tests
        ↓
Best-by-Visible-Tests Selector
        ↓
Final Code + cases.jsonl + metrics.json
```

## 五、v1 的阶段价值与局限

v1 的阶段价值在于证明了一个完整闭环可以成立：测试不仅用于最终评分，还可以参与接口对齐、失败诊断、修复提示、候选扩展和最终选择。相较于 naive Best-of-N + Repair，它开始根据样本状态分配推理预算；相较于普通 Reflexion，它把原始执行错误进一步转化为反例约束；相较于单次生成，它保留多个来源不同的候选并通过统一执行结果进行选择。

但 v1 仍存在三个主要局限。第一，任务特化 hints 和 spec-template 依赖人工总结的题型模式，可能在闭集样本上表现较强、在未见领域中失效。第二，失败分析主要由启发式规则完成，没有显式输出统一的 failure class、severity、confidence 和 evidence 结构。第三，选择器虽然能避免明显回退，但对候选风险、运行错误和选择原因的解释还不够完整。

这些问题构成了后续版本的直接动机：v2 将混合式失败提示拆成结构化 failure analysis 和分层 hints，并允许更细的动作组合；v2.1 则继续补充格式与接口错误、保守 repair prompt、selector audit 和阶段成本统计。
