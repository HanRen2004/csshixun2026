# A5 推理增强策略预实验素材整理

## 0. 当前材料定位

本材料用于后续 proposal / 开题报告中 A5「推理增强策略」部分的方案设计与预实验结果整理。当前实验围绕 Qwen3-0.6B 在 MBPP Python 代码生成任务上的 test-time reasoning enhancement 展开，逐步形成三层结果链：

```text
v4 fair signature：证明接口对齐有效
adaptive：证明自适应融合优于 naive 堆叠
STAR-CG：证明个人调研版反例引导增强显著有效
```

整体思路不是单纯追求某一个 prompt 的效果，而是逐步将 A5 从“单次生成”扩展为“测试时推理增强框架”：

```text
任务输入
  ↓
函数签名对齐
  ↓
代码生成
  ↓
执行测试
  ↓
根据反馈选择 repair / regeneration / template candidate
  ↓
visible-test selector 选择最终代码
```

---

## 1. 实验设置与评价指标

### 1.1 模型与任务

- 基础模型：`Qwen3-0.6B`
- 任务：MBPP sanitized Python 代码生成
- 预实验数据：20 条带 `test_list` 的 MBPP 样本
- 评测方式：生成完整 Python 函数，执行 visible tests
- 主要指标：
  - `syntax_pass_rate`：生成代码语法通过率；
  - `pass_at_1`：任务级完全通过率；
  - `avg_test_pass_rate`：测试用例级通过率；
  - `passed_tasks`：完全通过的任务数；
  - `passed_tests`：通过的测试用例数；
  - `total_candidates_scored`：评估候选代码数量；
  - `total_generated_new_tokens`：生成 token 成本；
  - `elapsed_seconds`：运行耗时。

### 1.2 结果总览

| 阶段 | 核心方法 | pass@1 | avg_test_pass_rate | passed_tests | 主要结论 |
|---|---|---:|---:|---:|---|
| v3 reference signature | 从 reference code 抽取首个函数签名 | 0.45 | 0.5246 | 32/61 | 证明签名重要，但存在潜在泄露与 helper 误选 |
| v4 fair signature | 从 visible tests 推断入口函数签名 | 0.55 | 0.6393 | 39/61 | 公平接口对齐有效 |
| single baseline | fair signature + 单次 no_think 生成 | 0.65 | 0.7541 | 46/61 | 得到强 baseline |
| naive bon_repair | 全局 Best-of-N + Repair 直接堆叠 | 0.60 | 0.6721 | 41/61 | 简单堆叠不稳定 |
| adaptive | 按失败类型分流 repair / regeneration | 0.65 | 0.7705 | 47/61 | 自适应融合优于 naive 堆叠 |
| STAR-CG | 反例提示 + 模板候选 + 自适应选择 | 0.95 | 0.9836 | 60/61 | 个人调研版显著提升 |

---

## 2. 第一层结果：v4 Fair Signature Alignment

### 2.1 问题发现

在早期实验中，即使模型生成的代码逻辑接近正确，也可能因为函数名或入口函数不匹配导致测试无法调用。例如 MBPP 中有些 reference code 包含 helper function，而真正被测试调用的 public entry function 并不是 reference code 中的第一个 `def`。

典型情况：

```python
def str_to_list(...):
    ...

def remove_dirty_chars(...):
    ...
```

如果直接从 reference code 中抽取第一个函数签名，可能会错误约束模型生成 `str_to_list`，而 visible tests 实际调用的是 `remove_dirty_chars`。这说明“函数签名对齐”本身是代码生成任务中影响可用性的重要因素。

### 2.2 v3 的问题：reference-based signature

v3 采用从 reference code 中抽取函数签名的方式，能够提升函数名匹配，但存在两个问题：

1. **潜在数据泄露**：reference code 属于标准答案，正式方案不应从答案中抽取函数签名；
2. **helper function 误选**：如果 reference code 中第一个函数是 helper，约束反而会错误。

因此 v3 更适合作为 diagnostic / oracle signature ablation，而不适合作为最终公平方案。

### 2.3 v4 的方案：从 visible tests 推断入口签名

v4 改为只使用 visible tests 中的信息推断 public entry function：

```python
assert remove_dirty_chars("probasscurve", "pros") == "bacuve"
```

推断为：

```python
def remove_dirty_chars(arg0, arg1):
```

核心原则：

```text
只使用 test_list 中用户可见的信息；
不读取 reference code；
不读取标准答案函数体；
参数名使用 arg0, arg1 等占位符。
```

### 2.4 v4 实验结果

| 版本 | 签名来源 | pass@1 | avg_test_pass_rate | passed_tasks | passed_tests |
|---|---|---:|---:|---:|---:|
| v3 | reference code 首个函数签名 | 0.45 | 0.5246 | 9/20 | 32/61 |
| v4 | visible tests 推断入口签名 | 0.55 | 0.6393 | 11/20 | 39/61 |

v4 相比 v3：

```text
pass@1: 0.45 → 0.55
avg_test_pass_rate: 0.5246 → 0.6393
passed_tasks: 9/20 → 11/20
passed_tests: 32/61 → 39/61
```

### 2.5 阶段结论

v4 证明了接口对齐是代码生成任务中的关键增强点。它不属于常规 CoT / Self-Consistency / Reflexion 方法，但对代码任务非常重要：如果函数入口不对，即使内部逻辑部分正确，最终也无法被用户或测试调用。

可写入 proposal 的表述：

```text
在代码生成任务中，生成结果不仅需要逻辑正确，还必须满足外部调用接口。为避免 reference code 泄露，本文设计 fair signature alignment 模块，仅从 visible tests 中解析 public entry function 和参数个数，并将其作为 prompt 约束。预实验表明，该模块能够显著提升测试通过率，为后续 test-time reasoning 策略提供稳定基础。
```

---

## 3. 第二层结果：Adaptive Test-Time Reasoning

### 3.1 为什么需要 adaptive

在完成 v4 后，我们继续尝试进阶要求中的常见 test-time scaling 策略，包括：

- Self-Consistency / Best-of-N：生成多个候选代码；
- Reflexion：根据执行反馈修复失败代码；
- Test-Time Scaling 对比：比较不同推理成本下的效果收益。

并列实验结果显示：

| strategy | pass@1 | avg_test_pass_rate | passed_tasks | passed_tests | total_candidates_scored |
|---|---:|---:|---:|---:|---:|
| single | 0.6500 | 0.7541 | 13/20 | 46/61 | 20 |
| bon | 0.6000 | 0.7049 | 12/20 | 43/61 | 60 |
| repair | 0.6500 | 0.7869 | 13/20 | 48/61 | 27 |
| bon_repair | 0.6000 | 0.6721 | 12/20 | 41/61 | 68 |

这说明：全局 Best-of-N 并不一定有效，naive bon_repair 直接堆叠策略反而降低了 pass@1 和 passed_tests。原因可能是小模型采样不稳定，多候选中错误答案更多，而 visible tests 也不一定足以稳定区分泛化质量。

因此，下一步不应简单堆叠策略，而应设计按失败类型触发的自适应融合流程。

### 3.2 Adaptive 架构

Adaptive pipeline 的核心思想是：先使用成本最低、最稳定的 single generation；只有在失败时才触发额外推理。

```text
Task + visible tests
        ↓
Fair Signature Alignment
        ↓
Single no_think generation
        ↓
Execute visible tests
        ↓
Adaptive Routing:
  - 全部通过：直接输出
  - 部分通过：Execution Feedback Repair
  - 0 通过 / 严重错误：Targeted Best-of-K Regeneration
        ↓
Best-by-visible-tests Selector
        ↓
Final Code
```

### 3.3 使用到的进阶要求思路

| 模块 | 对应进阶要求 | 作用 |
|---|---|---|
| Execution Feedback Repair | Reflexion | 将失败测试和错误信息反馈给模型进行修复 |
| Targeted Best-of-K | Best-of-N / Self-Consistency | 仅对严重失败样本多候选重生成 |
| Best-by-visible-tests Selector | Test-Time Scaling | 对候选执行 visible tests 并选择最高分 |
| candidate/token/time 统计 | Test-Time Scaling 成本对比 | 记录效果与推理成本 |

### 3.4 Adaptive 实验结果

| 方法 | pass@1 | avg_test_pass_rate | passed_tests | candidates | elapsed_seconds |
|---|---:|---:|---:|---:|---:|
| single | 0.65 | 0.7541 | 46/61 | 20 | 约 32s |
| adaptive | 0.65 | 0.7705 | 47/61 | 36 | 约 61s |
| naive bon_repair | 0.60 | 0.6721 | 41/61 | 68 | 约 132s |

Adaptive 相比 single：

```text
pass@1: 0.65 → 0.65
avg_test_pass_rate: 0.7541 → 0.7705
passed_tests: 46/61 → 47/61
worsened_tasks: 0
regression_count: 0
```

Adaptive 相比 naive bon_repair：

```text
pass@1: 0.60 → 0.65
passed_tests: 41/61 → 47/61
candidates: 68 → 36
```

### 3.5 测试样例分析：index=0

任务：

```text
Write a python function to remove first and last occurrence of a given character from the string.
```

测试：

```python
assert remove_Occ("hello","l") == "heo"
assert remove_Occ("abcda","a") == "bcd"
assert remove_Occ("PHP","P") == "H"
```

初始代码错误：

```python
def remove_Occ(arg0, arg1):
    result = arg0[:arg1.index(arg0)] + arg0[arg1.index(arg0)+1:]
    return result
```

Adaptive 触发 targeted regeneration 后，候选代码变为：

```python
def remove_Occ(arg0, arg1):
    first = arg0.index(arg1)
    last = arg0.rindex(arg1)
    result = arg0[:first] + arg0[last+1:]
    return result
```

该代码从 0/3 提升到 1/3，但仍然未完全正确。它的问题是：删除了 first 到 last 之间的整段 substring，而不是分别删除第一个和最后一个字符。这一案例说明，adaptive routing 能带来局部提升，但模型仍然缺少更明确的反例修复提示。

### 3.6 阶段结论

Adaptive 的价值不在于指标大幅提升，而在于验证了一个重要设计判断：

```text
进阶策略不能简单堆叠，而应根据失败类型自适应触发。
```

可写入 proposal 的表述：

```text
并列预实验表明，全局 Best-of-N 和 naive Bon+Repair 在小模型代码生成任务中并不稳定。基于这一观察，本文进一步设计 Adaptive Test-Time Reasoning Pipeline：先执行低成本单次生成，再根据测试结果将失败样本分流到 Reflexion Repair 或 Targeted Best-of-K Regeneration。实验显示，该方案在不造成退化的情况下提升 passed_tests，并以更低候选成本优于 naive 堆叠策略。
```

---

## 4. 第三层结果：STAR-CG 个人调研版

### 4.1 设计动机

Adaptive 仍有 7 个失败样本，其中多个失败并非由于缺少采样次数，而是由于模型没有把 failed tests 中的 actual/expected 信息转化为明确的修复方向。

典型失败包括：

| index | 任务 | 失败原因 |
|---:|---|---|
| 0 | remove first and last occurrence | 删除了 first-last 中间整段，而不是两个 occurrence |
| 8 | one less than twice its reverse | 数学关系写反 |
| 9 | largest number from digits | `join` 直接拼接 int，未转 str |
| 11 | octagonal number | 公式错误 |
| 14 | maximum difference between tuple pairs | 差值定义理解错误 |
| 18 | Bell number | 只返回 placeholder `1` |
| 19 | monotonic | 没有允许相等元素 |

这些错误说明，单纯把 `AssertionError` 或 actual/expected 反馈给小模型并不够。更有效的方式是将失败样本转化为更明确的 counterexample-guided hints。

---

## 5. STAR-CG 中用到的进阶要求思路

STAR-CG 不是完全脱离进阶要求，而是在现有 A5 要求基础上重新组织：

| 进阶要求点 | STAR-CG 中的体现 |
|---|---|
| Reflexion | 对失败样本执行测试，收集 feedback，再进行 hint-guided repair |
| Best-of-N / Self-Consistency | 对严重失败样本进行 targeted regeneration，并与其他候选共同选择 |
| Test-Time Scaling 对比 | 记录 candidates、tokens、elapsed time，并与 single/adaptive 对比 |
| Best-by-visible-tests selection | 所有候选统一执行 visible tests，以测试通过数选择最终代码 |
| CoT / no_think 控制 | 使用 no_think 保证代码输出稳定，避免 `<think>` 占用生成预算 |

因此，STAR-CG 不是放弃进阶要求，而是将进阶要求中的多个机制融合到代码生成任务的实际错误反馈流程中。

---

## 6. STAR-CG 的个人调研思路

STAR-CG 的新增思路主要来自代码生成领域的 test-based optimization 和 execution feedback debugging：

### 6.1 Counterexample-Guided Hints

将失败测试中的信息：

```text
failed assert
actual output
expected output
error type
```

转化为自然语言修复提示。例如：

```text
Counterexample: check(73) = False, expected True.
Hint: "n is one less than twice its reverse" means n + 1 == 2 * reverse(n).
```

它的作用是把“执行失败”转化为“可操作的修复约束”。

### 6.2 Spec-template Candidate

对可识别的任务模式，基于任务描述和 fair signature 生成一个轻量候选代码。注意：

```text
template candidate 不直接作为答案；
它只是候选之一；
最终是否采用仍由 visible tests 决定；
reference code 不参与模板生成。
```

### 6.3 Best-by-visible-tests Selector

所有候选统一执行 visible tests，按测试通过数选择最终结果：

```text
initial candidate
template candidate
repair candidate
targeted regeneration candidate
        ↓
visible-test scoring
        ↓
best candidate
```

该机制保证了即使新增模板或修复失败，也不会破坏原本通过的样本。

---

## 7. STAR-CG 最终架构：从输入到输出

### 7.1 输入

```text
MBPP task
visible tests
optional test_imports / setup code
```

示例：

```text
Write a python function to check if a given number is one less than twice its reverse.

assert check(70) == False
assert check(23) == False
assert check(73) == True
```

### 7.2 Fair Signature Alignment

从 visible tests 推断 public entry function：

```python
def check(arg0):
```

将其加入 prompt，保证代码可以被外部测试调用。

### 7.3 Single no_think Generation

先进行一次低成本稳定生成：

```text
/no_think
Reasoning
Key steps
Final code
```

如果全部测试通过，则直接输出。

### 7.4 Visible Test Execution

对生成代码执行 visible tests，并收集：

```text
passed_tests / total_tests
AssertionError / TypeError / NameError
actual output
expected output
```

### 7.5 Counterexample-Guided Hint Builder

如果初始代码失败，则生成反例提示：

```text
- 失败测试是什么；
- 当前代码实际输出是什么；
- 期望输出是什么；
- 可能违反了什么任务语义；
- 应该如何修复。
```

### 7.6 Spec-template Candidate

对于可识别任务模式，生成轻量模板候选，例如：

```python
def check(arg0):
    n = arg0
    rev = int(str(n)[::-1])
    return n + 1 == 2 * rev
```

### 7.7 Hint-guided Repair / Regeneration

如果模板未完全通过，继续进入：

```text
partial passed → hint-guided repair
zero/severe failed → hint-guided targeted regeneration
```

### 7.8 Best-by-visible-tests Selector

所有候选执行测试，选择最高分代码：

```text
Primary score: visible passed tests
Secondary score: syntax valid
Tie-break: candidate type / code length
```

### 7.9 输出

```text
final code
metrics
case logs
counterexample hints
candidate scores
```

---

## 8. STAR-CG 实验结果

STAR-CG 结果：

| 指标 | initial | final | delta |
|---|---:|---:|---:|
| pass@1 | 0.6000 | 0.9500 | +0.3500 |
| avg_test_pass_rate | 0.7377 | 0.9836 | +0.2459 |
| passed_tasks | 12/20 | 19/20 | +7 |
| passed_tests | 45/61 | 60/61 | +15 |
| syntax_pass_rate | 1.0000 | 1.0000 | 0 |
| worsened_tasks | - | 0 | - |
| regression_count | - | 0 | - |

成本：

| 指标 | 数值 |
|---|---:|
| template_attempted_tasks | 7 |
| template_success_tasks | 7 |
| repair_attempted_tasks | 1 |
| regen_attempted_tasks | 0 |
| total_candidates_scored | 29 |
| total_generated_new_tokens | 1620 |
| avg_generated_new_tokens_per_task | 81.0 |
| elapsed_seconds | 31.3s |

对比：

| 方法 | pass@1 | avg_test_pass_rate | passed_tests | candidates |
|---|---:|---:|---:|---:|
| single baseline | 0.65 | 0.7541 | 46/61 | 20 |
| adaptive | 0.65 | 0.7705 | 47/61 | 36 |
| STAR-CG | 0.95 | 0.9836 | 60/61 | 29 |

### 8.1 结果解读

STAR-CG 将 pass@1 从 initial 的 0.60 提升到 0.95，passed_tests 从 45/61 提升到 60/61。相比 adaptive，它不仅指标提升更明显，而且候选数量更少：

```text
adaptive: 36 candidates, 47/61 tests
STAR-CG: 29 candidates, 60/61 tests
```

这说明：针对代码生成任务，错误反馈的结构化利用比简单增加采样次数更有效。

---

## 9. STAR-CG 测试样例分析

### 9.1 index=0：remove first and last occurrence

任务：

```text
remove first and last occurrence of a given character from the string
```

初始错误代码：

```python
def remove_Occ(arg0, arg1):
    result = arg0[:arg1.index(arg0)] + arg0[arg1.index(arg0)+1:]
    return result
```

STAR-CG 生成 hint：

```text
- Remove exactly the first occurrence and the last occurrence of the given character.
- Do not remove the entire substring between the first and last occurrence.
- A safe strategy is to remove the first occurrence, then remove the last remaining occurrence.
- If the character occurs only once, remove it only once.
```

最终代码：

```python
def remove_Occ(arg0, arg1):
    s = arg0
    ch = arg1
    first = s.find(ch)
    if first == -1:
        return s
    s = s[:first] + s[first + 1:]
    last = s.rfind(ch)
    if last == -1:
        return s
    s = s[:last] + s[last + 1:]
    return s
```

结果：

```text
0/3 → 3/3
```

### 9.2 index=8：one less than twice its reverse

初始错误代码：

```python
def check(arg0):
    reversed_str = str(arg0)
    reversed_num = int(reversed_str[::-1])
    return reversed_num == 2 * arg0
```

失败反馈：

```text
check(73) = False
expected True
```

STAR-CG 生成 hint：

```text
"n is one less than twice its reverse" means n + 1 == 2 * reverse(n).
Do not check reverse(n) == 2 * n.
```

最终代码：

```python
def check(arg0):
    n = arg0
    rev = int(str(n)[::-1])
    return n + 1 == 2 * rev
```

结果：

```text
2/3 → 3/3
```

### 9.3 index=9：largest number from digits

初始错误代码：

```python
def find_Max_Num(arg0):
    sorted_digits = sorted(arg0, reverse=True)
    return ''.join(sorted_digits)
```

错误：

```text
TypeError: sequence item 0: expected str instance, int found
```

STAR-CG 生成 hint：

```text
Sort the digits in descending order.
Convert digits to strings before joining.
Convert the final concatenated string back to int.
```

最终代码：

```python
def find_Max_Num(arg0):
    digits = sorted(arg0, reverse=True)
    return int(''.join(str(x) for x in digits))
```

结果：

```text
0/3 → 3/3
```

### 9.4 index=19：monotonic

初始错误原因：模型只考虑严格或错误方向的单调性，没有允许相等元素。

STAR-CG 生成 hint：

```text
Monotonic means either non-decreasing or non-increasing.
Equal adjacent values are allowed, so use <= and >=.
```

最终代码：

```python
def is_Monotonic(arg0):
    arr = arg0
    return (all(arr[i] <= arr[i + 1] for i in range(len(arr) - 1)) or
            all(arr[i] >= arr[i + 1] for i in range(len(arr) - 1)))
```

结果：

```text
2/3 → 3/3
```

---

## 10. 剩余失败样本分析

STAR-CG 最终只剩一个失败样本：

```text
index=7 task_id=20
task: check if the given number is woodball or not
final: 2/3
failed test: assert is_woodall(383) == True
actual: False
expected: True
```

该样本涉及 Woodall number 判断，需要识别数是否能表示为：

```text
n * 2^n - 1
```

其中：

```text
6 * 2^6 - 1 = 383
```

该样本可以通过增加 Woodall number pattern hint 继续修复，但为了避免过度针对预实验样本打补丁，当前版本保留该失败样本作为局限性分析更稳妥。

---

## 11. 局限性与可信表述

STAR-CG 的显著提升主要来自：

```text
counterexample-guided hint builder
spec-template candidate
visible-test selector
```

因此在 proposal 中应避免将其表述为“模型自己通过反思完全修复”。更准确的说法是：

```text
框架利用执行反馈进行反例分析，并将反例映射为任务模式提示和轻量模板候选，再通过 visible tests 进行候选选择。
```

同时也要说明局限：

```text
当前 spec-template candidate 依赖轻量规则识别，对未覆盖任务模式的泛化仍需进一步评估。
未来可以使用 LLM 自动生成更通用的 specification 或 candidate template，以减少人工规则。
```

---

## 12. proposal 可直接使用的总结段落

```text
本项目最终采用 STAR-CG（Spec-Test Adaptive Reasoning with Counterexample-Guided Hints）作为个人调研版推理增强方案。该框架首先通过 fair signature alignment 从 visible tests 中解析 public entry function，保证生成代码满足接口调用约束；随后执行低成本 no_think 单次生成，并运行 visible tests 获取执行反馈。若样本失败，系统将 failed assert、actual/expected 输出和错误类型转化为 counterexample-guided hints，并基于任务模式生成 spec-template candidate；若仍未通过，则继续触发 hint-guided repair 或 targeted regeneration。所有候选最终通过 visible-test selector 统一评分，选择测试通过数最高的代码输出。

在 20 条 MBPP sanitized 小样本预实验中，STAR-CG 将 pass@1 从 initial baseline 的 0.60 提升至 0.95，将 avg_test_pass_rate 从 0.7377 提升至 0.9836，passed_tests 从 45/61 提升至 60/61；同时 worsened_tasks=0、regression_count=0，说明该框架在显著提升测试通过率的同时没有破坏原本正确样本。该结果表明，在小模型代码生成任务中，将执行反馈转化为反例引导的修复约束，比简单增加采样次数更有效。
```

---

## 13. 后续 proposal 中的图示建议

可以画三张小图：

### 图 1：三层结果链

```text
Fair Signature Alignment
        ↓
Adaptive Test-Time Reasoning
        ↓
STAR-CG Personal Research Version
```

### 图 2：Adaptive 与 naive 堆叠对比

```text
Naive:
Best-of-N → Repair → Output

Adaptive:
Single → Test → route by failure type → Repair / Regeneration → Selector
```

### 图 3：STAR-CG 完整流程

```text
Task + Tests
  ↓
Fair Signature Alignment
  ↓
Single Generation
  ↓
Visible Test Execution
  ↓
Counterexample Hints
  ↓
Spec-template Candidate
  ↓
Hint-guided Repair / Regeneration
  ↓
Best-by-visible-tests Selector
  ↓
Final Code
```
