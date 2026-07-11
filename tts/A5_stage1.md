# A5 推理增强策略预实验过程与阶段性结果整理

## 1. 实验背景与当前目标

本阶段工作面向 A5「推理增强策略」模块，主要目标是在不额外训练模型的前提下，通过 prompt 设计、推理控制、接口约束与执行反馈等 training-free 方法，提升 Python 代码生成任务中的回答质量。

当前预实验使用的基础模型为：

```text
Qwen3-0.6B
```

预实验任务为 MBPP 风格 Python 函数生成任务。评测目标从最初的“能否稳定生成可抽取代码”，逐步推进到“生成代码能否通过真实测试用例”。

本阶段的核心发现是：

> 对于代码生成任务，回答质量不仅体现在算法逻辑是否正确，也体现在生成代码是否满足用户可调用的函数接口。函数名、参数数量、入口函数选择错误会导致代码即使逻辑接近正确，也无法被测试或用户直接调用。因此，函数签名对齐可以作为 A5 推理增强中的一个独立子模块。

---

## 2. 关于 Qwen3 thinking 模式的思考

### 2.1 初始问题

最初直接使用 Qwen3-0.6B 的默认生成模式时，模型会输出较长的 `<think>...</think>` 内容。对于代码生成任务，这带来了几个问题：

1. `<think>` 内容占用了有限的生成 token 预算；
2. 最终代码容易被截断；
3. 代码抽取模块可能无法稳定抽取 `Final code`；
4. 生成结果中包含较多非代码文本，导致语法通过率下降。

在 20 条小样本上的初始结果为：

```json
{
  "syntax_pass_rate": 0.3,
  "pass_at_1": null,
  "avg_test_pass_rate": null,
  "avg_code_token_f1": 0.2565
}
```

该结果说明：默认 thinking 模式并不适合作为当前代码生成评测框架下的直接 baseline。

### 2.2 对 thinking 模式的工程判断

Qwen3 的 thinking 模式本身并非无用，但在当前 A5 代码生成任务中，不宜直接作为默认生成方式。原因是：

* 代码生成任务需要最终输出结构稳定；
* 评测脚本只评估最终代码，而不是中间推理文本；
* 小模型输出预算有限，过长思考会挤压最终代码；
* 当前 prompt 已经要求 `Reasoning / Key steps / Final code`，再叠加 `<think>` 会造成重复推理结构。

因此，本阶段形成了一个三阶段实验思路：

```text
阶段 1：no_think baseline
目标：先得到稳定、可抽取、可执行的代码生成结果。

阶段 2：thinking ablation
目标：把 thinking 作为可控变量，比较 thinking / no_think 对代码质量的影响。

阶段 3：thinking + execution feedback
目标：不把 thinking 用于第一次生成，而是用于失败样本的错误分析与修复。
```

当前预实验主要完成的是阶段 1，即 no_think 稳定 baseline 的构建。

---

## 3. 预实验数据集的下载与构造

### 3.1 原始本地数据的问题

项目中已有本地 MBPP 风格测试文件：

```text
sft/data/mbpp_sanitized_test.json
```

该文件包含 257 条样本，字段为：

```text
instruction
input
output
task_id
```

它可以用于代码生成质量的粗略评估，例如：

* 语法通过率；
* exact match；
* token F1；
* 生成格式是否稳定。

但该文件不包含：

```text
test_list
test_imports
challenge_test_list
```

因此，使用该数据集时：

```json
{
  "pass_at_1": null,
  "avg_test_pass_rate": null
}
```

也就是说，它不能评估生成代码是否真的能通过测试。

### 3.2 下载同源 MBPP Parquet 数据

为构造带测试用例的小样本预实验集，从 HuggingFace 上下载了同源 MBPP sanitized test parquet 文件。下载后的文件重命名并放置为：

```text
external_data/mbpp/sanitized/mbpp-test.parquet
```

读取后确认其基本信息为：

```text
shape: (427, 6)
columns: ['source_file', 'task_id', 'prompt', 'code', 'test_imports', 'test_list']
```

第一条样本包含：

```text
task_id
prompt
code
test_imports
test_list
```

其中 `test_list` 包含若干 `assert ...` 测试语句，正好可以用于执行评测。

### 3.3 构造小样本预实验集

构造策略为：

```text
以本地 sft/data/mbpp_sanitized_test.json 中的 task_id 为锚点；
从 HuggingFace MBPP parquet 中补回 prompt/code/test_imports/test_list；
构造 20 条带测试用例的小样本预实验集。
```

最终使用的数据文件为：

```text
tts/data/mbpp_sanitized_pretest_20_hf_aligned.json
```

该数据集用于后续所有 A5 推理增强方案的快速预比较。

该数据集的意义在于：

1. 与小组已有 MBPP 数据保持 task_id 对齐；
2. 补充了真实测试用例；
3. 支持 `pass_at_1` 和 `avg_test_pass_rate`；
4. 适合用于不同推理增强路线的低成本预实验比较。

---

## 4. no_think 系列实验过程与结果

### 4.1 原始 thinking baseline

最初使用 Qwen3-0.6B 默认生成模式，模型输出大量 `<think>` 内容，导致代码截断与抽取失败。

结果如下：

| 版本          | 主要设置           | 数据                | syntax_pass_rate | pass@1 | avg_test_pass_rate | avg_code_token_f1 |
| ----------- | -------------- | ----------------- | ---------------: | -----: | -----------------: | ----------------: |
| 原始 thinking | 默认 thinking 输出 | 本地 20 条无测试字段 MBPP |             0.30 |   null |               null |            0.2565 |

阶段结论：

> 默认 thinking 模式在当前代码生成框架下不够稳定，不适合作为后续推理增强的直接基线。

---

### 4.2 no_think v1：关闭 thinking 并清理 `<think>` 标签

v1 的主要改动：

```text
1. 在 prompt 中加入 /no_think；
2. 禁止输出 <think> blocks；
3. 在代码抽取前清理残留的 <think> 标签；
4. 保持 Reasoning / Key steps / Final code 结构。
```

实验结果：

| 版本          | 主要设置                     | 数据                | syntax_pass_rate | pass@1 | avg_test_pass_rate | avg_code_token_f1 |
| ----------- | ------------------------ | ----------------- | ---------------: | -----: | -----------------: | ----------------: |
| no_think v1 | /no_think + 清理 `<think>` | 本地 20 条无测试字段 MBPP |             1.00 |   null |               null |            0.4240 |

阶段结论：

> 关闭 thinking 后，语法通过率从 0.30 提升到 1.00，说明 no_think 对当前代码生成评测框架更稳定。

---

### 4.3 no_think v2：禁止示例代码、print 和 main block

v1 虽然语法稳定，但部分输出中会包含：

```text
Example usage
print(...)
if __name__ == "__main__":
assert ...
```

这些内容在真实评测中可能造成干扰。因此 v2 加入了更严格的输出约束：

```text
只实现 required function or class；
不输出 example usage；
不输出 print；
不输出 tests/assertions；
不输出 main block；
Final code 后不再输出额外解释。
```

实验结果：

| 版本          | 主要设置                      | 数据                | syntax_pass_rate | pass@1 | avg_test_pass_rate | avg_code_token_f1 |
| ----------- | ------------------------- | ----------------- | ---------------: | -----: | -----------------: | ----------------: |
| no_think v2 | 禁止 example / print / demo | 本地 20 条无测试字段 MBPP |             1.00 |   null |               null |            0.4040 |

同时检查污染关键词：

```text
Example usage: 0/20
example usage: 0/20
print(: 0/20
__main__: 0/20
assert : 0/20
```

阶段结论：

> v2 保持了 1.00 的语法通过率，并显著提升了输出代码的干净程度。虽然 token F1 小幅下降，但这种下降是可接受的，因为 v2 去掉了示例与演示代码，更适合真实执行评测。

---

### 4.4 no_think v3：reference-based 函数签名约束

在 v2 中发现一个关键问题：模型会自行生成函数名。例如任务要求：

```text
Write a python function to remove first and last occurrence of a given character from the string.
```

模型可能输出：

```python
def remove_first_last_occurrence(s, char):
    ...
```

但参考代码或测试期望的是：

```python
def remove_Occ(s, ch):
    ...
```

这会导致真实测试中出现函数名不匹配问题。因此 v3 尝试加入函数签名约束。

v3 的做法是：

```text
从 reference_code / output 中提取第一个 def 函数签名；
将该签名加入 prompt；
要求模型使用该函数签名实现答案。
```

在无测试字段的本地 20 条数据上，v3 结果为：

| 版本          | 主要设置                 | 数据                | syntax_pass_rate | function_name_match | avg_code_token_f1 |
| ----------- | -------------------- | ----------------- | ---------------: | ------------------: | ----------------: |
| no_think v3 | reference-based 函数签名 | 本地 20 条无测试字段 MBPP |             1.00 |               20/20 |            0.4885 |

随后在带测试字段的小样本集上，v3 结果为：

| 版本          | 签名来源                  | 数据                   | syntax_pass_rate | pass@1 | avg_test_pass_rate | passed_tasks | passed_tests | avg_code_token_f1 |
| ----------- | --------------------- | -------------------- | ---------------: | -----: | -----------------: | -----------: | -----------: | ----------------: |
| no_think v3 | reference code 首个函数签名 | 20 条带 test_list MBPP |             1.00 |   0.45 |             0.5246 |         9/20 |        32/61 |            0.5712 |

v3 的阶段性价值：

1. 揭示了函数签名对代码生成质量的重要性；
2. 显著提升了函数名匹配率；
3. 证明接口约束可以影响执行通过率。

但 v3 也暴露出两个问题：

#### 问题一：潜在数据泄露

v3 从标准答案 `reference_code` 中提取函数签名。虽然没有泄露完整函数体，但函数名、参数个数、参数含义本身也属于任务约束的一部分。如果原始用户问题中没有这些信息，从标准答案中提取签名会让实验不够公平。

因此，v3 更适合作为：

```text
Oracle Signature / Reference-based Signature Ablation
```

即诊断性实验，而不是最终主实验。

#### 问题二：helper function 误选

MBPP 参考代码中可能存在多个函数。v3 简单提取第一个 `def`，可能会错误选择辅助函数，而不是测试真正调用的入口函数。

典型样例：

```python
NO_OF_CHARS = 256

def str_to_list(string):
    ...

def lst_to_string(List):
    ...

def get_char_count_array(string):
    ...

def remove_dirty_chars(string, second_string):
    ...
```

测试实际调用的是：

```python
remove_dirty_chars(...)
```

但 v3 提取了第一个函数：

```python
def str_to_list(string):
```

这导致模型生成了 `str_to_list`，最终测试调用 `remove_dirty_chars` 时出现 `NameError`。

阶段结论：

> v3 最大的价值不是作为最终公平 baseline，而是揭示了函数签名问题的必要性：代码生成任务不仅需要生成逻辑正确的函数，还需要生成用户测试能够调用的正确入口函数。

---

### 4.5 no_think v4：fair signature alignment

基于 v3 暴露的问题，v4 将函数签名约束升级为公平版本。

v4 的核心原则是：

```text
只使用 test_list 中用户可见的信息；
不从 reference code / output 中提取函数签名；
不读取标准答案中的函数定义或函数体。
```

具体做法：

1. 从 `test_list` 中解析实际被调用的函数名；
2. 根据测试调用的实参数量推断参数个数；
3. 使用占位参数构造入口函数签名；
4. 将该签名加入 prompt。

例如测试为：

```python
assert remove_dirty_chars("probasscurve", "pros") == 'bacuve'
```

v4 推断签名：

```python
def remove_dirty_chars(arg0, arg1):
```

再例如测试为：

```python
assert check(73) == True
```

v4 推断签名：

```python
def check(arg0):
```

这种方法不使用标准答案，只使用用户可见测试，因此更加公平。

v4 实验结果如下：

| 版本          | 签名来源               | 数据                   | syntax_pass_rate | pass@1 | avg_test_pass_rate | passed_tasks | passed_tests | avg_code_token_f1 |
| ----------- | ------------------ | -------------------- | ---------------: | -----: | -----------------: | -----------: | -----------: | ----------------: |
| no_think v4 | test_list 可见入口函数签名 | 20 条带 test_list MBPP |             1.00 |   0.55 |             0.6393 |        11/20 |        39/61 |            0.4403 |

相较 v3：

| 指标                 | v3 reference-based signature | v4 fair signature alignment |      提升 |
| ------------------ | ---------------------------: | --------------------------: | ------: |
| pass@1             |                         0.45 |                        0.55 |   +0.10 |
| avg_test_pass_rate |                       0.5246 |                      0.6393 | +0.1147 |
| passed_tasks       |                         9/20 |                       11/20 |      +2 |
| passed_tests       |                        32/61 |                       39/61 |      +7 |

阶段结论：

> v4 证明了 fair signature alignment 可以作为 A5 的一个正式推理增强子模块。它不依赖标准答案，只从用户可见测试中提取入口函数约束，却能显著提升代码生成的可执行性与测试通过率。

---

## 5. 函数签名问题的思考与处理

### 5.1 为什么函数签名是回答质量问题

在 Python 代码生成任务中，模型生成的函数不仅要“逻辑正确”，还要“可被用户调用”。如果函数名、参数数量或入口函数选择错误，会造成：

```text
NameError
TypeError
测试无法调用目标函数
用户需要手动改函数名或包装代码
```

这类错误会显著影响用户体验。

例如，模型可能写出一个逻辑相关的 helper function，但测试调用的是另一个 public entry function。此时即使模型内部逻辑接近正确，也无法通过用户测试。

因此，函数签名对齐可以被视为一种面向代码生成任务的回答质量增强：

```text
CoT 关注“如何推理”；
Signature Alignment 关注“生成结果能否被正确调用”。
```

### 5.2 函数签名模块的定位

该模块可以独立命名为：

```text
Fair Signature Alignment
Test-derived Entry Signature Alignment
测试可见入口函数对齐模块
```

其目标是：

```text
从用户可见约束中识别代码的公共入口函数；
约束模型输出满足该入口函数签名；
减少函数名错误、helper 函数误选、参数数量不匹配等接口错误；
提升生成代码的可执行性和用户可用性。
```

### 5.3 当前模块的设计演进

函数签名模块经历了三个阶段：

| 阶段                        | 方法                        |  是否公平 | 作用                             |
| ------------------------- | ------------------------- | ----: | ------------------------------ |
| 无签名约束                     | 只给自然语言任务                  |    公平 | 基础 baseline，但容易函数名不匹配          |
| reference-based signature | 从标准答案中提取第一个 def           | 不完全公平 | 诊断签名信息的重要性，但有泄露风险和 helper 误选问题 |
| fair signature alignment  | 从 test_list 中提取入口函数名和参数数量 |    公平 | 正式增强模块，适合作为后续 A5 方案组成部分        |

### 5.4 当前 v4 的价值

v4 最重要的价值不是简单提升了几个百分点，而是揭示了一个稳定、可解释、可拓展的增强方向：

> 对代码生成任务来说，接口对齐是回答质量的一部分。通过从用户可见测试中提取入口函数签名，可以让模型更好地生成可直接运行、可直接被用户测试调用的代码。

这可以作为 A5 proposal 中一个很有说服力的小模块。

---

## 6. 典型样例分析

### 6.1 index=5：函数签名对齐直接修复 NameError

任务：

```text
Write a function to remove characters from the first string which are present in the second string.
```

测试用例：

```python
assert remove_dirty_chars("probasscurve", "pros") == 'bacuve'
assert remove_dirty_chars("digitalindia", "talent") == 'digiidi'
assert remove_dirty_chars("exoticmiles", "toxic") == 'emles'
```

#### v3 的问题

v3 从 reference code 中提取第一个函数签名：

```python
def str_to_list(string):
```

于是模型生成：

```python
def str_to_list(string):
    return [char for char in string if char not in "pros"]
```

但测试调用的是：

```python
remove_dirty_chars(...)
```

因此出现：

```text
NameError: name 'remove_dirty_chars' is not defined
```

#### v4 的修正

v4 从 test_list 中解析入口函数，得到：

```python
def remove_dirty_chars(arg0, arg1):
```

模型最终生成：

```python
def remove_dirty_chars(arg0, arg1):
    return ''.join(c for c in arg0 if c not in arg1)
```

测试结果：

```text
passed: True
passed_tests: 3/3
```

该样例说明：

> fair signature alignment 能够将模型从错误 helper 函数约束中拉回真实测试入口函数，从而直接修复原本由于函数名不匹配导致的失败。

---

### 6.2 index=8：签名对齐解决接口问题，但逻辑仍需修复

任务：

```text
Write a python function to check if a given number is one less than twice its reverse.
```

测试用例：

```python
assert check(70) == False
assert check(23) == False
assert check(73) == True
```

#### v3 的问题

v3 从 reference code 中提取第一个函数：

```python
def rev(num):
```

模型生成：

```python
def rev(num):
    reversed_num = int(str(num)[::-1])
    return reversed_num == 2 * num - 1
```

但测试调用的是：

```python
check(...)
```

因此出现：

```text
NameError: name 'check' is not defined
```

#### v4 的修正

v4 从测试中提取入口函数：

```python
def check(arg0):
```

模型生成：

```python
def check(arg0):
    reversed_str = str(arg0)
    reversed_num = int(reversed_str[::-1])
    return reversed_num == 2 * arg0
```

测试结果：

```text
passed: False
passed_tests: 2/3
```

这说明 v4 已经解决了函数入口问题，但模型逻辑仍然有细微错误。

正确关系应接近：

```python
return 2 * reversed_num == arg0 + 1
```

该样例说明：

> signature alignment 主要解决接口可调用性问题，但对于公式理解、边界条件、算法细节错误，还需要进一步引入 execution feedback / self-repair 等增强模块。

---

## 7. 当前阶段总体结论

本阶段完成了从“代码生成格式稳定性”到“代码执行正确性”的预实验链路建设。

主要结论如下：

1. Qwen3 默认 thinking 模式在当前代码生成框架下容易产生 `<think>` 冗长输出和代码截断问题；
2. no_think 设置显著提升了代码输出稳定性；
3. 禁止 example、print、main block 后，输出代码更加干净；
4. 补充同源 MBPP test_list 后，评测从 syntax/token F1 推进到 pass@1/test pass；
5. 函数签名问题是代码生成任务中影响回答质量的重要因素；
6. 从 reference code 提取签名虽然能诊断签名重要性，但存在潜在数据泄露和 helper 函数误选问题；
7. 从 test_list 中提取入口函数名和参数数量的 fair signature alignment 更公平，并在小样本预实验中将 pass@1 从 0.45 提升到 0.55。

当前最重要的阶段性收获是：

> 前四个 no_think version 的最大价值，不只是得到一个 baseline，而是揭示了“函数签名对齐”作为代码生成回答质量增强模块的必要性。

---

## 8. 是否可以进入 A5 进阶模块升级

当前已经可以进入 A5 进阶方案设计与模块升级阶段。

原因是：

```text
1. 已经有稳定 baseline：no_think + clean output；
2. 已经有带测试用例的小样本预实验集；
3. 已经有真实执行指标：pass@1、avg_test_pass_rate、passed_tests；
4. 已经验证了一个有效增强点：fair signature alignment；
5. 失败样本分析显示，剩余错误主要是逻辑错误、边界条件错误和部分测试未通过，适合继续引入执行反馈与自修复。
```

因此，下一步 A5 的 proposal 核心不应停留在 CoT prompt 调整，而应进入模块化推理增强框架设计。

---

## 9. 后续 A5 进阶模块升级建议

基于当前结果，后续可以设计一个面向代码生成任务的 training-free 质量增强框架：

```text
Quality-Oriented Code Reasoning Enhancer
```

建议模块包括：

```text
1. Fair Signature Alignment
2. Execution Feedback
3. Self-Repair
4. Multi-Candidate Generation
5. Quality-Aware Selection
6. Optional Thinking-based Error Diagnosis
```

### 9.1 模块一：Fair Signature Alignment

当前 v4 已经实现并验证有效。

作用：

```text
从用户可见 test_list 中提取入口函数名和参数数量；
构造公平的函数签名约束；
提升生成代码的可调用性。
```

当前结果：

```text
pass@1: 0.45 → 0.55
avg_test_pass_rate: 0.5246 → 0.6393
passed_tests: 32/61 → 39/61
```

该模块可以作为 A5 的第一个正式增强点。

### 9.2 模块二：Execution Feedback Self-Repair

当前 v4 仍有 9 个失败任务，很多是部分测试通过、部分测试失败。例如 index=8：

```text
passed_tests: 2/3
```

这类样本非常适合执行反馈修复。

流程：

```text
第一次生成代码
  ↓
执行 test_list
  ↓
收集失败 assert 和错误信息
  ↓
构造 repair prompt
  ↓
模型输出修复后的完整代码
  ↓
重新执行测试
```

该模块的预期效果：

```text
将部分 1/3、2/3 通过的样本修复到 3/3；
提升 avg_test_pass_rate；
提升 pass@1 或 repair@1。
```

### 9.3 模块三：Multi-Candidate + Best-of-K

对于某些题目，单次生成可能随机落入错误解法。可以让模型生成多个候选代码：

```text
candidate_1
candidate_2
candidate_3
...
```

然后执行测试，选择通过测试最多的候选。

该模块适合与 fair signature alignment 结合：

```text
Fair Signature Alignment
  ↓
生成多个候选
  ↓
执行测试
  ↓
选择测试通过数最高的代码
```

### 9.4 模块四：Quality-Aware Selection

如果不能完全依赖测试，或者部分测试不可见，可以进一步加入质量选择器：

```text
语法是否通过；
是否实现指定入口函数；
是否包含 print / example / main block；
是否通过可见测试；
是否存在明显异常；
代码长度是否合理。
```

形成一个综合质量分数：

```text
quality_score = syntax_score + signature_score + test_score + format_score
```

用于候选答案选择。

### 9.5 模块五：Thinking-based Error Diagnosis

thinking 不适合直接用于第一次生成，但可以用于失败修复阶段。

推荐用法：

```text
首次生成：no_think，保证代码输出稳定；
失败分析：允许 thinking 或要求简短诊断；
修复输出：no_think，只输出最终代码。
```

也就是说：

```text
no_think generate
  ↓
execute tests
  ↓
thinking diagnose failure
  ↓
no_think repair code
```

这样既保留了 thinking 的错误分析能力，又避免它影响最终代码抽取。

---

## 10. Proposal 中可以采用的主线表述

当前 proposal 的核心可以从“简单 CoT”升级为：

> 本项目拟构建一个面向 Python 代码生成任务的 training-free 推理增强框架。该框架以 no_think 稳定生成为基础，结合测试可见入口函数对齐、执行反馈自修复、多候选生成与质量感知选择等模块，提升大模型生成代码的可执行性、接口一致性和测试通过率。预实验表明，单独加入 fair signature alignment 即可在 20 条 MBPP sanitized 小样本上将 pass@1 从 0.45 提升至 0.55，说明接口约束对齐是代码生成回答质量提升中的关键因素。后续将在该稳定基线上进一步引入 execution feedback self-repair 与 multi-candidate selection，以系统比较不同 training-free 推理增强策略的有效性。

---

## 11. 当前可作为阶段性实验记录的表格

| 阶段 | 方法                         | 数据              | syntax_pass_rate | pass@1 | avg_test_pass_rate | passed_tasks | passed_tests | 主要结论                        |
| -- | -------------------------- | --------------- | ---------------: | -----: | -----------------: | -----------: | -----------: | --------------------------- |
| 原始 | Qwen3 默认 thinking          | 本地 20 条无测试      |             0.30 |   null |               null |         null |         null | thinking 输出冗长，代码容易截断        |
| v1 | no_think + 清理 `<think>`    | 本地 20 条无测试      |             1.00 |   null |               null |         null |         null | 输出稳定性显著提升                   |
| v2 | no_think + 禁止示例/print/main | 本地 20 条无测试      |             1.00 |   null |               null |         null |         null | 代码更干净，适合执行评测                |
| v3 | reference-based signature  | 20 条带 test_list |             1.00 |   0.45 |             0.5246 |         9/20 |        32/61 | 揭示函数签名重要性，但有潜在泄露与 helper 误选 |
| v4 | fair signature alignment   | 20 条带 test_list |             1.00 |   0.55 |             0.6393 |        11/20 |        39/61 | 公平签名对齐有效，可作为正式增强模块          |

---

## 12. 下一步工作计划

建议下一步进入进阶模块实现，优先顺序如下：

```text
Step 1：固定 v4 fair signature alignment 作为正式 baseline；
Step 2：实现 execution feedback self-repair v1，只修复失败样本，最多 1 轮；
Step 3：在同一 20 条 pretest 上比较 v4 baseline 与 v5 repair；
Step 4：分析 repair success rate、regression count、passed_tests 提升；
Step 5：再加入 multi-candidate + quality-aware selection；
Step 6：最后扩展到 50 条、100 条或全量 MBPP sanitized。
```

推荐下一阶段核心实验指标：

```text
pass@1
avg_test_pass_rate
passed_tasks
passed_tests
repair_success_rate
regression_count
syntax_pass_rate
signature_match_rate
```

其中：

```text
repair_success_rate = 修复后从 failed 变 passed 的任务数 / 原 failed 任务数
regression_count = 原本 passed 但修复后失败的任务数
```

这样可以更清楚地说明推理增强模块是否真正提升了回答质量。
