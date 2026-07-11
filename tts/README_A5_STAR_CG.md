# A5 STAR-CG Reasoning Pipeline 使用说明

## 1. 文件放置

将 `a5_star_cg_reasoning.py` 放到项目目录：

```bash
/home/assignment/tts/a5_star_cg_reasoning.py
```

然后执行：

```bash
cd /home/assignment
chmod +x tts/a5_star_cg_reasoning.py
```

## 2. 推荐运行命令

```bash
cd /home/assignment

python tts/a5_star_cg_reasoning.py \
  --input_file tts/data/mbpp_sanitized_pretest_20_hf_aligned.json \
  --model_path Qwen3-0.6b \
  --output_dir tts/outputs/a5_star_cg_pretest20 \
  --limit 20 \
  --batch_size 4 \
  --targeted_candidates 3 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024 \
  --regen_max_new_tokens 1024
```

## 3. 方案定位

STAR-CG = **Spec-Test Adaptive Reasoning with Counterexample-Guided Hints**。

这版不是简单并列测试 Self-Consistency / Best-of-N / Reflexion，而是在现有 adaptive pipeline 上加入“个人调研版”的代码生成专用增强模块：

```text
Fair Signature Alignment
  ↓
Single no_think generation
  ↓
Visible test execution
  ↓
Counterexample-guided hint builder
  ↓
Spec-template candidate synthesis
  ↓
Hint-guided repair / targeted regeneration
  ↓
Best-by-visible-tests selector
```

## 4. 与现有 adaptive 的区别

现有 adaptive：

```text
失败 → repair 或 regeneration
```

STAR-CG：

```text
失败 → actual/expected 反例分析 → 任务模式 hint → template candidate + hint-guided repair/regeneration
```

新增模块：

| 模块 | 作用 |
|---|---|
| Counterexample-guided hint builder | 将 failed assert、actual/expected、错误类型转成修复提示 |
| Spec-template candidate | 对可识别的常见代码任务模式生成一个轻量候选代码 |
| Hint-guided repair/regeneration | 将 counterexample hints 注入 repair / regeneration prompt |

## 5. 公平性说明

- 函数签名只从 visible `test_list` 中推断；
- 不从 reference code / output 中提取签名、hint 或模板；
- reference code 只用于 token-F1 日志；
- 最终评价仍然只使用原始 visible tests。

## 6. 输出文件

```text
tts/outputs/a5_star_cg_pretest20/
├── star_cg_metrics.json
├── star_cg_cases.jsonl
└── star_cg_summary_table.md
```

查看结果：

```bash
cat tts/outputs/a5_star_cg_pretest20/star_cg_summary_table.md
cat tts/outputs/a5_star_cg_pretest20/star_cg_metrics.json
```

## 7. 建议对比基线

已有结果：

```text
single baseline:
pass@1 = 0.65
passed_tests = 46/61

adaptive:
pass@1 = 0.65
passed_tests = 47/61
```

STAR-CG 目标：

```text
pass@1 >= 0.70
passed_tests > 47/61
regression_count = 0
```

## 8. 报告表述素材

在完成常规 test-time scaling 策略预实验后，进一步调研代码生成专用优化方法，借鉴 AlphaCodium 的 flow engineering、CodeT 的 test-based selection 以及 self-debugging / CEGIS 的反例驱动修复思想，设计 STAR-CG 框架。该框架将失败测试中的 actual/expected 执行反馈转化为 counterexample-guided hints，并在失败样本上引入轻量 spec-template candidate，再结合 hint-guided repair/regeneration 与 visible-test selector 选择最优代码。
