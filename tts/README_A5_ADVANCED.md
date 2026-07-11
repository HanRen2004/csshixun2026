# A5 Advanced Reasoning Engine 使用说明

## 1. 文件放置

将 `a5_advanced_reasoning.py` 放到项目目录：

```bash
/home/assignment/tts/a5_advanced_reasoning.py
```

赋予执行权限：

```bash
cd /home/assignment
chmod +x tts/a5_advanced_reasoning.py
```

## 2. 推荐预实验命令

使用你已经构造好的 20 条带测试样本：

```bash
cd /home/assignment

python tts/a5_advanced_reasoning.py \
  --input_file tts/data/mbpp_sanitized_pretest_20_hf_aligned.json \
  --model_path Qwen3-0.6b \
  --output_dir tts/outputs/a5_advanced_pretest20 \
  --limit 20 \
  --strategies single,bon,repair,bon_repair \
  --num_candidates 3 \
  --max_repair_rounds 1 \
  --batch_size 4 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024
```

## 3. 策略说明

| strategy | 对应进阶要求 | 含义 |
|---|---|---|
| `single` | baseline / fair signature | 单次生成，带 test-derived fair signature alignment |
| `bon` | Best-of-N / Self-Consistency | 生成 N 个候选，执行测试后选择最好候选 |
| `repair` | Reflexion | 单次生成，失败后做一轮 execution-feedback self-repair |
| `bon_repair` | BoN + Reflexion + TTS | 先 Best-of-N，再对失败样本做 repair，最后选择最优候选 |

当前实现已经覆盖：
- Fair Signature Alignment：你们自己的代码任务增强点；
- Best-of-N / Self-Consistency：多候选采样 + 测试选择；
- Reflexion：执行反馈修复；
- Test-Time Scaling 对比：统一输出不同策略的效果与成本指标。

## 4. 输出文件

运行后输出目录结构：

```text
tts/outputs/a5_advanced_pretest20/
├── single/
│   ├── metrics.json
│   └── cases.jsonl
├── bon/
│   ├── metrics.json
│   └── cases.jsonl
├── repair/
│   ├── metrics.json
│   └── cases.jsonl
├── bon_repair/
│   ├── metrics.json
│   └── cases.jsonl
├── comparison_metrics.json
└── comparison_table.md
```

最重要看：

```bash
cat tts/outputs/a5_advanced_pretest20/comparison_table.md
cat tts/outputs/a5_advanced_pretest20/comparison_metrics.json
```

## 5. 建议报告表述

本阶段构建了一个面向代码生成任务的 training-free test-time reasoning engine。系统首先通过从用户可见测试中解析入口函数名和参数个数，实现公平函数签名对齐；随后支持多候选生成与测试驱动选择，对应 Best-of-N / Self-Consistency；进一步引入基于执行反馈的 Reflexion 修复机制，对失败候选进行自修复；最后统一输出不同 test-time scaling 策略的效果与成本，用于比较推理增强收益。
