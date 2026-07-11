# A5 Adaptive Reasoning Pipeline 使用说明

## 1. 文件放置

将 `a5_adaptive_reasoning.py` 放到：

```bash
/home/assignment/tts/a5_adaptive_reasoning.py
```

然后执行：

```bash
cd /home/assignment
chmod +x tts/a5_adaptive_reasoning.py
```

## 2. 推荐运行命令

```bash
cd /home/assignment

python tts/a5_adaptive_reasoning.py \
  --input_file tts/data/mbpp_sanitized_pretest_20_hf_aligned.json \
  --model_path Qwen3-0.6b \
  --output_dir tts/outputs/a5_adaptive_pretest20 \
  --limit 20 \
  --batch_size 4 \
  --targeted_candidates 3 \
  --max_new_tokens 1024 \
  --repair_max_new_tokens 1024 \
  --regen_max_new_tokens 1024
```

如想让 targeted regeneration 使用采样，可以加：

```bash
--do_sample_regen
```

不过建议先不加，保持更稳定可复现。

## 3. 当前融合策略

该版本不是并列测试各个策略，而是一个自适应融合 pipeline：

```text
Fair Signature Alignment
  ↓
Single no_think generation
  ↓
Execute visible tests
  ↓
Route by failure type:
  - all passed → accept
  - partial passed → Reflexion repair
  - zero passed / severe error → Targeted Best-of-K regeneration
  - regen 后若部分通过 → optional repair
  ↓
Best-by-visible-tests selector
```

## 4. 覆盖的进阶要求

| 模块 | 对应进阶要求 |
|---|---|
| Fair Signature Alignment | 任务特化增强点 |
| Partial-failure Repair | Reflexion 反思修正 |
| Targeted Best-of-K | Best-of-N / Self-Consistency |
| Candidate scoring | Test-time scoring / selector |
| candidate/token/time 统计 | Test-Time Scaling 效果与成本对比 |

## 5. 输出

```text
tts/outputs/a5_adaptive_pretest20/
├── adaptive_metrics.json
├── adaptive_cases.jsonl
└── adaptive_summary_table.md
```

重点查看：

```bash
cat tts/outputs/a5_adaptive_pretest20/adaptive_summary_table.md
cat tts/outputs/a5_adaptive_pretest20/adaptive_metrics.json
```

## 6. 建议与现有结果对比

建议对比前一版：

```text
single baseline:
pass@1 = 0.65
passed_tests = 46/61

repair:
pass@1 = 0.65
passed_tests = 48/61
```

Adaptive 目标至少是：
- 不低于 single；
- passed_tests 高于 46；
- 如果 pass@1 能高于 0.65，则说明融合策略更明显有效。
