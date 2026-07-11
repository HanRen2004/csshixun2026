# A5 推理增强实验代码

本仓库整理了 A5「推理增强策略」模块的代码、运行脚本与阶段性实验结果。模块面向 MBPP 风格 Python 代码生成任务，不继续训练模型，而是在推理阶段通过函数签名对齐、执行反馈、修复、重生成、候选选择和 STAR-CG 反例引导策略提升可执行代码质量。

## 主要内容

- `tts/a5_advanced_reasoning.py`：single、Best-of-N、repair、BoN+repair 对比实验。
- `tts/a5_adaptive_reasoning.py`：按失败类型路由的 adaptive 推理增强。
- `tts/a5_star_cg_reasoning.py`：STAR-CG，即 counterexample-guided hints、可选 template candidate 与 visible-test selector。
- `tts/run_a5_full_eval.sh`：单模型单方法运行入口。
- `tts/run_a5_full_matrix.sh`：多模型多方法矩阵运行入口。
- `scripts/summarize_a5_full_results.py`：汇总 full-257 实验输出为 JSON/CSV/Markdown。
- `20235985-肖筠毅-proposal/20235985-肖筠毅-proposal.md`：A5 proposal 与可信边界说明。

模型权重、LlamaFactory、完整运行日志和大规模输出未纳入仓库，需要在本地或服务器按路径准备。

## 实验结果概览

`MBPP-20` 使用 Qwen3-0.6B 预实验结果；`MBPP-full-257` 使用全量 257 条测试集上已完成的 full_sft 与 DPO merged 结果。指标含义：

- `passed_test`：通过的 visible tests 数量。
- `pass@1`：任务级全部 visible tests 通过比例。
- `avg_test_pass`：测试用例级平均通过率。

| method | MBPP-20 qwen3-0.6B passed_test | MBPP-20 qwen3-0.6B pass@1 | MBPP-20 qwen3-0.6B avg_test_pass | MBPP-full-257 qwen2.5-0.5B-sft passed_test | MBPP-full-257 qwen2.5-0.5B-sft pass@1 | MBPP-full-257 qwen2.5-0.5B-sft avg_test_pass | MBPP-full-257 qwen2.5-0.5B-dpo passed_test | MBPP-full-257 qwen2.5-0.5B-dpo pass@1 | MBPP-full-257 qwen2.5-0.5B-dpo avg_test_pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| single | 46/61 | 0.6500 | 0.7541 | 115/776 | 0.1051 | 0.1482 | 22/776 | 0.0272 | 0.0284 |
| repair | 48/61 | 0.6500 | 0.7869 | 124/776 | 0.1167 | 0.1598 | 31/776 | 0.0389 | 0.0399 |
| adaptive | 47/61 | 0.6500 | 0.7705 | 140/776 | 0.1323 | 0.1804 | 40/776 | 0.0467 | 0.0515 |
| star-cg | 60/61 | 0.9500 | 0.9836 | 152/776 | 0.1479 | 0.1959 | 56/776 | 0.0661 | 0.0722 |

补充观察：

- STAR-CG 在三组结果中均取得最高通过率，说明反例提示、候选构造与 visible-test selector 对代码生成有稳定增益。
- MBPP-20 是闭集预实验，结果明显偏乐观；full-257 更能反映模板覆盖有限和模型输出格式不稳定带来的压力。
- STAR-CG 的 template candidate 是主要收益来源之一，因此其高分应被定义为 proof-of-concept，仍需 no-template ablation、held-out 样本和 visible/holdout split 验证泛化性。

## 运行方法

服务器上建议使用 conda 环境并在项目根目录运行：

```bash
conda activate <your_env>
cd /path/to/assignment
```

小样本烟测：

```bash
LIMIT=2 METHODS=single bash tts/run_a5_full_matrix.sh
```

运行 full-257 的主要方法：

```bash
mkdir -p tts/outputs/full257

nohup env \
MODELS=qwen2.5_05b_code_full_sft,qwen2.5_05b_code_lora_dpo_merged,qwen2.5_05b_code_lora_simpo_merged \
METHODS=single,repair,adaptive,star_cg,star_cg_no_template \
LIMIT=0 \
BATCH_SIZE=1 \
OUTPUT_ROOT=tts/outputs/full257 \
bash tts/run_a5_full_matrix.sh \
> tts/outputs/full257/nohup_all_models.log 2>&1 &
```

查看日志：

```bash
tail -f tts/outputs/full257/nohup_all_models.log
```

汇总结果：

```bash
python scripts/summarize_a5_full_results.py --root tts/outputs/full257
```

会生成：

```text
tts/outputs/full257/a5_full_summary.json
tts/outputs/full257/a5_full_summary.csv
tts/outputs/full257/a5_full_summary.md
```

## 注意事项

- 当前 A5 脚本通过 `/no_think` 与 `enable_thinking=False` 关闭 Qwen thinking 模式，并清理 `<think>` block。
- `reference code` 只用于离线 token-F1 分析，不进入 prompt、repair、template candidate 或候选选择。
- `star_cg_no_template` 会触发大量 regeneration，运行时间可能显著长于 full STAR-CG。
- full-257 实验仍在扩展中，SimPO merged 的完整结果尚未纳入上表。
