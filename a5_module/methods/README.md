# 独立方法脚本

本目录让每种推理方法都有可直接运行的 Python 入口。独立脚本负责声明方法阶段、候选预算和 selector，并通过 `method_entry.py` 接入统一数据/模型/评测协议；执行沙箱、模型加载等公共基础设施不重复复制。

| 文件 | 方法 | 独立流程 |
|---|---|---|
| `direct.py` | Direct | 单提示、单候选、评测 |
| `chain_of_thought.py` | CoT | 分步推理、最终答案协议 |
| `best_of_n.py` | Best-of-N | N 候选、外部评分、排序 |
| `self_consistency.py` | Self-Consistency | 多路径、归一化/执行、共识选择 |
| `reflexion.py` | Reflexion | 初始、反馈、反思、修复 |
| `tree_of_thoughts.py` | Tree of Thoughts | 扩展、价值评分、beam 剪枝、最终生成 |
| `tts_budgeted.py` | Budgeted TTS | Best-of-N、条件式 repair |
| `adaptive_tts.py` | Adaptive TTS | 按失败状态分配 repair/regen 预算 |
| `star_cg_v1.py` | STAR-CG v1 | Fair Signature、反例 hints、候选池 |
| `star_cg_v2.py` | STAR-CG v2 | failure JSON、多动作路由、稳健选择 |
| `star_cg_v21.py` | STAR-CG v2.1 | 接口错误、保守修复、选择审计 |

示例：

```bash
python a5_module/methods/self_consistency.py \
  --dataset gsm8k_200 --model_path Qwen3-0.6b \
  --output_dir a5_module/results/sc_gsm8k --num_candidates 3

python a5_module/methods/tree_of_thoughts.py \
  --dataset mbpp_full257 --model_path Qwen3-0.6b \
  --output_dir a5_module/results/tot_mbpp \
  --tree_width 3 --tree_depth 2 --branching_factor 2
```

STAR-CG 三个入口最终调用 `a5_module/src/engines/a5_star_cg*.py` 中经过既有实验验证的完整算法体。入口、算法、评测器和脚本均位于 `a5_module/` 内，提交目录可独立运行。
