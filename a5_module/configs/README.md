# A5 数据集与模型配置指南

本目录是 A5 正式实验的配置中心。目标是让“更换服务器、模型或数据路径”只修改配置，不修改算法 Python 文件和批量实验脚本。

## 1. 配置文件

| 文件 | 角色 | 是否提交 |
|---|---|---|
| `datasets.yaml` | 数据集别名、任务类型、规模和项目相对路径 | 是 |
| `models.yaml` | 九类模型的可读注册表、默认路径、来源和实验用途 | 是 |
| `models.env.example` | Shell 模型变量模板 | 是 |
| `runtime.env.example` | batch、token、timeout、ToT 搜索宽度等运行参数 | 是 |
| `models.env` | 当前机器的真实模型路径，由工具生成或手动修改 | 否 |
| `runtime.env` | 当前机器的真实运行参数 | 否 |
| `experiment_manifest.yaml` | 四张正式实验表的模型、方法、数据集组合 | 是 |

优先级为：命令行环境变量 > `models.env/runtime.env` > example 默认值。

## 2. 一键生成本机模型配置

```bash
python a5_module/src/configure_models.py --check
python a5_module/src/configure_models.py
```

第二条命令会自动探测项目根目录中的 Qwen3、SFT、DPO、SimPO，并生成 `a5_module/configs/models.env`。服务器路径不同也可以直接编辑该文件：

```bash
MODEL_QWEN3='/root/autodl-tmp/assignment/Qwen3-0.6b'
MODEL_SFT='/root/autodl-tmp/assignment/qwen2.5_05b_code_full_sft'
MODEL_DPO='/root/autodl-tmp/assignment/qwen2.5_05b_code_lora_dpo_merged'
MODEL_SIMPO='/root/autodl-tmp/assignment/qwen2.5_05b_code_lora_simpo_merged'
MODEL_KTO='qwen2.5_05b_code_full_kto'
MODEL_GSPO='qwen2.5_05b_code_full_gspo'
MODEL_GRPO='qwen2.5_05b_code_full_grpo'
MODEL_DAPO='qwen2.5_05b_code_full_dapo'
```

空路径表示该 checkpoint 尚未提供，矩阵脚本会明确跳过，不会把它当成零分结果。

## 3. 下载公共模型

Qwen3 和 Qwen2.5-Coder Base 可以按注册表下载：

```bash
python a5_module/src/download_models.py --models qwen3,base
```

SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO 是团队训练产物，必须由对应训练模块提供合并后的 HuggingFace checkpoint。每个目录至少应包含：

```text
config.json
tokenizer_config.json 或 tokenizer.json
model.safetensors（或权重 index + shards）
```

## 4. 数据集配置

| 别名 | 路径 | 规模 | 必要字段 |
|---|---|---:|---|
| `mbpp_full257` | `test/sanitized/test-00000-of-00001.parquet` | 257 | prompt/instruction、test_list/tests |
| `humaneval_plus_100` | `datasets/processed/python_code/humaneval_plus_test_100.jsonl` | 100 | prompt、tests、entry signature |
| `gsm8k_200` | `datasets/processed/gsm8k/gsm8k_test.jsonl` | 200 | question、final_answer |
| `multipl_e_java_100` | `datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl` | 100 | prompt、tests、stop_tokens |
| `cruxeval_x_python_100` | `datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl` | 100 | question、final_answer |

准备或重新下载：

```bash
bash a5_module/scripts/prepare_datasets.sh
```

数据文件进入 runner 后统一转换为 JSON 型 `dict`，模型不接触 reference solution；参考答案只用于最终离线评测。

## 5. 运行参数

```bash
cp a5_module/configs/runtime.env.example a5_module/configs/runtime.env
```

`A5_MAX_INPUT_TOKENS` 默认是 `4096`，用于约束发送给模型的输入长度。它不会裁剪本地执行器使用的测试代码；主要用于避免 HumanEval+ 等包含超长测试程序的数据在小显存 GPU 上产生异常大的注意力张量。服务器显存充足时可以调高，设为 `0` 表示关闭该保护。

重要变量：

| 变量 | 默认值 | 含义 |
|---|---:|---|
| `LIMIT` | 0 | 0 为全量，1/3/20 用于 smoke |
| `BATCH_SIZE` | 4 | 模型生成 batch |
| `MAX_NEW_TOKENS` | 1024 | 最终候选最大生成长度 |
| `NUM_CANDIDATES` | 3 | BoN/Self-Consistency 候选数 |
| `TARGETED_CANDIDATES` | 3 | Adaptive/STAR-CG 定向候选数 |
| `TREE_WIDTH` | 3 | ToT 每层保留节点数 |
| `TREE_DEPTH` | 2 | ToT 搜索深度 |
| `BRANCHING_FACTOR` | 2 | ToT 非根节点分支数 |
| `TEST_TIMEOUT` | 5 | 单候选执行超时 |
| `OUTPUT_ROOT` | `a5_module/results` | 输出根目录 |

临时覆盖无需改文件：

```bash
LIMIT=3 BATCH_SIZE=1 MAX_NEW_TOKENS=256 bash a5_module/scripts/run_iid_table.sh
```

## 6. 配置和可运行性检查

只检查数据、checkpoint 文件和 tokenizer：

```bash
bash a5_module/scripts/check_assets.sh
```

进一步逐个加载所有本地模型权重：

```bash
LOAD_MODELS=true bash a5_module/scripts/check_assets.sh
```

报告保存在 `a5_module/results/preflight/preflight_report.json`，包含数据行数、无效字段、CUDA/Java 状态、模型完整性以及四张表中可运行/阻塞的组合数。

## 7. 三种验证等级

```bash
# 全部组合只做 route/dataset/CLI 检查，不生成
VALIDATION_LEVEL=routes bash a5_module/scripts/run_validation_suite.sh

# 推荐：每个方法至少真实生成一条，并覆盖五个数据集和三类 evaluator
VALIDATION_LEVEL=representative bash a5_module/scripts/run_validation_suite.sh

# 对所有已配置模型和表格组合各跑 LIMIT 条
VALIDATION_LEVEL=cartesian LIMIT=1 bash a5_module/scripts/run_validation_suite.sh
```

验证脚本支持断点续跑：已有 `metrics.json` 的代表性任务默认跳过；设置 `FORCE=true` 可重跑。

单独确认每个已配置 checkpoint 都能完成真实生成、代码提取和执行评分：

```bash
LIMIT=1 MAX_NEW_TOKENS=128 bash a5_module/scripts/run_model_smoke.sh
```

脚本会自动跳过空路径或不存在的本地 checkpoint；这类组合会在 preflight 报告中记为 blocked，而不会伪装成实验零分。

## 8. 全量运行

配置检查和 smoke 通过后：

```bash
LIMIT=0 nohup bash a5_module/scripts/run_all_tables.sh \
  > a5_module/results/full_tables.log 2>&1 &
tail -f a5_module/results/full_tables.log
```

九模型全矩阵只有在九个 checkpoint 均配置时才是完整实验。可使用 `REQUIRE_ALL_MODELS=true bash a5_module/scripts/check_assets.sh` 强制检查。
