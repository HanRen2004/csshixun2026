# 数据集、模型与运行配置

本页描述数据契约；本地/服务器的路径填写、模型自动探测、下载和一键预检请见 [`configs/README.md`](../configs/README.md)。

## 数据集

| 别名 | 任务 | 规模 | 角色 | 本地路径 |
|---|---:|---:|---|---|
| `mbpp_full257` | Python 代码生成 | 257 | IID 主集 | `test/sanitized/test-00000-of-00001.parquet` |
| `humaneval_plus_100` | Python 代码生成 | 100 | IID/近域补充 | `datasets/processed/python_code/humaneval_plus_test_100.jsonl` |
| `gsm8k_200` | 数学推理 | 200 | OOD | `datasets/processed/gsm8k/gsm8k_test.jsonl` |
| `multipl_e_java_100` | Java 代码生成 | 100 | 跨语言 OOD | `datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl` |
| `cruxeval_x_python_100` | 代码执行推理 | 100 | 任务类型 OOD | `datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl` |

统一配置位于 `a5_module/configs/datasets.yaml`。执行 `bash a5_module/scripts/prepare_datasets.sh` 可准备除项目自带 MBPP parquet 外的数据。

## 模型

模型通过 `a5_module/configs/models.env` 接入。运行器要求 checkpoint 能被 HuggingFace `AutoTokenizer.from_pretrained` 与 `AutoModelForCausalLM.from_pretrained` 加载，并提供兼容的 chat template/generate 接口。

```bash
cp a5_module/configs/models.env.example a5_module/configs/models.env
cp a5_module/configs/runtime.env.example a5_module/configs/runtime.env
```

模型矩阵预留 Base、SFT、DPO、KTO、SimPO、GSPO、GRPO、DAPO、Qwen3 九个槽位。空路径会被矩阵脚本跳过；这表示 checkpoint 尚未配置，而不是该实验得到空结果。

## 公平性约束

- 所有同数据集方法使用同一输入与评测器。
- `reference_solution/output` 只用于离线分析，不进入生成、repair、routing 或 selector prompt。
- Python/Java 代码以真实执行结果评分；GSM8K 与 CRUXEval-X 分别使用数值、Python literal 归一化精确匹配。
- 预测性表格数值不能写回 `metrics.json`，正式结果只由运行器生成。
