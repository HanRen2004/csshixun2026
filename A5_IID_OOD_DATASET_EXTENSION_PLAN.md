# A5 IID/OOD Dataset Extension Plan

本文档记录下一阶段的五数据集扩展方案。目标不是一次性把所有空格跑满，而是用较小但有解释力的样本量补充 IID/OOD 证据，并服务最终报告中的“域内实验表、域外实验表、模型-方法提升矩阵、消融/边界表”。

## 1. 数据集下载与抽样状态

已经新增统一准备脚本：

```bash
python scripts/prepare_datasets/prepare_extended_datasets.py --limit 100
```

也可以通过总入口运行：

```bash
python scripts/prepare_datasets/prepare_all.py --datasets extended_ood --limit 100
```

| 数据集 | 任务定位 | IID/OOD 定位 | HF 来源 | 抽样文件 | 样本数 | 当前状态 |
| --- | --- | --- | --- | --- | ---: | --- |
| GSM8K | 数学推理主实验 | OOD | `gsm8k/main` | `datasets/processed/gsm8k/gsm8k_test_100.jsonl` | 100 | 已下载、已可跑 |
| MultiPL-E MBPP Java | Java 代码生成主实验 | OOD | `nuprl/MultiPL-E`, config `mbpp-java` | `datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl` | 100 | 已下载、需 Java evaluator |
| HumanEval+ | Python 代码生成补充集 | IID-like / Python transfer | `evalplus/humanevalplus` | `datasets/processed/python_code/humaneval_plus_test_100.jsonl` | 100 | 已下载、已可跑 visible tests |
| MultiPL-E MBPP C++ | C/C++ 方向补充集 | OOD | `nuprl/MultiPL-E`, config `mbpp-cpp` | `datasets/processed/cpp_code/multipl_e_mbpp_cpp_test_100.jsonl` | 100 | 已下载、需 C++ evaluator |
| CRUXEval-X Python | 代码执行推理 | OOD | `xhwl/cruxeval-x`, split `Python` | `datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl` | 100 | 已下载、需 exact-match runner 接入 |

对应 config：

| 数据集 | Config |
| --- | --- |
| GSM8K-100 | `configs/datasets/gsm8k_100.yaml` |
| HumanEval+-100 | `configs/datasets/humaneval_plus_100.yaml` |
| MultiPL-E MBPP Java-100 | `configs/datasets/multipl_e_mbpp_java_100.yaml` |
| MultiPL-E MBPP C++-100 | `configs/datasets/multipl_e_mbpp_cpp_100.yaml` |
| CRUXEval-X Python-100 | `configs/datasets/cruxeval_x_python_100.yaml` |

## 2. 域内实验表设计

域内实验用于回答：A5/STAR-CG 在 Python 代码生成任务上是否稳定优于传统 test-time scaling baseline。

推荐先选一个经典模型作为主表模型：`qwen2.5_05b_code_full_sft`。如果时间允许，再补 `Qwen3-0.6b` 作为强通用模型对照。

| Dataset | Domain | Model | single / direct | repair | adaptive | STAR-CG v1 | STAR-CG v2 | STAR-CG v2.1 | 指标 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| MBPP-full-257 | Python in-domain | full_sft | 已有 | 已有 | 已有 | 已有 | 已有 | - | pass@1, avg test pass, syntax, tokens, time, regression |
| MBPP-full-257 | Python in-domain | Qwen3-0.6B | 已有 | 已有 | 已有 | 已有 | 已有 | - | pass@1, avg test pass, syntax, tokens, time, regression |
| HumanEval+-100 | Python transfer | full_sft | 待跑 | 待跑 | - | - | 待跑 | 待跑 | pass@1, test pass, syntax, runtime error, tokens, time |
| HumanEval+-100 | Python transfer | Qwen3-0.6B | smoke 已通 | 待跑 | - | - | 待跑 | 待跑 | pass@1, test pass, syntax, runtime error, tokens, time |

说明：

- HumanEval+ 虽然不是 MBPP 原分布，但仍是 Python 代码生成，因此可作为“域内/近域补充集”。
- 当前统一 runner 已支持 HumanEval+ 的 Python visible tests；但它不是 evalplus 官方沙箱评估，只适合作为本项目内的一致性评估。
- `adaptive` 和 `STAR-CG v1` 的 full MBPP runner 是 MBPP 专用脚本；HumanEval+ 上优先跑 dataset runner 中已接入的 `baseline_direct`、`single_round_repair`、`star_cg_v2`、`star_cg_v21`。

## 3. 域外实验表设计

域外实验用于回答：A5 架构思想能否迁移到非 Python-MBPP 任务，以及边界在哪里。

| Dataset | Domain | Model | baseline | other baseline | main old | main | 当前可跑性 | 指标 |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| GSM8K-100 | Math reasoning | Qwen3-0.6B | baseline_direct | CoT, self_consistency-3 | - | math_STAR-CG v2.1 | 可直接跑 | accuracy, correct, avg tokens, avg time |
| GSM8K-100 | Math reasoning | SimPO | baseline_direct | CoT, self_consistency-3 | - | math_STAR-CG v2.1 | 可直接跑 | accuracy, correct, avg tokens, avg time |
| MultiPL-E MBPP Java-100 | Java code generation | full_sft / Qwen3 | single | repair-like | - | STAR-CG-style | 需补 Java compile evaluator | compile rate, pass@1, test pass, tokens, time |
| MultiPL-E MBPP C++-100 | C++ code generation | full_sft / Qwen3 | single | repair-like | - | STAR-CG-style | 需补 C++ compile evaluator | compile rate, pass@1, test pass, tokens, time |
| CRUXEval-X Python-100 | Code execution reasoning | Qwen3 | direct | CoT | - | execution_STAR-CG-style | 需补 exact-match runner | accuracy, exact match, tokens, time |

最小但有结论价值的域外实验：

| 优先级 | 实验 |
| ---: | --- |
| 1 | GSM8K-100: Qwen3 + baseline_direct / CoT / self_consistency-3 / math_STAR-CG v2.1 |
| 2 | GSM8K-100: SimPO + CoT / math_STAR-CG v2.1，必要时补 baseline_direct / self_consistency-3 |
| 3 | HumanEval+-100: full_sft + baseline_direct / single_round_repair / STAR-CG v2 / STAR-CG v2.1 |
| 4 | CRUXEval-X Python-100: Qwen3 + direct / CoT，补 exact-match runner 后运行 |
| 5 | MultiPL-E Java/C++: 先实现 compile evaluator，再各跑 20 条 smoke，最后扩到 100 条 |

## 4. 推荐报告表格

### 4.1 域内/近域代码生成表

单元格建议格式：`Pass@1 / Avg Test Pass / Syntax / Tokens`。

| Dataset | Model | single/direct | repair | adaptive | STAR-CG v1 | STAR-CG v2 | STAR-CG v2.1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MBPP-full-257 | full_sft | 10.51 / 14.82 / - / 16,822 | 11.67 / 15.98 / - / 49,484 | 13.23 / 18.04 / - / 100,434 | 14.79 / 19.59 / - / 119,750 | 42.41 / 48.71 / - / 156,306 | - |
| MBPP-full-257 | Qwen3-0.6B | 45.91 / 53.48 / 99.61 / 36,858 | 46.30 / 54.51 / 99.61 / 59,197 | 47.08 / 55.41 / 99.61 / 81,785 | 49.03 / 55.28 / 100.00 / 78,469 | 50.19 / 56.70 / 99.22 / 76,416 | - |
| HumanEval+-100 | full_sft | - | - | - | - | - | - |
| HumanEval+-100 | Qwen3-0.6B | smoke only | - | - | - | - | - |

### 4.2 域外实验表

单元格建议格式：`Primary metric / Avg Tokens / Avg Time`。

| Dataset | Model | direct | CoT / repair baseline | self-consistency / adaptive | main method |
| --- | --- | ---: | ---: | ---: | ---: |
| GSM8K-100 | Qwen3-0.6B | - | smoke only | - | - |
| GSM8K-100 | SimPO | - | - | - | - |
| MultiPL-E Java-100 | full_sft | - | - | - | - |
| MultiPL-E C++-100 | full_sft | - | - | - | - |
| CRUXEval-X Python-100 | Qwen3-0.6B | - | - | - | - |

### 4.3 模型-方法提升矩阵

数据集建议先固定为 MBPP-full-257；HumanEval+-100 可作为第二张补充矩阵。

| Method | Qwen3-0.6B | full_sft | DPO | SimPO | GSPO | GRPO | DAPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single/direct | 45.91 / 53.48 | 10.51 / 14.82 | 2.72 / 2.84 | - | - | - | - |
| repair | 46.30 / 54.51 | 11.67 / 15.98 | 3.89 / 3.99 | - | - | - | - |
| adaptive | 47.08 / 55.41 | 13.23 / 18.04 | 4.67 / 5.15 | - | - | - | - |
| STAR-CG v1 | 49.03 / 55.28 | 14.79 / 19.59 | 6.61 / 7.22 | - | - | - | - |
| STAR-CG v2 | 50.19 / 56.70 | 42.41 / 48.71 | 23.74 / 27.06 | 40.86 / 48.32 | - | - | - |
| STAR-CG v2.1 | - | - | - | 42.41 / 49.48 | - | - | - |

## 5. 当前可直接运行的命令

GSM8K-100 smoke：

```bash
python scripts/run_experiment.py \
  --config configs/datasets/gsm8k_100.yaml \
  --method cot \
  --model_path Qwen3-0.6b \
  --limit 2 \
  --max_new_tokens 256 \
  --output_dir results/smoke_gsm8k_100_qwen3_cot2
```

HumanEval+-100 smoke：

```bash
python scripts/run_experiment.py \
  --config configs/datasets/humaneval_plus_100.yaml \
  --method baseline_direct \
  --model_path Qwen3-0.6b \
  --limit 1 \
  --max_new_tokens 256 \
  --output_dir results/smoke_humaneval_plus_100_qwen3_direct1
```

GSM8K-100 正式建议：

```bash
python scripts/run_experiment.py --config configs/datasets/gsm8k_100.yaml --method baseline_direct --model_path Qwen3-0.6b --limit 0 --output_dir results/gsm8k_100/qwen3/baseline_direct
python scripts/run_experiment.py --config configs/datasets/gsm8k_100.yaml --method cot --model_path Qwen3-0.6b --limit 0 --output_dir results/gsm8k_100/qwen3/cot
python scripts/run_experiment.py --config configs/datasets/gsm8k_100.yaml --method self_consistency-3 --model_path Qwen3-0.6b --limit 0 --output_dir results/gsm8k_100/qwen3/self_consistency_3
python scripts/run_experiment.py --config configs/datasets/gsm8k_100.yaml --method math_star_cg_v21 --model_path Qwen3-0.6b --limit 0 --output_dir results/gsm8k_100/qwen3/math_star_cg_v21
```

HumanEval+-100 正式建议：

```bash
python scripts/run_experiment.py --config configs/datasets/humaneval_plus_100.yaml --method baseline_direct --model_path qwen2.5_05b_code_full_sft --limit 0 --output_dir results/humaneval_plus_100/full_sft/baseline_direct
python scripts/run_experiment.py --config configs/datasets/humaneval_plus_100.yaml --method single_round_repair --model_path qwen2.5_05b_code_full_sft --limit 0 --output_dir results/humaneval_plus_100/full_sft/single_round_repair
python scripts/run_experiment.py --config configs/datasets/humaneval_plus_100.yaml --method star_cg_v2 --model_path qwen2.5_05b_code_full_sft --limit 0 --output_dir results/humaneval_plus_100/full_sft/star_cg_v2
python scripts/run_experiment.py --config configs/datasets/humaneval_plus_100.yaml --method star_cg_v21 --model_path qwen2.5_05b_code_full_sft --limit 0 --output_dir results/humaneval_plus_100/full_sft/star_cg_v21
```

## 6. 需要补的工程项

| 工程项 | 影响数据集 | 必要性 |
| --- | --- | --- |
| Java compile/test evaluator | MultiPL-E MBPP Java | 必须，否则只能生成不能自动评分 |
| C++ compile/test evaluator | MultiPL-E MBPP C++ | 必须，否则只能生成不能自动评分 |
| code_execution_reasoning exact-match runner | CRUXEval-X Python | 必须，否则不能统计 accuracy |
| HumanEval+ 官方 evalplus 沙箱适配 | HumanEval+ | 可选；当前 visible tests 可跑，但不是官方完整 evalplus pipeline |
| OOD summary script | 全部扩展数据集 | 建议，用于统一生成报告矩阵 |

## 7. 报告解释口径

1. MBPP-full-257 是主 IID 代码生成实验，用于说明 A5 主方法相对 baseline 的核心提升。
2. HumanEval+-100 是 Python 近域补充集，用于检验 Python 代码生成结论是否只依赖 MBPP。
3. GSM8K-100 是数学 OOD，用于展示 A5 思想迁移到非代码任务后的收益与边界。
4. MultiPL-E Java/C++ 是跨语言 OOD，用于展示未来扩展方向；在 evaluator 完成前先作为数据接入工作量展示。
5. CRUXEval-X 是代码执行推理 OOD，用于补足“代码不只是生成，还包括理解与执行”的维度。
