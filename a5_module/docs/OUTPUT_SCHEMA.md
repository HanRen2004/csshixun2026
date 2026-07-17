# 输入输出与协作接口

## 输入

外部文件可以是 JSON、JSONL 或 Parquet，进入运行器后统一为 Python `dict`。代码任务的核心字段是 `id/task_id`、`prompt/question`、`tests/test_list`、`signature`；答案任务使用 `question` 与 `final_answer`。模型参数通过 CLI/env 传入，不写入数据样本。

## 内部对象

| 对象 | 关键字段 | 用途 |
|---|---|---|
| task record | task、tests、signature、metadata | 数据适配后的任务 |
| candidate | response、code/completion、candidate_type、new_tokens | 一次生成候选 |
| test result | passed、passed_tests、total_tests、diagnostic | 外部验证证据 |
| failure analysis | class、severity、confidence、evidence、hints | v2/v2.1 路由依据 |
| case | initial、candidates、selected、audit | 单样本完整轨迹 |
| metrics | pass@1/accuracy、test pass、tokens、elapsed | 聚合结果 |

## 输出

每个标准运行目录至少包含：

| 文件 | 格式 | 含义 |
|---|---|---|
| `metrics.json` | JSON | 标准化汇总指标，供表格脚本读取 |
| `predictions.jsonl` 或 `cases.jsonl` | JSONL | 每题候选、选择结果与执行证据 |
| `failed_cases.jsonl` | JSONL | 失败样本，供案例分析 |
| `run_config.json` | JSON | 非 Python legacy runner 的运行参数快照 |
| `experiment_index.csv/.md` | CSV/Markdown | 全部标准运行的索引 |

## 系统协作

上游 A2/A4 等训练模块只需交付模型目录；A5 不依赖训练框架内部状态。下游展示或报告模块读取 `metrics.json`/JSONL，不需要解析终端日志。未来替换为 vLLM 或远程 API 时，只需替换模型加载与 generation adapter，candidate、failure、case 和 metrics 协议保持不变。
