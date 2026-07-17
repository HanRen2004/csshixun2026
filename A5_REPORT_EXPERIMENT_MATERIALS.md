# A5 Report Experiment Materials

本文档用于写总结报告时直接取材。组织原则是“展示工作量 + 说明迭代关系 + 保留未完成空位”：已经完成的实验填入数值，尚未完成或未接入的数据集/模型/方法统一用 `-` 标记。

## 0. 指标与来源说明

### 指标

| 指标 | 含义 | 适用任务 |
| --- | --- | --- |
| Pass@1 | 单次生成/最终选择后，整题所有测试通过的比例 | 代码生成、数学问答 |
| Avg Test Pass | 所有 visible tests 的平均通过比例 | 代码生成 |
| Syntax Pass | 生成代码语法可解析比例 | 代码生成 |
| Passed Tests | 通过测试数 / 总测试数 | 代码生成 |
| Accuracy | 答案完全正确比例 | 数学问答 |
| Avg Tokens | 平均生成 token 数，用于估计推理成本 | 全部生成任务 |
| Elapsed | 实验耗时 | 全部生成任务 |
| Regression | 初始已通过样例在增强后退化的数量 | A5 推理增强 |

### 数据来源

| 来源 | 说明 |
| --- | --- |
| PPT/direct generation figure | 直接生成的模型微调方法结果，主要用于展示模型训练侧 baseline 能力 |
| Local A5 runner | 当前代码仓库内运行得到的 single、repair、adaptive、STAR-CG v1/v2/v2.1 结果 |
| Holdout/Ablation runs | STAR-CG v2 的泛化边界与消融实验结果 |
| Dataset extension runner | GSM8K-200 数学任务扩展实验结果 |

注意：PPT 图中的模型微调结果和本地 A5 runner 中的 checkpoint/提示词/解码设置可能不完全一致。报告中可以把它们分别表述为“训练侧 direct generation 结果”和“推理增强侧 A5 结果”，不要在没有额外校准前强行视为同一实验设置。

## 1. PPT Direct Generation Model Scores

这张表对应报告参考图 1：各种微调方法在 MBPP 上直接生成的 single 方法点数。可用于说明“模型训练本身已经形成一条 baseline 曲线”，A5 模块是在这些模型之上做 test-time inference enhancement。

| Family | Model / Method | Dataset | Inference Method | Pass@1 (%) | Avg Test Pass (%) | Syntax Pass (%) |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Base | Base Model | MBPP | single/direct | 36.96 | 40.59 | 97.28 |
| Base | SFT | MBPP | single/direct | 42.41 | 47.04 | 99.61 |
| RLHF | DPO | MBPP | single/direct | 19.46 | 22.55 | 94.94 |
| RLHF | KTO | MBPP | single/direct | 28.40 | 29.51 | 97.28 |
| RLHF | SimPO | MBPP | single/direct | 37.35 | 42.53 | 97.67 |
| RLVR | GSPO | MBPP | single/direct | 42.80 | 49.74 | 100.00 |
| RLVR | GRPO | MBPP | single/direct | 45.91 | 53.48 | 100.00 |
| RLVR | DAPO | MBPP | single/direct | 49.03 | 56.57 | 100.00 |

## 2. 域内代码生成实验表

表格定位：报告中的“域内实验表”。这里以 MBPP-full-257 为主，附带计划扩展但尚未完成的其他代码数据集空位。数值格式为百分数；`-` 表示尚未完成。

| Dataset | Language / Domain | Model | Method Family | Method | Pass@1 (%) | Avg Test Pass (%) | Passed Tests | Syntax Pass (%) | Tokens | Elapsed | Regression |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | baseline | single | 45.91 | 53.48 | 415/776 | 99.61 | 36,858 | 548s | 0 |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | baseline | repair | 46.30 | 54.51 | 423/776 | 99.61 | 59,197 | 1,564s | 0 |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | baseline | adaptive | 47.08 | 55.41 | 430/776 | 99.61 | 81,785 | 2,325s | 0 |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | main old | STAR-CG v1 | 49.03 | 55.28 | 429/776 | 100.00 | 78,469 | 2,063s | 0 |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | main | STAR-CG v2 full | 50.19 | 56.70 | 440/776 | 99.22 | 76,416 | 29.3m | 0 |
| MBPP-full-257 | Python / in-domain | Qwen3-0.6B | main | STAR-CG v2.1 full | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | full_sft | baseline | single | 10.51 | 14.82 | 115/776 | - | 16,822 | 305s | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | baseline | repair | 11.67 | 15.98 | 124/776 | - | 49,484 | 709s | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | baseline | adaptive | 13.23 | 18.04 | 140/776 | - | 100,434 | 1,444s | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | main old | STAR-CG v1 | 14.79 | 19.59 | 152/776 | - | 119,750 | 1,749s | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | main old | STAR-CG v1 no-template | 11.67 | 16.75 | 130/776 | - | 121,865 | 1,798s | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | main | STAR-CG v2 full | 42.41 | 48.71 | 378/776 | - | 156,306 | 49.4m | 0 |
| MBPP-full-257 | Python / in-domain | full_sft | main | STAR-CG v2.1 full | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | DPO | baseline | single | 2.72 | 2.84 | 22/776 | - | 93,885 | 1,152s | 0 |
| MBPP-full-257 | Python / in-domain | DPO | baseline | repair | 3.89 | 3.99 | 31/776 | - | 200,689 | 2,482s | 0 |
| MBPP-full-257 | Python / in-domain | DPO | baseline | adaptive | 4.67 | 5.15 | 40/776 | - | 408,728 | 5,016s | 0 |
| MBPP-full-257 | Python / in-domain | DPO | main old | STAR-CG v1 | 6.61 | 7.22 | 56/776 | - | 347,968 | 4,192s | 0 |
| MBPP-full-257 | Python / in-domain | DPO | main | STAR-CG v2 full | 23.74 | 27.06 | 210/776 | - | 608,809 | 139.0m | 0 |
| MBPP-full-257 | Python / in-domain | SimPO | baseline | single | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | SimPO | baseline | repair | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | SimPO | baseline | adaptive | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | SimPO | main old | STAR-CG v1 | - | - | - | - | - | - | - |
| MBPP-full-257 | Python / in-domain | SimPO | main | STAR-CG v2 full | 40.86 | 48.32 | 375/776 | - | 166,683 | 32.1m | 0 |
| MBPP-full-257 | Python / in-domain | SimPO | main | STAR-CG v2.1 full | 42.41 | 49.48 | 384/776 | - | 158,619 | 65.9m | 0 |
| Python-OOD-100 | Python / out-of-distribution code | Qwen3-0.6B | baseline | single | - | - | - | - | - | - | - |
| Python-OOD-100 | Python / out-of-distribution code | Qwen3-0.6B | main | STAR-CG v2.1 | - | - | - | - | - | - | - |
| Java-100 | Java / cross-language code | Qwen3-0.6B | baseline | single | - | - | - | - | - | - | - |
| Java-100 | Java / cross-language code | Qwen3-0.6B | main | STAR-CG v2.1 | - | - | - | - | - | - | - |
| CPP-100 | C++ / cross-language code | Qwen3-0.6B | baseline | single | - | - | - | - | - | - | - |
| CPP-100 | C++ / cross-language code | Qwen3-0.6B | main | STAR-CG v2.1 | - | - | - | - | - | - | - |

## 3. 域外数学推理实验表

表格定位：报告中的“域外实验表”。这里用 GSM8K-200 作为数学域外任务，用于检验 STAR-CG 思想是否能迁移到非代码任务。指标格式为 Accuracy / Correct / Avg Tokens / Avg Time。

| Dataset | Domain | Model | Method Family | Method | Accuracy (%) | Correct | Avg Tokens | Avg Time | Delta vs CoT |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| GSM8K-200 | Math reasoning | Qwen3-0.6B | baseline | baseline_direct | 13.00 | 26/200 | 28.0 | 4.67s | - |
| GSM8K-200 | Math reasoning | Qwen3-0.6B | baseline | CoT | 43.00 | 86/200 | 111.4 | 10.31s | 0 |
| GSM8K-200 | Math reasoning | Qwen3-0.6B | baseline | self_consistency-3 | 45.00 | 90/200 | 401.1 | 13.31s | +4 correct |
| GSM8K-200 | Math reasoning | Qwen3-0.6B | main | math_STAR-CG v2.1 | 44.50 | 89/200 | 159.0 | 13.98s | +3 correct |
| GSM8K-200 | Math reasoning | SimPO | baseline | baseline_direct | - | - | - | - | - |
| GSM8K-200 | Math reasoning | SimPO | baseline | CoT | 30.50 | 61/200 | 184.9 | 11.11s | 0 |
| GSM8K-200 | Math reasoning | SimPO | baseline | self_consistency-3 | - | - | - | - | - |
| GSM8K-200 | Math reasoning | SimPO | main | math_STAR-CG v2.1 | 30.00 | 60/200 | 230.7 | 13.91s | -1 correct |
| GSM8K-200 | Math reasoning | full_sft | baseline | CoT | - | - | - | - | - |
| GSM8K-200 | Math reasoning | full_sft | main | math_STAR-CG v2.1 | - | - | - | - | - |
| GSM8K-200 | Math reasoning | DPO | baseline | CoT | - | - | - | - | - |
| GSM8K-200 | Math reasoning | DPO | main | math_STAR-CG v2.1 | - | - | - | - | - |

## 4. 模型-方法提升矩阵

表格定位：报告中的“模型-方法提升矩阵”。单元格格式为 `Pass@1% / Avg Test Pass%`。这个表突出 test-time 方法相对 single 的提升趋势；没有完成的组合用 `-` 保留。

### 4.1 本地 A5 Runner 矩阵：MBPP-full-257

| Method | Qwen3-0.6B | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| single | 45.91 / 53.48 | 10.51 / 14.82 | 2.72 / 2.84 | - |
| repair | 46.30 / 54.51 | 11.67 / 15.98 | 3.89 / 3.99 | - |
| adaptive | 47.08 / 55.41 | 13.23 / 18.04 | 4.67 / 5.15 | - |
| STAR-CG v1 | 49.03 / 55.28 | 14.79 / 19.59 | 6.61 / 7.22 | - |
| STAR-CG v1 no-template | - | 11.67 / 16.75 | - | - |
| STAR-CG v2 full | 50.19 / 56.70 | 42.41 / 48.71 | 23.74 / 27.06 | 40.86 / 48.32 |
| STAR-CG v2.1 full | - | - | - | 42.41 / 49.48 |

### 4.2 训练侧模型占位矩阵：PPT Direct Generation + 待补增强

单元格格式为 `Pass@1% / Avg Test Pass%`。目前只有 direct/single 来自 PPT 图，其余增强方法尚未对这些训练侧模型逐一跑完。

| Method | Base Model | SFT | DPO | KTO | SimPO | GSPO | GRPO | DAPO |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| single/direct | 36.96 / 40.59 | 42.41 / 47.04 | 19.46 / 22.55 | 28.40 / 29.51 | 37.35 / 42.53 | 42.80 / 49.74 | 45.91 / 53.48 | 49.03 / 56.57 |
| repair | - | - | - | - | - | - | - | - |
| adaptive | - | - | - | - | - | - | - | - |
| STAR-CG v1 | - | - | - | - | - | - | - | - |
| STAR-CG v2 full | - | - | - | - | - | - | - | - |
| STAR-CG v2.1 full | - | - | - | - | - | - | - | - |

## 5. 消融实验矩阵

表格定位：报告中的“消融实验矩阵”。数据集为 MBPP-full-257，方法为 STAR-CG v2 及其 w/o 变体。单元格格式为 `Pass@1% / Avg Test Pass% / Passed Tests`。

| Ablation Mode | Qwen3-0.6B | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| full | 50.19 / 56.70 / 440/776 | - | - | 40.86 / 48.32 / 375/776 |
| w/o_template | 49.03 / 55.80 / 433/776 | - | - | 39.69 / 47.42 / 368/776 |
| w/o_hints | 50.19 / 56.57 / 439/776 | - | - | 39.30 / 45.36 / 352/776 |
| w/o_adaptive | 49.03 / 55.54 / 431/776 | - | - | 33.85 / 39.43 / 306/776 |

可写入报告的消融结论素材：

| 观察点 | Qwen3-0.6B | SimPO |
| --- | --- | --- |
| template 贡献 | 去掉 template 后 pass@1 下降 1.16 pct，passed tests 少 7 个 | 去掉 template 后 pass@1 下降 1.17 pct，passed tests 少 7 个 |
| hints 贡献 | 去掉 hints 后 pass@1 基本不变，passed tests 少 1 个 | 去掉 hints 后 pass@1 下降 1.56 pct，passed tests 少 23 个 |
| adaptive 贡献 | 去掉 adaptive 后 pass@1 下降 1.16 pct，passed tests 少 9 个 | 去掉 adaptive 后 pass@1 下降 7.01 pct，passed tests 少 69 个 |

## 6. Heldout / 泛化边界与其他结果

表格定位：报告中的“其他表”，用于说明 visible-test adaptation 的可信边界。Holdout 单元格格式为 `adapt-pass@1% / adapt-avg% / holdout-pass%`。

### 6.1 Holdout 泛化验证

| Dataset | Method | Qwen3-0.6B | full_sft | DPO | SimPO |
| --- | --- | ---: | ---: | ---: | ---: |
| MBPP-full-257 | STAR-CG v2 last_holdout | 50.58 / 55.11 / 51.75 | 42.41 / 47.21 / 44.75 | - | 42.02 / 46.63 / 46.69 |
| MBPP-full-257 | STAR-CG v2 first_holdout | - | - | - | 38.91 / 42.20 / 42.02 |
| MBPP-full-257 | STAR-CG v2.1 holdout | - | - | - | - |

### 6.2 MBPP-20 预实验

单元格格式为 `Pass@1% / Avg Test Pass% / Passed Tests`。

| Method | Qwen3-0.6B | full_sft | DPO | SimPO |
| --- | ---: | ---: | ---: | ---: |
| single | 65.00 / 75.41 / 46/61 | - | - | - |
| repair | 65.00 / 78.69 / 48/61 | - | - | - |
| adaptive | 65.00 / 77.05 / 47/61 | - | - | - |
| STAR-CG v1 | 95.00 / 98.36 / 60/61 | - | - | - |
| STAR-CG v1 no-template | - | - | - | - |
| STAR-CG v2 | - | - | - | - |
| STAR-CG v2.1 | - | - | - | - |

### 6.3 Smoke Test / 工程连通性

这些结果主要证明数据集适配、runner、输出格式、指标统计链路可运行，不作为正式 benchmark。

| Dataset | Model | Method | Limit | Primary Metric | Avg Tokens | Avg Time |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| GSM8K toy | Qwen3-0.6B | CoT | 2 | acc=100.00% | 55.5 | 4.81s |
| GSM8K toy | Qwen3-0.6B | math_STAR-CG v2.1 | 2 | acc=100.00% | 79.5 | 12.63s |
| MBPP tiny | Qwen3-0.6B | baseline_direct | 1 | pass@1=0.00% | 77.0 | 8.13s |
| MBPP tiny | Qwen3-0.6B | signature_alignment | 2 | pass@1=50.00% | 49.0 | 6.56s |
| MBPP tiny | Qwen3-0.6B | single_round_repair | 1 | pass@1=0.00% | 96.0 | 11.04s |
| MBPP tiny | Qwen3-0.6B | STAR-CG v2 | 1 | pass@1=100.00% | 144.0 | 27.09s |
| MBPP tiny | Qwen3-0.6B | STAR-CG v2.1 | 1 | pass@1=100.00% | 144.0 | 18.02s |

## 7. Baseline / 主方法迭代关系素材

这部分对应报告参考图 2：PPT 中的 A5 进阶要求本身可以作为 baseline 方法来源，而 STAR-CG 是在这些 baseline 基础上的组合与改造。

| 阶段 | 方法 | 角色 | 当前实现 / 对应实验 |
| --- | --- | --- | --- |
| 0 | single/direct | 最基础直接生成 | MBPP-full-257 single；GSM8K baseline_direct |
| 1 | Self-Consistency | 多路径采样与答案一致性选择 | GSM8K self_consistency-3；代码侧可对应 BoN/self_consistency 预留 |
| 2 | Best-of-N | 多候选生成与重排序 | A5 advanced 中的 bon / selector 思路；STAR-CG 的 candidate pool |
| 3 | Reflexion / repair | 根据失败信息进行反思修正 | repair baseline；STAR-CG repair stage |
| 4 | Tree-of-Thoughts / search | 多路径生成、评分、扩展、剪枝 | adaptive routing；STAR-CG repair/regen/template 多候选选择 |
| 5 | Test-Time Scaling comparison | 效果与成本比较 | tokens、elapsed、regression、ablation、holdout 表 |
| 6 | STAR-CG v1 | signature + counterexample hints + templates + adaptive routing | MBPP-full-257 STAR-CG v1 |
| 7 | STAR-CG v2 | structured failure analysis + robust selector + ablation/holdout | MBPP-full-257 STAR-CG v2 |
| 8 | STAR-CG v2.1 | 保守修复提示、细粒度 failure class、selector audit、stage token cost | SimPO full-257 v2.1；GSM8K math_STAR-CG v2.1 |

## 8. 接口与协作关系清单

本项目的接口可以按一条以数据为核心的流水线理解：外部接入“训练好的模型 + 数据集记录”，内部各模块通过 Python `dict`、JSON 或 JSONL 传递任务、候选与测试反馈，最终输出逐样本结果和汇总指标。模型生成的原始文本会先解码并提取代码/答案，再进入执行、选择和统计阶段。

### 8.1 总体数据流

| 阶段 | 输入数据 | 内部表示 | 输出数据 | 协作关系 |
| --- | --- | --- | --- | --- |
| 数据集适配 | parquet / json / jsonl / csv | `row: dict` | 统一 task records | 把不同数据集映射为 `task/prompt`、`tests`、`entry point`、`setup` 等统一字段 |
| 模型加载 | 模型目录、tokenizer 配置、device 参数 | model + tokenizer | 可调用的生成接口 | Qwen3、SFT、DPO、SimPO 等模型原则上复用 HuggingFace CausalLM 接口 |
| Prompt 构造 | task record、方法配置、可选执行反馈 | `messages: list[dict]` | system/user messages | single/BoN 使用任务与候选风格；repair/STAR-CG 继续加入 passed/failed tests、failure hints |
| 模型生成与解码 | messages、generation args | token ids / raw text | decoded code or answer | `generate` 负责批处理，解码器从 `Final code` 或答案格式中抽取有效内容 |
| 执行反馈 | candidate code、visible tests、setup | result records | pass/fail、traceback、actual/expected | 为 repair、failure analysis、routing 和 selector 提供可见测试证据 |
| Failure analysis | 失败测试、异常类型、输出差异 | failure JSON | failure class、hints、route decision | STAR-CG v2/v2.1 将原始日志压缩为模型和路由可使用的结构化信息 |
| 候选扩展 | 当前最佳候选、route、hints | candidate records | repair / regen / template candidates | 路由决定是否追加计算，prompt 决定向模型展示哪些失败证据 |
| Selector | candidates、visible-test score、risk metadata | ranking/audit record | final candidate | 优先提高测试通过数，并通过保守选择降低 regression |
| 指标与报告 | cases、initial/final candidates、运行成本 | metrics dict | JSON / JSONL / Markdown 表 | 输出 Pass@1、Avg Test Pass、syntax、tokens、elapsed、holdout、ablation 等指标 |

### 8.2 模型接口与推理参数

| 接口项 | 典型内容 | 传入推理架构后的作用 |
| --- | --- | --- |
| `model_path` | Qwen3、SFT、DPO、SimPO 等本地模型目录 | 决定加载哪一个训练或微调后的权重 |
| tokenizer | 模型目录中的 tokenizer/chat template | 把统一 messages 转成该模型可接受的 token 输入，并负责输出解码 |
| 生成参数 | `max_new_tokens`、`temperature`、`top_p`、`batch_size` | 控制回答长度、采样多样性、吞吐和显存占用 |
| 设备参数 | `device_map`、dtype、CUDA device | 决定单卡/多卡放置方式和推理精度 |
| 方法参数 | candidate 数、repair/regen 开关、templates、hints | 决定采用 single、baseline 或 STAR-CG 的哪条推理路径 |
| 评测参数 | test timeout、memory limit、holdout mode | 控制代码沙箱约束以及 visible/holdout 测试协议 |

当前几类模型虽然训练方式不同，但只要能够提供与 `AutoModelForCausalLM.generate` 等价的接口，就能直接接入同一推理架构。若后续模型采用 vLLM、远程 API 或不同 chat template，只需在“模型加载 + messages 编码/解码”边界增加适配器，下游 candidate、case 和 metrics 的 JSON 结构无需改变。

### 8.3 测试输入、内部 JSON 与输出

| 数据对象 | 主要字段示例 | 产生位置 | 消费位置 |
| --- | --- | --- | --- |
| 外部任务记录 | `task_id`、`prompt/task`、`test_list`、`entry_point`、`setup` | 数据集文件 | 数据适配层、prompt 构造层 |
| Prompt 消息 | `[{"role": "system", "content": ...}, {"role": "user", "content": ...}]` | 各 reasoning 方法 | tokenizer / model generation |
| Candidate record | `candidate_id`、`candidate_type`、`raw_text`、`code`、`test_results`、`score` | 生成与执行阶段 | failure analysis、selector、case analysis |
| Test result | `test`、`passed`、`error_type`、`stderr`、`diagnosis` | 执行器 | repair prompt、route、selector、metrics |
| Case record | `task_id`、`initial`、`candidates`、`selected`、`failure_analysis` | 完整推理流程 | `cases.jsonl`、案例分析脚本 |
| Metrics record | total、Pass@1、Avg Test Pass、tokens、elapsed、regression 等 | 汇总阶段 | `metrics.json`、README、报告表格 |

测试输入在文件层面可以是 parquet、JSON、JSONL 或 CSV；加载后统一为 JSON-like Python 字典。内部数据不依赖某个具体文件格式，而是依赖上述字段契约。逐题结果通常写入 `cases.jsonl`，每行一个完整 case；整体统计写入 `metrics.json`；模型输出则保留 `raw_text`，同时保存解码和清洗后的 `code` 或 final answer，便于复核抽取是否正确。

### 8.4 数据边界与协作约束

1. `reference code/reference answer` 可以随数据集记录保留，用于离线核对或数据分析，但不得进入 prompt、repair、route 或 selector，避免答案泄漏。
2. 可见测试负责生成执行反馈并驱动 repair/regen；holdout 测试只用于最终验证，不参与候选生成和选择。
3. 推理模块只依赖统一 task/candidate/test-result 字段，因此训练侧只需交付可加载模型目录，数据侧只需交付可适配的数据记录。
4. 统计与报告层读取已经落盘的 JSON/JSONL，不再调用模型，从而可以独立复算指标、生成表格和进行 case analysis。

## 9. 可以直接写入报告的实验现象

1. MBPP-full-257 上，Qwen3 的 direct single 已经较强：45.91% Pass@1，53.48% Avg Test Pass。
2. 在同一 Qwen3 模型上，repair 与 adaptive 有小幅提升，但 STAR-CG v1 提升更明显：single 45.91% -> STAR-CG v1 49.03%。
3. STAR-CG v2 在 Qwen3 上进一步达到 50.19% Pass@1、56.70% Avg Test Pass，说明 v2 的 structured failure analysis 与 robust selector 有增益。
4. SimPO 上，STAR-CG v2.1 相比 v2 有提升：40.86% -> 42.41% Pass@1，passed tests 从 375/776 到 384/776。
5. 消融中，SimPO 对 adaptive routing 更敏感；去掉 adaptive 后 pass@1 从 40.86% 降到 33.85%。
6. GSM8K-200 上，CoT 是主要增益来源；math_STAR-CG v2.1 在 Qwen3 上接近 self-consistency-3，但 token 成本明显更低。
7. Holdout 结果说明：默认 STAR-CG 结果属于 visible-test adaptation；已有 holdout 表可作为可信边界说明，而不是把 visible-test 结果直接当成 hidden-test 泛化结果。
