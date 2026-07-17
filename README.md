# A5 推理增强模块：STAR-CG v2.1

> **模块全称：** Spec-Test Adaptive Reasoning with Counterexample-Guided Hints v2.1  
> **中文名称：** 基于规格与测试、由反例提示引导的自适应推理框架 v2.1  
> **模块定位：** 位于训练模型与最终答案之间的可插拔 Test-Time Reasoning 层，不更新模型权重。

本文档按照个人模块 README 模板组织。主文只描述最终提交模块 **STAR-CG v2.1**；版本迭代、实验流程、完整结果和参考文献统一放在附录。更细的技术说明见[架构文档](a5_module/docs/ARCHITECTURE.md)、[数据与模型协议](a5_module/docs/DATA_MODELS.md)、[输入输出协议](a5_module/docs/OUTPUT_SCHEMA.md)、[实验结果与图表](a5_module/docs/EXPERIMENT_COVERAGE.md)和[可运行性验证记录](a5_module/docs/VALIDATION.md)。

## 目录

- [1. 模块概述](#1-模块概述)
- [2. 环境、模型与数据依赖](#2-环境模型与数据依赖)
- [3. 文件结构与接口边界](#3-文件结构与接口边界)
- [4. 基础要求实现与演示](#4-基础要求实现与演示)
- [5. 进阶要求实现与演示](#5-进阶要求实现与演示)
- [6. 与团队系统的集成说明](#6-与团队系统的集成说明)
- [7. 已知问题与后续改进](#7-已知问题与后续改进)
- [附录 A：STAR-CG 版本迭代](#附录-astar-cg-版本迭代)
- [附录 B：实验流程、结果与解读](#附录-b实验流程结果与解读)
- [附录 C：验证、复现与运行记录](#附录-c验证复现与运行记录)
- [附录 D：参考文献](#附录-d参考文献)

---

## 1. 模块概述

### 1.1 模块名称

**A5 推理增强策略：STAR-CG v2.1**

STAR-CG 是 **Spec-Test Adaptive Reasoning with Counterexample-Guided Hints** 的缩写。名称中的四个关键词分别对应本模块的核心设计：

- **Spec-Test**：将任务描述、公开函数签名和可见测试共同视为可执行规格；
- **Adaptive Reasoning**：依据失败类型按需触发修复、重生成或模式候选，而非统一增加预算；
- **Counterexample-Guided Hints**：把失败断言、异常类型和 actual/expected 差异转化为下一轮生成可用的反例约束；


### 1.2 模块说明

课程项目从 A1 到 A4 依次完成数据构造、监督微调、偏好数据构造和偏好/强化学习训练。A5 位于整条链路末端：它加载训练完成的 Base、SFT、DPO、SimPO 或 RLVR 模型，在不进行梯度更新的前提下，通过额外推理计算提高最终输出质量。

![图 1：A5 模块在课程系统中的定位](a5_module/docs/images/a5_system_positioning.svg)

**图 1：A5 模块在课程系统中的定位。** A1-A4 负责数据构造与模型训练，A5 接收训练后的模型 checkpoint、任务及可见测试，在不更新模型参数的条件下执行测试时推理增强，并输出最终答案、逐题审计记录和汇总指标。

单次生成的代码可能语法正确但功能错误，也可能出现函数名、参数数量、返回类型、边界条件或输出格式问题。STAR-CG v2.1 不依赖文本相似度判断代码，而是把 Python 测试、Java 编译执行或答案归一化结果作为外部证据，构成“生成—验证—分析—扩展—选择”的闭环。

![图 2：STAR-CG v2.1 模块主架构](a5_module/docs/images/star_cg_v21_architecture.jpg)

**图 2：STAR-CG v2.1 模块主架构。** 系统先根据可见测试完成公平签名对齐和初始代码生成，再通过测试执行获得反例；细化失败诊断与结构化提示驱动置信度感知路由，并采用 Minimal-Preservation Repair、Targeted Regeneration 和 Template Candidate 扩展候选，最终由 Execution-Guided Best-of-N 与 Post-Selection Audit 给出可审计结果。

图 1 由 PlantUML 生成，可编辑源文件为 [a5_system_positioning.puml](a5_module/docs/diagrams/a5_system_positioning.puml)；图 2 采用最终 STAR-CG v2.1 架构设计图。

### 1.3 完成情况概览

| 类型 | 完成情况 |
|---|---|
| 基础要求 | 完成 CoT/few-shot 输出协议、代码抽取、语法检查、MBPP assert 执行、统一指标与逐题记录 |
| 进阶要求 | 完成 Self-Consistency、Best-of-N、Reflexion、Tree of Thoughts、TTS 效果/成本比较及最终 STAR-CG v2.1 |
| 最终模块 | 完成结构化失败分析、分层反例提示、自适应多动作路由、最小修改修复、稳健选择、回退保护与 Selector Audit |
| 独立演示 | 提供单方法 Python 入口、四张实验表批量脚本、三类 evaluator 和 dry-run/smoke/full 三档运行方式 |
| 团队集成 | 接收 HuggingFace 兼容 checkpoint 与 JSON/JSONL/Parquet，输出 JSON/JSONL/CSV/Markdown/PNG/PDF |
| 工程验证 | 五个数据集通过字段检查；当前已配置模型可完成加载、生成、代码抽取和执行评分；详细状态见[验证记录](a5_module/docs/VALIDATION.md) |

---

## 2. 环境、模型与数据依赖

### 2.1 运行环境

| 项目 | 要求 |
|---|---|
| Python | 推荐 3.10–3.12；当前验证环境为 Python 3.13.2 |
| 深度学习 | PyTorch、Transformers、Accelerate |
| 数据处理 | pandas、pyarrow、datasets、PyYAML、tqdm |
| 可视化 | matplotlib |
| GPU | dry-run 不需要；正式模型推理建议 CUDA GPU，0.5B/0.6B 模型建议至少 8 GB 显存 |
| Java | MultiPL-E Java 评测需要 JDK 17+；安装脚本会把依赖下载到 `vendor/javatuples-1.2.jar` |
| 操作系统 | 推荐 Linux/AutoDL；Windows 可使用 Git Bash 或 WSL 执行 `.sh` 脚本 |

依赖版本下限见 [requirements.txt](a5_module/requirements.txt)。

### 2.2 模型依赖

模型通过 [configs/models.env.example](a5_module/configs/models.env.example) 和 [configs/models.yaml](a5_module/configs/models.yaml) 注册。模型目录需兼容 HuggingFace `AutoTokenizer.from_pretrained`、`AutoModelForCausalLM.from_pretrained` 与 `generate` 接口。

| 模型槽位 | 默认名称或来源 | 用途 |
|---|---|---|
| Qwen3 | `Qwen3-0.6b` / `Qwen/Qwen3-0.6B` | IID、OOD 与方法对比主模型 |
| Base | `Qwen2.5-Coder-0.5B-Instruct` | 未微调代码模型基线 |
| SFT | `qwen2.5_05b_code_full_sft` | 监督微调模型 |
| DPO | `qwen2.5_05b_code_lora_dpo_merged` | 偏好优化模型 |
| SimPO | `qwen2.5_05b_code_lora_simpo_merged` | v2/v2.1 与消融代表模型 |
| KTO | `qwen2.5_05b_code_full_kto` | KTO 偏好优化模型 |
| GSPO | `qwen2.5_05b_code_full_gspo` | GSPO 强化学习模型与模型—方法矩阵槽位 |
| GRPO | `qwen2.5_05b_code_full_grpo` | GRPO 强化学习模型与模型—方法矩阵槽位 |
| DAPO | `qwen2.5_05b_code_full_dapo` | DAPO 强化学习模型与模型—方法矩阵槽位 |

配置本机路径：

```bash
cp a5_module/configs/models.env.example a5_module/configs/models.env
cp a5_module/configs/runtime.env.example a5_module/configs/runtime.env
python a5_module/src/configure_models.py --check
python a5_module/src/configure_models.py
source a5_module/configs/models.env
```

公共 Base/Qwen3 模型可按注册表下载：

```bash
python a5_module/src/download_models.py --models qwen3,base
```

SFT、DPO、SimPO、KTO、GSPO、GRPO、DAPO 应由上游训练模块提供合并后的 checkpoint。未配置槽位会被矩阵脚本明确标为 blocked/skip，不会被当作零分结果。换机与服务器配置见[配置指南](a5_module/configs/README.md)。

### 2.3 数据集或样例数据依赖

| 数据集别名 | 规模 | 任务类型 | 实验角色 | 配置内相对路径 |
|---|---:|---|---|---|
| `mbpp_full257` | 257 | Python 代码生成 | IID 主集、模型矩阵、消融 | `test/sanitized/test-00000-of-00001.parquet` |
| `humaneval_plus_100` | 100 | Python 代码生成 | IID/近域补充 | `datasets/processed/python_code/humaneval_plus_test_100.jsonl` |
| `gsm8k_200` | 200 | 数学推理 | OOD | `datasets/processed/gsm8k/gsm8k_test.jsonl` |
| `multipl_e_java_100` | 100 | Java 代码生成 | 跨语言 OOD | `datasets/processed/java_code/multipl_e_mbpp_java_test_100.jsonl` |
| `cruxeval_x_python_100` | 100 | 代码执行推理 | 任务类型 OOD | `datasets/processed/code_execution/cruxeval_x_python_test_100.jsonl` |

统一数据注册表为 [configs/datasets.yaml](a5_module/configs/datasets.yaml)。准备命令：

```bash
bash a5_module/scripts/prepare_datasets.sh
```

### 2.4 安装步骤

在项目根目录执行：

```bash
# 推荐：创建模块独立环境并安装依赖
bash a5_module/scripts/setup_env.sh
source .venv-a5/bin/activate

# 或在已有 Conda/venv 环境中安装
python -m pip install -r a5_module/requirements.txt
```

安装后先运行资产检查：

```bash
# 检查 Python/CUDA/Java、数据文件、模型目录和实验覆盖
bash a5_module/scripts/check_assets.sh

# 进一步逐个加载已配置模型
LOAD_MODELS=true bash a5_module/scripts/check_assets.sh
```

---

## 3. 文件结构与接口边界

### 3.1 文件结构

```text
a5_module/
├── README.md                         # 本文档
├── requirements.txt                 # Python 依赖
├── configs/
│   ├── datasets.yaml                # 数据集别名、路径与任务类型
│   ├── models.yaml                  # 模型注册表
│   ├── experiment_manifest.yaml     # 四张实验表组合清单
│   ├── models.env.example           # 模型路径模板
│   └── runtime.env.example          # 预算、batch、timeout 等运行参数
├── methods/
│   ├── direct.py                    # Direct baseline
│   ├── chain_of_thought.py          # CoT baseline
│   ├── best_of_n.py                 # Best-of-N
│   ├── self_consistency.py          # Self-Consistency
│   ├── reflexion.py                 # Reflexion
│   ├── tree_of_thoughts.py          # Tree of Thoughts
│   ├── tts_budgeted.py              # Budgeted Best-of-N + Repair
│   ├── adaptive_tts.py              # Adaptive TTS
│   ├── star_cg_v1.py                # 历史版本入口
│   ├── star_cg_v2.py                # 历史版本入口
│   └── star_cg_v21.py               # 最终 STAR-CG v2.1 入口
├── src/
│   ├── common.py                    # 配置、路径、JSON/JSONL/Parquet 公共接口
│   ├── engines/                     # 自包含推理引擎
│   │   ├── a5_advanced_reasoning.py # Direct/CoT/BoN/SC/Reflexion
│   │   ├── a5_adaptive_reasoning.py # Adaptive TTS
│   │   ├── a5_star_cg_reasoning.py  # STAR-CG v1
│   │   ├── a5_star_cg_v2_reasoning.py # STAR-CG v2
│   │   └── a5_star_cg_v21_reasoning.py # STAR-CG v2.1
│   ├── run_python_method.py         # Python 代码生成适配与执行评测
│   ├── run_java_method.py           # Java 编译执行评测
│   ├── run_answer_reasoning.py      # 数学/代码执行答案评测
│   ├── run_tree_of_thoughts.py      # ToT 搜索执行器
│   ├── preflight.py                 # 资产预检
│   ├── validate_suite.py            # 实验组合路由检查
│   └── summarize_results.py         # 标准结果汇总
├── scripts/                         # 环境、数据、验证、单表和全表启动脚本
├── docs/                            # 架构、接口、实验、验证与图片
├── results/                         # 运行结果、预检报告和 README 演示记录
└── vendor/                           # Java 评测依赖下载目录
```

各独立方法的算法阶段与命令示例见 [methods/README.md](a5_module/methods/README.md)。

### 3.2 接口边界

| 类型 | 来源或去向 | 数据格式 | 说明 |
|---|---|---|---|
| 模型输入 | A2/A4 训练模块 | checkpoint 路径、tokenizer、chat template | A5 不读取优化器、梯度或训练器内部状态 |
| 任务输入 | 数据准备模块 | JSON、JSONL、Parquet | 进入 runner 后统一为 Python `dict` |
| 运行输入 | shell/CLI | 字符串、数值、布尔值 | 控制模型、预算、batch、超时、设备和输出目录 |
| 中间对象 | A5 内部 | JSON 可序列化 dict/list | task、messages、candidate、test result、failure analysis、selector audit |
| 最终输出 | 展示、报告或下游系统 | JSON、JSONL、CSV、Markdown | 下游无需解析控制台日志 |

#### 任务输入字段

| 字段 | 类型 | 是否必需 | 说明 |
|---|---|---:|---|
| `task_id` / `id` | string/int | 否 | 逐题追踪标识；缺失时使用行号 |
| `prompt` / `instruction` / `question` | string | 是 | 自然语言任务描述 |
| `test_list` / `tests` | list[string] | 代码任务必需 | 可执行测试或断言 |
| `test_imports` / `setup_code` | list/string | 否 | 测试依赖与初始化代码 |
| `entry_signature` / `signature` | string | 否 | 目标入口函数约束 |
| `final_answer` | string/number | 答案任务必需 | 只用于离线评测，不进入生成 Prompt |
| `reference_solution` / `output` | string | 否 | 仅用于离线分析，不进入 repair、routing 或 selector |

#### 输出文件

| 输出文件 | 格式 | 说明 |
|---|---|---|
| `metrics.json` | JSON | Pass@1/Accuracy、Avg Test Pass、syntax/compile、tokens、elapsed、regression 等汇总指标 |
| `cases.jsonl` / `predictions.jsonl` | JSONL | 每题初始候选、扩展候选、执行证据、路由、选择结果和 audit |
| `failed_cases.jsonl` | JSONL | 失败样本，供案例分析 |
| `run_config.json` | JSON | 本次运行参数快照 |
| `experiment_index.csv/.md` | CSV/Markdown | 多目录实验索引 |

完整字段协议见 [docs/OUTPUT_SCHEMA.md](a5_module/docs/OUTPUT_SCHEMA.md)。

---

## 4. 基础要求实现与演示

### 4.1 基础功能说明

课程 PDF 第 16–18 页与 PPT 第 35–37 页将 A5 基础要求概括为：公平比较训练前后模型；使用 CoT few-shot Prompt 输出 `Reasoning / Key steps / Final code`；抽取最终代码；执行语法检查与 MBPP tests；保存汇总指标和逐题结果。

本模块对这些要求的实现如下：

| 基础要求 | 实现方式 | 对应文件 |
|---|---|---|
| Base/DPO 公平比较 | 同一数据别名、同一 evaluator 和同一运行参数，仅替换 `model_path` | `configs/models.env`、`methods/direct.py` |
| CoT few-shot Prompt | 强制 Reasoning、Key steps、Final code 三段式输出，评测只抽取最终代码 | `methods/chain_of_thought.py`、`src/run_python_method.py` |
| 代码抽取 | 从 Markdown code fence/Final code 中提取完整程序 | `src/run_python_method.py` |
| 语法与功能验证 | Python AST/子进程 tests；Java `javac + java -ea`；答案归一化匹配 | `src/run_python_method.py`、`src/run_java_method.py`、`src/run_answer_reasoning.py` |
| 结果落盘 | 统一写出 metrics、cases/predictions、failed cases 和配置快照 | `src/common.py`、`src/summarize_results.py` |

### 4.2 基础功能实现路径

```text
数据集记录
  -> 字段统一与测试完整性检查
  -> CoT Prompt: Reasoning / Key steps / Final code
  -> tokenizer + model.generate
  -> Final code 抽取
  -> 语法检查
  -> 子进程执行可见测试
  -> metrics.json + cases.jsonl
```

基础评测仍使用外部执行结果，而不是要求模型输出 reference code 的文本复现。这样能够把“代码长得像答案”和“代码确实满足功能”区分开。

### 4.3 基础功能输入格式与样例

最小 Python 代码任务：

```json
{
  "task_id": 0,
  "prompt": "Write a function square_sum(values) that returns the sum of squares.",
  "test_list": [
    "assert square_sum([1, 2, 3]) == 14",
    "assert square_sum([]) == 0"
  ],
  "entry_signature": "def square_sum(values):"
}
```

同一道题在 Direct、CoT、DPO 或 Base 模型之间比较时，任务记录与 evaluator 保持不变。

### 4.4 基础功能演示命令

先使用 dry-run 验证数据与命令路由：

```bash
python a5_module/methods/chain_of_thought.py \
  --dataset mbpp_full257 \
  --model_path Qwen3-0.6b \
  --output_dir a5_module/results/demo/basic_cot \
  --limit 1 --dry_run
```

运行 20 条 CoT 基础演示：

```bash
python a5_module/methods/chain_of_thought.py \
  --dataset mbpp_full257 \
  --model_path Qwen3-0.6b \
  --output_dir a5_module/results/demo/basic_cot \
  --limit 20 --batch_size 1 --max_new_tokens 512
```

公平比较 Base 与 DPO 时，只替换模型路径：

```bash
source a5_module/configs/models.env

python a5_module/methods/chain_of_thought.py \
  --dataset mbpp_full257 --model_path "$MODEL_BASE" \
  --output_dir a5_module/results/basic/base_cot --limit 20

python a5_module/methods/chain_of_thought.py \
  --dataset mbpp_full257 --model_path "$MODEL_DPO" \
  --output_dir a5_module/results/basic/dpo_cot --limit 20
```

### 4.5 基础功能输出格式

基础示例会输出标准 `metrics.json` 和逐题 JSONL。以下截图来自保存于 [results/readme_demo/basic_cot_mbpp20_metrics.json](a5_module/results/readme_demo/basic_cot_mbpp20_metrics.json) 的 20 条 MBPP CoT 运行记录及其逐题案例；该小样本用于展示功能链路，不替代全量主实验。

### 4.6 基础功能结果截图

![基础要求：真实 PowerShell 中的 CoT 与 MBPP 汇总指标](a5_module/docs/images/basic_requirement_metrics_powershell.png)

<p align="center"><b>图 3　基础要求演示：真实 PowerShell 中读取 CoT 与 MBPP 汇总指标</b></p>

![基础要求：真实 PowerShell 中的代码抽取与逐测试点结果](a5_module/docs/images/basic_requirement_case_powershell.png)

<p align="center"><b>图 4　基础要求演示：Final Code 抽取、语法检查与 3/3 可见测试执行结果</b></p>

图 3 显示该运行完成 20 条任务，语法通过率为 100%，Pass@1 为 55%，并输出 39/61 的测试点通过数。图 4 展示其中一个真实逐题记录：系统从模型响应中抽取 `sort_matrix` 函数，通过 Python 语法检查，并在三个可见测试上全部通过。两张截图均来自带有“肖筠毅”标识的本机 Windows PowerShell 会话。

---

## 5. 进阶要求实现与演示

### 5.1 选择的进阶要求

课程 PDF 第 17–18 页与 PPT 第 38 页提出五项进阶方向。本模块不仅提供各方法独立入口，还将其组合并改进为最终 STAR-CG v2.1。

| 课程进阶要求 | 完成情况 | 独立入口 | 在 STAR-CG v2.1 中的作用 |
|---|---|---|---|
| Self-Consistency | 完成 | `methods/self_consistency.py` | 多路径候选与一致性选择对照 |
| Best-of-N | 完成 | `methods/best_of_n.py` | 多候选池与执行证据排序基础 |
| Reflexion | 完成 | `methods/reflexion.py` | 失败反馈驱动 repair candidate |
| Tree of Thoughts | 完成 | `methods/tree_of_thoughts.py` | 多分支扩展、价值评分与剪枝对照 |
| TTS 效果/成本比较 | 完成 | `methods/tts_budgeted.py`、`methods/adaptive_tts.py` | 按失败状态追加计算并统计 token/elapsed |
| 最终个人模块 STAR-CG v2.1 | 完成 | `methods/star_cg_v21.py` | 结构化反馈、定向扩展、稳健选择和审计 |

### 5.2 进阶功能：STAR-CG v2.1

#### 功能说明

简单 Best-of-N 会为所有样本生成更多候选；普通 Reflexion 通常把原始 traceback 直接交回模型。对 0.5B/0.6B 小模型而言，这两种做法容易增加成本，却未必提供明确的修复方向。STAR-CG v2.1 将额外计算拆成可解释的阶段：

1. **Fair Signature Alignment**：从 visible tests 提取被调用的公开入口和参数数量，约束所有候选使用同一外部接口；
2. **Initial Generation**：先生成一个低成本初始候选并执行测试；
3. **Structured Failure Analysis**：将原始结果转换为 failure class、severity、confidence、evidence 和 notes；
4. **Layered Counterexample Hints**：区分通用错误证据与任务特定提示；
5. **Adaptive Multi-Action Routing**：依据失败类型触发 minimal repair、targeted regeneration 或 pattern candidate；
6. **Robust Selector**：以测试通过数为主证据，结合语法、运行风险、候选来源和长度排序；
7. **Regression Guard**：增强候选不优于 initial 时保留初始答案；
8. **Selector Audit 与 Stage Cost**：记录候选为何被选择/拒绝，以及每个阶段消耗的 token。

#### Prompt 构造

STAR-CG v2.1 的 Prompt 不是一个固定模板，而是由任务状态动态组装：

| Prompt 类型 | 注入信息 | 约束目的 |
|---|---|---|
| Initial Prompt | 任务描述、fair signature、输出协议 | 只提供公平接口，不泄露 reference solution |
| Failure Analysis Prompt/Data | failed assert、error type、actual/expected、stderr 摘要 | 把原始日志转换为可操作证据 |
| Minimal Repair Prompt | 当前代码、已通过测试、失败证据、最小修改要求 | 保留正确部分，降低大范围重写回退 |
| Targeted Regeneration Prompt | 任务规格、主要 failure class、分层 hints | 严重失败时重新规划解法，而非继续修补错误结构 |
| Output Contract | 单个完整代码块、正确入口、禁止 demo/test/main 污染 | 提高代码抽取和外部调用稳定性 |

Reference code、reference solution 和标准答案不会进入 initial、repair、routing 或 selector Prompt。完整公平性约束见 [docs/DATA_MODELS.md](a5_module/docs/DATA_MODELS.md)。

#### 实现路径

| 文件或脚本 | 作用 |
|---|---|
| `methods/star_cg_v21.py` | 最终模块的独立 CLI 入口，声明 v2.1 阶段和保守 selector |
| `methods/method_entry.py` | 将统一参数路由到 Python、Java 或答案任务 evaluator |
| `src/run_python_method.py` | 统一 Python 数据字段、调用核心流程并标准化输出 |
| `src/run_java_method.py` | Java 候选生成、编译、断言执行和反馈修复 |
| `src/run_answer_reasoning.py` | GSM8K/CRUXEval-X 答案归一化与一致性评测 |
| `configs/runtime.env.example` | 候选数、生成长度、超时、搜索宽度和输入长度保护 |
| `scripts/run_iid_table.sh` | IID 方法对比 |
| `scripts/run_ood_table.sh` | OOD 方法对比 |
| `scripts/run_model_method_matrix.sh` | 模型—方法矩阵 |
| `scripts/run_ablation_table.sh` | 组件消融 |

#### 演示命令

单独运行 STAR-CG v2.1：

```bash
python a5_module/methods/star_cg_v21.py \
  --dataset mbpp_full257 \
  --model_path qwen2.5_05b_code_lora_simpo_merged \
  --output_dir a5_module/results/demo/star_cg_v21 \
  --limit 20 --batch_size 1 \
  --targeted_candidates 3 --max_new_tokens 1024
```

全量 257 条运行：

```bash
python a5_module/methods/star_cg_v21.py \
  --dataset mbpp_full257 \
  --model_path qwen2.5_05b_code_lora_simpo_merged \
  --output_dir a5_module/results/full/star_cg_v21_simpo \
  --limit 0 --batch_size 4 \
  --targeted_candidates 3 --max_new_tokens 1024
```

后台运行：

```bash
mkdir -p a5_module/results/logs
nohup python a5_module/methods/star_cg_v21.py \
  --dataset mbpp_full257 \
  --model_path qwen2.5_05b_code_lora_simpo_merged \
  --output_dir a5_module/results/full/star_cg_v21_simpo \
  --limit 0 --batch_size 4 --targeted_candidates 3 --max_new_tokens 1024 \
  > a5_module/results/logs/star_cg_v21_simpo.log 2>&1 &
tail -f a5_module/results/logs/star_cg_v21_simpo.log
```

#### 输出格式

v2.1 的 `cases.jsonl` 除最终代码外，还保存 initial candidate、failure analysis、候选池、route、selector audit 和分阶段 token；`metrics.json` 聚合初始/最终质量、增量、候选数、token、耗时与 regression。

#### 示例图片

以下两张截图来自 [results/readme_demo/advanced_star_cg_v21_simpo257_metrics.json](a5_module/results/readme_demo/advanced_star_cg_v21_simpo257_metrics.json) 及对应逐题 JSONL，分别展示 SimPO + STAR-CG v2.1 的全量 MBPP-257 汇总结果和候选级选择审计。

![进阶要求：真实 PowerShell 中的 STAR-CG v2.1 全量运行指标](a5_module/docs/images/advanced_requirement_metrics_powershell.png)

<p align="center"><b>图 5　进阶要求演示：STAR-CG v2.1 全量运行指标与回退控制</b></p>

![进阶要求：真实 PowerShell 中的 STAR-CG v2.1 候选选择审计](a5_module/docs/images/advanced_requirement_audit_powershell.png)

<p align="center"><b>图 6　进阶要求演示：结构化失败、路由动作与 Selector Audit</b></p>

图 5 显示该运行将初始 Pass@1 从 23.35% 提升到 42.41%，Avg Test Pass 达到 49.48%，通过 384/776 个测试点，且 `regression_count=0`。图 6 展示 `task_id=17` 的真实改进案例：初始候选因 `syntax_error` 仅通过 0/3 测试，路由器保留初始候选并触发定向重生成和最小修复，最终选择 `minimal_repair` 候选并通过 3/3 测试。两张截图共同说明最终模块不仅增加候选，还通过定向修复、稳健选择和审计字段控制“初始正确、增强后变错”的风险。

---

## 6. 与团队系统的集成说明

### 6.1 上下游协作

| 阶段 | 上游输入 | A5 处理 | 下游输出 |
|---|---|---|---|
| 模型接入 | A2/A4 提供 checkpoint 目录 | 通过模型槽位和 HuggingFace adapter 加载 | 统一生成接口 |
| 数据接入 | A1/测试模块提供 JSON/JSONL/Parquet | 注册数据别名并转换为 task record | 统一任务对象 |
| 推理增强 | task、tests、模型、runtime config | Prompt、生成、执行、失败分析、路由、选择 | final candidate、audit |
| 指标汇总 | cases/predictions | 统一字段与聚合 | metrics、CSV、Markdown |
| 展示报告 | metrics/CSV/PNG/PDF | 表格与绘图脚本 | README、汇报与案例分析 |

### 6.2 接入步骤

1. 上游训练模块把合并后的模型目录写入 `configs/models.env`；
2. 数据模块把文件路径、任务类型和字段约定写入 `configs/datasets.yaml`；
3. 调用 `methods/star_cg_v21.py` 或四张表脚本；
4. 下游读取 `metrics.json` 与 JSONL，不解析控制台日志；
5. 调用 `scripts/summarize_results.sh` 生成统一实验索引。

```bash
bash a5_module/scripts/summarize_results.sh
python a5_module/scripts/plot_final_experiments.py
```

未来若切换到 vLLM、远程 API 或新的 chat template，只需要替换模型加载、messages 编码与输出解码 adapter；candidate、test result、failure analysis、case 和 metrics 协议可以保持不变。

---

## 7. 已知问题与后续改进

| 问题 | 当前原因 | 后续改进 |
|---|---|---|
| Visible-test selector 存在适应性偏差 | 同一组测试既提供反馈又参与候选选择 | 扩大 first/last holdout，并加入完全隐藏测试 |
| Template/pattern 泛化边界 | 部分规则来自已观察题型 | 降低规则优先级，扩展通用 evidence 与 learned verifier |
| 雷达图受归一化方式影响 | 多指标压缩到相对 0–100 | 只作为总结图，主结论仍使用原始表、Pareto 图和增益图 |
| Java evaluator 依赖 JDK/JAR | 跨语言任务需要编译环境 | 固定容器镜像和 JDK 版本，补充编译诊断单元测试 |
| 答案归一化覆盖有限 | 当前主要处理数值与 Python literal | 加入符号等价、结构化执行 verifier |
| 模型矩阵受 checkpoint 可用性影响 | 部分训练模型需由上游提供 | 运行前执行 preflight；缺失模型明确 blocked，不写入伪结果 |
| 多随机种子统计不足 | 全矩阵运行成本较高 | 对关键模型/方法增加 3–5 个随机种子和置信区间 |

---

## 附录 A：STAR-CG 版本迭代

最终提交模块是 v2.1，本附录用于说明其形成过程。

### A.1 思想起点

早期实验发现，Direct 是稳定的低成本起点；Reflexion 能修复局部错误；Best-of-N 扩大候选覆盖，但 naive Best-of-N + Repair 可能同时增加错误候选与 token。由此形成核心判断：**Test-Time Scaling 不应等同于无差别增加采样，而应依据执行反馈分配预算。**

课程进阶要求提供 Best-of-N、Self-Consistency、Reflexion、Tree of Thoughts 与 TTS 比较框架；个人调研进一步引入 Self-Debugging、CEGIS、CodeT 与 AlphaCodium 的思想，将代码生成组织为测试驱动的多阶段流程。

### A.2 三个版本的改进关系

| 版本 | 核心思想 | 主要新增 | 解决的问题 | 阶段局限 |
|---|---|---|---|---|
| v1 | 生成—执行—反例—扩展—选择闭环 | Fair Signature、counterexample hints、spec-template、adaptive repair/regen、visible selector | 把执行反馈从最终评分转化为下一轮生成约束 | hints/template 偏启发式，failure 信息缺少统一结构 |
| v2 | 结构化失败分析与稳健选择 | failure JSON、分层 hints、多动作 route、robust selector、holdout、ablation | 提高路由精度、实验可解释性与回退控制 | 格式、入口和签名错误仍需细化 |
| v2.1 | 保守修复与后验审计 | `format_error`、`empty_code`、`missing_entry_function`、`signature_mismatch`、minimal repair、selector audit、stage cost | 适配小模型常见输出问题，减少破坏正确部分的修复 | 仍需要更多 hidden-test 与多随机种子验证 |

![图 A-1：STAR-CG v1 主架构](a5_module/docs/images/star_cg_v1_architecture.jpg)

<p align="center"><b>图 A-1　STAR-CG v1：执行反馈驱动的反例提示、自适应路由与 Execution-Guided Best-of-N 闭环</b></p>

v1 将可见测试从最终评分工具前移为推理过程中的反馈来源：先做公平签名对齐和初始生成，测试失败后构造 counterexample-guided hints，再按错误情况选择 Hint Repair、Targeted Regeneration 或 Template Candidate，最后依据实际测试通过情况完成候选选择。

![图 A-2：STAR-CG v2 主架构](a5_module/docs/images/star_cg_v2_architecture.jpg)

<p align="center"><b>图 A-2　STAR-CG v2：结构化失败诊断与置信度感知多动作路由</b></p>

v2 在 v1 闭环上加入统一 failure schema，把严重程度、主要失败类型、证据和模式置信度显式化；General Hints 与 Task-Specific Hints 分层构造，多动作路由同时保留初始候选并按置信度分配修复预算，从而增强决策可解释性与回退能力。

```text
v1：测试驱动闭环
  -> v2：failure / hints / routing / selector 结构化
  -> v2.1：接口错误优先 + minimal repair + selector audit + stage cost
```

更完整的 v1 实施过程与数据流见 [docs/ARCHITECTURE.md](a5_module/docs/ARCHITECTURE.md)。

---

## 附录 B：实验流程、结果与解读

### B.1 实验流程

```text
资产预检
  -> 基础 Direct/CoT 与课程进阶 baselines
  -> STAR-CG v1/v2/v2.1
  -> IID 与 OOD 方法对比
  -> 模型—方法矩阵
  -> holdout 与 ablation
  -> metrics 汇总
  -> 表格、Pareto、热力图、消融图和雷达图
```

所有同数据集方法共用输入、评测器和主要生成配置。Reference solution 只用于离线分析，不进入 Prompt、repair、routing 或 selector。指标定义与统计口径见[实验覆盖文档](a5_module/docs/EXPERIMENT_COVERAGE.md#指标解释与统计口径)。

### B.2 四张核心实验表

#### B.2.1 IID Python 代码生成

![Qwen3-0.6B 在 MBPP-full-257 与 HumanEval+100 上的 IID 对比](a5_module/docs/final_experiment_table/iid.png)

<p align="center"><b>表 B-1　IID Python 代码生成方法对比</b></p>

STAR-CG v2.1 在 MBPP 与 HumanEval+ 的 Pass@1、Avg Test Pass 和 passed tests 上取得最高综合结果。Tree of Thoughts 是较强的搜索式基线，但 token 与耗时明显更高；v1 的语法通过率突出，v2/v2.1 的主要增益进一步来自语义修复与稳健选择。

#### B.2.2 OOD 数学、跨语言代码与执行推理

![Qwen3-0.6B 在 GSM8K、Java 与 CRUXEval-X 上的 OOD 对比](a5_module/docs/final_experiment_table/ood.png)

<p align="center"><b>表 B-2　三类 OOD 推理任务的方法对比</b></p>

GSM8K 缺少细粒度执行反馈，因此宽搜索和一致性方法更有竞争力；Java 与 CRUXEval-X 能提供编译、执行或结构化反馈，STAR-CG v2.1 的失败分类和定向修复优势更明显。

#### B.2.3 模型—方法矩阵

![不同模型与推理方法的 MBPP Pass@1/Avg Test Pass 矩阵](a5_module/docs/final_experiment_table/model_method.png)

<p align="center"><b>表 B-3　MBPP-full-257 模型—方法提升矩阵</b></p>

v2.1 在各模型列中保持最高值，说明推理增强收益能够跨越 SFT、偏好优化与 RLVR checkpoint。训练决定能力起点，测试时推理在不同起点上提供二次增益；较弱模型的绝对提升通常更大。

#### B.2.4 组件消融

![SimPO + STAR-CG v2 的组件消融](a5_module/docs/final_experiment_table/ablation.png)

<p align="center"><b>表 B-4　SimPO + STAR-CG v2 组件消融实验</b></p>

adaptive routing、failure analysis 与 robust selector 是主要质量来源；selector 和 regression guard 在平均指标之外还承担防止回退的安全职责。Template 与 pattern candidate 单项增益较小，说明主方法并不依赖单一闭集模板。

### B.3 汇报可视化

#### 质量—成本 Pareto

![IID 质量—成本 Pareto](a5_module/docs/final_experiment_table/figures/iid_quality_cost_pareto.png)

STAR-CG v2.1 在两个 IID 数据集上均位于左上方 Pareto 前沿；Tree of Thoughts 虽然正确率较高，但处于高 token、高耗时区域。

#### 模型—方法热力图

![模型—方法 Pass@1 热力图](a5_module/docs/final_experiment_table/figures/model_method_pass_at_1_heatmap.png)

单元格第一行是 Pass@1，第二行是相对同模型 Direct 的绝对增益。v2.1 在全部模型列保持最高结果。

#### 消融贡献与回退风险

![消融贡献与 Regression 风险](a5_module/docs/final_experiment_table/figures/ablation_contribution_regression.png)

条形表示移除组件后的 Pass@1 降幅，紫色菱形表示非零 Regression。质量贡献与安全贡献在图中被同时区分。

#### 效果—耗时—预算综合雷达图

![代表性方法效果—耗时—预算雷达图](a5_module/docs/final_experiment_table/figures/mbpp_effect_cost_radar.png)

质量维度使用“当前值/最高值”，效率维度使用“最低成本/当前成本”，统一归一化到 0–100。雷达面积仅用于汇报总结，不作为新的主指标；具体得分见 [radar_normalized_scores.csv](a5_module/docs/final_experiment_table/data/radar_normalized_scores.csv)。

### B.4 四张表运行命令

```bash
# IID、OOD、模型矩阵、消融
bash a5_module/scripts/run_iid_table.sh
bash a5_module/scripts/run_ood_table.sh
bash a5_module/scripts/run_model_method_matrix.sh
bash a5_module/scripts/run_ablation_table.sh

# 串行运行并汇总
bash a5_module/scripts/run_all_tables.sh

# 重新生成 PNG/PDF 图表
python a5_module/scripts/plot_final_experiments.py
```

---

## 附录 C：验证、复现与运行记录

### C.1 三档验证

```bash
# 1. 路由、数据、CLI 和配置检查，不生成模型输出
VALIDATION_LEVEL=routes LIMIT=1 \
  bash a5_module/scripts/run_validation_suite.sh

# 2. 每种独立方法至少真实生成一条，覆盖五个数据集和三类 evaluator
VALIDATION_LEVEL=representative LIMIT=1 MAX_NEW_TOKENS=128 \
  bash a5_module/scripts/run_validation_suite.sh

# 3. 对全部已配置模型和表格组合各运行 LIMIT 条
VALIDATION_LEVEL=cartesian LIMIT=1 \
  bash a5_module/scripts/run_validation_suite.sh
```

当前验证记录覆盖 Direct、CoT、Best-of-N、Self-Consistency、Reflexion、Tree of Thoughts、TTS-Budgeted、Adaptive、STAR-CG v1、v2 和 v2.1，以及 Python、Java、数学与代码执行推理三类 evaluator。详细环境和组合数量见 [docs/VALIDATION.md](a5_module/docs/VALIDATION.md)。

### C.2 正式运行建议

```bash
# 先检查数据和模型
LOAD_MODELS=true bash a5_module/scripts/check_assets.sh

# 全量实验；LIMIT=0 表示使用配置中的完整数据集
mkdir -p a5_module/results/logs
nohup env LIMIT=0 BATCH_SIZE=4 MAX_NEW_TOKENS=1024 \
  bash a5_module/scripts/run_all_tables.sh \
  > a5_module/results/logs/all_tables.log 2>&1 &

tail -f a5_module/results/logs/all_tables.log
```

### C.3 结果证据边界

- `LIMIT=1` smoke 用于证明加载、生成、抽取和 evaluator 链路可运行，不作为正式性能结论；
- 正式数值应能追溯到对应输出目录中的 `metrics.json` 和逐题 JSONL；
- 表格和图形是汇总展示，原始 JSON/JSONL 是结果复核依据；
- Visible-test adaptation 与 hidden-test 泛化不是同一结论，holdout 测试不得参与候选生成或选择；
- 缺少 checkpoint 的模型组合应报告 blocked/skip，不得以 0 分代替。

---

## 附录 D：参考文献

### D.1 课内的材料与论文

1. 《2026 实训 A 方向》课程 PDF，第 16–18 页：A5 模块目标、CoT 基础要求、执行评测流程与 Test-Time Scaling 进阶要求。
2. 《2026 实训 A 方向》课程 PPT，第 35–38 页：A5 基础演示、Self-Consistency、Best-of-N、Reflexion、Tree of Thoughts 与效果—成本比较要求。
3. Wang, X. et al. **Self-Consistency Improves Chain of Thought Reasoning in Language Models.** ICLR 2023. [arXiv:2203.11171](https://arxiv.org/abs/2203.11171)；用于多路径采样和一致性选择基线。
4. Yao, S. et al. **Tree of Thoughts: Deliberate Problem Solving with Large Language Models.** NeurIPS 2023. [arXiv:2305.10601](https://arxiv.org/abs/2305.10601)；用于中间思路扩展、评分和剪枝基线。

### D.2 个人调研参考文献

1. Shinn, N. et al. **Reflexion: Language Agents with Verbal Reinforcement Learning.** NeurIPS 2023. [NeurIPS Proceedings](https://papers.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)；启发把环境反馈转化为下一轮语言修复上下文。
2. Chen, B. et al. **CodeT: Code Generation with Generated Tests.** ICLR 2023. [arXiv:2207.10397](https://arxiv.org/abs/2207.10397)；启发使用执行结果而非文本相似度选择代码候选。
3. Chen, X. et al. **Teaching Large Language Models to Self-Debug.** ICLR 2024. [ICLR Proceedings](https://proceedings.iclr.cc/paper_files/paper/2024/hash/2460396f2d0d421885997dd1612ac56b-Abstract-Conference.html)；启发模型根据代码执行与错误反馈修复自身输出。
4. Ridnik, T., Kredo, D., Friedman, I. **Code Generation with AlphaCodium: From Prompt Engineering to Flow Engineering.** 2024. [arXiv:2401.08500](https://arxiv.org/abs/2401.08500)；启发从单次 Prompt 转向规格、生成、执行、分析和修复组成的多阶段流程。
5. Solar-Lezama, A. et al. **Combinatorial Sketching for Finite Programs.** ASPLOS 2006. [DOI:10.1145/1168857.1168907](https://doi.org/10.1145/1168857.1168907)；其反例驱动综合思想对应“候选—验证—反例—再综合”闭环。
6. Austin, J. et al. **Program Synthesis with Large Language Models.** 2021. [arXiv:2108.07732](https://arxiv.org/abs/2108.07732)；提供 MBPP 程序综合任务与 few-shot/反馈背景。
7. Chen, M. et al. **Evaluating Large Language Models Trained on Code.** 2021. [arXiv:2107.03374](https://arxiv.org/abs/2107.03374)；提供 HumanEval、Pass@k 与功能正确性评测背景。
