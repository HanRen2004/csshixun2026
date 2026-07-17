# A5 实验可运行性验证记录

验证日期：2026-07-17。本文记录的是工程可运行性，不把 `LIMIT=1` 的 smoke 指标解释为正式实验结论。

## 1. 验证环境

| 项目 | 实际状态 |
|---|---|
| Python | 3.13.2 |
| PyTorch / CUDA | 2.11.0+cu128 / 可用 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，8 GB |
| Transformers | 5.7.0 |
| Java | JDK 21，`java` 与 `javac` 可用 |
| Java 依赖 | `javatuples-1.2.jar` 可读取 |

## 2. 数据与模型

五个数据集均通过存在性、行数和必要字段检查：MBPP 257、HumanEval+ 100、GSM8K 200、MultiPL-E Java 100、CRUXEval-X Python 100。

| 模型槽位 | 权重加载 | 真实生成 | 状态 |
|---|---:|---:|---|
| SFT | 通过 | 通过 | ready |
| DPO | 通过 | 通过 | ready |
| SimPO | 通过 | 通过 | ready |
| Qwen3-0.6B | 通过 | 通过 | ready |
| Base / KTO / GSPO / GRPO / DAPO | 未提供 checkpoint | 未执行 | blocked |

四个现有模型的 smoke 输出均可正常 UTF-8 解码，可打印字符比例为 100%。128-token 验证配额可能截断代码，因此该次语法/正确率不是正式性能结果。

## 3. 实验路由覆盖

`validate_suite.py` 对四张表共 130 个组合完成静态路由验证：

| 实验表 | 总组合 | 当前可运行 | 阻塞原因 |
|---|---:|---:|---|
| IID 方法比较 | 18 | 18 | - |
| OOD 方法比较 | 27 | 27 | - |
| 模型-方法矩阵 | 81 | 36 | 5 个 checkpoint 缺失 |
| SimPO v2 消融 | 4 | 4 | - |
| 合计 | 130 | 85 | 45 个组合缺权重 |

所有 130 个组合均存在可执行脚本、数据适配器和参数路由；当前资产下的 85 个组合通过逐入口 dry-run。缺失权重的 45 个组合不能声称已经完成真实实验，但补入兼容 HuggingFace CausalLM 的 checkpoint 后无需修改算法代码。

## 4. 真实小样本覆盖

代表性验证以 Qwen3、`LIMIT=1` 覆盖了全部独立方法和全部 evaluator：Direct、CoT、Best-of-N、Self-Consistency、Reflexion、Tree of Thoughts、TTS-Budgeted、Adaptive、STAR-CG v1、v2、v2.1；同时覆盖 MBPP、HumanEval+、GSM8K、Java 和 CRUXEval-X。

SimPO 消融的 `full`、`w/o_template`、`w/o_hints`、`w/o_adaptive` 四个模式也分别完成一条真实推理。模型 smoke 另行验证了 SFT、DPO、SimPO、Qwen3 的加载、chat template、生成、代码提取和执行评分链路。

验证中发现 HumanEval+ 单条测试程序可超过 77,000 字符，原实现会在 8 GB GPU 上触发超大注意力分配。现已统一加入 `A5_MAX_INPUT_TOKENS=4096` 输入保护；完整测试仍由本地执行器运行，因此只限制模型上下文，不缩减评测。

## 5. 复现命令

```bash
# 数据、依赖、tokenizer 与权重加载
LOAD_MODELS=true bash a5_module/scripts/check_assets.sh

# 全部表格路由，不做模型生成
VALIDATION_LEVEL=routes LIMIT=1 bash a5_module/scripts/run_validation_suite.sh

# 全方法、全 evaluator 的代表性真实生成
VALIDATION_LEVEL=representative LIMIT=1 MAX_NEW_TOKENS=128 \
  bash a5_module/scripts/run_validation_suite.sh

# 每个已配置 checkpoint 的真实生成
LIMIT=1 MAX_NEW_TOKENS=128 bash a5_module/scripts/run_model_smoke.sh

# 当前可用模型与四张表的逐格小样本运行
VALIDATION_LEVEL=cartesian LIMIT=1 bash a5_module/scripts/run_validation_suite.sh
```

完整正式实验把 `LIMIT=0`、`MAX_NEW_TOKENS=1024` 写入启动环境。运行前应先查看 preflight 的 `blocked` 数量；只有九个模型槽位全部具备权重时，81 格模型-方法矩阵才是完整实测矩阵。
