# STAR-CG 架构与版本迭代

## 1. 模块定位

A5 位于训练模型之后、最终答案之前。它接收 Base/SFT/DPO/SimPO/RLVR 等已训练 checkpoint 和标准化任务记录，在测试时执行候选生成、外部验证、失败诊断、按需扩展与最终选择，不修改模型权重。

```text
训练完成的模型 + JSON/JSONL/Parquet 任务
  -> Prompt/接口约束
  -> 候选生成
  -> Python tests / Java compile-and-run / answer normalization
  -> 失败证据与路由
  -> repair / regeneration / template candidate
  -> selector
  -> cases.jsonl + metrics.json
```

## 2. 思想来源

STAR-CG 全称为 **Spec-Test Adaptive Reasoning with Counterexample-Guided Hints**，可译为“基于规格与测试、由反例提示引导的自适应推理”。课程要求提供了 Best-of-N、Reflexion 与 Test-Time Scaling 的基本骨架；个人调研进一步吸收：

| 思想来源 | 在本项目中的落点 |
|---|---|
| Self-Debugging | 模型阅读实际失败并修正自己的候选 |
| CEGIS | visible test 产生反例，反例约束下一轮生成 |
| CodeT | 用执行结果而非文本相似度选择代码 |
| AlphaCodium | 规格理解、候选生成、执行反馈和修复组成阶段化流程 |

## 3. v1

v1 建立“生成 -> 执行 -> 反例 -> 扩展 -> 选择”闭环。主要组件是 Fair Signature、counterexample-guided hints、spec-template candidate、按测试状态选择 repair/regeneration 的 adaptive routing，以及保留 initial candidate 的 visible-test selector。

实现文件：`a5_module/src/engines/a5_star_cg_reasoning.py`。

局限是任务特定模板和 hints 偏启发式，failure 信息没有统一结构，闭集提升不等于跨任务泛化。

## 4. v2

v2 保留 v1 主流程，新增结构化 failure JSON，将通用证据与任务特定 hints 分层；路由由单动作变成可组合的多动作候选扩展；robust selector 同时考虑测试通过数、语法、运行风险、候选来源和代码长度，并记录回退与 regression。v2 还提供 holdout 和 ablation 入口。

实现文件：`a5_module/src/engines/a5_star_cg_v2_reasoning.py`。

## 5. v2.1

v2.1 针对小模型常见的输出格式、目标入口缺失、签名不一致和“修复反而破坏正确部分”等问题做低风险细化：增加 failure classes，提高接口错误优先级，使用 minimal-change repair prompt，并保存 selector audit 与分阶段成本。

实现文件：`a5_module/src/engines/a5_star_cg_v21_reasoning.py`。

## 6. Baseline 边界

| 方法 | 核心差异 |
|---|---|
| Direct | 单次生成，无反馈 |
| CoT | 先推理再回答，主要用于数学/执行推理 |
| Reflexion | 初始失败后进行一次反馈修复 |
| Best-of-N | 多候选生成后按执行分数或答案一致性选择 |
| Self-Consistency | 多路径采样与多数答案选择 |
| Tree of Thoughts | 显式扩展中间计划、模型价值评分、beam 剪枝和最终候选评测 |
| TTS-Budgeted | Best-of-N 后对失败候选做 repair，是朴素组合对照 |
| Adaptive | 根据测试状态按需分配 repair/regeneration 预算 |
