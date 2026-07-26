# Trace、评估与数据飞轮

## Trace

聊天与评估使用同一套 Run/Span 数据结构和前端组件。Run 表示一次完整任务，Span 表示路由、LLM、检索、Reranker、工具或聚合节点。

界面上每个节点可查看：

- 开始时间、结束时间、节点耗时与总耗时
- 为什么执行该操作
- 经裁剪的输入和输出
- 父子关系及并行分支
- LLM 名称和运行位置
- 检索候选的 BM25/BGE-M3 来源
- Reranker 是否被请求、是否真实执行及实际设备

敏感字段应在写 Trace 前脱敏。Trace 不是原始 Prompt/响应的无限期日志。

## Prompt 版本

Prompt 按以下关系保存：

```text
prompts
  ├─ prompt_drafts          可反复编辑的草稿
  └─ prompt_versions        发布后不可变的版本
       └─ config_prompt_bindings
            └─ agent_config_versions
```

修改草稿不会改变历史运行。创建版本时记录父版本、内容 SHA-256、变量 Schema、模型默认值和变更说明。评估运行绑定具体版本 ID，而不是只保存 Prompt 名称。

## Dataset 版本

评测集支持单轮与多轮 Case。每个版本保存规范化 JSON 快照和 SHA-256，导入新内容会创建新版本，不覆盖历史。

期望契约可以包括：

- 目标路由、必须/禁止调用的工具
- 期望文档 ID 和 Top-K
- 必须包含的答案要点与引用
- 是否需要 Human Feedback
- 多轮上下文延续和会话记忆
- 延迟预算与错误兜底

## 单版本评估

一次运行只选择一个 Agent 配置版本，输出：

- 检索：Hit Rate@K、Recall@K、Precision@K、MRR@K、nDCG@K
- 路由与工具：Intent 准确率、Tool Selection/Arguments 合规率
- 答案：忠实度、上下文相关性、答案相关性、完整性
- 安全与可靠性：范围外兜底、HITL、结构化格式合规率
- 工程指标：成功率、p50/p95 延迟、Judge 置信度

确定性指标由程序计算；主观质量由独立 `EvaluationOptimizationAgent` 评审。Judge 接收问题、检索证据、最终答案和期望契约，不与主问答 Agent 混用。

## 版本对比

版本对比只接受使用同一 Dataset 版本的两个已完成运行。它不会重新执行 Agent，而是比较冻结结果，再由评估优化 Agent总结：

- Prompt 和展示用 LLM 方案是否变化
- 每个指标的绝对值与增量
- 哪些 Case 改善、持平或退化
- 是否达到质量门禁和推荐发布结论

当前演示只真实评估 Prompt 变化；页面中的 LLM 方案用于展示配置治理，不伪装为已完成多模型切换。

## 专项基准与 CLI

页面支持检索、工具执行、记忆消融和结构化生成专项基准。CLI 仍可用于 CI：

```bash
python rag-agent/evals/run_eval.py
python rag-agent/evals/run_eval.py \
  --live-es \
  --thresholds rag-agent/evals/thresholds-live-es.json \
  --output rag-agent/evals/reports/live-es.json
```

报告记录 Dataset SHA、运行配置和时间。任何“提升百分比”都应由可追溯的 baseline/candidate 报告计算。

## Kafka 数据飞轮

```mermaid
flowchart LR
    F["用户负反馈"] --> O["SQLite Outbox"]
    O --> K["Kafka Topic"]
    K --> I["Inbox 去重"]
    I --> C["坏案例聚类"]
    C --> Q["候选 QA"]
    Q --> H["人工审核"]
    H --> V["回归验证"]
    V --> P["ES staging / alias 发布"]
```

Outbox 保证业务记录与待发送事件同一事务落库；Inbox 以 event ID 去重，消费者重试不会重复处理。发布前必须经过内容审核、PII 检查与评估门禁。
