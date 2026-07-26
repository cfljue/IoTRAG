# 系统架构

## 设计目标

IoTRAG 的核心不是单一问答接口，而是一套可解释、可恢复、可评估的 Agent 应用骨架：

1. 让简单问题走短链路，复杂问题才进入多步 Agent，控制成本与延迟。
2. 把知识、实时状态和工具结果统一为可追踪证据。
3. 把执行过程、Prompt 与运行配置冻结下来，使一次结果可复现、可比较。
4. 在线链路与反馈分析解耦，分析失败不能阻塞用户问答。

## 组件关系

```mermaid
flowchart LR
    U["用户浏览器"] --> W["React Web"]
    W -->|SSE / REST| API["FastAPI"]

    API --> R["Intent Router"]
    R -->|知识/API/操作说明| WF["RAG Workflow"]
    R -->|诊断/资源查询| DG["LangGraph Diagnostic Agent"]
    R -->|无关问题| SG["Scope Guard"]

    WF --> QR["Query Rewrite"]
    QR --> ES["Elasticsearch<br/>BM25 + Vector"]
    ES --> RR["Qwen3-Reranker（可选）"]

    DG --> PLAN["受控 ReAct 规划"]
    PLAN --> KB["知识检索工具"]
    PLAN --> IOT["IoTDA 工具协议"]
    IOT --> MOCK["Mock Provider"]
    KB --> MERGE["证据聚合"]
    MOCK --> MERGE

    API --> REDIS["Redis<br/>会话 / Checkpoint"]
    API --> DB["SQLite 控制面<br/>Prompt / Dataset / Eval / Trace"]
    API --> K["Kafka<br/>反馈事件"]
    K --> FW["数据飞轮 Worker"]
    FW --> DB
```

## 在线问答链路

### 1. 范围判断与路由

`scope_guard.py` 先识别问候、随机输入和系统范围外问题。有效 IoT 问题由 `IntentRewriteAgent` 分类并在需要时生成语义改写；改写文本与原问题都会进入 Trace。

路由输出不是一个不可见标签，而是后续 Workflow 的输入：

- 概念、FAQ、API 和操作指南：进入专门 RAG Agent。
- 复杂知识组合：规划多个检索子任务，可并行执行。
- 设备状态、影子和故障诊断：进入 LangGraph 诊断图。

### 2. RAG 检索

Elasticsearch 是唯一在线知识检索后端：

- BM25 负责专有名词、错误码、API 名称等精确匹配。
- BGE-M3 负责语义召回。
- RRF 只用于合并不同排序列表，不作为面向用户的相关度。
- Qwen3-Reranker 对候选精排，并把归一化相关度展示给用户。

每个候选在 Trace 中保留召回通道、原始分数、融合位次和精排分数。实时工具证据不伪造“相似度”。

### 3. 诊断 Agent

诊断路径由 `diagnostic/graph.py` 定义，核心状态包括问题、设备参数、计划、工具证据、错误和恢复点。

```mermaid
flowchart TD
    A["初始化"] --> B["意图分类与改写"]
    B --> C{"是否需要实时诊断"}
    C -->|否| D["检索知识"]
    C -->|是| E["提取并校验参数"]
    E --> F{"关键参数完整？"}
    F -->|否| G["Human Feedback 表单"]
    G --> E
    F -->|是| H["规划工具任务"]
    H --> I["并行执行知识与实时工具"]
    I --> J{"需要补充查询？"}
    J -->|是| K["补充工具调用"]
    K --> J
    J -->|否| L["生成结构化诊断报告"]
    D --> M["持久化结果"]
    L --> M
```

工具通过 LangChain `@tool`、Pydantic Schema 和统一 Provider 协议声明。仓库只带 Mock Provider；真实实现应遵循同一接口并由部署方管理凭据。

### 4. 状态、记忆与恢复

- Redis 是会话消息和 LangGraph Checkpoint 的主存储。
- 会话同时保留本地 JSON 降级镜像；生产部署应替换为受控持久化服务。
- 长对话达到阈值后自动生成摘要，保留最近原始消息。
- 用户显式确认的偏好或事实可写入 Elasticsearch 长期记忆索引。
- URL 使用会话唯一 ID，刷新后可恢复具体会话。

## 可观测性

Trace 采用 Run/Span 模型。每个 Span 包含：

- 稳定节点 ID、父节点 ID 和执行顺序
- 节点类型、状态、开始/结束时间与耗时
- 经裁剪与脱敏的输入、输出和错误
- LLM 名称、运行位置（API/CPU/GPU）及 Prompt 版本
- 检索候选、召回通道和 Reranker 实际开关

同一个 Trace 组件复用于聊天抽屉和评估报告，并能按父子关系展示并行分支。

## 评估控制面

SQLite 作为轻量控制面，保存 Prompt、不可变版本、配置快照、Dataset 版本、运行、逐 Case 结果、LLM Judge 结论、Trace 和发布事件。它适合单机演示；企业部署可将 Store 接口迁移到 PostgreSQL。

评估运行必须冻结：

- Dataset 版本与 SHA-256
- Agent 配置版本
- Prompt 版本
- 检索与 Reranker 参数
- Judge 配置
- Git Commit 与硬件快照（专项基准）

详见[评估与 Trace](evaluation-and-tracing.md)。

## 数据飞轮

用户反馈先与业务记录写入同一 SQLite 事务，同时写入 Outbox。后台发布器把事件发送到 Kafka；消费者用 Inbox 去重后异步分析。这样 Kafka 暂时不可用不会丢反馈，也不会拖慢问答。

坏案例经过规则或 LLM 聚类、生成候选 QA、人工审核、回归验证后才允许发布到 ES staging/production alias。演示环境不会自动把模型生成内容直接放入在线知识库。

## 当前边界

- 单机演示使用 SQLite，不支持多实例并发迁移。
- 真实 IoTDA SDK、鉴权和租户隔离未随仓库分发。
- CPU 快速模式默认只启用 BM25；混合检索需要本地模型与 GPU profile。
- 结构化生成 vLLM profile 面向 6 GB 级演示显卡做了取舍，不能与所有模型同时驻留。
