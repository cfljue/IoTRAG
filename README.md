# IoTRAG：可观测、可评估的 IoT Agent 演示系统

IoTRAG 是一个面向物联网场景的轻量级企业 AI 应用样板。它不只演示“文档问答”，还把 Agent 路由、实时工具、Human-in-the-loop、记忆、Trace、Prompt 版本评估和数据飞轮放在同一条可运行链路中。同时你也可以使用自己的文档库，体验数据预处理的能力

项目默认使用脱敏的合成知识和 Mock IoT 数据，可在没有企业内网与真实设备的情况下完整演示。云端 LLM 目前通过 OpenAI-compatible 接口接入 DeepSeek；检索与状态组件均可本地运行。

## 能看到什么

- 快慢分流：普通知识问答进入 RAG Workflow，复杂诊断进入 LangGraph Agent
- 混合检索：Elasticsearch BM25 + BGE-M3 向量召回 + 可选 Qwen3-Reranker
- 并行工具：知识库与设备实时数据并行查询，工具参数由 Schema 约束
- 人机协作：缺少设备 ID 等关键参数时暂停工作流，通过表单补全后恢复
- 多层记忆：Redis 会话/Checkpoint、长对话摘要、Elasticsearch 长期语义记忆
- 全链路 Trace：节点耗时、父子关系、输入输出、候选来源和实际运行模型均可见
- 评估优化：Prompt 不可变版本、Golden Dataset、单版本评估、版本对比和 LLM Judge
- 数据飞轮：用户反馈经 Kafka Outbox/Inbox 可靠传递，聚类为坏案例并生成待审核 QA

## 5 分钟启动

前置条件：

- Docker Desktop 及 Docker Compose v2
- Node.js 20.19+、npm 10+
- 至少 8 GB 可用内存
- 一个 DeepSeek API Key 或自定义使用LLM和key

```bash
cp rag-agent/.env.example rag-agent/.env
# 编辑 rag-agent/.env，填写 DEEPSEEK_API_KEY
docker compose up -d
cd agent-web
npm ci
npm run dev
```

Windows PowerShell 的第一条命令可改为：

```powershell
Copy-Item rag-agent/.env.example rag-agent/.env
```

打开：

- Web：<http://localhost:5173>
- API 文档：<http://localhost:8000/docs>
- Elasticsearch：<http://localhost:9200>

默认编排会启动 Redis、Elasticsearch、Kafka、后端，并幂等导入 `pre-data/sample` 中的 12 条合成知识。CPU 快速模式使用 BM25，IoTDA 工具使用确定性 Mock；不需要下载本地模型。

检查运行状态：

```bash
docker compose ps
curl http://localhost:8000/api/health
curl http://localhost:8000/api/runtime/profiles
```

停止服务：

```bash
docker compose down
```

保留数据请不要添加 `-v`；彻底重置本地数据才使用 `docker compose down -v`。

## 运行模式

| 模式 | 命令 | 用途 |
|---|---|---|
| CPU 快速体验 | `docker compose up -d` | 最低门槛，BM25 + Mock 工具 |
| NVIDIA GPU 混合检索 | `docker compose -f compose.gpu.yaml --profile runtime up -d` | BGE-M3 + Qwen3-Reranker |
| 本地 vLLM 结构化生成 | 叠加 `-f compose.vllm.yaml --profile runtime --profile structured-local` | 在显存允许时演示 FSM-guided JSON |

GPU 模式需要 NVIDIA Container Toolkit，并需提前准备本地模型。完整步骤见[运行配置](docs/runtime-profiles.md)。

## 推荐演示路径

1. 输入普通 API 问题，观察 Query Rewrite、BM25/向量候选及 Reranker。
2. 查询设备影子或离线原因，观察知识与实时工具的并行 Trace。
3. 省略设备 ID 发起诊断，展示表单补全与 LangGraph 恢复执行。
4. 在左下角进入“Agent 评估优化”，查看 Prompt 历史版本、评测集和 A/B 结论。
5. 对答案提交负反馈，在数据飞轮页查看 Kafka 事件、聚类、候选 QA 审核与发布门禁。

可直接使用 [RAG-test.json](RAG-test.json) 中覆盖不同路由的演示问题。

## 项目结构

```text
agent-web/          React + TypeScript 前端
rag-agent/          FastAPI、RAG、LangGraph Agent、评估与数据飞轮
pre-data/           文档处理、ES 导入、Golden Dataset 构建
docs/               架构、运行、数据、评估和开发文档
compose.yaml        CPU 快速启动
compose.gpu.yaml    NVIDIA GPU 检索模式
compose.vllm.yaml   可选 vLLM 结构化生成叠加配置
```

## 文档导航

- [📋 项目全景报告](https://cfljue.github.io/IoTRAG/report/index.html) — 数据链路、架构、运行时、评估、技术选型、部署（含架构图和截图）
- [系统架构](docs/architecture.md)
- [本地启动与故障排查](docs/getting-started.md)
- [CPU、GPU 与 vLLM 运行配置](docs/runtime-profiles.md)
- [知识数据与 Mock 边界](docs/data-pipeline.md)
- [Trace、评估与数据飞轮](docs/evaluation-and-tracing.md)
- [开发、测试与贡献](docs/development.md)
- [代码质量与演进约束](docs/code-quality.md)
- [GitHub 公开发布检查清单](docs/release-checklist.md)
- [安全说明](SECURITY.md)
- [贡献指南](CONTRIBUTING.md)

## 数据与能力边界

- 原始文档（`pre-data/raw_doc/`）和分片中间产物（`pre-data/chunks/`）不入库；仓库仅包含 12 条脱敏合成样本用于冷启动演示。如需用自己的文档构建知识库，参见 [pre-data/README.md](pre-data/README.md)。
- 默认 IoT Provider 是 Mock；真实适配器应在部署方环境按同一工具协议实现。
- 项目报告中的指标只对对应 Dataset SHA、配置快照和运行环境有效，不应外推为生产效果。
- AI 输出可能出错，尤其不能替代真实运维操作、官方文档或安全审批。

## License

本项目采用 [MIT License](LICENSE)。
