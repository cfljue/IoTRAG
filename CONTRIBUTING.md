# 贡献指南

感谢你改进 IoTRAG。这个仓库强调“功能可演示，也能解释为什么可靠”，因此新能力需要同时考虑运行路径、Trace、测试和文档。

## 开始之前

1. 先阅读[架构文档](docs/architecture.md)和[开发文档](docs/development.md)。
2. 对大改动先创建 Issue，说明场景、边界、替代方案和验证方式。
3. 不要在 Issue、提交、测试数据或 Trace 中放入真实客户数据与密钥。

## 本地开发

```bash
cp rag-agent/.env.example rag-agent/.env
docker compose up -d
cd agent-web
npm ci
npm run dev
```

后端依赖和测试命令见[开发文档](docs/development.md)。

## Pull Request 要求

- 一个 PR 聚焦一个可说明的目标。
- 描述用户可见变化、架构影响和降级策略。
- 新工具需有 Pydantic Schema、权限/副作用说明和失败测试。
- 新 Agent 节点需写入 Trace，并提供输入输出裁剪策略。
- 修改 Prompt 或检索策略时，附相同 Dataset 版本下的对比报告。
- 修改 UI 时，至少验证对话、历史 URL、Trace 抽屉和评估路由。
- 不提交 `node_modules`、模型、数据库、运行报告、会话或 `.env`。

提交前执行：

```bash
cd agent-web && npm run check
cd ..
python -m pytest rag-agent/tests -q
python -m compileall -q rag-agent/src pre-data/script
docker compose config --quiet
```

## 提交信息

推荐使用清晰的命令式主题，例如：

```text
feat(trace): expose reranker execution device
fix(session): sort conversations by updated_at
docs(runtime): document CPU and GPU profiles
```

## 报告问题

请提供最小复现、期望行为、实际行为、运行模式和已脱敏日志。安全问题不要创建公开 Issue，请遵循 [SECURITY.md](SECURITY.md)。
