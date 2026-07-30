# 代码质量与演进约束

IoTRAG 是用于展示企业级 Agent 技术的轻量项目。代码治理采用“行为兼容、渐进收敛”的方式，避免为了形式上的分层一次性重写可工作的链路。

## 本地检查

前端：

```bash
cd agent-web
npm run check
```

后端：

```bash
python -m pip install -r rag-agent/requirements-dev.txt
python -m ruff check rag-agent/src rag-agent/tests pre-data/script
python scripts/check_architecture_budgets.py
python -m pytest rag-agent/tests -q \
  --cov=rag-agent/src \
  --cov-report=term-missing:skip-covered
```

CI 还会检查三个 Docker Compose 组合能否正确解析。

## 架构预算

`scripts/check_architecture_budgets.py` 为当前几个编排文件设置行数上限。它的作用是阻止文件重新膨胀，而不是鼓励把代码压缩到更少的行。新增能力应优先放入职责明确的服务、领域模型、Repository、Hook 或展示组件中。

每次成功拆分后，应同步调低对应上限，使复杂度只能下降，不能反弹。

## 模块边界

- API 层负责参数校验、协议转换和依赖装配，不承载检索或 Agent 决策。
- Agent/Workflow 层负责路由、规划和执行，不直接处理 HTTP/SSE 细节。
- Repository 层负责 SQLite、Redis、Elasticsearch 等持久化细节。
- 前端页面负责组合能力；SSE 解析、Trace 数据归并和纯展示组件独立维护。

## 下一步

当前最值得继续拆分的是 `chat_engine.py` 的检索编排与记忆职责，以及评估模块散落的直接 SQL。覆盖率先作为可见基线输出，待统计稳定后再设置逐步提高的失败阈值。
