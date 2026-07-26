# 开发与测试

## 前端

```bash
cd agent-web
npm ci
npm run check
```

`check` 会依次执行 ESLint、TypeScript 和生产构建。页面路由：

- `/chat`：新会话，不会在发送第一条消息前入库
- `/chat/:sessionId`：按唯一 ID 恢复历史会话
- `/lab/overview`、`/lab/prompts`、`/lab/datasets` 等：独立可刷新的评估优化路由

Chat 与 Lab 已做路由级按需加载。修改大型页面时优先拆出稳定组件和明确 API 类型，不要继续扩大单文件职责。

## 后端

创建完整开发环境：

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install -r rag-agent/requirements-dev.txt
```

运行测试：

```bash
python -m pytest rag-agent/tests -q
python -m compileall -q rag-agent/src pre-data/script
```

测试默认应使用 Mock Provider、内存 Checkpoint 或隔离的测试 Redis，不能调用真实设备或修改生产索引。

## API

后端启动后访问 <http://localhost:8000/docs> 查看由 FastAPI 代码实时生成的 OpenAPI 文档。代码是接口契约的唯一事实来源，避免维护一份很快过期的手写 API YAML。

主要接口分组：

- `/api/chat/stream`：SSE 对话
- `/api/sessions`：会话管理
- `/api/diagnostic/*`、`/api/runs/*`：诊断与恢复
- `/api/lab/*`：Prompt、Dataset、评估、Trace
- `/api/feedback`、`/api/lab/flywheel/*`：反馈和数据飞轮
- `/api/runtime/health`：模型与基础设施实际状态

## 代码约定

- Python 3.11+，新公共函数补充类型注解。
- TypeScript 不新增未经说明的 `any`；外部动态数据应在 API 边界解析。
- 所有网络 I/O 必须有超时，失败要进入 Trace。
- 新工具必须声明 Pydantic 输入 Schema、用途和副作用。
- 新运行路径必须有至少一个正常用例和一个失败/降级测试。
- 不硬编码本机盘符、用户名、密钥或容器 ID。
- 不把生成报告、模型权重、数据库和会话记录提交到 Git。

## 提交前检查

```bash
cd agent-web
npm run check
cd ..
python -m pytest rag-agent/tests -q
docker compose config --quiet
docker compose -f compose.gpu.yaml config --quiet
```

同时执行一次敏感信息检查，并确认示例数据仍明确标记为合成数据。详细流程见根目录[贡献指南](../CONTRIBUTING.md)。
