# 本地启动与故障排查

## 1. 环境要求

推荐环境：

- Windows 11 + WSL2 + Docker Desktop，或原生 Linux
- Docker Engine 24+、Compose v2
- Node.js 20.19+、npm 10+
- 8 GB 以上可用内存；GPU 模式另需 NVIDIA Container Toolkit

在 WSL2 中执行 `docker version` 若提示未找到 Docker，请在 Docker Desktop 的 Settings → Resources → WSL Integration 中启用当前发行版，然后重开终端。

## 2. 配置密钥

```bash
cp rag-agent/.env.example rag-agent/.env
```

至少填写：

```dotenv
DEEPSEEK_API_KEY=你的密钥
```

`.env` 已被 Git 忽略。不要把真实密钥写入 Compose、截图、Trace 或 Issue。

## 3. 启动后端基础设施

从项目根目录执行：

```bash
docker compose up -d
docker compose ps
```

首次启动会下载镜像、安装 Python 依赖并导入示例知识，因此比后续启动慢。等待 `backend` 显示 healthy 后检查：

```bash
curl http://localhost:8000/api/health
curl http://localhost:8000/api/runtime/profiles
curl http://localhost:9200/iot_aliyun/_count
```

查看失败服务日志：

```bash
docker compose logs --tail=200 backend
docker compose logs --tail=200 knowledge-seed
```

## 4. 启动前端

另开一个终端：

```bash
cd agent-web
npm ci
npm run dev
```

访问 <http://localhost:5173>。开发服务器把 `/api` 代理到 `http://localhost:8000`。

## 5. 首次验证

建议依次输入：

1. `CreateProduct API 有哪些参数？`
2. `设备为什么离线？`
3. `查询设备 device-offline-001 的影子状态并分析异常。`
4. `今天天气怎么样？`

它们分别覆盖普通 RAG、需要补充参数的诊断、知识/实时工具并行链路和范围外兜底。更多问题见根目录 `RAG-test.json`。

## 6. 停止与重置

停止并保留 Redis/ES 数据：

```bash
docker compose down
```

彻底删除容器和数据卷：

```bash
docker compose down -v
```

后一个命令会删除本地会话与 ES 索引，只应在确认需要重置时使用。

## 常见问题

### 5173 无法访问

前端不在默认 Compose 中，需单独执行 `npm run dev`。检查终端是否仍在运行，以及 Node 版本是否满足要求。

### 后端长时间 starting

首次安装依赖可能需要数分钟。用 `docker compose logs -f backend` 判断是在下载依赖还是应用启动；不要反复重建容器。

### Elasticsearch 启动失败

确保 Docker 至少分配 4 GB 内存，且 9200 端口未被占用。Linux 上还可能需要：

```bash
sudo sysctl -w vm.max_map_count=262144
```

### 回答报 LLM 鉴权错误

确认 `rag-agent/.env` 中的 Key 有效，修改后执行：

```bash
docker compose restart backend
```

### GPU profile 提示 CUDA unavailable

先验证容器 GPU：

```bash
docker run --rm --gpus all nvidia/cuda:12.6.0-base-ubuntu22.04 nvidia-smi
```

失败时优先修复 Docker GPU 接入，不要开启静默 CPU 回退来掩盖部署错误。

### Reranker 开关与 Trace 不一致

环境变量 `RERANK_ENABLED` 只是服务器默认值；对话设置中的开关按请求覆盖默认值。以该次 Trace 的 `requested`、`executed` 和实际设备字段为准。
