# 运行配置

项目明确区分三种运行模式，避免“文档说 GPU、实际跑 CPU”。

## CPU 快速体验

```bash
docker compose up -d
```

特点：

- Python 3.11 CPU 后端
- Elasticsearch BM25
- Redis 会话与 Checkpoint
- Kafka 数据飞轮
- Mock IoTDA 工具
- 不加载 BGE-M3 与 Reranker

这是新贡献者和 CI 的默认路径。

## NVIDIA GPU 混合检索

### 下载模型

```bash
python pre-data/script/download_hf_model.py \
  --repo-id Qwen/Qwen3-Reranker-0.6B \
  --output-dir .runtime/models/Qwen3-Reranker-0.6B
```

BGE-M3 默认由 Sentence Transformers 从 Hugging Face cache 读取。首次联网下载时可暂时将 `EMBED_LOCAL_FILES_ONLY=false`；下载成功后改回 `true`，避免每次启动访问网络。

### 启动

```bash
docker compose -f compose.gpu.yaml --profile runtime up -d
```

GPU profile 的真实配置为：

- `CHAT_RETRIEVAL_MODE=hybrid`
- `EMBED_DEVICE=cuda`
- `RERANK_DEVICE=cuda`
- `RERANK_ENABLED=true`
- CPU 回退默认关闭

导入带向量的自有知识：

```bash
python pre-data/script/build_es_index.py \
  --input /path/to/knowledge.jsonl \
  --with-vectors \
  --device cuda
```

不要在已有索引上随意使用 `--recreate`；该参数会删除并重建指定索引。

### 验证实际设备

```bash
curl http://localhost:8000/api/runtime/profiles
curl http://localhost:8000/api/health
```

`/api/runtime/profiles` 展示配置的模型与位置，`/api/health` 展示 Redis、ES 和 Kafka
状态。前端 Trace 同时显示“请求设备”和“实际设备”；实际模型设备以执行过该节点后的
Trace 为准。

## vLLM 结构化生成

此模式把 Qwen3-0.6B 暴露为 OpenAI-compatible 服务，并通过 guided JSON/Outlines 约束诊断报告结构。

```bash
docker compose \
  -f compose.gpu.yaml \
  -f compose.vllm.yaml \
  --profile runtime \
  --profile structured-local \
  up -d
```

为适配 6 GB 显存，叠加配置会：

- 把在线知识检索降为 lexical
- 关闭 Reranker
- 将 GPU 优先留给 vLLM
- 保留 DeepSeek API 作为 ReAct 规划模型

这是一种演示取舍，不是生产容量规划。

## 请求级检索设置

对话设置支持：

- 相关度阈值
- 是否启用 Reranker

请求级设置优先于服务默认值，但无法突破运行时能力：CPU 快速镜像没有安装 ML 依赖，因此打开 Reranker 时应返回明确的“未执行/能力不可用”，不能伪装为已运行。

## 主要环境变量

| 变量 | 默认 | 说明 |
|---|---:|---|
| `CHAT_RETRIEVAL_MODE` | `lexical` | `lexical` 或 `hybrid` |
| `EMBED_DEVICE` | `cpu` | `cpu`、`cuda` 或 `cuda:n` |
| `RERANK_ENABLED` | `false` | 服务端默认开关 |
| `RERANK_DEVICE` | 跟随 Embedding | 精排实际设备 |
| `REDIS_REQUIRED` | `false` | 为 true 时 Redis 故障阻止启动 |
| `LANGGRAPH_CHECKPOINT_BACKEND` | `redis` | 单测可用 `memory` |
| `IOTDA_PROVIDER` | `mock` | 仓库只提供 Mock |
| `STRUCTURED_GENERATION_ENABLED` | `false` | 是否调用本地 vLLM |
| `REACT_LLM_ENABLED` | `false` | 是否让 LLM 进行受控多轮规划 |

完整默认值以 `rag-agent/.env.example` 和 `rag-agent/src/config.py` 为准。
