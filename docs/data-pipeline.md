# 知识数据与 Mock 边界

## 仓库内数据

`pre-data/sample/aliyun_iot_knowledge.jsonl` 是 12 条脱敏合成知识，只用于让新用户完成冷启动。每条记录均带有 `provenance=sanitized_synthetic`，不包含客户文档、设备标识或内部链接。

`rag-agent/data/mock_iotda.json` 是确定性设备场景，覆盖在线、离线、影子异常、日志和告警等演示路径。

`rag-agent/evals/golden_dataset_v3.json` 是合成评测集，Review 状态明确标记，不冒充真实人工标注数据。

## 数据处理流程

```mermaid
flowchart LR
    A["原始文档（不入库）"] --> B["元数据提取"]
    B --> C["结构化切片"]
    C --> D["JSONL 知识文件"]
    D --> E["ES Mapping"]
    E --> F["BM25 文档"]
    D -->|--with-vectors| G["BGE-M3 Embedding"]
    G --> H["dense_vector"]
```

相关脚本：

- `pre-data/script/extract_aliyun_meta.py`：提取文档元数据
- `pre-data/script/chunk_aliyun_docs.py`：按标题与长度切片
- `pre-data/script/build_es_index.py`：创建 Mapping 并幂等写入 ES

所有脚本都使用项目相对路径或命令行参数，不依赖开发者的 D 盘绝对路径。

## 导入自有 JSONL

最低字段：

```json
{"doc_id":"unique-id","title":"标题","content":"正文","source_url":"https://example.invalid/doc"}
```

BM25 导入：

```bash
python -m pip install -r pre-data/requirements-es-import.txt
python pre-data/script/build_es_index.py --input /path/to/knowledge.jsonl
```

混合检索导入：

```bash
python -m pip install -r rag-agent/requirements-ml.txt
python pre-data/script/build_es_index.py \
  --input /path/to/knowledge.jsonl \
  --with-vectors \
  --device cuda
```

脚本使用稳定文档 ID，重复导入会覆盖同一文档而不是制造副本。

## 数据治理要求

公开或企业部署前至少执行：

1. 删除客户名称、租户 ID、设备 ID、账号、密钥、内网地址和工单链接。
2. 明确每条数据的来源、许可证、更新时间和 Review 状态。
3. 对外部文档遵守抓取条款与版权，优先使用官方开放 API。
4. 建立删除和重建索引流程，不在脚本中默认执行破坏性 `--recreate`。
5. 将模型生成 QA 放入 staging，经人工审核和回归门禁后再发布。

## 为什么没有 LanceDB

在线后端已统一为 Elasticsearch。早期 LanceDB 原型与迁移脚本已经移除，避免维护两套召回语义、两份数据和相互冲突的启动文档。
