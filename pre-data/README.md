# 数据管道说明

本目录包含知识库构建的完整脚本。**不需要运行这些脚本即可体验 IoTRAG**——Docker Compose 启动时会自动将 `sample/` 中的 12 条合成知识导入 Elasticsearch。

## 管道路径

```
raw_doc/                ← 原始文档（未包含在仓库中，见下方说明）
  → extract_aliyun_meta.py   → chunks/aliyun_metadata.jsonl
  → chunk_aliyun_docs.py     → chunks/aliyun_chunks.jsonl
                                  → build_es_index.py → Elasticsearch
sample/aliyun_iot_knowledge.jsonl  ← 合成样本（已包含）
                                  → build_es_index.py → Elasticsearch ✅
```

## 为什么没有原始文档

- `raw_doc/` 中的文档来自公开的企业文档，受版权保护，不能随仓库分发。
- `chunks/` 和 `clean_md/` 是处理中间产物，已通过 `.gitignore` 排除。
- 仓库中保留了分片和元数据提取脚本，**可供参考或适配你自己的文档源**。

## 如何用自己的文档

1. 将原始 Markdown 文件放入 `raw_doc/<你的文档集名称>/`。
2. 提取元数据：
   ```bash
   python pre-data/script/extract_aliyun_meta.py \
     --source pre-data/raw_doc/<你的文档集名称> \
     --output pre-data/chunks/your_metadata.jsonl
   ```
3. 执行分片：
   ```bash
   python pre-data/script/chunk_aliyun_docs.py \
     --source pre-data/raw_doc/<你的文档集名称> \
     --meta pre-data/chunks/your_metadata.jsonl \
     --output pre-data/chunks/your_chunks.jsonl
   ```
4. 导入 Elasticsearch：
   ```bash
   python pre-data/script/build_es_index.py \
     --input pre-data/chunks/your_chunks.jsonl \
     --es-host http://localhost:9200
   ```
   如需向量检索，追加 `--with-vectors`（需 GPU 或 `sentence-transformers`）。

## 格式要求

`build_es_index.py` 期望的 JSONL 格式（每行一条）：

```json
{
  "chunk_id": "唯一ID",
  "title": "文档标题",
  "section": "所属章节",
  "source_url": "原始链接（可选）",
  "category": "分类",
  "handbook_type": "api / guide / concept / faq",
  "content": "分片正文"
}
```

`sample/aliyun_iot_knowledge.jsonl` 是一个可参考的示例。
