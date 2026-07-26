"""User-scoped semantic long-term memory backed by a dedicated ES index."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any
from uuid import uuid4

from elasticsearch import Elasticsearch

from config import ES_HOST, LONG_TERM_MEMORY_ENABLED, LONG_TERM_MEMORY_TOP_K, MEMORY_ES_INDEX
from embedding_runtime import encode_queries


MEMORY_TYPES = {"preference", "environment", "resolved_case"}
_SECRET = re.compile(r"(?i)(access.?key|secret|token|password|密码|密钥)\s*[:=：]")
_CONFIRMED = re.compile(r"(?:请记住|记住[：:]?|以后默认|我的(?:产品|设备|环境)是|问题已解决|已经解决)")
_es: Elasticsearch | None = None


def _client() -> Elasticsearch:
    global _es
    if _es is None:
        _es = Elasticsearch(ES_HOST, request_timeout=15)
    return _es


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_memory_index() -> None:
    if not LONG_TERM_MEMORY_ENABLED:
        return
    es = _client()
    if es.indices.exists(index=MEMORY_ES_INDEX):
        return
    es.indices.create(index=MEMORY_ES_INDEX, mappings={"properties": {
        "memory_id": {"type": "keyword"}, "user_id": {"type": "keyword"},
        "type": {"type": "keyword"}, "content": {"type": "text"},
        "vector": {"type": "dense_vector", "dims": 1024, "index": True, "similarity": "cosine"},
        "source_message_ids": {"type": "keyword"}, "confidence": {"type": "float"},
        "confirmed": {"type": "boolean"}, "status": {"type": "keyword"},
        "created_at": {"type": "date"}, "updated_at": {"type": "date"}, "expires_at": {"type": "date"},
    }})


def validate_memory_content(content: str) -> str:
    value = " ".join(content.strip().split())
    if not value or len(value) > 500:
        raise ValueError("长期记忆内容不能为空且不能超过 500 字")
    if _SECRET.search(value):
        raise ValueError("长期记忆禁止保存密码、Token 或密钥")
    return value


def create_memory(*, user_id: str, memory_type: str, content: str,
                  source_message_ids: list[str] | None = None, confirmed: bool = True,
                  confidence: float = 1.0, expires_at: str | None = None) -> dict[str, Any]:
    if memory_type not in MEMORY_TYPES:
        raise ValueError("不支持的长期记忆类型")
    if not confirmed:
        raise ValueError("未经用户确认的内容不能写入长期记忆")
    value = validate_memory_content(content)
    ensure_memory_index()
    memory_id, ts = f"mem_{uuid4().hex}", _now()
    document = {
        "memory_id": memory_id, "user_id": user_id, "type": memory_type, "content": value,
        "vector": encode_queries([value])[0], "source_message_ids": source_message_ids or [],
        "confidence": min(1.0, max(0.0, float(confidence))), "confirmed": True,
        "status": "active", "created_at": ts, "updated_at": ts, "expires_at": expires_at,
    }
    _client().index(index=MEMORY_ES_INDEX, id=memory_id, document=document, refresh="wait_for")
    return {key: value for key, value in document.items() if key != "vector"}


def list_memories(user_id: str, size: int = 100) -> list[dict[str, Any]]:
    ensure_memory_index()
    response = _client().search(index=MEMORY_ES_INDEX, query={"bool": {"filter": [
        {"term": {"user_id": user_id}}, {"term": {"status": "active"}}, {"term": {"confirmed": True}},
    ]}}, sort=[{"updated_at": "desc"}], size=min(size, 100), source_excludes=["vector"])
    return [hit["_source"] for hit in response["hits"]["hits"]]


def search_memories(user_id: str, query: str, top_k: int = LONG_TERM_MEMORY_TOP_K) -> list[dict[str, Any]]:
    if not LONG_TERM_MEMORY_ENABLED or not query.strip():
        return []
    ensure_memory_index()
    count = _client().count(index=MEMORY_ES_INDEX, query={"bool": {"filter": [
        {"term": {"user_id": user_id}}, {"term": {"status": "active"}}, {"term": {"confirmed": True}},
    ]}}).get("count", 0)
    if not count:
        return []
    vector = encode_queries([query])[0]
    active = {"bool": {"filter": [
        {"term": {"user_id": user_id}}, {"term": {"status": "active"}}, {"term": {"confirmed": True}},
    ], "must_not": [{"range": {"expires_at": {"lte": "now"}}}]}}
    response = _client().search(index=MEMORY_ES_INDEX, query={"script_score": {
        "query": active,
        "script": {"source": "cosineSimilarity(params.vector, 'vector') + 1.0", "params": {"vector": vector}},
    }}, size=min(max(1, top_k), 5), source_excludes=["vector"])
    result = []
    for hit in response["hits"]["hits"]:
        item = dict(hit["_source"])
        item["semantic_score"] = round(max(0.0, min(1.0, float(hit.get("_score", 1)) - 1)), 4)
        result.append(item)
    return result


def update_memory(user_id: str, memory_id: str, *, content: str | None = None,
                  memory_type: str | None = None, expires_at: str | None = None) -> dict[str, Any]:
    existing = _client().get(index=MEMORY_ES_INDEX, id=memory_id, source_excludes=["vector"])
    source = existing["_source"]
    if source.get("user_id") != user_id:
        raise KeyError(memory_id)
    patch: dict[str, Any] = {"updated_at": _now()}
    if content is not None:
        patch["content"] = validate_memory_content(content)
        patch["vector"] = encode_queries([patch["content"]])[0]
    if memory_type is not None:
        if memory_type not in MEMORY_TYPES:
            raise ValueError("不支持的长期记忆类型")
        patch["type"] = memory_type
    if expires_at is not None:
        patch["expires_at"] = expires_at or None
    _client().update(index=MEMORY_ES_INDEX, id=memory_id, doc=patch, refresh="wait_for")
    return {**source, **{key: value for key, value in patch.items() if key != "vector"}}


def delete_memory(user_id: str, memory_id: str) -> None:
    source = _client().get(index=MEMORY_ES_INDEX, id=memory_id)["_source"]
    if source.get("user_id") != user_id:
        raise KeyError(memory_id)
    _client().update(index=MEMORY_ES_INDEX, id=memory_id, doc={"status": "deleted", "updated_at": _now()}, refresh="wait_for")


def extract_confirmed_memory(user_text: str) -> tuple[str, str] | None:
    """Strict automatic write gate; explicit UI creation uses create_memory directly."""
    text = " ".join(user_text.strip().split())
    if not _CONFIRMED.search(text) or _SECRET.search(text) or len(text) > 500:
        return None
    if "解决" in text:
        memory_type = "resolved_case"
    elif re.search(r"产品|设备|环境|地域|实例", text):
        memory_type = "environment"
    else:
        memory_type = "preference"
    cleaned = re.sub(r"^(?:请记住|记住)[：:\s]*", "", text).strip()
    return (memory_type, cleaned) if cleaned else None


def memory_context(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return ""
    lines = [f"- [{item['type']}] {item['content']}" for item in memories[:5]]
    return "\n\n用户已确认的长期记忆（仅作个性化上下文，不作为知识证据）：\n" + "\n".join(lines)
