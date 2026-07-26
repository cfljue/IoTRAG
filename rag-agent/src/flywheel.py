"""Bad-case clustering, candidate QA generation, publication gates and A/B bucketing."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from elasticsearch import Elasticsearch

from config import (
    DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, ES_HOST,
    QA_ACTIVE_ALIAS, QA_PRODUCTION_ES_INDEX, QA_STAGING_ES_INDEX,
)
from embedding_runtime import encode_queries


_PII_PATTERNS = {
    "secret": re.compile(r"(?i)(access.?key|secret|token|password|密码|密钥)\s*[:=：]\s*\S+"),
    "phone": re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    "email": re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}"),
}
_TOPICS = {
    "设备影子": ("影子", "shadow"), "设备日志": ("日志", "log"),
    "API 调用": ("api", "参数", "接口"), "控制台操作": ("控制台", "配置", "创建"),
    "设备状态": ("设备", "状态", "在线", "离线"), "鉴权连接": ("mqtt", "鉴权", "连接"),
}


def pii_flags(text: str) -> list[str]:
    return [name for name, pattern in _PII_PATTERNS.items() if pattern.search(text)]


def cluster_key(question: str, reason: str = "") -> tuple[str, str]:
    normalized = f"{question} {reason}".lower()
    for title, terms in _TOPICS.items():
        if any(term in normalized for term in terms):
            return hashlib.sha256(title.encode()).hexdigest()[:16], title
    tokens = re.findall(r"[a-z][a-z0-9_]{2,}|[\u4e00-\u9fff]{2,4}", normalized)
    fingerprint = "|".join(sorted(set(tokens))[:4]) or "其他问题"
    return hashlib.sha256(fingerprint.encode()).hexdigest()[:16], "其他问题"


def stable_variant(user_id: str, experiment_key: str, variants: tuple[str, ...] = ("control", "candidate")) -> str:
    digest = hashlib.sha256(f"{experiment_key}:{user_id}".encode()).digest()
    return variants[int.from_bytes(digest[:8], "big") % len(variants)]


def generate_candidate(question: str, answer: str, sources: list[dict[str, Any]]) -> tuple[str, str]:
    if not DEEPSEEK_API_KEY:
        return answer, "fallback"
    try:
        from openai import OpenAI
        evidence = [{"title": item.get("title"), "section": item.get("section"), "text": item.get("text")} for item in sources[:6]]
        response = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL, timeout=30).chat.completions.create(
            model=DEEPSEEK_MODEL, temperature=0, max_tokens=900,
            messages=[
                {"role": "system", "content": "你是数据闭环候选 QA 生成 Agent。仅依据证据改进答案，不得编造；输出简体中文答案正文。候选结果必须等待人工审核。"},
                {"role": "user", "content": json.dumps({"question": question, "old_answer": answer, "evidence": evidence}, ensure_ascii=False)},
            ],
        )
        value = (response.choices[0].message.content or "").strip()
        return (value or answer), "llm"
    except Exception:
        return answer, "fallback"


def _es() -> Elasticsearch:
    return Elasticsearch(ES_HOST, request_timeout=20)


def _ensure_qa_index(index: str) -> None:
    es = _es()
    if not es.indices.exists(index=index):
        es.indices.create(index=index, mappings={"properties": {
            "candidate_id": {"type": "keyword"}, "question": {"type": "text"}, "answer": {"type": "text"},
            "content": {"type": "text"}, "vector": {"type": "dense_vector", "dims": 1024, "index": True, "similarity": "cosine"},
            "citations": {"type": "object", "enabled": False}, "published_at": {"type": "date"},
        }})


def index_candidate(candidate: dict[str, Any], *, production: bool = False) -> None:
    index = QA_PRODUCTION_ES_INDEX if production else QA_STAGING_ES_INDEX
    _ensure_qa_index(index)
    content = f"{candidate['question']}\n{candidate['answer']}"
    _es().index(index=index, id=candidate["id"], document={
        "candidate_id": candidate["id"], "question": candidate["question"], "answer": candidate["answer"],
        "content": content, "vector": encode_queries([content])[0],
        "citations": json.loads(candidate.get("citations_json") or "[]"), "published_at": candidate.get("published_at"),
    }, refresh="wait_for")
    if production:
        es = _es()
        aliases = es.indices.get_alias(name=QA_ACTIVE_ALIAS) if es.indices.exists_alias(name=QA_ACTIVE_ALIAS) else {}
        actions = [{"remove": {"index": name, "alias": QA_ACTIVE_ALIAS}} for name in aliases if name != QA_PRODUCTION_ES_INDEX]
        if QA_PRODUCTION_ES_INDEX not in aliases:
            actions.append({"add": {"index": QA_PRODUCTION_ES_INDEX, "alias": QA_ACTIVE_ALIAS}})
        if actions:
            es.indices.update_aliases(actions=actions)
