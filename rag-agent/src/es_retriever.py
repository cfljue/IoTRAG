"""ElasticSearch 混合检索器：BM25 + dense(BGE-M3) + CrossEncoder re-rank"""

from __future__ import annotations

import math
import re
import threading
from typing import TYPE_CHECKING

import jieba
from elasticsearch import Elasticsearch
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, TextNode
from embedding_runtime import encode_queries, get_embedding_runtime_info

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

from config import (
    RETRIEVER_TOP_K, RETRIEVER_DENSE_LIMIT, RETRIEVER_LEXICAL_LIMIT,
    RERANK_ENABLED, RERANK_MODEL, RERANK_LOCAL_FILES_ONLY, RERANK_MAX_LENGTH,
    RERANK_CANDIDATE_POOL, RERANK_BATCH_SIZE,
    RERANK_INPUT_MAX_CHARS, RERANK_DEVICE, RERANK_ALLOW_CPU_FALLBACK,
    ES_HOST, ES_INDEX, RRF_K, QA_ACTIVE_ALIAS,
)

INDEX_NAME = ES_INDEX

# 全局复用 ES 客户端
_es_client: Elasticsearch | None = None

def _get_es() -> Elasticsearch:
    global _es_client
    if _es_client is None:
        _es_client = Elasticsearch(ES_HOST, request_timeout=30)
    return _es_client

jieba.initialize()

# ── CrossEncoder 懒加载 ──
_reranker: CrossEncoder | None = None
_reranker_lock = threading.Lock()
_reranker_device: str | None = None


def _resolve_reranker_device() -> str:
    """Resolve the requested device and make any CPU fallback observable."""
    requested = RERANK_DEVICE or "cpu"
    if not requested.startswith("cuda"):
        return requested
    import torch
    if torch.cuda.is_available():
        return "cuda:0" if requested == "cuda" else requested
    message = f"RERANK_DEVICE={requested}, but torch.cuda.is_available() is false"
    if RERANK_ALLOW_CPU_FALLBACK:
        print(f"WARNING: {message}; falling back to CPU")
        return "cpu"
    raise RuntimeError(message)


def get_reranker_device() -> str:
    """Return the actual device used by the shared CrossEncoder."""
    global _reranker_device
    if _reranker_device is None:
        _reranker_device = _resolve_reranker_device()
    return _reranker_device


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        _reranker = CrossEncoder(
            RERANK_MODEL,
            device=get_reranker_device(),
            max_length=RERANK_MAX_LENGTH,
            local_files_only=RERANK_LOCAL_FILES_ONLY,
            trust_remote_code=True,
        )
    return _reranker


def _rerank_candidates(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Return an independent query-document relevance score in [0, 1]."""
    if not candidates:
        return []
    # CrossEncoder/model forward is not guaranteed to be thread-safe. Complex
    # questions therefore retrieve ES candidates in parallel and call this
    # function once after merging, instead of running one CPU rerank per tool.
    with _reranker_lock:
        logits = _get_reranker().predict(
            [(query, candidate["content"][:RERANK_INPUT_MAX_CHARS]) for candidate in candidates],
            batch_size=RERANK_BATCH_SIZE,
            show_progress_bar=False,
        )
    ranked = []
    for logit, candidate in zip(logits, candidates):
        raw = float(logit)
        # Qwen3-Reranker emits relevance logits, not probabilities.
        relevance = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, raw))))
        value = dict(candidate)
        value["reranker_logit"] = round(raw, 6)
        value["relevance_score"] = round(relevance, 6)
        value["score_type"] = "reranker"
        # NodeWithScore follows the final reranker order; RRF remains available
        # only as retrieval_score for observability and is never user-facing.
        value["score"] = value["relevance_score"]
        ranked.append(value)
    ranked.sort(key=lambda item: item["relevance_score"], reverse=True)
    return ranked[:top_k]


def rerank_candidates(query: str, candidates: list[dict], top_k: int = RETRIEVER_TOP_K) -> list[dict]:
    """Public rerank boundary used after parallel multi-query retrieval."""
    return _rerank_candidates(query, candidates, top_k)


def _retain_exact_title_candidates(
    ranked: list[tuple[str, float]],
    documents: dict[str, dict],
    scores: dict[str, float],
    query: str,
    pool_size: int,
) -> list[tuple[str, float]]:
    """Keep explicit API/entity titles in the pool before semantic reranking."""
    selected = list(ranked[:pool_size])
    selected_ids = {chunk_id for chunk_id, _score in selected}
    generic = {"api", "http", "https", "mqtt", "sdk", "bge", "bm25", "rrf"}
    entities = {
        value.casefold()
        for value in re.findall(r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]{3,})(?=[^A-Za-z0-9]|$)", query)
        if value.casefold() not in generic
    }
    if not entities:
        return selected
    best_exact_by_title: dict[str, tuple[str, float]] = {}
    for chunk_id, document in documents.items():
        title = str(document.get("title", "")).strip().casefold()
        if title not in entities or chunk_id in selected_ids:
            continue
        candidate = (chunk_id, scores[chunk_id])
        if title not in best_exact_by_title or candidate[1] > best_exact_by_title[title][1]:
            best_exact_by_title[title] = candidate
    exact = list(best_exact_by_title.values())
    for candidate in sorted(exact, key=lambda item: item[1], reverse=True):
        if len(selected) >= pool_size:
            selected[-1] = candidate
        else:
            selected.append(candidate)
        selected_ids.add(candidate[0])
    return selected


def es_lexical_search(
    query: str,
    top_k: int = RETRIEVER_TOP_K,
    *,
    rerank: bool | None = None,
) -> list[dict]:
    """Low-latency BM25 + keyword RRF path used by realtime diagnosis."""
    es = _get_es()
    keywords = " ".join(jieba.cut(query, cut_all=False))
    source_fields = ["chunk_id", "title", "section", "content", "source_url", "category"]
    response = es.msearch(body=[
        {"index": INDEX_NAME},
        {"query": {"multi_match": {"query": query, "fields": ["title^5", "section^2", "content"]}}, "size": RETRIEVER_LEXICAL_LIMIT, "_source": source_fields},
        {"index": INDEX_NAME},
        {"query": {"match": {"keywords": keywords}}, "size": RETRIEVER_LEXICAL_LIMIT, "_source": source_fields},
    ])
    scores: dict[str, float] = {}
    relevance_scores: dict[str, float] = {}
    recall_details: dict[str, dict[str, list[dict]]] = {}
    documents: dict[str, dict] = {}
    for query_type, weight, result in (
        ("multi_match", 1.0, response["responses"][0]),
        ("keywords", 0.5, response["responses"][1]),
    ):
        for rank, hit in enumerate(result["hits"]["hits"]):
            source = hit["_source"]
            chunk_id = source["chunk_id"]
            documents[chunk_id] = source
            scores[chunk_id] = scores.get(chunk_id, 0.0) + weight / (RRF_K + rank + 1)
            relevance_scores[chunk_id] = max(
                relevance_scores.get(chunk_id, 0.0),
                float(hit.get("_score") or 0.0),
            )
            recall_details.setdefault(chunk_id, {}).setdefault("BM25", []).append({
                "query_type": query_type,
                "rank": rank + 1,
                "score": round(float(hit.get("_score") or 0.0), 6),
            })
    use_reranker = RERANK_ENABLED if rerank is None else rerank
    pool_size = min(RERANK_CANDIDATE_POOL, len(scores)) if use_reranker else top_k
    ranked = sorted(scores, key=scores.get, reverse=True)[:pool_size]
    candidates = [{
        **documents[chunk_id],
        "score": round(scores[chunk_id], 6),
        "retrieval_score": round(scores[chunk_id], 6),
        "relevance_score": round(relevance_scores.get(chunk_id, 0.0), 6),
        "score_type": "bm25",
        "recall_methods": ["BM25"],
        "recall_details": recall_details.get(chunk_id, {}),
    } for chunk_id in ranked]
    return _rerank_candidates(query, candidates, top_k) if use_reranker else candidates[:top_k]


def es_hybrid_search(
    query: str,
    top_k: int = RETRIEVER_TOP_K,
    *,
    rerank: bool | None = None,
    query_vector: list[float] | None = None,
) -> list[dict]:
    """BM25 + 向量混合检索 + CrossEncoder 精排（手动 RRF 融合）。"""
    es = _get_es()
    qv = query_vector if query_vector is not None else encode_queries([query])[0]
    kw = " ".join(jieba.cut(query, cut_all=False))
    rrf_k = 60

    id_map: dict[str, dict] = {}
    scores: dict[str, float] = {}
    lexical_relevance: dict[str, float] = {}
    semantic_relevance: dict[str, float] = {}
    recall_details: dict[str, dict[str, list[dict]]] = {}

    # 合并 3 次查询为 1 次 msearch
    src = ["chunk_id", "title", "section", "content", "source_url", "category"]
    msearch_body = [
        {"index": INDEX_NAME},
        {
            "query": {
                "multi_match": {
                    "query": query,
                    "fields": ["title^8", "section^2", "content"],
                }
            },
            "size": RETRIEVER_LEXICAL_LIMIT,
            "_source": src,
        },
        {"index": INDEX_NAME},
        {"query": {"match": {"keywords": kw}}, "size": RETRIEVER_LEXICAL_LIMIT, "_source": src},
        {"index": INDEX_NAME},
        {"knn": {"field": "vector", "query_vector": qv, "k": RETRIEVER_DENSE_LIMIT, "num_candidates": RETRIEVER_DENSE_LIMIT * 2}, "size": RETRIEVER_DENSE_LIMIT, "_source": src},
    ]
    resp = es.msearch(body=msearch_body)
    res1, res2, res3 = resp["responses"]

    for rank, h in enumerate(res1["hits"]["hits"]):
        cid = h["_source"]["chunk_id"]
        id_map[cid] = h["_source"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1)
        lexical_relevance[cid] = max(lexical_relevance.get(cid, 0.0), float(h.get("_score") or 0.0))
        recall_details.setdefault(cid, {}).setdefault("BM25", []).append({
            "query_type": "multi_match", "rank": rank + 1,
            "score": round(float(h.get("_score") or 0.0), 6),
        })

    for rank, h in enumerate(res2["hits"]["hits"]):
        cid = h["_source"]["chunk_id"]
        if cid not in id_map:
            id_map[cid] = h["_source"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1) * 0.5
        lexical_relevance[cid] = max(lexical_relevance.get(cid, 0.0), float(h.get("_score") or 0.0))
        recall_details.setdefault(cid, {}).setdefault("BM25", []).append({
            "query_type": "keywords", "rank": rank + 1,
            "score": round(float(h.get("_score") or 0.0), 6),
        })

    for rank, h in enumerate(res3["hits"]["hits"]):
        cid = h["_source"]["chunk_id"]
        if cid not in id_map:
            id_map[cid] = h["_source"]
        scores[cid] = scores.get(cid, 0) + 1.0 / (rrf_k + rank + 1) * (0.5 + 0.5 * (h["_score"] or 1))
        # Elasticsearch maps cosine similarity to _score=(1+cosine)/2.
        semantic_relevance[cid] = max(0.0, min(1.0, 2 * float(h.get("_score") or 0.5) - 1))
        recall_details.setdefault(cid, {}).setdefault("BGE-M3", []).append({
            "query_type": "vector", "rank": rank + 1,
            "score": round(float(h.get("_score") or 0.0), 6),
            "cosine_similarity": round(semantic_relevance[cid], 6),
        })

    # RRF sort
    use_reranker = RERANK_ENABLED if rerank is None else rerank
    pool_size = RERANK_CANDIDATE_POOL if use_reranker else top_k
    ranked = _retain_exact_title_candidates(
        sorted(scores.items(), key=lambda x: x[1], reverse=True),
        id_map,
        scores,
        query,
        pool_size,
    )
    candidates = [
        {
            "chunk_id": id_map[cid].get("chunk_id", cid),
            "title": id_map[cid].get("title", ""),
            "section": id_map[cid].get("section", ""),
            "content": id_map[cid].get("content", ""),
            "source_url": id_map[cid].get("source_url", ""),
            "category": id_map[cid].get("category", ""),
            "score": round(score, 6),
            "retrieval_score": round(score, 6),
            "relevance_score": round(
                semantic_relevance.get(cid, lexical_relevance.get(cid, 0.0)), 6
            ),
            "score_type": "cosine" if cid in semantic_relevance else "bm25",
            "recall_methods": [method for method in ("BM25", "BGE-M3") if method in recall_details.get(cid, {})],
            "recall_details": recall_details.get(cid, {}),
        }
        for cid, score in ranked
    ]

    # CrossEncoder 精排
    if use_reranker and candidates:
        candidates = _rerank_candidates(query, candidates, top_k)

    return candidates


def es_multi_query_search(
    queries: list[str],
    top_k: int = RETRIEVER_TOP_K,
    *,
    rerank: bool | None = None,
    relevance_threshold: float = 0.3,
) -> list[dict]:
    """Recall with one canonical query plus LLM-selected semantic variants."""
    unique = list(dict.fromkeys(query.strip() for query in queries if query.strip()))[:3]
    if not unique:
        return []
    vectors = encode_queries(unique)
    merged: dict[str, dict] = {}
    for query, vector in zip(unique, vectors):
        for candidate in es_hybrid_search(query, top_k=max(top_k, RERANK_CANDIDATE_POOL), rerank=False, query_vector=vector):
            chunk_id = candidate.get("chunk_id") or f"{candidate.get('title', '')}:{candidate.get('section', '')}"
            current = merged.get(chunk_id)
            value = dict(candidate)
            value["matched_queries"] = [query]
            if current is None:
                merged[chunk_id] = value
                continue
            current["matched_queries"] = list(dict.fromkeys(current.get("matched_queries", []) + [query]))
            current["recall_methods"] = list(dict.fromkeys(current.get("recall_methods", []) + value.get("recall_methods", [])))
            current["recall_details"] = {**current.get("recall_details", {}), **value.get("recall_details", {})}
            current["retrieval_score"] = max(float(current.get("retrieval_score", 0) or 0), float(value.get("retrieval_score", 0) or 0))
            current["relevance_score"] = max(float(current.get("relevance_score", 0) or 0), float(value.get("relevance_score", 0) or 0))
    use_reranker = RERANK_ENABLED if rerank is None else rerank
    pool = sorted(merged.values(), key=lambda item: float(item.get("retrieval_score", 0) or 0), reverse=True)
    ranked = _rerank_candidates(unique[0], pool[:RERANK_CANDIDATE_POOL], top_k) if use_reranker and pool else pool[:top_k]
    threshold = max(0.0, min(1.0, float(relevance_threshold)))
    return [item for item in ranked if item.get("relevance_score") is None or float(item.get("relevance_score") or 0) >= threshold]


def search_active_qa(query: str, top_k: int = 2) -> list[dict]:
    """Retrieve manually published QA through the production alias only."""
    es = _get_es()
    try:
        if not es.indices.exists_alias(name=QA_ACTIVE_ALIAS):
            return []
        response = es.search(
            index=QA_ACTIVE_ALIAS,
            query={"multi_match": {"query": query, "fields": ["question^4", "answer", "content"]}},
            size=top_k,
        )
    except Exception:
        return []
    return [{
        "chunk_id": f"curated:{hit['_source']['candidate_id']}",
        "title": "人工审核候选 QA", "section": hit["_source"].get("question", ""),
        "content": hit["_source"].get("answer", ""), "source_url": "",
        "score": 0.95, "retrieval_score": float(hit.get("_score") or 0),
        "relevance_score": 0.95, "score_type": "curated",
        "recall_methods": ["人工审核 QA"], "recall_details": {}, "matched_queries": [query],
        "source_type": "curated_qa",
    } for hit in response["hits"]["hits"]]


class ESRetriever(BaseRetriever):
    """LlamaIndex 自定义 Retriever，封装 ES 混合检索。"""

    def __init__(self, top_k: int = RETRIEVER_TOP_K, mode: str = "lexical", **kwargs):
        super().__init__(**kwargs)
        self._top_k = top_k
        self._mode = mode if mode in {"lexical", "hybrid"} else "lexical"

    def _retrieve(self, query, **kwargs):
        query_str = query.query_str if hasattr(query, "query_str") else str(query)
        search = es_hybrid_search if self._mode == "hybrid" else es_lexical_search
        results = search(query_str, top_k=self._top_k)
        return self._to_nodes(results)

    def retrieve_with_options(
        self,
        query: str,
        *,
        semantic_queries: list[str] | None = None,
        rerank: bool | None = None,
        relevance_threshold: float = 0.3,
        include_published_qa: bool = False,
    ):
        queries = [query, *(semantic_queries or [])]
        if self._mode == "hybrid":
            results = es_multi_query_search(
                queries,
                top_k=self._top_k,
                rerank=rerank,
                relevance_threshold=relevance_threshold,
            )
        else:
            results = es_lexical_search(query, top_k=self._top_k, rerank=rerank)
            results = [
                item for item in results
                if item.get("relevance_score") is None
                or float(item.get("relevance_score") or 0) >= relevance_threshold
            ]
        if include_published_qa:
            curated = search_active_qa(query)
            results = (curated + results)[:self._top_k]
        return self._to_nodes(results)

    @staticmethod
    def _to_nodes(results):
        nodes = []
        for r in results:
            node = TextNode(
                text=r["content"],
                metadata={
                    "title": r["title"],
                    "section": r["section"],
                    "chunk_id": r["chunk_id"],
                    "source_url": r["source_url"],
                    "retrieval_score": r.get("retrieval_score", r.get("score", 0)),
                    "relevance_score": r.get("relevance_score"),
                    "score_type": r.get("score_type", "rrf"),
                    "recall_methods": r.get("recall_methods", []),
                    "recall_details": r.get("recall_details", {}),
                    "matched_queries": r.get("matched_queries", []),
                    "source_type": r.get("source_type", "knowledge"),
                },
            )
            nodes.append(NodeWithScore(node=node, score=r["score"]))
        return nodes


# 启动时预热 ES（同步，首次查询 ~21s → 预热后 ~0.1s）
# 由 server.py 在 uvicorn 启动前调用
def warmup_es():
    print("预热 ES 索引...")
    import time
    from config import CHAT_RETRIEVAL_MODE
    t0 = time.time()
    try:
        search = es_hybrid_search if CHAT_RETRIEVAL_MODE == "hybrid" else es_lexical_search
        search("物联网平台 设备接入 MQTT", top_k=3)
        reranker_device = get_reranker_device() if RERANK_ENABLED else "disabled"
        embedding = (
            get_embedding_runtime_info()
            if CHAT_RETRIEVAL_MODE == "hybrid"
            else {"device": "disabled", "precision": "disabled"}
        )
        print(
            f"ES 预热完成 ({time.time()-t0:.1f}s, retrieval_mode={CHAT_RETRIEVAL_MODE}, "
            f"embedding_device={embedding['device']}, embedding_precision={embedding['precision']}, "
            f"reranker_device={reranker_device})"
        )
    except Exception as e:
        print(f"ES 预热失败: {e}")
