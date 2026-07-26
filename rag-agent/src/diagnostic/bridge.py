"""Compatibility bridge from the new LangGraph runtime to the existing RAG engine."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from diagnostic.models import RouteDecision


EngineFactory = Callable[[str], Any]


class ExistingRAGBridge:
    """Reuse existing memory/router/specialist Agents behind LangGraph handlers."""

    def __init__(self, engine_factory: EngineFactory, *, use_lightweight_es: bool = False):
        self._engine_factory = engine_factory
        self._use_lightweight_es = use_lightweight_es

    @staticmethod
    def _diagnostic_task(query: str) -> tuple[str | None, list[str]]:
        lower = query.lower()
        action_words = ("删除设备", "重启设备", "下发指令", "修改影子", "更新影子")
        if any(word in lower for word in action_words):
            return "action", []

        diagnosis_words = ("诊断", "排查", "故障", "异常", "为什么离线", "频繁掉线")
        resource_words = ("在线状态", "设备状态", "查询设备", "查看设备", "影子状态")
        if any(word in lower for word in diagnosis_words):
            capabilities = ["device_detail", "device_events", "device_logs", "knowledge_search"]
            if "影子" in lower:
                capabilities.insert(1, "device_shadow")
            return "diagnosis", capabilities
        if any(word in lower for word in resource_words) or ("查看" in lower and "设备" in lower):
            # A resource query needs both current device truth and the relevant
            # platform documentation.  Keeping these as independent capabilities
            # lets the executor run the live API and ES retrieval concurrently.
            capabilities = (
                ["device_shadow", "knowledge_search"]
                if "影子" in lower
                else ["device_detail", "knowledge_search"]
            )
            return "resource_query", capabilities
        return None, []

    def route(self, query: str, session_id: str) -> RouteDecision:
        task_type, capabilities = self._diagnostic_task(query)
        if task_type is not None:
            return RouteDecision(
                task_type=task_type,
                knowledge_domain="Mixed",
                rewritten_query=query,
                is_complex=task_type in {"diagnosis", "action"},
                required_capabilities=capabilities,
                confidence=0.9,
            )
        engine = self._engine_factory(session_id)
        history = engine._history_text()
        routed = engine._router.rewrite(query, history)
        return RouteDecision(
            task_type="knowledge",
            knowledge_domain=routed.get("intent", "Concept"),
            rewritten_query=routed.get("query", query),
            is_complex=bool(routed.get("is_complex", False)),
            required_capabilities=["knowledge_search"],
            confidence=0.85,
        )

    def knowledge(self, query: str, domain: str, session_id: str) -> dict[str, Any]:
        if self._use_lightweight_es:
            from config import DIAGNOSTIC_RETRIEVAL_MODE
        else:
            DIAGNOSTIC_RETRIEVAL_MODE = "hybrid"
        if self._use_lightweight_es and DIAGNOSTIC_RETRIEVAL_MODE == "lexical":
            from es_retriever import es_lexical_search
            rows = es_lexical_search(query)
            return {
                "query": query,
                "answer": "",
                "sources": [{
                    "chunk_id": row.get("chunk_id", ""),
                    "title": row.get("title", ""),
                    "section": row.get("section", ""),
                    "source_url": row.get("source_url", ""),
                    "score": float(row.get("relevance_score", row.get("score", 0))),
                    "retrieval_score": float(row.get("retrieval_score", row.get("score", 0))),
                    "score_type": row.get("score_type", "rrf"),
                    "source_type": "knowledge",
                    "tools": ["search_iot_knowledge"],
                    "text": str(row.get("content", ""))[:300],
                } for row in rows],
            }
        engine = self._engine_factory(session_id)
        agent = engine._agent_map.get(domain, engine._concept)
        # Diagnosis needs authoritative evidence, not a second generated answer.
        # Retrieval-only avoids an unnecessary LLM round trip inside the parallel
        # tool branch; the graph synthesizes the final structured report later.
        if not hasattr(agent, "retrieve"):
            return agent.answer(query)
        nodes = agent.retrieve(query)
        sources = []
        for item in nodes:
            metadata = item.node.metadata
            sources.append({
                "chunk_id": metadata.get("chunk_id", ""),
                "title": metadata.get("title", ""),
                "section": metadata.get("section", ""),
                "source_url": metadata.get("source_url", ""),
                "score": float(item.score or 0),
                "text": (item.node.text or "")[:300],
            })
        return {"query": query, "answer": "", "sources": sources, "_nodes": nodes}
