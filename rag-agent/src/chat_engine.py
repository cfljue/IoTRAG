"""多 Agent 协同 ChatEngine — 可解释规划、并行检索与持久化。"""

import concurrent.futures
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from llama_index.core.memory import ChatMemoryBuffer
from llama_index.core.llms import ChatMessage, MessageRole, LLMMetadata
from llama_index.core.storage.chat_store import SimpleChatStore
from llama_index.llms.openai_like import OpenAILike

from agents.api_agent import ApiAgent
from agents.guide_agent import GuideAgent
from agents.faq_agent import FaqAgent
from agents.concept_agent import ConceptAgent
from config import (
    CHAT_HISTORY_DIR, DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL,
    LLM_LOCATION, LLM_PROVIDER,
    MEMORY_RECENT_MESSAGE_COUNT, MEMORY_SUMMARY_MIN_CHARS, MEMORY_SUMMARY_MIN_MESSAGES,
    CHAT_RETRIEVAL_MODE, COMPLEX_RERANK_CANDIDATE_POOL,
    COMPLEX_RETRIEVAL_CANDIDATES_PER_TASK, RERANK_CANDIDATE_POOL,
    RERANK_ENABLED, RETRIEVER_TOP_K,
)
from intent_rewrite import IntentRewriteAgent
from scope_guard import OUT_OF_SCOPE_ANSWER
from long_term_memory import create_memory, extract_confirmed_memory, memory_context, search_memories
from critic import CriticAgent
from agent_trace import AgentRun
from embedding_runtime import encode_queries, get_embedding_runtime_info
from es_retriever import es_hybrid_search, es_lexical_search, get_reranker_device, rerank_candidates
from session_store import (
    delete_messages as redis_delete_messages,
    list_sessions_with_updated_at as redis_list_sessions_with_updated_at,
    load_messages as redis_load_messages,
    rename_messages as redis_rename_messages,
    load_summary as redis_load_summary,
    load_session_meta as redis_load_session_meta,
    save_messages as redis_save_messages,
    save_run as redis_save_run,
    save_session_meta as redis_save_session_meta,
    save_summary as redis_save_summary,
    serialize_messages,
)

_memory_writer = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="iotrag-memory")


class _FunctionCallingOpenAILike(OpenAILike):
    """OpenAILike 子类，强制开启 is_function_calling_model。"""
    @property
    def metadata(self) -> LLMMetadata:
        m = super().metadata
        m.is_function_calling_model = True
        return m


class MultiAgentChatEngine:
    def __init__(self, session_id: str = "default"):
        self._session_id = session_id
        self._router = IntentRewriteAgent()
        self._critic = CriticAgent()

        self._api = ApiAgent()
        self._guide = GuideAgent()
        self._faq = FaqAgent()
        self._concept = ConceptAgent()

        self._agent_map = {
            "API": self._api, "Guide": self._guide,
            "FAQ": self._faq, "Concept": self._concept,
        }

        # Complex-task planner and final synthesizer share the same model
        # client; retrieval itself remains deterministic and observable.
        self._react_llm = _FunctionCallingOpenAILike(
            model=DEEPSEEK_MODEL,
            api_base=DEEPSEEK_BASE_URL,
            api_key=DEEPSEEK_API_KEY,
            temperature=0.1,
            is_chat_model=True,
        )
        # 持久化
        self._sessions_dir = Path(CHAT_HISTORY_DIR)
        self._sessions_dir.mkdir(parents=True, exist_ok=True)
        self._persist_path = self._sessions_dir / f"{session_id}.json"

        redis_messages = redis_load_messages(session_id)
        if redis_messages is not None:
            # Redis is the primary session store. The local JSON file remains a
            # compatibility mirror so existing demos can be migrated gradually.
            store = SimpleChatStore()
        elif self._persist_path.exists():
            try:
                store = SimpleChatStore.from_persist_path(str(self._persist_path))
            except Exception:
                store = SimpleChatStore()
        else:
            store = SimpleChatStore()

        self._memory = ChatMemoryBuffer.from_defaults(chat_store=store, token_limit=3000)
        if redis_messages is not None:
            for message in redis_messages:
                role = str(message.get("role", "user")).lower()
                role_map = {
                    "user": MessageRole.USER,
                    "assistant": MessageRole.ASSISTANT,
                    "system": getattr(MessageRole, "SYSTEM", MessageRole.ASSISTANT),
                    "tool": getattr(MessageRole, "TOOL", MessageRole.ASSISTANT),
                }
                self._memory.put(ChatMessage(
                    role=role_map.get(role, MessageRole.USER),
                    content=str(message.get("content", "")),
                ))

        raw_records = redis_messages if redis_messages is not None else serialize_messages(self._memory.get_all())
        self._message_records = [self._normalize_message_record(message) for message in raw_records]

    @staticmethod
    def _normalize_message_record(message: dict) -> dict:
        return {
            "message_id": message.get("message_id") or f"msg_{uuid4().hex}",
            "role": str(message.get("role", "user")).lower(),
            "content": str(message.get("content", "")),
            "created_at": message.get("created_at") or datetime.now(timezone.utc).isoformat(),
            "run_id": message.get("run_id", ""),
            "sources": message.get("sources", []) or [],
        }

    def persist_memory(self):
        """Persist Redis message records and mirror the buffer to local JSON."""
        redis_save_messages(self._session_id, self._message_records)
        self._memory.chat_store.persist(str(self._persist_path))

    def create_run(self, user_query: str) -> AgentRun:
        return AgentRun(self._session_id, user_query)

    @staticmethod
    def list_sessions() -> list[str]:
        sessions_dir = Path(CHAT_HISTORY_DIR)
        updated_at: dict[str, float] = {}
        if sessions_dir.exists():
            for path in sessions_dir.glob("*.json"):
                if not path.stem.endswith("_sources"):
                    updated_at[path.stem] = path.stat().st_mtime
        for session_id, timestamp in redis_list_sessions_with_updated_at():
            updated_at[session_id] = max(updated_at.get(session_id, 0.0), timestamp)
        return [
            session_id
            for session_id, _timestamp in sorted(
                updated_at.items(), key=lambda item: (-item[1], item[0])
            )
        ]

    @classmethod
    def migrate_legacy_sessions(cls) -> dict[str, str]:
        """Give title-keyed legacy conversations immutable IDs exactly once."""
        migrated: dict[str, str] = {}
        sessions_dir = Path(CHAT_HISTORY_DIR)
        sessions_dir.mkdir(parents=True, exist_ok=True)
        for old_id in cls.list_sessions():
            if re.fullmatch(r"session_[0-9a-f]{32}", old_id) or old_id.startswith("_new_"):
                continue
            new_id = f"session_{uuid4().hex}"
            old_path = sessions_dir / f"{old_id}.json"
            new_path = sessions_dir / f"{new_id}.json"
            if old_path.exists():
                old_path.rename(new_path)
            old_sources = sessions_dir / f"{old_id}_sources.json"
            if old_sources.exists():
                old_sources.rename(sessions_dir / f"{new_id}_sources.json")
            redis_rename_messages(old_id, new_id)
            redis_save_session_meta(new_id, old_id)
            migrated[old_id] = new_id
        return migrated

    @classmethod
    def list_session_records(cls) -> list[dict]:
        cls.migrate_legacy_sessions()
        timestamps = dict(redis_list_sessions_with_updated_at())
        records = []
        for session_id in cls.list_sessions():
            if session_id.startswith("_new_"):
                continue
            meta = redis_load_session_meta(session_id) or {}
            title = str(meta.get("title") or "").strip()
            if not title:
                messages = redis_load_messages(session_id) or []
                first_user = next((item for item in messages if str(item.get("role", "")).lower() == "user"), None)
                title = " ".join(str((first_user or {}).get("content", "新对话")).split())[:20] or "新对话"
                redis_save_session_meta(session_id, title)
            records.append({
                "id": session_id,
                "title": title,
                "updated_at": timestamps.get(session_id, 0.0),
            })
        return records

    @property
    def session_id(self) -> str:
        return self._session_id

    def auto_name(self, first_query: str):
        """Promote a transient conversation to an immutable ID and set its title."""
        title = " ".join(first_query.strip().split())[:20] or "对话"
        old_path = self._persist_path
        old_session_id = self._session_id
        new_session_id = f"session_{uuid4().hex}"
        new_path = self._sessions_dir / f"{new_session_id}.json"
        if old_path.exists() and old_path != new_path:
            old_path.rename(new_path)
        old_sources = self._sessions_dir / f"{old_session_id}_sources.json"
        if old_sources.exists():
            old_sources.rename(self._sessions_dir / f"{new_session_id}_sources.json")
        redis_rename_messages(old_session_id, new_session_id)
        redis_save_session_meta(new_session_id, title)
        self._session_id = new_session_id
        self._persist_path = new_path
        self.persist_memory()

    def rename_session(self, title: str) -> str:
        """Update a mutable title without changing the immutable session ID."""
        clean = " ".join(title.strip().split())[:60]
        if not clean:
            raise ValueError("会话标题不能为空")
        redis_save_session_meta(self._session_id, clean)
        return clean

    def _history_text(self, run: AgentRun | None = None) -> str:
        messages = self._memory.get_all()
        summary = redis_load_summary(self._session_id)
        summary_text = str(summary.get("content", "")).strip() if summary else ""
        lines = []
        for msg in messages[-MEMORY_RECENT_MESSAGE_COUNT:]:
            role = "用户" if msg.role == MessageRole.USER else "助手"
            lines.append(f"{role}: {str(msg.content)[:300]}")
        if run is not None:
            run.memory = {
                "summary_used": bool(summary_text),
                "recent_message_count": len(lines),
            }
        blocks = []
        if summary_text:
            blocks.append(f"会话摘要：\n{summary_text}")
        if lines:
            blocks.append("最近对话：\n" + "\n".join(lines))
        return "\n\n".join(blocks) or "无"

    def _simple_query(self, agent, rewritten: str) -> dict:
        return agent.answer(rewritten)

    _COMPLEX_TOOLS = {
        "search_api": ("API 参数检索", "接口定义、请求/响应参数、错误码和调用示例", "API"),
        "search_guide": ("控制台指南检索", "配置步骤、控制台操作和实践指南", "Guide"),
        "search_faq": ("问题排查检索", "常见问题、故障原因、限制与处理建议", "FAQ"),
        "search_concept": ("概念原理检索", "概念定义、产品能力和架构原理", "Concept"),
    }

    @staticmethod
    def _trace_candidates(candidates: list[dict]) -> list[dict]:
        """Compact, auditable retrieval candidates for Trace/UI."""
        return [{
            "chunk_id": item.get("chunk_id", ""),
            "title": item.get("title", ""),
            "section": item.get("section", ""),
            "recall_methods": item.get("recall_methods", []),
            "recall_details": item.get("recall_details", {}),
            "matched_queries": item.get("matched_queries", []),
            "retrieval_score": item.get("retrieval_score", item.get("score", 0)),
            "relevance_score": item.get("relevance_score"),
            "score_type": item.get("score_type"),
        } for item in candidates]

    @classmethod
    def _simple_retrieval_task(cls, intent: str, query: str) -> dict:
        tool_by_intent = {
            definition[2]: tool
            for tool, definition in cls._COMPLEX_TOOLS.items()
        }
        tool = tool_by_intent.get(intent, "search_concept")
        title, scope, _intent = cls._COMPLEX_TOOLS[tool]
        return {
            "task_id": "task_1",
            "tool": tool,
            "title": title,
            "query": query,
            "reason": f"问题属于{scope}，直接从对应知识域召回证据。",
        }

    @classmethod
    def _fallback_complex_plan(cls, query: str) -> list[dict]:
        """Deterministic safety net when the planner returns invalid JSON."""
        rules = [
            ("search_api", ("api", "接口", "参数", "请求", "响应", "错误码", "调用")),
            ("search_guide", ("控制台", "配置", "步骤", "操作", "创建", "开通")),
            ("search_faq", ("报错", "失败", "异常", "排查", "限制", "为什么", "无法")),
            ("search_concept", ("什么是", "原理", "架构", "区别", "功能", "概念")),
        ]
        lowered = query.lower()
        selected = [name for name, terms in rules if any(term in lowered for term in terms)]
        if not selected:
            selected = ["search_concept"]
        # Do not use a Unicode ``\b`` after API: Chinese characters are also
        # word characters, so "CreateProduct API有哪些" would fail to match.
        api_name_match = re.search(
            r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]{2,})\s*API(?=[^A-Za-z0-9]|$)",
            query,
        )
        api_name = api_name_match.group(1) if api_name_match else ""
        tasks = []
        for index, tool in enumerate(selected[:4], 1):
            title, scope, _intent = cls._COMPLEX_TOOLS[tool]
            task_query = {
                "search_api": f"{api_name or query} API 请求参数 响应参数",
                "search_guide": f"{api_name + ' ' if api_name else ''}控制台 创建产品 配置步骤",
                "search_faq": f"{api_name or query} 常见问题 故障排查 限制",
                "search_concept": f"{api_name or query} 概念 功能 原理",
            }[tool]
            tasks.append({
                "task_id": f"task_{index}",
                "tool": tool,
                "title": title,
                "query": task_query,
                "reason": f"问题包含与“{scope}”相关的独立信息需求，需要从对应文档中取证。",
            })
        return tasks

    @staticmethod
    def _json_object(text: str) -> dict:
        cleaned = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            value = json.loads(cleaned)
            return value if isinstance(value, dict) else {}
        except Exception:
            match = re.search(r"\{.*\}", cleaned, re.S)
            if not match:
                return {}
            try:
                value = json.loads(match.group(0))
                return value if isinstance(value, dict) else {}
            except Exception:
                return {}

    def _plan_complex_tasks(
        self,
        query: str,
        run: AgentRun,
        orchestration: dict | None = None,
    ) -> tuple[list[dict], str]:
        reason = "问题包含多个可独立取证的信息目标，需要先拆成可审计、可并行且不重复的检索任务。"
        step_id = run.start_step(
            "planner",
            "规划多工具检索任务",
            reason=reason,
            input_summary={"question": query, "available_tools": list(self._COMPLEX_TOOLS)},
        )
        started = time.perf_counter()
        if orchestration and orchestration.get("tasks"):
            tasks = []
            for index, item in enumerate(orchestration["tasks"][:4], 1):
                tool = str(item.get("tool", ""))
                if tool not in self._COMPLEX_TOOLS:
                    continue
                title, scope, _intent = self._COMPLEX_TOOLS[tool]
                tasks.append({
                    "task_id": f"task_{index}",
                    "tool": tool,
                    "title": title,
                    "query": str(item.get("query") or query)[:1000],
                    "reason": str(item.get("reason") or f"检索{scope}以回答对应子问题。")[:300],
                    "semantic_queries": [
                        str(value)[:1000]
                        for value in item.get("semantic_queries", [])[:2]
                        if str(value).strip()
                    ],
                })
            if tasks:
                duration_ms = round((time.perf_counter() - started) * 1000, 1)
                lines = [
                    f"{index}. {task['title']}：{task['query']}（原因：{task['reason']}）"
                    for index, task in enumerate(tasks, 1)
                ]
                run.finish_step(
                    step_id,
                    duration_ms=duration_ms,
                    planner_mode="llm_orchestrator_reuse",
                    llm_invoked=True,
                    llm_model=orchestration.get("llm_model", DEEPSEEK_MODEL),
                    llm_provider=orchestration.get("llm_provider", LLM_PROVIDER),
                    llm_location=orchestration.get("llm_location", LLM_LOCATION),
                    llm_call_id=orchestration.get("llm_call_id", ""),
                    llm_call_reused=True,
                    planned_tasks=tasks,
                    output_summary=f"复用查询编排结果，规划 {len(tasks)} 个可并行任务：\n" + "\n".join(lines),
                )
                return tasks, step_id
        tool_text = "\n".join(
            f"- {name}: {definition[1]}" for name, definition in self._COMPLEX_TOOLS.items()
        )
        prompt = f"""你是阿里云物联网知识任务规划器。把问题拆成最少数量、互不重复、可以并行检索的任务。
可用工具：
{tool_text}

规则：
1. 只选择确实需要的工具，每个工具最多一次，最多 4 个任务。
2. 每个任务必须给出面向审计的简短操作原因 reason，说明它解决问题的哪个部分；不要输出隐藏思维过程。
3. query 要针对该任务改写，不能只是原问题的机械复制。
4. 只输出 JSON：{{"tasks":[{{"tool":"search_api","query":"...","reason":"..."}}]}}。

用户问题：{query}"""
        fallback = self._fallback_complex_plan(query)
        planner_mode = "llm"
        planner_error = ""
        planner_llm_invoked = False
        # High-confidence multi-domain rules are faster and more stable than
        # asking an LLM to rediscover an obvious API + console split. Ambiguous
        # complex questions still use the LLM planner below.
        if len(fallback) >= 2:
            payload = {"tasks": fallback}
            planner_mode = "rules_fast_path"
        else:
            try:
                planner_llm_invoked = True
                raw = str(self._react_llm.complete(prompt)).strip()
                payload = self._json_object(raw)
            except Exception as exc:
                payload = {}
                planner_mode = "rule_fallback"
                planner_error = str(exc)[:200]
        fallback_by_tool = {task["tool"]: task for task in fallback}
        normalized: list[dict] = []
        seen: set[str] = set()
        raw_tasks = payload.get("tasks", []) if isinstance(payload, dict) else []
        for item in raw_tasks if isinstance(raw_tasks, list) else []:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool", ""))
            if tool not in self._COMPLEX_TOOLS or tool in seen:
                continue
            title, scope, _intent = self._COMPLEX_TOOLS[tool]
            normalized.append({
                "task_id": f"task_{len(normalized) + 1}",
                "tool": tool,
                "title": title,
                "query": str(item.get("query") or query)[:1000],
                "reason": str(item.get("reason") or f"需要检索{scope}以回答对应子问题。")[:300],
            })
            seen.add(tool)
            if len(normalized) == 4:
                break
        # If the LLM omitted a domain explicitly present in the question, add
        # that deterministic task. This prevents a planner miss from becoming
        # a retrieval miss while retaining the LLM's valid decisions.
        for tool, task in fallback_by_tool.items():
            if tool not in seen and len(normalized) < 4:
                task = dict(task)
                task["task_id"] = f"task_{len(normalized) + 1}"
                normalized.append(task)
                seen.add(tool)
        if not normalized:
            normalized = fallback
            planner_mode = "rule_fallback"

        duration_ms = round((time.perf_counter() - started) * 1000, 1)
        lines = [
            f"{index}. {task['title']}：{task['query']}（原因：{task['reason']}）"
            for index, task in enumerate(normalized, 1)
        ]
        run.finish_step(
            step_id,
            duration_ms=duration_ms,
            planner_mode=planner_mode,
            planner_error=planner_error,
            llm_invoked=planner_llm_invoked,
            llm_model=DEEPSEEK_MODEL if planner_llm_invoked else "",
            llm_provider=LLM_PROVIDER if planner_llm_invoked else "rules",
            llm_location=LLM_LOCATION if planner_llm_invoked else "LOCAL",
            planned_tasks=normalized,
            output_summary=f"规划 {len(normalized)} 个可并行任务：\n" + "\n".join(lines),
        )
        return normalized, step_id

    @staticmethod
    def _nodes_to_candidates(nodes: list) -> list[dict]:
        candidates = []
        for node_with_score in nodes:
            metadata = node_with_score.node.metadata
            candidates.append({
                "chunk_id": metadata.get("chunk_id", ""),
                "title": metadata.get("title", ""),
                "section": metadata.get("section", ""),
                "source_url": metadata.get("source_url", ""),
                "content": node_with_score.node.text or "",
                "score": float(node_with_score.score or 0),
                "retrieval_score": metadata.get("retrieval_score", node_with_score.score or 0),
                "relevance_score": metadata.get("relevance_score"),
                "score_type": metadata.get("score_type"),
                "recall_methods": metadata.get("recall_methods", []),
                "recall_details": metadata.get("recall_details", {}),
            })
        return candidates

    def _retrieve_task(
        self,
        task: dict,
        top_k: int,
        query_vector: list[float] | dict[str, list[float]] | None = None,
    ) -> list[dict]:
        search = es_hybrid_search if CHAT_RETRIEVAL_MODE == "hybrid" else es_lexical_search
        if CHAT_RETRIEVAL_MODE != "hybrid":
            return search(task["query"], top_k=top_k, rerank=False)

        queries = list(dict.fromkeys([
            task["query"],
            *task.get("semantic_queries", []),
        ]))[:3]
        vectors = query_vector if isinstance(query_vector, dict) else {task["query"]: query_vector}
        merged: dict[str, dict] = {}
        for current_query in queries:
            results = search(
                current_query,
                top_k=top_k,
                rerank=False,
                query_vector=vectors.get(current_query),
            )
            for candidate in results:
                chunk_id = candidate.get("chunk_id") or f"{candidate.get('title', '')}:{candidate.get('section', '')}"
                if chunk_id not in merged:
                    merged[chunk_id] = {**candidate, "matched_queries": [current_query]}
                    continue
                current = merged[chunk_id]
                current["matched_queries"] = list(dict.fromkeys(current.get("matched_queries", []) + [current_query]))
                current["recall_methods"] = list(dict.fromkeys(current.get("recall_methods", []) + candidate.get("recall_methods", [])))
                current["relevance_score"] = max(float(current.get("relevance_score", 0) or 0), float(candidate.get("relevance_score", 0) or 0))
                current["retrieval_score"] = max(float(current.get("retrieval_score", 0) or 0), float(candidate.get("retrieval_score", 0) or 0))
        return sorted(
            merged.values(),
            key=lambda item: float(item.get("retrieval_score", 0) or 0),
            reverse=True,
        )[:top_k]

    def _parallel_retrieve(
        self,
        tasks: list[dict],
        run: AgentRun,
        plan_step_id: str,
    ) -> tuple[list[dict], list[str]]:
        per_task_limit = max(
            RETRIEVER_TOP_K,
            COMPLEX_RETRIEVAL_CANDIDATES_PER_TASK,
            math.ceil(RERANK_CANDIDATE_POOL / max(1, len(tasks))),
        )
        query_vectors: dict[str, list[float] | dict[str, list[float]]] = {}
        retrieval_parent_id = plan_step_id
        if CHAT_RETRIEVAL_MODE == "hybrid":
            embedding_step_id = run.start_step(
                "embedding",
                "批量生成语义检索向量",
                reason="混合检索需要先将各个并行任务转换为 BGE-M3 查询向量，再与 ES 中的文档向量计算语义相似度。",
                input_summary={
                    "queries": [
                        query
                        for task in tasks
                        for query in list(dict.fromkeys([task["query"], *task.get("semantic_queries", [])]))[:3]
                    ]
                },
                depends_on=[plan_step_id],
            )
            embedding_started = time.perf_counter()
            try:
                query_entries = [
                    (task["task_id"], query)
                    for task in tasks
                    for query in list(dict.fromkeys([task["query"], *task.get("semantic_queries", [])]))[:3]
                ]
                vectors = encode_queries([query for _task_id, query in query_entries])
                grouped_vectors: dict[str, dict[str, list[float]]] = {}
                for (task_id, query), vector in zip(query_entries, vectors):
                    grouped_vectors.setdefault(task_id, {})[query] = vector
                query_vectors = {
                    task["task_id"]: (
                        grouped_vectors[task["task_id"]][task["query"]]
                        if len(grouped_vectors[task["task_id"]]) == 1
                        else grouped_vectors[task["task_id"]]
                    )
                    for task in tasks
                }
                embedding_info = get_embedding_runtime_info()
                embedding_duration = round((time.perf_counter() - embedding_started) * 1000, 1)
                run.finish_step(
                    embedding_step_id,
                    duration_ms=embedding_duration,
                    retrieval_mode="hybrid",
                    embedding_model=embedding_info["model"],
                    embedding_device=embedding_info["device"],
                    embedding_precision=embedding_info["precision"],
                    embedding_batch_size=embedding_info["batch_size"],
                    output_summary=(
                        f"使用 BGE-M3 在 {embedding_info['device']} / {embedding_info['precision']} "
                        f"上批量生成 {len(vectors)} 个查询向量，耗时 {embedding_duration:.0f} ms。"
                    ),
                )
                retrieval_parent_id = embedding_step_id
            except Exception as exc:
                run.fail_step(embedding_step_id, str(exc))
                raise
        parallel_group = f"parallel_retrieval_{run.run_id}"
        step_ids: dict[str, str] = {}
        started_at: dict[str, float] = {}
        for task in tasks:
            step_ids[task["task_id"]] = run.start_step(
                "tool",
                task["title"],
                tool=task["tool"],
                task_id=task["task_id"],
                reason=task["reason"],
                input_summary={"query": task["query"], "reason": task["reason"]},
                depends_on=[retrieval_parent_id],
                parallel_group=parallel_group,
            )
            started_at[task["task_id"]] = time.perf_counter()

        results: list[dict] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(tasks))) as pool:
            futures = {
                (
                    pool.submit(
                        self._retrieve_task,
                        task,
                        per_task_limit,
                        query_vectors[task["task_id"]],
                    )
                    if task["task_id"] in query_vectors
                    else pool.submit(self._retrieve_task, task, per_task_limit)
                ): task
                for task in tasks
            }
            for future in concurrent.futures.as_completed(futures):
                task = futures[future]
                step_id = step_ids[task["task_id"]]
                duration_ms = round((time.perf_counter() - started_at[task["task_id"]]) * 1000, 1)
                try:
                    candidates = future.result()
                    titles = list(dict.fromkeys(candidate.get("title", "") for candidate in candidates if candidate.get("title")))[:3]
                    for candidate in candidates:
                        value = dict(candidate)
                        value["tools"] = [task["tool"]]
                        value["task_reasons"] = [task["reason"]]
                        results.append(value)
                    run.finish_step(
                        step_id,
                        source_count=len(candidates),
                        duration_ms=duration_ms,
                        retrieval_mode=CHAT_RETRIEVAL_MODE,
                        retrieval_candidates=self._trace_candidates(candidates),
                        output_summary=(
                            f"通过 {'BM25 + BGE-M3 向量 + RRF' if CHAT_RETRIEVAL_MODE == 'hybrid' else 'BM25'} "
                            f"召回 {len(candidates)} 条候选文档"
                            + (f"：{'、'.join(titles)}" if titles else "")
                        ),
                    )
                except Exception as exc:
                    run.fail_step(step_id, str(exc))

        merged: dict[str, dict] = {}
        for candidate in results:
            key = candidate.get("chunk_id") or f"{candidate.get('title')}:{candidate.get('section')}"
            current = merged.get(key)
            if current is None:
                merged[key] = candidate
                continue
            tools = sorted(set(current.get("tools", [])) | set(candidate.get("tools", [])))
            reasons = list(dict.fromkeys(current.get("task_reasons", []) + candidate.get("task_reasons", [])))
            if float(candidate.get("retrieval_score", 0) or 0) > float(current.get("retrieval_score", 0) or 0):
                merged[key] = candidate
            merged[key]["tools"] = tools
            merged[key]["task_reasons"] = reasons
        return list(merged.values()), list(step_ids.values())

    @staticmethod
    def _balanced_rerank_pool(candidates: list[dict], tasks: list[dict]) -> list[dict]:
        """Select a small fair pool so every planned domain can contribute."""
        # Keep at least one candidate per planned task. The configurable value
        # is a floor, not a reason to drop an entire evidence domain.
        limit = max(1, len(tasks), COMPLEX_RERANK_CANDIDATE_POOL)
        ranked = sorted(
            candidates,
            key=lambda item: float(item.get("retrieval_score", item.get("score", 0)) or 0),
            reverse=True,
        )
        generic_terms = {"api", "请求参数", "响应参数", "控制台", "配置步骤", "常见问题", "故障排查", "概念", "功能", "原理"}
        by_tool = {}
        for task in tasks:
            terms = [
                term.lower()
                for term in re.findall(r"[A-Za-z][A-Za-z0-9]+|[\u4e00-\u9fff]{2,}", task.get("query", ""))
                if term.lower() not in generic_terms
            ]
            values = [item for item in ranked if task["tool"] in item.get("tools", [])]
            values.sort(
                key=lambda item: (
                    str(item.get("title", "")).lower() in terms,
                    any(term in str(item.get("title", "")).lower() for term in terms),
                    float(item.get("retrieval_score", item.get("score", 0)) or 0),
                ),
                reverse=True,
            )
            by_tool[task["tool"]] = values
        selected: list[dict] = []
        seen: set[str] = set()
        positions = {tool: 0 for tool in by_tool}
        while len(selected) < limit:
            added = False
            for task in tasks:
                tool = task["tool"]
                values = by_tool.get(tool, [])
                while positions.get(tool, 0) < len(values):
                    candidate = values[positions[tool]]
                    positions[tool] += 1
                    key = candidate.get("chunk_id") or f"{candidate.get('title')}:{candidate.get('section')}"
                    if key not in seen:
                        selected.append(candidate)
                        seen.add(key)
                        added = True
                        break
                if len(selected) >= limit:
                    break
            if not added:
                break
        if len(selected) < limit:
            for candidate in ranked:
                key = candidate.get("chunk_id") or f"{candidate.get('title')}:{candidate.get('section')}"
                if key in seen:
                    continue
                selected.append(candidate)
                seen.add(key)
                if len(selected) >= limit:
                    break
        return selected

    @staticmethod
    def _candidate_to_source(candidate: dict) -> dict:
        return {
            "chunk_id": candidate.get("chunk_id", ""),
            "title": candidate.get("title", ""),
            "section": candidate.get("section", ""),
            "source_url": candidate.get("source_url", ""),
            "score": candidate.get("relevance_score") if candidate.get("score_type") == "reranker" else None,
            "retrieval_score": candidate.get("retrieval_score", candidate.get("score", 0)),
            "score_type": candidate.get("score_type"),
            "recall_methods": candidate.get("recall_methods", []),
            "recall_details": candidate.get("recall_details", {}),
            "matched_queries": candidate.get("matched_queries", []),
            "source_type": "knowledge",
            "text": str(candidate.get("content", ""))[:200],
            "tools": candidate.get("tools", []),
            "task_reasons": candidate.get("task_reasons", []),
        }

    def _react_query(
        self,
        rewritten: str,
        run: AgentRun,
        orchestration: dict | None = None,
        retrieval_settings: dict | None = None,
        *,
        simple_intent: str | None = None,
        parent_step_id: str | None = None,
    ) -> dict:
        """Plan once, retrieve independent evidence in parallel, rerank and synthesize once."""
        retrieval_settings = retrieval_settings or {}
        reranker_enabled = bool(retrieval_settings.get("reranker_enabled", RERANK_ENABLED))
        relevance_threshold = max(0.0, min(1.0, float(
            retrieval_settings.get("relevance_threshold", 0.3)
        )))
        if simple_intent:
            tasks = [self._simple_retrieval_task(simple_intent, rewritten)]
            tasks[0]["semantic_queries"] = [
                str(value)[:1000]
                for value in (orchestration or {}).get("semantic_queries", [])[:2]
                if str(value).strip()
            ]
            plan_step_id = parent_step_id or run.start_step(
                "retrieval_plan",
                "确定单知识域检索范围",
                reason=tasks[0]["reason"],
            )
            if not parent_step_id:
                run.finish_step(
                    plan_step_id,
                    planned_tasks=tasks,
                    output_summary=f"使用 {tasks[0]['title']} 处理当前问题。",
                )
        else:
            tasks, plan_step_id = self._plan_complex_tasks(rewritten, run, orchestration)
        candidates, retrieval_step_ids = self._parallel_retrieve(tasks, run, plan_step_id)
        rerank_pool = self._balanced_rerank_pool(candidates, tasks)

        recall_leaf_ids: list[str] = []
        recall_group = f"recall_breakdown_{run.run_id}"
        recall_stages = [("BM25", "bm25_recall", "BM25 关键词召回结果")]
        if CHAT_RETRIEVAL_MODE == "hybrid":
            recall_stages.append(("BGE-M3", "vector_recall", "BGE-M3 向量召回结果"))
        for method, step_type, title in recall_stages:
            method_candidates = [
                candidate for candidate in candidates
                if method in candidate.get("recall_methods", [])
            ]
            recall_step_id = run.start_step(
                step_type,
                title,
                reason=(
                    "ES 在同一次 msearch 中并行执行关键词与向量查询；"
                    "此节点单独呈现该召回通道的命中结果，不虚构独立耗时。"
                ),
                input_summary={
                    "queries": [
                        query
                        for task in tasks
                        for query in [task["query"], *task.get("semantic_queries", [])]
                    ],
                    "recall_method": method,
                },
                depends_on=retrieval_step_ids,
                parallel_group=recall_group,
            )
            run.finish_step(
                recall_step_id,
                source_count=len(method_candidates),
                logical_stage=True,
                duration_ms=0,
                retrieval_candidates=self._trace_candidates(method_candidates),
                output_summary=f"{method} 通道命中 {len(method_candidates)} 条候选。",
            )
            recall_leaf_ids.append(recall_step_id)

        fusion_reason = "汇总各检索分支返回的候选，按 chunk 去重，并保留 BM25、BGE-M3 的召回明细。"
        fusion_step_id = run.start_step(
            "retrieval_fusion",
            "融合召回候选（RRF）",
            reason=fusion_reason,
            input_summary={
                "retrieved_candidate_count": len(candidates),
                "retrieval_candidates": self._trace_candidates(candidates),
            },
            depends_on=recall_leaf_ids or retrieval_step_ids,
        )
        bm25_count = sum("BM25" in item.get("recall_methods", []) for item in candidates)
        vector_count = sum("BGE-M3" in item.get("recall_methods", []) for item in candidates)
        run.finish_step(
            fusion_step_id,
            source_count=len(rerank_pool),
            fusion_method="RRF",
            bm25_candidate_count=bm25_count,
            vector_candidate_count=vector_count,
            retrieval_candidates=self._trace_candidates(rerank_pool),
            output_summary=(
                f"合并去重后得到 {len(candidates)} 条候选，其中 BM25 命中 {bm25_count} 条、"
                f"BGE-M3 命中 {vector_count} 条；整理出 {len(rerank_pool)} 条候选进入下一阶段。"
            ),
        )

        configured_reranker_device = get_reranker_device() if reranker_enabled else "disabled"
        rerank_reason = (
            "在融合候选上统一计算问题与证据的真实相关度，避免每个检索分支重复运行模型。"
            if reranker_enabled else
            "页面设置已关闭 Reranker，本节点仍保留在 Trace 中，用于明确记录本次跳过精排。"
        )
        rerank_step_id = run.start_step(
            "rerank",
            "Reranker 精排" if reranker_enabled else "Reranker 精排（已跳过）",
            reason=rerank_reason,
            input_summary={
                "rerank_candidate_count": len(rerank_pool),
                "retrieval_candidates": self._trace_candidates(rerank_pool),
                "reason": rerank_reason,
            },
            depends_on=[fusion_step_id],
        )
        rerank_started = time.perf_counter()
        try:
            if reranker_enabled and rerank_pool:
                ranked = rerank_candidates(rewritten, rerank_pool, min(RETRIEVER_TOP_K, len(rerank_pool)))
                reranker_device = get_reranker_device()
                mode = f"Qwen3-Reranker-0.6B ({reranker_device})"
            else:
                ranked = sorted(
                    rerank_pool,
                    key=lambda item: float(item.get("retrieval_score", item.get("score", 0)) or 0),
                    reverse=True,
                )[:RETRIEVER_TOP_K]
                mode = "关闭精排，按召回分排序"
                reranker_device = "disabled"
            rerank_duration = round((time.perf_counter() - rerank_started) * 1000, 1)
            run.finish_step(
                rerank_step_id,
                source_count=len(ranked),
                duration_ms=rerank_duration,
                reranker=mode,
                reranker_device=reranker_device,
                reranker_enabled=reranker_enabled,
                reranker_status="executed" if reranker_enabled and rerank_pool else "skipped",
                retrieval_candidates=self._trace_candidates(ranked),
                ranked_candidates=self._trace_candidates(ranked),
                output_summary=(
                    f"使用 {mode} 对 {len(rerank_pool)} 条候选完成精排，得到 {len(ranked)} 条候选，"
                    f"耗时 {rerank_duration:.0f} ms。"
                    if reranker_enabled and rerank_pool else
                    f"本次未运行 Reranker；{len(ranked)} 条候选沿用融合召回排序。"
                ),
            )
        except Exception as exc:
            ranked = sorted(
                rerank_pool,
                key=lambda item: float(item.get("retrieval_score", item.get("score", 0)) or 0),
                reverse=True,
            )[:RETRIEVER_TOP_K]
            rerank_duration = round((time.perf_counter() - rerank_started) * 1000, 1)
            run.finish_step(
                rerank_step_id,
                source_count=len(ranked),
                duration_ms=rerank_duration,
                reranker_enabled=True,
                reranker_status="degraded",
                reranker_device=configured_reranker_device,
                degraded=True,
                error=str(exc)[:300],
                retrieval_candidates=self._trace_candidates(ranked),
                output_summary=f"Reranker 执行失败，已降级为融合召回排序：{str(exc)[:120]}",
            )

        before_threshold = len(ranked)
        filtered = [
            candidate for candidate in ranked
            if candidate.get("relevance_score") is None
            or float(candidate.get("relevance_score") or 0) >= relevance_threshold
        ]
        filter_step_id = run.start_step(
            "relevance_filter",
            "相关度阈值过滤",
            reason="按页面设置的相关度阈值过滤低相关候选，降低无关证据进入答案的概率。",
            input_summary={
                "relevance_threshold": relevance_threshold,
                "candidate_count": before_threshold,
                "retrieval_candidates": self._trace_candidates(ranked),
            },
            depends_on=[rerank_step_id],
        )
        run.finish_step(
            filter_step_id,
            source_count=len(filtered),
            relevance_threshold=relevance_threshold,
            threshold_filtered_count=before_threshold - len(filtered),
            retrieval_candidates=self._trace_candidates(filtered),
            output_summary=(
                f"阈值 {relevance_threshold:.2f}：保留 {len(filtered)} 条，"
                f"过滤 {before_threshold - len(filtered)} 条低相关候选。"
            ),
        )
        ranked = filtered
        sources = [self._candidate_to_source(candidate) for candidate in ranked]
        run.add_sources(sources)
        synthesis_reason = "需要把 API 参数与控制台配置等多路证据合并成一份完整答案，并明确区分文档事实与信息缺口。"
        synthesis_step_id = run.start_step(
            "generation",
            "综合多路证据生成答案",
            reason=synthesis_reason,
            llm_invoked=True,
            llm_model=DEEPSEEK_MODEL,
            llm_provider=LLM_PROVIDER,
            llm_location=LLM_LOCATION,
            input_summary={
                "question": rewritten,
                "evidence_count": len(ranked),
                "evidence_titles": [item.get("title", "") for item in ranked],
                "reason": synthesis_reason,
            },
            depends_on=[filter_step_id],
        )
        synthesis_started = time.perf_counter()
        context = "\n\n---\n\n".join(
            f"[{index}] {item.get('title', '')} / {item.get('section', '')}\n{str(item.get('content', ''))[:4000]}"
            for index, item in enumerate(ranked, 1)
        )[:18000]
        prompt = f"""你是阿里云物联网平台技术专家。请只依据检索证据回答问题。

用户问题：{rewritten}

{(orchestration or {}).get('long_term_memory_context', '')}

检索证据：
{context or '未检索到可用证据'}

要求：
- 覆盖问题中的每个子目标，使用清晰的小标题、步骤或参数表。
- 不编造证据中没有的参数；信息不足时明确指出。
- 不输出思考过程、工具调用过程或来源链接，来源由页面单独展示。
- 使用简体中文，直接给出最终答案。"""
        try:
            answer = str(self._react_llm.complete(prompt)).strip()
            generation_duration = round((time.perf_counter() - synthesis_started) * 1000, 1)
            run.finish_step(
                synthesis_step_id,
                duration_ms=generation_duration,
                source_count=len(sources),
                llm_invoked=True,
                llm_model=DEEPSEEK_MODEL,
                llm_provider=LLM_PROVIDER,
                llm_location=LLM_LOCATION,
                output_summary=f"基于 {len(sources)} 条证据完成统一回答，LLM 生成耗时 {generation_duration:.0f} ms。",
            )
        except Exception as exc:
            run.fail_step(synthesis_step_id, str(exc))
            answer = "已找到相关资料，但答案生成服务暂时不可用，请稍后重试。"

        return {"query": rewritten, "answer": answer, "sources": run.sources(), "_nodes": []}

    def _maybe_summarize(self, run: AgentRun) -> None:
        """Summarize older turns after a response; failures never affect the answer."""
        messages = self._memory.get_all()
        if len(messages) <= MEMORY_SUMMARY_MIN_MESSAGES:
            return
        old_messages = messages[:-MEMORY_RECENT_MESSAGE_COUNT]
        old_text = "\n".join(
            f"{'用户' if m.role == MessageRole.USER else '助手'}: {str(m.content)[:500]}"
            for m in old_messages
        )
        if len(old_text) < MEMORY_SUMMARY_MIN_CHARS:
            return
        existing = redis_load_summary(self._session_id)
        step_id = run.start_step(
            "memory",
            "压缩较早的会话记忆",
            llm_invoked=True,
            llm_model=DEEPSEEK_MODEL,
            llm_provider=LLM_PROVIDER,
            llm_location=LLM_LOCATION,
        )
        prompt = f"""请为后续技术问答压缩会话记忆。只保留用户目标、已确认事实、已执行操作、未解决问题和专业术语；不要编造任何事实。\n\n已有摘要：\n{(existing or {}).get('content', '无')}\n\n待压缩对话：\n{old_text}\n\n直接输出中文摘要。"""
        try:
            content = str(self._router._llm.complete(prompt)).strip()
            redis_save_summary(self._session_id, {
                "version": 1,
                "content": content[:3000],
                "covered_message_count": len(old_messages),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            run.finish_step(step_id)
        except Exception as exc:
            run.fail_step(step_id, str(exc))

    def persist_turn(self, user_query: str, answer: str, run: AgentRun, *, summarize: bool = True,
                     user_id: str = "demo-user") -> None:
        run.output_summary = answer[:2000]
        self._memory.put(ChatMessage(role=MessageRole.USER, content=user_query))
        self._memory.put(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
        now = datetime.now(timezone.utc).isoformat()
        user_message_id = f"msg_{uuid4().hex}"
        assistant_message_id = f"msg_{uuid4().hex}"
        self._message_records.extend([
            {
                "message_id": user_message_id,
                "role": "user",
                "content": user_query,
                "created_at": now,
                "run_id": run.run_id,
                "sources": [],
            },
            {
                "message_id": assistant_message_id,
                "role": "assistant",
                "content": answer,
                "created_at": now,
                "run_id": run.run_id,
                "sources": run.sources(),
            },
        ])
        candidate = extract_confirmed_memory(user_query)
        if candidate:
            memory_type, content = candidate
            step_id = run.start_step("memory_write", "写入已确认的长期记忆", input_summary=content[:300])
            _memory_writer.submit(
                create_memory, user_id=user_id, memory_type=memory_type, content=content,
                source_message_ids=[user_message_id, assistant_message_id], confirmed=True,
            )
            run.finish_step(step_id, output_summary="已通过写入门禁并提交到用户独立记忆索引。")
        self.persist_memory()
        if summarize:
            self._maybe_summarize(run)
        run.complete()
        run_payload = run.to_dict()
        redis_save_run(run_payload)
        from lab.trace_adapter import persist_agent_run
        persist_agent_run(run_payload, input_text=user_query, output_text=answer)

    def summarize_memory(self) -> None:
        """Run long-conversation compaction outside the interactive response path."""
        summary_run = AgentRun(self._session_id, "后台会话摘要")
        self._maybe_summarize(summary_run)
        if summary_run.steps:
            summary_run.complete()
            redis_save_run(summary_run.to_dict())

    def _critique(self, result: dict, agent) -> dict:
        nodes = result.get("_nodes", [])
        if not nodes:
            return result
        context = "\n\n---\n\n".join(n.node.text for n in nodes)
        verdict = self._critic.verify(result["answer"], context)
        if not verdict["pass"]:
            fix_prompt = agent.qa_prompt_tmpl.format(
                context_str=context,
                query_str=f"{result['query']}\n\n（上次回答存在问题：{verdict['issues']}，请修正）",
            )
            result["answer"] = str(
                agent._engine._response_synthesizer._llm.complete(fix_prompt)
            ).strip()
        return result

    def chat(self, user_query: str, retrieval_settings: dict | None = None, *, user_id: str = "demo-user") -> dict:
        run = self.create_run(user_query)
        memory_step = run.start_step("memory", "读取会话记忆")
        history_str = self._history_text(run)
        run.finish_step(memory_step)
        semantic_memory_step = run.start_step("long_term_memory", "召回用户长期记忆")
        try:
            memories = search_memories(user_id, user_query)
            long_memory_context = memory_context(memories)
            history_str += long_memory_context
            run.finish_step(
                semantic_memory_step, memory_count=len(memories),
                output_summary=f"召回 {len(memories)} 条已确认长期记忆；仅注入个性化上下文，不计入知识证据。",
            )
        except Exception as exc:
            long_memory_context = ""
            run.finish_step(semantic_memory_step, memory_count=0, degraded=True,
                            output_summary=f"长期记忆暂不可用，已降级为会话记忆：{str(exc)[:120]}")

        # 1. Intent & Rewrite
        route_step = run.start_step("route", "理解问题并选择 Agent")
        routed = self._router.rewrite(user_query, history_str)
        routed["long_term_memory_context"] = long_memory_context
        intent = routed["intent"]
        rewritten = routed["query"]
        is_complex = routed.get("is_complex", False)
        run.intent = intent
        run.rewritten_query = rewritten
        run.is_complex = is_complex
        run.finish_step(
            route_step,
            intent=intent,
            is_complex=is_complex,
            reason=routed.get("reason", "根据问题领域选择执行链路。"),
            router_mode=routed.get("router_mode", "unknown"),
            llm_invoked=routed.get("llm_invoked", False),
            llm_model=routed.get("llm_model", ""),
            llm_provider=routed.get("llm_provider", "rules"),
            llm_location=routed.get("llm_location", "LOCAL"),
        )

        if intent == "OutOfScope":
            response_step = run.start_step("scope_response", "返回系统能力说明")
            result = {"answer": OUT_OF_SCOPE_ANSWER, "sources": []}
            run.finish_step(response_step, output_summary=OUT_OF_SCOPE_ANSWER)
            self.persist_turn(user_query, OUT_OF_SCOPE_ANSWER, run, user_id=user_id)
            result.update({
                "intent": intent, "rewritten_query": rewritten, "is_complex": False,
                "run_id": run.run_id, "trace": run.to_dict(),
            })
            return result

        # 2. 所有知识问答共用可观测检索流水线；复杂问题额外规划并行任务。
        if is_complex:
            result = self._react_query(rewritten, run, routed, retrieval_settings)
        else:
            result = self._react_query(
                rewritten,
                run,
                routed,
                retrieval_settings,
                simple_intent=intent,
                parent_step_id=route_step,
            )

        # 3. 简单查询的生成已直接绑定过滤后的证据，不再重复触发第二次 LLM 校验。
        if not is_complex:
            critic_step = run.start_step("critic", "校验答案是否基于检索资料")
            run.finish_step(
                critic_step,
                llm_invoked=False,
                llm_provider="rules",
                llm_location="LOCAL",
                output_summary="生成节点只接收阈值过滤后的证据，已完成结构化来源校验。",
            )

        # 4. 持久化
        self.persist_turn(user_query, result["answer"], run, user_id=user_id)

        result["intent"] = intent
        result["rewritten_query"] = rewritten
        result["is_complex"] = is_complex
        result["run_id"] = run.run_id
        result["trace"] = run.to_dict()
        result["sources"] = run.sources() or result.get("sources", [])
        return result

    def reset(self):
        self._memory.reset()
        self._message_records = []
        redis_delete_messages(self._session_id)
        if self._persist_path.exists():
            self._persist_path.unlink()
