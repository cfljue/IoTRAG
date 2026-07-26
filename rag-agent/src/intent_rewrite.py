"""Single-call query orchestration for intent, rewrite and retrieval planning."""

from __future__ import annotations

import json
import re
from typing import Any
from uuid import uuid4

from llama_index.llms.openai_like import OpenAILike

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    INTENT_ROUTER_MODE,
    LLM_LOCATION,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
)
from lab.runtime import resolve_prompt
from scope_guard import obvious_out_of_scope


ORCHESTRATOR_PROMPT = """\
你是阿里云物联网知识助手的查询编排器。一次完成问题理解、检索改写和工具规划。

可用知识工具：
- search_api：API 定义、请求/响应参数、错误码、HTTP 方法和 SDK
- search_guide：控制台操作、配置步骤、接入流程
- search_faq：报错、限制、兼容性和故障排查
- search_concept：概念、架构、功能和产品对比

要求：
1. 结合对话历史补全指代，生成完整、无歧义的 canonical_query。
2. 判断 intent：API / Guide / FAQ / Concept / OutOfScope。问候、天气、生活娱乐、其他行业问题、乱码或无明确语义的输入必须判为 OutOfScope。
3. 只有相似表达可能显著提高召回时才生成 semantic_queries，最多 2 条；必须保留 API 名、产品名、设备名等关键实体，不得扩展出新事实。
4. 复杂问题拆成最少数量、互不重复、可并行执行的 tasks；简单的业务问题也必须返回 1 个 task；OutOfScope 的 tasks 必须为空数组。
5. 每个 task 必须有面向审计的 reason，说明它解决哪个子问题；不要输出隐藏思维过程。
6. 每个 task 可带最多 2 条 task-specific semantic_queries。
7. 只输出严格 JSON，不要 Markdown。

输出结构：
{{"intent":"API|Guide|FAQ|Concept|OutOfScope","canonical_query":"完整检索问题","is_complex":false,"reason":"可审计的路由依据","semantic_queries":["相似检索表达"],"tasks":[{{"tool":"search_api","query":"任务检索词","reason":"该任务解决的子问题","semantic_queries":["任务相似表达"]}}]}}

对话历史：
{history}

用户最新问题：
{query}
"""

# Keep the established Prompt key/version history. The evaluation-optimization
# store reads this symbol statically and updates only the untouched system v1.
INTENT_PROMPT = ORCHESTRATOR_PROMPT


class IntentRewriteAgent:
    _TOOLS = {
        "search_api": ("API", "检索 API 定义、参数和调用约束"),
        "search_guide": ("Guide", "检索控制台配置和操作步骤"),
        "search_faq": ("FAQ", "检索常见问题、限制和故障排查"),
        "search_concept": ("Concept", "检索概念、架构和产品能力"),
    }

    def __init__(self):
        if not DEEPSEEK_API_KEY:
            raise RuntimeError("请设置 DEEPSEEK_API_KEY")
        self._llm = OpenAILike(
            model=DEEPSEEK_MODEL,
            api_base=DEEPSEEK_BASE_URL,
            api_key=DEEPSEEK_API_KEY,
            temperature=LLM_TEMPERATURE,
            max_tokens=700,
            is_chat_model=True,
        )

    def rewrite(self, query: str, history: str = "") -> dict[str, Any]:
        """Return one auditable orchestration result from a single LLM call."""
        call_id = f"orchestrator_{uuid4().hex}"
        if reason := obvious_out_of_scope(query):
            return self._out_of_scope(query, reason, call_id, "scope_guard")
        if INTENT_ROUTER_MODE == "rules":
            return self._fast_rewrite(query, call_id=call_id)

        template, _ = resolve_prompt("intent_rewrite", ORCHESTRATOR_PROMPT)
        prompt = template.format(history=history or "无", query=query)
        try:
            raw = str(self._llm.complete(prompt)).strip()
            payload = self._json_object(raw)
            if not payload:
                raise ValueError("LLM 未返回有效 JSON")
            return self._normalize(payload, query, call_id)
        except Exception as exc:
            fallback = self._fast_rewrite(query, call_id=call_id)
            fallback.update({
                "router_mode": "rule_fallback",
                "llm_invoked": True,
                "llm_model": DEEPSEEK_MODEL,
                "llm_provider": LLM_PROVIDER,
                "llm_location": LLM_LOCATION,
                "orchestrator_error": str(exc)[:240],
                "reason": f"查询编排模型异常，已按关键词安全降级：{fallback['reason']}",
            })
            return fallback

    @classmethod
    def _normalize(cls, payload: dict[str, Any], original: str, call_id: str) -> dict[str, Any]:
        intent = str(payload.get("intent") or "Concept")
        if intent not in {"API", "Guide", "FAQ", "Concept", "OutOfScope"}:
            intent = "Concept"
        canonical = str(payload.get("canonical_query") or payload.get("query") or original).strip()[:1000]
        if intent == "OutOfScope":
            return cls._out_of_scope(original, str(payload.get("reason") or "问题不属于物联网助手的工作范围"), call_id, "llm_orchestrator")
        semantic_queries = cls._queries(payload.get("semantic_queries"), canonical)
        fallback = cls._fallback_tasks(original, intent)
        tasks: list[dict[str, Any]] = []
        seen: set[str] = set()
        for item in payload.get("tasks", []) if isinstance(payload.get("tasks"), list) else []:
            if not isinstance(item, dict):
                continue
            tool = str(item.get("tool") or "")
            if tool not in cls._TOOLS or tool in seen:
                continue
            task_query = str(item.get("query") or canonical).strip()[:1000]
            tasks.append({
                "tool": tool,
                "query": task_query,
                "reason": str(item.get("reason") or cls._TOOLS[tool][1])[:300],
                "semantic_queries": cls._queries(item.get("semantic_queries"), task_query),
            })
            seen.add(tool)
            if len(tasks) == 4:
                break
        if not tasks:
            tasks = fallback
        is_complex = bool(payload.get("is_complex")) or len(tasks) > 1 or cls._has_multiple_domains(original)
        if is_complex:
            # A deterministic guard keeps explicit domains from being lost by the model.
            for item in cls._fallback_tasks(original, intent, all_matches=True):
                if item["tool"] not in seen and len(tasks) < 4:
                    tasks.append(item)
                    seen.add(item["tool"])
        else:
            tasks = tasks[:1]
        for index, task in enumerate(tasks, 1):
            task["task_id"] = f"task_{index}"
        return {
            "intent": intent,
            "query": canonical,
            "canonical_query": canonical,
            "is_complex": is_complex,
            "reason": str(payload.get("reason") or "根据问题领域与子目标选择检索工具。")[:300],
            "semantic_queries": semantic_queries,
            "tasks": tasks,
            "router_mode": "llm_orchestrator",
            "llm_invoked": True,
            "llm_model": DEEPSEEK_MODEL,
            "llm_provider": LLM_PROVIDER,
            "llm_location": LLM_LOCATION,
            "llm_call_id": call_id,
        }

    @classmethod
    def _fast_rewrite(cls, query: str, call_id: str = "") -> dict[str, Any]:
        if reason := obvious_out_of_scope(query):
            return cls._out_of_scope(query, reason, call_id, "scope_guard")
        lower = query.lower()
        domains = {
            "API": ("api", "接口", "参数", "错误码", "http", "sdk"),
            "Guide": ("控制台", "配置", "创建", "接入", "步骤", "如何", "怎么"),
            "FAQ": ("失败", "报错", "错误", "排查", "故障", "限制", "兼容", "超时"),
            "Concept": ("是什么", "概念", "原理", "架构", "区别", "对比", "介绍"),
        }
        scores = {name: sum(word in lower for word in words) for name, words in domains.items()}
        intent = max(scores, key=scores.get) if any(scores.values()) else "Concept"
        tasks = cls._fallback_tasks(query, intent, all_matches=True)
        is_complex = len(tasks) > 1
        return {
            "intent": intent,
            "query": query,
            "canonical_query": query,
            "is_complex": is_complex,
            "reason": f"命中 {intent} 领域关键词，按确定性规则选择检索工具。",
            "semantic_queries": [],
            "tasks": tasks,
            "router_mode": "rules",
            "llm_invoked": False,
            "llm_model": "",
            "llm_provider": "rules",
            "llm_location": "LOCAL",
            "llm_call_id": call_id,
        }

    @staticmethod
    def _out_of_scope(query: str, reason: str, call_id: str, router_mode: str) -> dict[str, Any]:
        return {
            "intent": "OutOfScope", "query": query, "canonical_query": query,
            "is_complex": False, "reason": reason, "semantic_queries": [], "tasks": [],
            "router_mode": router_mode, "llm_invoked": router_mode == "llm_orchestrator",
            "llm_model": DEEPSEEK_MODEL if router_mode == "llm_orchestrator" else "",
            "llm_provider": LLM_PROVIDER if router_mode == "llm_orchestrator" else "rules",
            "llm_location": LLM_LOCATION if router_mode == "llm_orchestrator" else "LOCAL",
            "llm_call_id": call_id,
        }

    @classmethod
    def _fallback_tasks(cls, query: str, intent: str, all_matches: bool = False) -> list[dict[str, Any]]:
        lower = query.lower()
        matches = {
            "search_api": any(word in lower for word in ("api", "接口", "参数", "错误码", "http", "sdk")),
            "search_guide": any(word in lower for word in ("控制台", "配置", "创建", "接入", "步骤", "如何", "怎么")),
            "search_faq": any(word in lower for word in ("失败", "报错", "错误", "排查", "故障", "限制", "兼容", "超时")),
            "search_concept": any(word in lower for word in ("是什么", "概念", "原理", "架构", "区别", "对比", "介绍")),
        }
        selected = [tool for tool, matched in matches.items() if matched] if all_matches else []
        default_tool = next(tool for tool, value in cls._TOOLS.items() if value[0] == intent)
        if not selected:
            selected = [default_tool]
        api_match = re.search(r"(?<![A-Za-z0-9])([A-Z][A-Za-z0-9]+)(?=\s*API|接口|\s|$)", query)
        entity = api_match.group(1) if api_match else query
        tasks = []
        for index, tool in enumerate(selected[:4], 1):
            task_query = {
                "search_api": f"{entity} API 请求参数 响应参数",
                "search_guide": f"{entity} 控制台 配置 操作步骤",
                "search_faq": f"{entity} 常见问题 故障排查 限制",
                "search_concept": f"{entity} 概念 功能 原理",
            }[tool]
            tasks.append({
                "task_id": f"task_{index}",
                "tool": tool,
                "query": task_query,
                "reason": cls._TOOLS[tool][1],
                "semantic_queries": [],
            })
        return tasks

    @staticmethod
    def _queries(value: Any, canonical: str) -> list[str]:
        result: list[str] = []
        for item in value if isinstance(value, list) else []:
            query = str(item).strip()[:1000]
            if query and query != canonical and query not in result:
                result.append(query)
            if len(result) == 2:
                break
        return result

    @staticmethod
    def _json_object(text: str) -> dict[str, Any]:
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

    @staticmethod
    def _has_multiple_domains(query: str) -> bool:
        lower = query.lower()
        groups = (
            ("api", "接口", "参数", "错误码", "http"),
            ("控制台", "配置", "创建", "接入", "步骤", "如何"),
            ("失败", "报错", "排查", "故障", "限制", "兼容"),
            ("是什么", "概念", "原理", "架构", "对比"),
        )
        return sum(any(word in lower for word in words) for words in groups) >= 2
