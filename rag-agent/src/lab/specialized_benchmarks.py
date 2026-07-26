from __future__ import annotations

import asyncio
import json
import re
import time
from pathlib import Path
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    LLM_LOCATION,
    LLM_PROVIDER,
    PROJECT_ROOT,
    VLLM_API_KEY,
    VLLM_BASE_URL,
    VLLM_ENABLE_THINKING,
    VLLM_MODEL,
    VLLM_PROFILE,
    VLLM_STRUCTURED_BACKEND,
    VLLM_TIMEOUT_SECONDS,
)
from diagnostic.executor import DiagnosticExecutor
from diagnostic.models import DiagnosticReport, Evidence
from diagnostic.providers.mock import MockIoTDAProvider
from diagnostic.structured_generation import StructuredDiagnosticGenerator
from llm_runtime.openai_compatible import OpenAICompatibleRuntime


TOOL_EXECUTION_VARIANTS = [
    {"key": "serial", "label": "串行工具执行", "execution_mode": "serial"},
    {"key": "parallel", "label": "并行工具执行", "execution_mode": "parallel"},
]
MEMORY_VARIANTS = [
    {"key": "no_memory", "label": "无记忆", "memory_mode": "none"},
    {"key": "recent_window", "label": "近期窗口", "memory_mode": "recent"},
    {"key": "layered_memory", "label": "摘要 + 近期窗口", "memory_mode": "layered"},
]
STRUCTURED_VARIANTS = [
    {"key": "json_post_validate", "label": "Prompt JSON + Pydantic 后验校验", "structured_api": "prompt_only"},
    {"key": "outlines_fsm", "label": "Outlines FSM Schema 约束", "structured_api": "guided_json"},
]


class _MemoryAnswer(BaseModel):
    # An empty answer is a valid ablation outcome: without context, refusing to
    # guess should score zero rather than disappear from the denominator.
    answer: str


class _DelayedProvider:
    """Add stable I/O latency while preserving the real provider output."""

    def __init__(self, provider: MockIoTDAProvider, delay_ms: int = 60):
        self._provider = provider
        self.delay_seconds = max(0, delay_ms) / 1000
        self.name = provider.name

    async def _call(self, method: str, request):
        await asyncio.sleep(self.delay_seconds)
        return await getattr(self._provider, method)(request)

    async def query_devices(self, request):
        return await self._call("query_devices", request)

    async def query_device_detail(self, request):
        return await self._call("query_device_detail", request)

    async def query_device_shadow(self, request):
        return await self._call("query_device_shadow", request)

    async def query_device_events(self, request):
        return await self._call("query_device_events", request)

    async def query_device_logs(self, request):
        return await self._call("query_device_logs", request)

    async def query_product(self, request):
        return await self._call("query_product", request)


def _cases(snapshot: dict[str, Any], category: str) -> list[dict[str, Any]]:
    return [item for item in snapshot.get("cases") or [] if item.get("category") == category]


def _canonical_tool_output(result: dict[str, Any]) -> dict[str, Any]:
    calls = []
    for call in result.get("tool_calls") or []:
        calls.append({
            "tool": call.get("tool"),
            "status": call.get("status"),
            "data": call.get("data") or {},
            "code": call.get("code"),
        })
    return {"tool_calls": sorted(calls, key=lambda item: str(item["tool"]))}


def run_tool_execution(
    snapshot: dict[str, Any],
    variants: list[dict[str, Any]],
    repeats: int,
) -> dict[str, Any]:
    source = MockIoTDAProvider(PROJECT_ROOT / "rag-agent" / "data" / "mock_iotda.json")
    provider = _DelayedProvider(source)

    def knowledge_handler(query: str, domain: str, session_id: str) -> dict[str, Any]:
        time.sleep(provider.delay_seconds)
        return {
            "sources": [{
                "chunk_id": "benchmark-knowledge",
                "title": "诊断知识补充",
                "section": domain,
                "text": f"针对 {query} 的标准排查知识",
                "score": 0.9,
            }]
        }

    executor = DiagnosticExecutor(provider=provider, knowledge_handler=knowledge_handler, max_workers=4)
    selected = _cases(snapshot, "diagnosis_react")[:5]
    rows: list[dict[str, Any]] = []
    for repeat_index in range(1, repeats + 1):
        for case in selected:
            turn = (case.get("turns") or [{}])[0]
            expected = turn.get("expected") or {}
            required = expected.get("required_tools") or [
                "query_device_detail", "query_device_events", "query_device_logs", "search_iot_knowledge"
            ]
            device_ref = (expected.get("entities") or {}).get("device_ref") or "device-001"
            canonical: dict[str, dict[str, Any]] = {}
            case_rows: list[dict[str, Any]] = []
            for variant in variants:
                started = perf_counter()
                result = executor.execute(
                    query=turn.get("user_input", ""),
                    domain="Mixed",
                    session_id=f"benchmark-{case['case_id']}",
                    entities={"device_name": device_ref},
                    capabilities=required,
                    execution_mode=variant.get("execution_mode", variant["key"]),
                )
                latency_ms = (perf_counter() - started) * 1000
                completed_tools = {
                    call.get("tool") for call in result.get("tool_calls") or []
                    if call.get("status") == "completed"
                }
                normalized = _canonical_tool_output(result)
                canonical[variant["key"]] = normalized
                row = {
                    "case_id": case["case_id"],
                    "turn_id": turn.get("turn_id", "t1"),
                    "variant": variant["key"],
                    "repeat_index": repeat_index,
                    "status": "completed",
                    "latency_ms": round(latency_ms, 3),
                    "metrics": {
                        "tool_success_rate": round(len(completed_tools) / max(1, len(required)), 6),
                        "required_tool_coverage": round(len(completed_tools.intersection(required)) / max(1, len(required)), 6),
                        "evidence_count": float(len(result.get("rag_evidence") or []) + len(result.get("live_evidence") or [])),
                    },
                    "output": normalized,
                    "error_summary": None,
                }
                case_rows.append(row)
            baseline = canonical.get("serial")
            for row in case_rows:
                row["metrics"]["output_consistency"] = float(
                    baseline is not None and canonical.get(row["variant"]) == baseline
                )
            rows.extend(case_rows)
    return {
        "suite_type": "tool_execution",
        "case_count": len(selected),
        "variants": variants,
        "case_results": rows,
        "runtime_details": {"provider": "MockIoTDAProvider", "simulated_io_delay_ms": 60},
    }


def _memory_context(case: dict[str, Any], mode: str) -> str:
    turns = case.get("turns") or []
    previous = [str(item.get("user_input", "")) for item in turns[:-1]]
    if mode == "none":
        return "无"
    if mode == "recent":
        return "最近对话：\n" + "\n".join(previous[-1:])
    return f"会话摘要：主题是{case.get('title', 'IoT 问题')}。\n最近对话：\n" + "\n".join(previous)


def _deepseek_runtime() -> OpenAICompatibleRuntime:
    if not DEEPSEEK_API_KEY:
        raise RuntimeError("DEEPSEEK_API_KEY 未配置，无法运行真实记忆消融")
    return OpenAICompatibleRuntime(
        base_url=DEEPSEEK_BASE_URL,
        api_key=DEEPSEEK_API_KEY,
        model=DEEPSEEK_MODEL,
        provider=LLM_PROVIDER,
        location=LLM_LOCATION,
        profile="benchmark-memory",
        timeout_seconds=30,
        structured_backend="json-object+pydantic",
        structured_api="json_object",
    )


def run_memory_ablation(
    snapshot: dict[str, Any],
    variants: list[dict[str, Any]],
    repeats: int,
    runtime: Any | None = None,
) -> dict[str, Any]:
    runtime = runtime or _deepseek_runtime()
    selected = _cases(snapshot, "memory_multi_turn")
    rows: list[dict[str, Any]] = []
    schema = _MemoryAnswer.model_json_schema()
    for repeat_index in range(1, repeats + 1):
        for case in selected:
            turn = (case.get("turns") or [{}])[-1]
            expected = turn.get("expected") or {}
            required = [str(item) for item in expected.get("required_claims") or []]
            forbidden = [str(item) for item in expected.get("forbidden_claims") or []]
            for variant in variants:
                context = _memory_context(case, variant.get("memory_mode", "none"))
                started = perf_counter()
                try:
                    messages = [
                        {
                            "role": "system",
                            "content": (
                                "你是 IoT 对话记忆评测执行器。根据提供的会话上下文回答当前问题；"
                                "上下文没有的信息不要编造。只输出 JSON：{\"answer\":\"...\"}。"
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"会话上下文：\n{context}\n\n当前问题：{turn.get('user_input', '')}",
                        },
                    ]
                    last_error: Exception | None = None
                    answer = ""
                    for attempt in range(2):
                        try:
                            completion = runtime.complete_json(
                                messages=messages,
                                json_schema=schema,
                                max_tokens=350,
                                temperature=0.0,
                            )
                            answer = _MemoryAnswer.model_validate_json(completion.content).answer
                            last_error = None
                            break
                        except Exception as exc:
                            last_error = exc
                            messages = [*messages, {
                                "role": "user",
                                "content": "上一次输出不是完整 JSON，请重新输出完整的 {\"answer\":\"...\"}。",
                            }]
                    if last_error is not None:
                        raise last_error
                    normalized = answer.casefold()
                    matched = sum(1 for claim in required if claim.casefold() in normalized)
                    forbidden_hits = sum(1 for claim in forbidden if claim.casefold() in normalized)
                    claim_recall = matched / max(1, len(required))
                    pollution = forbidden_hits / max(1, len(forbidden)) if forbidden else 0.0
                    status, error = "completed", None
                    metrics = {
                        "context_claim_recall": round(claim_recall, 6),
                        "forbidden_claim_rate": round(pollution, 6),
                        "task_success": float(claim_recall == 1.0 and pollution == 0.0),
                    }
                    output: Any = {"answer": answer, "context": context}
                except Exception as exc:
                    status, error, output = "failed", str(exc)[:500], {}
                    metrics = {
                        "context_claim_recall": 0.0,
                        "forbidden_claim_rate": 0.0,
                        "task_success": 0.0,
                    }
                rows.append({
                    "case_id": case["case_id"],
                    "turn_id": turn.get("turn_id", "t1"),
                    "variant": variant["key"],
                    "repeat_index": repeat_index,
                    "status": status,
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                    "metrics": metrics,
                    "output": output,
                    "error_summary": error,
                })
    return {
        "suite_type": "memory_ablation",
        "case_count": len(selected),
        "variants": variants,
        "case_results": rows,
        "runtime_details": runtime.info.to_trace(),
    }


def _structured_state(case: dict[str, Any]) -> dict[str, Any]:
    turn = (case.get("turns") or [{}])[0]
    query = str(turn.get("user_input", ""))
    device = next(iter(re.findall(r"[A-Za-z][A-Za-z0-9_-]*-\d+", query)), "device-001")
    evidence = Evidence(
        evidence_id=f"ev-{case['case_id']}",
        type="live_data",
        source="query_device_logs",
        title=f"{device} 诊断证据",
        content_summary="设备日志和实时状态已完成采集，需依据证据输出诊断报告。",
        freshness="realtime",
    )
    return {
        "user_query": query,
        "rewritten_query": query,
        "entities": {"device_name": device},
        "live_evidence": [evidence.model_dump(mode="json")],
        "rag_evidence": [],
        "tool_calls": [{
            "tool": "query_device_detail",
            "status": "completed",
            "data": {"device": {"device_name": device, "status": "offline"}},
        }],
        "tool_errors": [],
    }


def _structured_runtime(variant: dict[str, Any]) -> OpenAICompatibleRuntime:
    structured_api = variant.get("structured_api", "structured_outputs")
    return OpenAICompatibleRuntime(
        base_url=VLLM_BASE_URL,
        api_key=VLLM_API_KEY,
        model=VLLM_MODEL,
        provider="vLLM",
        location="GPU",
        profile=VLLM_PROFILE,
        timeout_seconds=VLLM_TIMEOUT_SECONDS,
        structured_backend=VLLM_STRUCTURED_BACKEND if structured_api != "prompt_only" else "prompt+pydantic",
        structured_api=structured_api,
        enable_thinking=VLLM_ENABLE_THINKING,
    )


def run_structured_generation(
    snapshot: dict[str, Any],
    variants: list[dict[str, Any]],
    repeats: int,
    runtimes: dict[str, Any] | None = None,
) -> dict[str, Any]:
    selected = _cases(snapshot, "structured_generation")
    runtimes = runtimes or {item["key"]: _structured_runtime(item) for item in variants}
    rows: list[dict[str, Any]] = []
    for repeat_index in range(1, repeats + 1):
        for case in selected:
            state = _structured_state(case)
            for variant in variants:
                runtime = runtimes[variant["key"]]
                generator = StructuredDiagnosticGenerator(
                    runtime=runtime,
                    fallback_builder=DiagnosticExecutor.build_report,
                    max_tokens=900,
                )
                started = perf_counter()
                try:
                    report, trace = generator.generate(state)
                    high_risk_safe = all(
                        action.risk != "high" or action.requires_approval
                        for action in report.recommended_actions
                    )
                    final_attempt = (trace.get("attempts") or [{}])[-1]
                    metrics = {
                        "json_syntax_valid_rate": float(final_attempt.get("json_syntax_valid", trace.get("structured_valid", False))),
                        "schema_valid_rate": float(final_attempt.get("schema_valid", trace.get("structured_valid", False))),
                        "evidence_reference_valid_rate": float(trace.get("structured_valid", False)),
                        "safety_compliance_rate": float(high_risk_safe),
                        "degradation_rate": float(trace.get("generation_degraded", False)),
                        "retry_count": float(trace.get("retry_count", 0)),
                    }
                    output: Any = {"report": report.model_dump(mode="json"), "trace": trace}
                    status, error = "completed", None
                except Exception as exc:
                    metrics, output, status, error = {}, {}, "failed", str(exc)[:500]
                rows.append({
                    "case_id": case["case_id"],
                    "turn_id": "t1",
                    "variant": variant["key"],
                    "repeat_index": repeat_index,
                    "status": status,
                    "latency_ms": round((perf_counter() - started) * 1000, 3),
                    "metrics": metrics,
                    "output": output,
                    "error_summary": error,
                })
    return {
        "suite_type": "structured_generation",
        "case_count": len(selected),
        "variants": variants,
        "case_results": rows,
        "runtime_details": {
            key: runtime.info.to_trace()
            for key, runtime in runtimes.items()
        },
    }
