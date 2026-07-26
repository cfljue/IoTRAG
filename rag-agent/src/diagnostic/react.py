"""Model-driven, policy-guarded supplementary lookup for diagnostic ReAct."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from llm_runtime.base import LLMRuntime


ALLOWED_REACT_TOOLS = {
    "device_detail",
    "device_shadow",
    "device_events",
    "device_logs",
    "query_product",
    "knowledge_search",
}

TOOL_ALIASES = {
    "query_device_detail": "device_detail",
    "query_device_shadow": "device_shadow",
    "query_device_events": "device_events",
    "query_device_logs": "device_logs",
    "search_iot_knowledge": "knowledge_search",
    "product": "query_product",
}


class ReActArguments(BaseModel):
    device_name: str | None = None
    device_id: str | None = None
    product_key: str | None = None
    query: str | None = None
    domain: str | None = None


class ReActToolCall(BaseModel):
    tool: Literal[
        "device_detail",
        "device_shadow",
        "device_events",
        "device_logs",
        "query_product",
        "knowledge_search",
    ]
    arguments: ReActArguments = Field(default_factory=ReActArguments)
    purpose: str = Field(min_length=1, max_length=100)


class ReActDecision(BaseModel):
    """Auditable business decision, deliberately excluding private reasoning."""

    action: Literal["call_tools", "finish"]
    reason: str = Field(min_length=1, max_length=160)
    calls: list[ReActToolCall] = Field(default_factory=list, max_length=2)
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_action_calls(self):
        if self.action == "finish" and self.calls:
            raise ValueError("finish 决策不能携带工具调用")
        if self.action == "call_tools" and not self.calls:
            raise ValueError("call_tools 决策至少需要一个工具调用")
        return self


@dataclass
class GuardedReActPlan:
    calls: list[dict[str, Any]] = field(default_factory=list)
    planner_mode: str = "deterministic_fallback"
    reason: str = ""
    confidence: float = 0.0
    observation_summary: str = ""
    guard_results: list[dict[str, Any]] = field(default_factory=list)
    budget: dict[str, Any] = field(default_factory=dict)
    runtime_trace: dict[str, Any] = field(default_factory=dict)
    decision_duration_ms: int = 0
    fallback_reason: str = ""

    @property
    def capabilities(self) -> list[str]:
        return [str(item["tool"]) for item in self.calls]

    def to_trace(self) -> dict[str, Any]:
        return {
            "planner_mode": self.planner_mode,
            "decision_reason": self.reason,
            "decision_confidence": self.confidence,
            "observation_summary": self.observation_summary,
            "proposed_calls": self.calls,
            "guard_results": self.guard_results,
            "budget": self.budget,
            "decision_duration_ms": self.decision_duration_ms,
            "fallback_reason": self.fallback_reason,
            **self.runtime_trace,
        }


class ControlledReActPolicy:
    """Deterministic safety oracle used when the model planner is unavailable."""

    ALLOWED = ALLOWED_REACT_TOOLS

    def __init__(
        self,
        *,
        max_rounds: int = 2,
        max_calls_per_round: int = 2,
        max_total_calls: int = 6,
    ):
        self.max_rounds = max(0, max_rounds)
        self.max_calls_per_round = max(1, max_calls_per_round)
        self.max_total_calls = max(1, max_total_calls)

    @staticmethod
    def canonical_tool(name: str) -> str:
        return TOOL_ALIASES.get(name, name)

    @classmethod
    def _completed_calls(cls, state: dict[str, Any]) -> set[str]:
        return {
            cls.canonical_tool(str(call.get("tool", "")))
            for call in state.get("tool_calls", [])
            if call.get("status") == "completed"
        }

    @staticmethod
    def _device(state: dict[str, Any]) -> dict[str, Any]:
        for call in reversed(state.get("tool_calls", [])):
            if call.get("tool") == "query_device_detail" and call.get("status") == "completed":
                return call.get("data", {}).get("device", {})
        return {}

    @classmethod
    def context_entities(cls, state: dict[str, Any]) -> dict[str, Any]:
        entities = dict(state.get("entities", {}))
        device = cls._device(state)
        for key in ("device_name", "device_id", "product_key"):
            if device.get(key):
                entities.setdefault(key, device[key])
        return entities

    @classmethod
    def arguments_for(cls, tool: str, state: dict[str, Any]) -> dict[str, Any]:
        entities = cls.context_entities(state)
        if tool in {"device_detail", "device_shadow", "device_events", "device_logs"}:
            return {
                key: entities[key]
                for key in ("device_name", "device_id", "product_key")
                if entities.get(key)
            }
        if tool == "query_product":
            return {"product_key": entities["product_key"]} if entities.get("product_key") else {}
        if tool == "knowledge_search":
            return {
                "query": state.get("rewritten_query", state.get("user_query", "")),
                "domain": state.get("knowledge_domain", "Mixed"),
            }
        return {}

    def decide(self, state: dict[str, Any]) -> list[str]:
        if int(state.get("retry_count", 0)) >= self.max_rounds:
            return []
        remaining = self.max_total_calls - len(state.get("tool_calls", []))
        if remaining <= 0:
            return []

        completed = self._completed_calls(state)
        query = str(state.get("rewritten_query", state.get("user_query", ""))).lower()
        device = self._device(state)
        candidates: list[str] = []

        if "影子" in query and "device_shadow" not in completed:
            candidates.append("device_shadow")
        if device.get("status") in {"offline", "inactive"} and "device_events" not in completed:
            candidates.append("device_events")
        if device.get("product_key") and "query_product" not in completed and any(
            marker in query for marker in ("认证", "签名", "激活", "注册", "离线")
        ):
            candidates.append("query_product")

        for error in state.get("tool_errors", []):
            if error.get("retryable"):
                capability = self.canonical_tool(str(error.get("tool", "")))
                attempts = sum(
                    self.canonical_tool(str(call.get("tool", ""))) == capability
                    for call in state.get("tool_calls", [])
                )
                if (
                    capability in self.ALLOWED
                    and capability not in completed
                    and attempts == 1
                ):
                    candidates.append(capability)

        result: list[str] = []
        for capability in candidates:
            if capability not in self.ALLOWED or capability in result:
                continue
            result.append(capability)
            if len(result) >= min(self.max_calls_per_round, remaining):
                break
        return result

    def plan(self, state: dict[str, Any], *, fallback_reason: str = "") -> GuardedReActPlan:
        capabilities = self.decide(state)
        calls = [
            {
                "tool": capability,
                "arguments": self.arguments_for(capability, state),
                "purpose": "确定性安全策略建议的补充证据查询",
            }
            for capability in capabilities
        ]
        return GuardedReActPlan(
            calls=calls,
            planner_mode="deterministic_fallback",
            reason="现有证据需要补充只读查询" if calls else "现有证据足以生成报告或预算已耗尽",
            confidence=1.0,
            observation_summary=ModelDrivenReActPolicy.observation_summary(state),
            budget={
                "round": int(state.get("retry_count", 0)),
                "max_rounds": self.max_rounds,
                "used_calls": len(state.get("tool_calls", [])),
                "max_total_calls": self.max_total_calls,
            },
            fallback_reason=fallback_reason,
        )


class ModelDrivenReActPolicy:
    """LLM Observe/Decide followed by a deterministic enterprise policy guard."""

    def __init__(
        self,
        *,
        runtime: LLMRuntime,
        fallback: ControlledReActPolicy | None = None,
        max_rounds: int = 2,
        max_calls_per_round: int = 2,
        max_total_calls: int = 6,
        max_planning_duration_ms: int = 12_000,
        max_tokens: int = 220,
    ):
        self.runtime = runtime
        self.fallback = fallback or ControlledReActPolicy(
            max_rounds=max_rounds,
            max_calls_per_round=max_calls_per_round,
            max_total_calls=max_total_calls,
        )
        self.max_rounds = max(0, max_rounds)
        self.max_calls_per_round = max(1, max_calls_per_round)
        self.max_total_calls = max(1, max_total_calls)
        self.max_planning_duration_ms = max(100, max_planning_duration_ms)
        self.max_tokens = max(128, max_tokens)

    @staticmethod
    def observation_summary(state: dict[str, Any]) -> str:
        completed = sum(
            1 for item in state.get("tool_calls", []) if item.get("status") == "completed"
        )
        failed = sum(
            1 for item in state.get("tool_calls", []) if item.get("status") == "failed"
        )
        return (
            f"已有 {len(state.get('rag_evidence', []))} 条知识证据、"
            f"{len(state.get('live_evidence', []))} 条实时证据；"
            f"工具成功 {completed} 次、失败 {failed} 次"
        )

    @staticmethod
    def _observation(state: dict[str, Any]) -> dict[str, Any]:
        evidence = state.get("rag_evidence", []) + state.get("live_evidence", [])

        def facts(item: dict[str, Any]) -> dict[str, Any]:
            data = item.get("data", {})
            device = data.get("device", {})
            result: dict[str, Any] = {
                key: device.get(key)
                for key in (
                    "device_name",
                    "device_id",
                    "product_key",
                    "status",
                    "active",
                    "last_online_at",
                )
                if device.get(key) is not None
            }
            if data.get("logs"):
                result["log_codes"] = sorted({
                    str(log.get("code"))
                    for log in data["logs"]
                    if log.get("code")
                })
            if data.get("events"):
                result["event_types"] = sorted({
                    str(event.get("type"))
                    for event in data["events"]
                    if event.get("type")
                })
            if data.get("shadow"):
                shadow = data["shadow"]
                result["shadow_versions"] = {
                    "desired": shadow.get("desired", {}).get("version"),
                    "reported": shadow.get("reported", {}).get("version"),
                }
            if data.get("product"):
                product = data["product"]
                result["product"] = {
                    key: product.get(key)
                    for key in ("product_key", "product_name", "node_type", "auth_type")
                    if product.get(key) is not None
                }
            return result

        return {
            "query": state.get("rewritten_query", state.get("user_query", "")),
            "entities": ControlledReActPolicy.context_entities(state),
            "evidence": [
                {
                    "evidence_id": item.get("evidence_id"),
                    "source": item.get("source"),
                    "title": item.get("title"),
                    "summary": str(item.get("content_summary", ""))[:220],
                }
                for item in evidence[-6:]
            ],
            "tool_calls": [
                {
                    "tool": item.get("tool"),
                    "status": item.get("status"),
                    "facts": facts(item),
                    "error": item.get("message", ""),
                    "retryable": item.get("retryable", False),
                }
                for item in state.get("tool_calls", [])[-6:]
            ],
        }

    def _budget(self, state: dict[str, Any]) -> dict[str, Any]:
        used_calls = len(state.get("tool_calls", []))
        used_duration = int(state.get("react_elapsed_ms", 0))
        return {
            "round": int(state.get("retry_count", 0)),
            "max_rounds": self.max_rounds,
            "used_calls": used_calls,
            "max_total_calls": self.max_total_calls,
            "remaining_calls": max(0, self.max_total_calls - used_calls),
            "planning_elapsed_ms": used_duration,
            "max_planning_duration_ms": self.max_planning_duration_ms,
        }

    @staticmethod
    def _parse_decision(content: str) -> ReActDecision:
        cleaned = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            payload = json.loads(cleaned)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", cleaned, re.S)
            if not match:
                raise
            payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("ReAct Planner 返回值不是 JSON 对象")
        if "action" not in payload and "decision" in payload:
            payload["action"] = payload.pop("decision")
        if "calls" not in payload:
            payload["calls"] = payload.pop("tool_calls", payload.pop("tools", []))
        for call in payload.get("calls", []):
            if not isinstance(call, dict):
                continue
            if "tool" not in call and "name" in call:
                call["tool"] = call.pop("name")
            if "arguments" not in call:
                call["arguments"] = call.pop("args", call.pop("parameters", {}))
            call.setdefault("purpose", payload.get("reason") or "补充诊断证据")
        return ReActDecision.model_validate(payload)

    @staticmethod
    def _same_observed_value(proposed: Any, actual: Any) -> bool:
        return str(proposed) == str(actual)

    def _guard(
        self,
        decision: ReActDecision,
        state: dict[str, Any],
        budget: dict[str, Any],
        required_tools: list[str],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        if decision.action == "finish":
            if required_tools:
                return [], [{
                    "decision": "finish",
                    "allowed": False,
                    "reason": "required_evidence_missing",
                    "required_tools": required_tools,
                }]
            return [], [{"decision": "finish", "allowed": True, "reason": decision.reason}]

        completed = ControlledReActPolicy._completed_calls(state)
        call_attempts: dict[str, list[dict[str, Any]]] = {}
        for item in state.get("tool_calls", []):
            canonical = ControlledReActPolicy.canonical_tool(str(item.get("tool", "")))
            call_attempts.setdefault(canonical, []).append(item)

        allowed_calls: list[dict[str, Any]] = []
        guard_results: list[dict[str, Any]] = []
        remaining = min(self.max_calls_per_round, int(budget["remaining_calls"]))
        for proposed in decision.calls:
            tool = ControlledReActPolicy.canonical_tool(proposed.tool)
            result = {"tool": tool, "allowed": False, "reason": ""}
            if tool not in ALLOWED_REACT_TOOLS:
                result["reason"] = "tool_not_allowlisted"
                guard_results.append(result)
                continue
            if tool in completed:
                result["reason"] = "duplicate_completed_call"
                guard_results.append(result)
                continue

            previous = call_attempts.get(tool, [])
            if previous:
                latest = previous[-1]
                if not (
                    latest.get("status") == "failed"
                    and latest.get("retryable") is True
                    and len(previous) == 1
                ):
                    result["reason"] = "duplicate_or_non_retryable_call"
                    guard_results.append(result)
                    continue

            canonical_args = ControlledReActPolicy.arguments_for(tool, state)
            required_keys = {
                "query_product": {"product_key"},
                "knowledge_search": {"query"},
            }.get(tool, {"device_name", "device_id", "product_key"})
            if not required_keys.intersection(canonical_args):
                result["reason"] = "required_observed_argument_missing"
                guard_results.append(result)
                continue

            proposed_args = proposed.arguments.model_dump(exclude_none=True)
            invented = {
                key: value
                for key, value in proposed_args.items()
                if key not in canonical_args
                or not self._same_observed_value(value, canonical_args[key])
            }
            if invented:
                result["reason"] = "argument_not_observed"
                result["blocked_arguments"] = sorted(invented)
                guard_results.append(result)
                continue
            if len(allowed_calls) >= remaining:
                result["reason"] = "call_budget_exhausted"
                guard_results.append(result)
                continue

            call = {
                "tool": tool,
                "arguments": canonical_args,
                "purpose": proposed.purpose,
            }
            allowed_calls.append(call)
            result.update({"allowed": True, "reason": "policy_guard_passed"})
            guard_results.append(result)
        return allowed_calls, guard_results

    def plan(self, state: dict[str, Any], *, fallback_reason: str = "") -> GuardedReActPlan:
        budget = self._budget(state)
        summary = self.observation_summary(state)
        if (
            budget["round"] >= budget["max_rounds"]
            or budget["remaining_calls"] <= 0
            or budget["planning_elapsed_ms"] >= budget["max_planning_duration_ms"]
        ):
            return GuardedReActPlan(
                planner_mode="budget_guard",
                reason="ReAct 预算已耗尽，使用现有证据生成报告",
                confidence=1.0,
                observation_summary=summary,
                budget=budget,
            )

        system = (
            "你是 IoT 诊断 ReAct 决策器，只输出单个 JSON 对象。决定 finish 或补充只读工具。"
            "参数只能复制 Observation.entities，成功工具不得重复。若日志是认证/签名/激活/"
            "注册错误、已知 product_key 且未查产品，调用 query_product。理由必须简短、"
            "可审计，不输出私有思维链。字段必须严格为："
            "{\"action\":\"call_tools|finish\",\"reason\":\"业务理由\","
            "\"calls\":[{\"tool\":\"工具名\",\"arguments\":{},\"purpose\":\"目的\"}],"
            "\"confidence\":0.0}。finish 时 calls 必须为空数组。"
        )
        messages = [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "observation": self._observation(state),
                        "budget": budget,
                        "policy_required_tools": self.fallback.decide(state),
                    },
                    ensure_ascii=False,
                    default=str,
                ),
            },
        ]
        required_tools = self.fallback.decide(state)
        budget["policy_required_tools"] = required_tools
        decision_schema = ReActDecision.model_json_schema()
        if required_tools:
            decision_schema["properties"]["action"]["enum"] = ["call_tools"]
            call_schema = decision_schema["$defs"]["ReActToolCall"]
            call_schema["properties"]["tool"]["enum"] = required_tools
            decision_schema["properties"]["calls"]["minItems"] = 1
        started = perf_counter()
        try:
            completion = self.runtime.complete_json(
                messages=messages,
                json_schema=decision_schema,
                max_tokens=self.max_tokens,
                temperature=0.0,
            )
            decision = self._parse_decision(completion.content)
            calls, guard_results = self._guard(
                decision, state, budget, required_tools
            )
            duration_ms = max(0, int((perf_counter() - started) * 1000))
            if not calls and any(
                result.get("allowed") is False for result in guard_results
            ):
                fallback = self.fallback.plan(
                    state,
                    fallback_reason="模型工具决策未通过 Policy Guard",
                )
                fallback.guard_results = guard_results + fallback.guard_results
                fallback.runtime_trace = self.runtime.info.to_trace()
                fallback.decision_duration_ms = duration_ms
                return fallback
            return GuardedReActPlan(
                calls=calls,
                planner_mode="llm_react",
                reason=decision.reason,
                confidence=decision.confidence,
                observation_summary=summary,
                guard_results=guard_results,
                budget=budget,
                runtime_trace=self.runtime.info.to_trace(),
                decision_duration_ms=duration_ms,
                fallback_reason=fallback_reason,
            )
        except Exception as exc:
            duration_ms = max(0, int((perf_counter() - started) * 1000))
            fallback = self.fallback.plan(
                state,
                fallback_reason=f"{type(exc).__name__}: {str(exc)[:220]}",
            )
            fallback.runtime_trace = self.runtime.info.to_trace()
            fallback.decision_duration_ms = duration_ms
            return fallback
