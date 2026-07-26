"""Evidence-grounded structured diagnostic report generation."""

from __future__ import annotations

import json
from time import perf_counter
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from diagnostic.models import (
    DiagnosticFinding,
    DiagnosticReport,
    Evidence,
    PossibleCause,
    RecommendedAction,
)
from llm_runtime.base import LLMRuntime


class DiagnosticReportDraft(BaseModel):
    """LLM-owned fields; canonical Evidence is appended by the application."""

    summary: str = Field(min_length=1)
    severity: Literal["info", "low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    device: dict[str, Any] = Field(default_factory=dict)
    findings: list[DiagnosticFinding] = Field(default_factory=list)
    possible_causes: list[PossibleCause] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(min_length=1)
    missing_data: list[str] = Field(default_factory=list)


class StructuredDiagnosticGenerator:
    """Generate, validate, retry once, then degrade deterministically."""

    def __init__(
        self,
        *,
        runtime: LLMRuntime,
        fallback_builder: Callable[[dict[str, Any]], DiagnosticReport],
        max_tokens: int = 1400,
        max_attempts: int = 2,
    ):
        self._runtime = runtime
        self._fallback_builder = fallback_builder
        self._max_tokens = max(256, max_tokens)
        self._max_attempts = max(1, min(max_attempts, 2))

    @property
    def runtime(self) -> LLMRuntime:
        return self._runtime

    @staticmethod
    def _canonical_evidence(state: dict[str, Any]) -> list[Evidence]:
        return [
            Evidence.model_validate(item)
            for item in state.get("rag_evidence", []) + state.get("live_evidence", [])
        ]

    @staticmethod
    def _allowed_device_values(state: dict[str, Any]) -> set[str]:
        values = {
            str(value)
            for value in state.get("entities", {}).values()
            if value is not None and not isinstance(value, (dict, list))
        }
        for call in state.get("tool_calls", []):
            device = call.get("data", {}).get("device", {})
            values.update(str(value) for value in device.values() if value is not None)
        return values

    def _validate(
        self,
        content: str,
        *,
        state: dict[str, Any],
        evidence: list[Evidence],
    ) -> tuple[DiagnosticReport, list[dict[str, Any]]]:
        raw = json.loads(content)
        safety_adjustments: list[dict[str, Any]] = []
        for action in raw.get("recommended_actions", []):
            if action.get("risk") == "high" and action.get("requires_approval") is not True:
                action["requires_approval"] = True
                safety_adjustments.append({
                    "type": "force_high_risk_approval",
                    "priority": action.get("priority"),
                })
        draft = DiagnosticReportDraft.model_validate(raw)
        valid_ids = {item.evidence_id for item in evidence}
        referenced_ids = {
            evidence_id
            for item in [*draft.findings, *draft.possible_causes]
            for evidence_id in item.evidence_ids
        }
        unknown_ids = sorted(referenced_ids - valid_ids)
        if unknown_ids:
            raise ValueError(f"引用了不存在的 evidence_id: {', '.join(unknown_ids)}")
        if evidence and (draft.findings or draft.possible_causes) and not referenced_ids:
            raise ValueError("关键发现或可能原因必须引用 evidence_id")
        allowed_device_values = self._allowed_device_values(state)
        invented_device = {
            str(value)
            for value in draft.device.values()
            if value is not None
            and not isinstance(value, (dict, list))
            and str(value) not in allowed_device_values
        }
        if draft.device and invented_device:
            raise ValueError("device 字段包含证据中不存在的标识或状态")
        return (
            DiagnosticReport(
                **draft.model_dump(mode="python"),
                evidence=evidence,
            ),
            safety_adjustments,
        )

    @staticmethod
    def _input_payload(state: dict[str, Any], evidence: list[Evidence]) -> dict[str, Any]:
        return {
            "user_query": state.get("user_query", ""),
            "rewritten_query": state.get("rewritten_query", ""),
            "entities": state.get("entities", {}),
            "tool_errors": state.get("tool_errors", []),
            "evidence": [
                {
                    "evidence_id": item.evidence_id,
                    "type": item.type,
                    "source": item.source,
                    "title": item.title,
                    "content_summary": item.content_summary,
                    "freshness": item.freshness,
                    "relevance": item.relevance,
                }
                for item in evidence
            ],
        }

    def generate(self, state: dict[str, Any]) -> tuple[DiagnosticReport, dict[str, Any]]:
        started = perf_counter()
        evidence = self._canonical_evidence(state)
        payload = json.dumps(
            self._input_payload(state, evidence),
            ensure_ascii=False,
            default=str,
        )
        system = (
            "你是阿里云物联网设备诊断报告生成器。只能根据输入 Evidence 下结论；"
            "不得编造设备字段、事实或 evidence_id。每个关键发现和可能原因必须引用输入中的"
            " evidence_id。高风险操作必须 requires_approval=true。只输出符合 JSON Schema 的对象。"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": payload},
        ]
        attempts: list[dict[str, Any]] = []
        last_error = ""
        for attempt_index in range(1, self._max_attempts + 1):
            try:
                completion = self._runtime.complete_json(
                    messages=messages,
                    json_schema=DiagnosticReportDraft.model_json_schema(),
                    max_tokens=self._max_tokens,
                    temperature=0.0,
                )
                report, safety_adjustments = self._validate(
                    completion.content,
                    state=state,
                    evidence=evidence,
                )
                attempts.append({
                    "attempt": attempt_index,
                    "valid": True,
                    "json_syntax_valid": True,
                    "schema_valid": True,
                    "grounding_valid": True,
                    "finish_reason": completion.finish_reason,
                    "duration_ms": completion.duration_ms,
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": completion.completion_tokens,
                })
                return report, {
                    **self._runtime.info.to_trace(),
                    "schema_name": "DiagnosticReportDraft",
                    "structured_valid": True,
                    "generation_degraded": False,
                    "retry_count": attempt_index - 1,
                    "safety_adjustments": safety_adjustments,
                    "attempts": attempts,
                    "duration_ms": max(0, int((perf_counter() - started) * 1000)),
                }
            except json.JSONDecodeError as exc:
                last_error = str(exc)[:500]
                attempts.append({
                    "attempt": attempt_index,
                    "valid": False,
                    "error_type": "validation",
                    "error": last_error,
                    "json_syntax_valid": False,
                    "schema_valid": False,
                    "grounding_valid": False,
                })
            except ValidationError as exc:
                last_error = str(exc)[:500]
                attempts.append({
                    "attempt": attempt_index,
                    "valid": False,
                    "error_type": "validation",
                    "error": last_error,
                    "json_syntax_valid": True,
                    "schema_valid": False,
                    "grounding_valid": False,
                })
            except ValueError as exc:
                last_error = str(exc)[:500]
                attempts.append({
                    "attempt": attempt_index,
                    "valid": False,
                    "error_type": "validation",
                    "error": last_error,
                    "json_syntax_valid": True,
                    "schema_valid": True,
                    "grounding_valid": False,
                })
            except Exception as exc:
                last_error = str(exc)[:500]
                attempts.append({
                    "attempt": attempt_index,
                    "valid": False,
                    "error_type": "runtime",
                    "error": last_error,
                    "json_syntax_valid": False,
                    "schema_valid": False,
                    "grounding_valid": False,
                })
            if attempt_index < self._max_attempts:
                messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "上一次输出未通过校验。请修正后重新输出完整 JSON。"
                            f"校验错误：{last_error}"
                        ),
                    },
                ]

        fallback = self._fallback_builder(state)
        return fallback, {
            **self._runtime.info.to_trace(),
            "schema_name": "DiagnosticReportDraft",
            "structured_valid": False,
            "generation_degraded": True,
            "retry_count": max(0, len(attempts) - 1),
            "attempts": attempts,
            "validation_error": last_error,
            "duration_ms": max(0, int((perf_counter() - started) * 1000)),
        }
