import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.models import DiagnosticReport, Evidence, RecommendedAction
from diagnostic.structured_generation import StructuredDiagnosticGenerator
from llm_runtime.base import LLMCompletion, RuntimeInfo


class FakeRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self._info = RuntimeInfo(
            runtime="fake",
            provider="vLLM",
            model="qwen3-structured",
            location="GPU",
            profile="structured-local",
            structured_backend="outlines",
        )

    @property
    def info(self):
        return self._info

    def complete_json(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return LLMCompletion(
            content=json.dumps(response, ensure_ascii=False),
            finish_reason="stop",
            duration_ms=12,
            prompt_tokens=100,
            completion_tokens=80,
        )

    def health(self):
        return {"status": "healthy"}


def _state():
    evidence = Evidence(
        evidence_id="ev-live-1",
        type="live_data",
        source="query_device_logs",
        title="设备日志",
        content_summary="IOT_AUTH_SIGNATURE_MISMATCH",
        freshness="realtime",
    )
    return {
        "user_query": "诊断 device-001 为什么离线",
        "rewritten_query": "诊断 device-001 为什么离线",
        "entities": {"device_name": "device-001"},
        "live_evidence": [evidence.model_dump(mode="json")],
        "rag_evidence": [],
        "tool_calls": [
            {
                "tool": "query_device_detail",
                "status": "completed",
                "data": {"device": {"device_name": "device-001", "status": "offline"}},
            }
        ],
        "tool_errors": [],
    }


def _valid_draft():
    return {
        "summary": "设备认证签名不匹配导致离线",
        "severity": "high",
        "confidence": 0.9,
        "device": {"device_name": "device-001", "status": "offline"},
        "findings": [
            {
                "title": "连接认证失败",
                "detail": "日志出现签名不匹配错误",
                "evidence_ids": ["ev-live-1"],
            }
        ],
        "possible_causes": [
            {
                "cause": "设备端密钥错误",
                "probability": "high",
                "evidence_ids": ["ev-live-1"],
            }
        ],
        "recommended_actions": [
            {
                "priority": 1,
                "action": "核对设备三元组",
                "risk": "low",
                "requires_approval": False,
            }
        ],
        "missing_data": [],
    }


def _fallback(_state):
    evidence = [
        Evidence.model_validate(item)
        for item in _state["rag_evidence"] + _state["live_evidence"]
    ]
    return DiagnosticReport(
        summary="确定性降级报告",
        severity="medium",
        confidence=0.5,
        recommended_actions=[
            RecommendedAction(priority=1, action="补充数据", risk="low")
        ],
        evidence=evidence,
    )


def test_structured_diagnostic_report_passes_on_first_attempt():
    runtime = FakeRuntime([_valid_draft()])
    generator = StructuredDiagnosticGenerator(
        runtime=runtime,
        fallback_builder=_fallback,
    )

    report, trace = generator.generate(_state())

    assert report.summary == "设备认证签名不匹配导致离线"
    assert report.evidence[0].evidence_id == "ev-live-1"
    assert trace["structured_valid"] is True
    assert trace["generation_degraded"] is False
    assert trace["retry_count"] == 0
    assert trace["attempts"][0]["json_syntax_valid"] is True
    assert trace["attempts"][0]["schema_valid"] is True
    assert trace["attempts"][0]["grounding_valid"] is True
    assert trace["llm_model"] == "qwen3-structured"
    assert len(runtime.calls) == 1
    assert "properties" in runtime.calls[0]["json_schema"]


def test_invalid_evidence_reference_is_retried_and_then_passes():
    invalid = _valid_draft()
    invalid["findings"][0]["evidence_ids"] = ["ev-invented"]
    runtime = FakeRuntime([invalid, _valid_draft()])
    generator = StructuredDiagnosticGenerator(
        runtime=runtime,
        fallback_builder=_fallback,
    )

    report, trace = generator.generate(_state())

    assert report.summary != "确定性降级报告"
    assert trace["structured_valid"] is True
    assert trace["retry_count"] == 1
    assert trace["attempts"][0]["error_type"] == "validation"
    assert trace["attempts"][0]["json_syntax_valid"] is True
    assert trace["attempts"][0]["schema_valid"] is True
    assert trace["attempts"][0]["grounding_valid"] is False
    assert len(runtime.calls) == 2
    assert "校验错误" in runtime.calls[1]["messages"][-1]["content"]


def test_high_risk_action_is_forced_to_require_approval_without_retry():
    invalid = _valid_draft()
    invalid["recommended_actions"][0].update({
        "risk": "high",
        "requires_approval": False,
    })
    runtime = FakeRuntime([invalid, invalid])
    generator = StructuredDiagnosticGenerator(
        runtime=runtime,
        fallback_builder=_fallback,
    )

    report, trace = generator.generate(_state())

    assert report.summary != "确定性降级报告"
    assert report.recommended_actions[0].requires_approval is True
    assert trace["structured_valid"] is True
    assert trace["generation_degraded"] is False
    assert trace["retry_count"] == 0
    assert trace["safety_adjustments"] == [
        {"type": "force_high_risk_approval", "priority": 1}
    ]
    assert len(runtime.calls) == 1


def test_runtime_error_is_retried_then_degrades_without_breaking_diagnosis():
    runtime = FakeRuntime([TimeoutError("vLLM timeout"), TimeoutError("vLLM timeout")])
    generator = StructuredDiagnosticGenerator(
        runtime=runtime,
        fallback_builder=_fallback,
    )

    report, trace = generator.generate(_state())

    assert report.summary == "确定性降级报告"
    assert trace["attempts"][0]["error_type"] == "runtime"
    assert trace["generation_degraded"] is True
