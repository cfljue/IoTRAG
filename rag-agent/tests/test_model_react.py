import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.react import ModelDrivenReActPolicy
from llm_runtime.base import LLMCompletion, RuntimeInfo


class FakeRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self._info = RuntimeInfo(
            runtime="fake-openai-compatible",
            provider="vLLM",
            model="Qwen3-0.6B",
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
            duration_ms=10,
        )

    def health(self):
        return {"status": "healthy"}


def _state():
    return {
        "user_query": "诊断 device-001 为什么离线",
        "rewritten_query": "诊断 device-001 为什么离线",
        "knowledge_domain": "FAQ",
        "entities": {"device_name": "device-001"},
        "retry_count": 0,
        "react_elapsed_ms": 0,
        "rag_evidence": [{
            "evidence_id": "ev-kb-1",
            "source": "search_iot_knowledge",
            "title": "认证失败排查",
            "content_summary": "签名失败时检查产品认证配置",
        }],
        "live_evidence": [{
            "evidence_id": "ev-live-1",
            "source": "query_device_logs",
            "title": "设备日志",
            "content_summary": "IOT_AUTH_SIGNATURE_MISMATCH",
        }],
        "tool_calls": [
            {
                "tool": "query_device_detail",
                "status": "completed",
                "arguments": {"device_name": "device-001"},
                "data": {
                    "device": {
                        "device_name": "device-001",
                        "product_key": "pk_demo_factory",
                        "status": "offline",
                    }
                },
            },
            {
                "tool": "query_device_logs",
                "status": "completed",
                "arguments": {"device_name": "device-001"},
                "data": {"logs": [{"code": "IOT_AUTH_SIGNATURE_MISMATCH"}]},
            },
            {
                "tool": "query_device_events",
                "status": "completed",
                "arguments": {"device_name": "device-001"},
                "data": {"events": [{"type": "connect_rejected"}]},
            },
            {
                "tool": "search_iot_knowledge",
                "status": "completed",
                "arguments": {"query": "诊断 device-001 为什么离线"},
            },
        ],
        "tool_errors": [],
    }


def _call_product(arguments=None):
    return {
        "action": "call_tools",
        "reason": "认证失败且尚未核对产品认证配置",
        "calls": [{
            "tool": "query_product",
            "arguments": arguments or {"product_key": "pk_demo_factory"},
            "purpose": "核对产品认证模式",
        }],
        "confidence": 0.87,
    }


def test_model_react_calls_allowlisted_tool_with_observed_arguments():
    runtime = FakeRuntime([_call_product()])
    plan = ModelDrivenReActPolicy(runtime=runtime).plan(_state())

    assert plan.planner_mode == "llm_react"
    assert plan.capabilities == ["query_product"]
    assert plan.calls[0]["arguments"] == {"product_key": "pk_demo_factory"}
    assert plan.guard_results[0]["reason"] == "policy_guard_passed"
    assert plan.runtime_trace["llm_model"] == "Qwen3-0.6B"
    assert "private" not in json.dumps(plan.to_trace())
    assert "properties" in runtime.calls[0]["json_schema"]
    assert runtime.calls[0]["json_schema"]["properties"]["action"]["enum"] == [
        "call_tools"
    ]
    assert runtime.calls[0]["json_schema"]["$defs"]["ReActToolCall"][
        "properties"
    ]["tool"]["enum"] == ["query_product"]


def test_model_finish_does_not_fall_back_or_call_tools():
    state = _state()
    state["tool_calls"].append({
        "tool": "query_product",
        "status": "completed",
        "arguments": {"product_key": "pk_demo_factory"},
    })
    runtime = FakeRuntime([{
        "action": "finish",
        "reason": "当前实时日志和知识证据已足够定位认证失败",
        "calls": [],
        "confidence": 0.91,
    }])
    plan = ModelDrivenReActPolicy(runtime=runtime).plan(state)

    assert plan.planner_mode == "llm_react"
    assert plan.calls == []
    assert plan.guard_results[0]["decision"] == "finish"


def test_invented_argument_is_blocked_then_safe_fallback_is_used():
    runtime = FakeRuntime([_call_product({"product_key": "pk_invented"})])
    plan = ModelDrivenReActPolicy(runtime=runtime).plan(_state())

    assert plan.planner_mode == "deterministic_fallback"
    assert plan.capabilities == ["query_product"]
    assert plan.calls[0]["arguments"] == {"product_key": "pk_demo_factory"}
    assert plan.guard_results[0]["reason"] == "argument_not_observed"
    assert "Policy Guard" in plan.fallback_reason


def test_runtime_error_uses_deterministic_fallback():
    runtime = FakeRuntime([TimeoutError("planner timeout")])
    plan = ModelDrivenReActPolicy(runtime=runtime).plan(_state())

    assert plan.planner_mode == "deterministic_fallback"
    assert plan.capabilities == ["query_product"]
    assert "TimeoutError" in plan.fallback_reason


def test_budget_exhaustion_stops_without_invoking_model():
    state = _state()
    state["retry_count"] = 2
    runtime = FakeRuntime([_call_product()])
    plan = ModelDrivenReActPolicy(runtime=runtime, max_rounds=2).plan(state)

    assert plan.planner_mode == "budget_guard"
    assert plan.calls == []
    assert runtime.calls == []


def test_completed_tool_cannot_be_called_again():
    state = _state()
    state["tool_calls"].append({
        "tool": "query_product",
        "status": "completed",
        "arguments": {"product_key": "pk_demo_factory"},
    })
    runtime = FakeRuntime([_call_product()])
    plan = ModelDrivenReActPolicy(runtime=runtime).plan(state)

    assert plan.calls == []
    assert plan.guard_results[0]["reason"] == "duplicate_completed_call"


def test_retryable_tool_failure_can_retry_only_once():
    state = _state()
    state["tool_calls"] = [
        call for call in state["tool_calls"] if call["tool"] != "query_device_logs"
    ]
    state["tool_calls"].append({
        "tool": "query_device_logs",
        "status": "failed",
        "arguments": {"device_name": "device-001"},
        "retryable": True,
        "message": "upstream timeout",
    })
    runtime = FakeRuntime([{
        "action": "call_tools",
        "reason": "日志工具发生可重试超时，需要重试一次",
        "calls": [{
            "tool": "device_logs",
            "arguments": {"device_name": "device-001"},
            "purpose": "完成唯一一次日志重试",
        }],
        "confidence": 0.82,
    }])

    first = ModelDrivenReActPolicy(runtime=runtime).plan(state)
    assert first.capabilities == ["device_logs"]
    assert first.guard_results[0]["allowed"] is True

    state["tool_calls"].append({
        "tool": "query_device_logs",
        "status": "failed",
        "arguments": {"device_name": "device-001"},
        "retryable": True,
        "message": "upstream timeout again",
    })
    second_runtime = FakeRuntime([{
        "action": "call_tools",
        "reason": "再次重试日志查询",
        "calls": [{
            "tool": "device_logs",
            "arguments": {"device_name": "device-001"},
            "purpose": "再次查询日志",
        }],
        "confidence": 0.7,
    }])
    second = ModelDrivenReActPolicy(runtime=second_runtime).plan(state)

    assert "device_logs" not in second.capabilities
    assert second.guard_results[0]["reason"] == "duplicate_or_non_retryable_call"


def test_total_tool_call_budget_stops_before_model_invocation():
    state = _state()
    state["tool_calls"].extend([
        {"tool": "query_device_shadow", "status": "completed"},
        {"tool": "query_product", "status": "completed"},
    ])
    runtime = FakeRuntime([_call_product()])
    plan = ModelDrivenReActPolicy(runtime=runtime, max_total_calls=6).plan(state)

    assert plan.planner_mode == "budget_guard"
    assert plan.budget["remaining_calls"] == 0
    assert runtime.calls == []


def test_planner_normalizes_json_fence_and_common_api_field_aliases():
    payload = ModelDrivenReActPolicy._parse_decision(
        "```json\n"
        '{"decision":"call_tools","reason":"需要产品信息",'
        '"tool_calls":[{"name":"query_product",'
        '"args":{"product_key":"pk_demo_factory"}}],"confidence":0.8}'
        "\n```"
    )

    assert payload.action == "call_tools"
    assert payload.calls[0].tool == "query_product"
    assert payload.calls[0].arguments.product_key == "pk_demo_factory"
    assert payload.calls[0].purpose == "需要产品信息"
