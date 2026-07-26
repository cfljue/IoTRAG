import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.executor import DiagnosticExecutor
from diagnostic.providers.mock import MockIoTDAProvider
from diagnostic.react import ControlledReActPolicy


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_iotda.json"


def knowledge_handler(query, domain, _session_id):
    return {
        "answer": f"{domain}:{query}",
        "sources": [
            {
                "chunk_id": "kb-auth-1",
                "title": "MQTT 设备认证失败排查",
                "section": "签名校验",
                "text": "签名不匹配时应核对 ProductKey、DeviceName 和 DeviceSecret。",
                "source_url": "https://example.test/kb-auth-1",
                "score": 0.9,
            }
        ],
    }


def test_parallel_executor_joins_rag_and_live_evidence_and_builds_report():
    executor = DiagnosticExecutor(
        provider=MockIoTDAProvider(DATA_PATH),
        knowledge_handler=knowledge_handler,
    )

    state = executor.execute(
        query="诊断 device-001 为什么离线",
        domain="FAQ",
        session_id="session-1",
        entities={"device_name": "device-001"},
        capabilities=["device_detail", "device_events", "device_logs", "knowledge_search"],
    )
    report = executor.build_report(state)

    assert {call["tool"] for call in state["tool_calls"]} == {
        "query_device_detail",
        "query_device_events",
        "query_device_logs",
        "search_iot_knowledge",
    }
    assert len(state["rag_evidence"]) == 1
    assert len(state["live_evidence"]) == 3
    assert report.severity == "high"
    assert report.confidence == 0.88
    assert "认证失败" in report.summary
    assert report.possible_causes[0].evidence_ids
    assert "核对设备端" in executor.render_report(report)


def test_partial_tool_failure_reduces_confidence_but_keeps_report():
    executor = DiagnosticExecutor(
        provider=MockIoTDAProvider(DATA_PATH, scenario="upstream_timeout"),
        knowledge_handler=knowledge_handler,
    )
    state = executor.execute(
        query="诊断 device-001 为什么离线",
        domain="FAQ",
        session_id="session-1",
        entities={"device_name": "device-001"},
        capabilities=["device_detail", "device_logs", "knowledge_search"],
    )
    report = executor.build_report(state)

    assert state["tool_errors"][0]["code"] == "UPSTREAM_TIMEOUT"
    assert report.missing_data == ["query_device_logs"]
    assert report.confidence < 0.8
    assert report.recommended_actions


@pytest.mark.parametrize(
    ("device_name", "expected_summary", "extra_capabilities"),
    [
        ("sensor-auth-failed-02", "动态注册认证失败", []),
        ("gateway-flapping-01", "心跳超时", []),
        ("device-inactive-01", "未激活状态", []),
        ("rule-forward-fail-01", "规则引擎", []),
        ("ota-stuck-01", "OTA 任务停滞", []),
        ("message-drop-01", "PUBACK 超时", []),
        ("shadow-lag-02", "影子", ["device_shadow"]),
    ],
)
def test_batch_demo_devices_produce_reproducible_diagnoses(
    device_name, expected_summary, extra_capabilities
):
    executor = DiagnosticExecutor(
        provider=MockIoTDAProvider(DATA_PATH),
        knowledge_handler=knowledge_handler,
    )
    state = executor.execute(
        query=f"诊断 {device_name}",
        domain="FAQ",
        session_id="session-1",
        entities={"device_name": device_name},
        capabilities=[
            "device_detail",
            "device_events",
            "device_logs",
            "knowledge_search",
            *extra_capabilities,
        ],
    )
    report = executor.build_report(state)

    assert expected_summary in report.summary
    assert report.possible_causes
    assert report.recommended_actions


def test_controlled_react_policy_enforces_budget_allowlist_and_deduplication():
    policy = ControlledReActPolicy(max_rounds=1, max_calls_per_round=2)
    state = {
        "rewritten_query": "排查设备认证签名失败和影子状态",
        "retry_count": 0,
        "tool_calls": [{
            "tool": "query_device_detail",
            "status": "completed",
            "data": {"device": {"status": "offline", "product_key": "pk_sensor"}},
        }],
        "tool_errors": [{
            "tool": "query_device_logs",
            "retryable": True,
        }],
    }

    assert policy.decide(state) == ["device_shadow", "device_events"]
    state["retry_count"] = 1
    assert policy.decide(state) == []
