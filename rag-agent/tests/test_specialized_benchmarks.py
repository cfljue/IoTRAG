import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab.specialized_benchmarks import (
    MEMORY_VARIANTS,
    STRUCTURED_VARIANTS,
    TOOL_EXECUTION_VARIANTS,
    run_memory_ablation,
    run_structured_generation,
    run_tool_execution,
)
from llm_runtime.base import LLMCompletion, RuntimeInfo


def _snapshot():
    return json.loads(
        (Path(__file__).resolve().parents[1] / "evals" / "golden_dataset_v3.json")
        .read_text(encoding="utf-8")
    )


class MemoryRuntime:
    info = RuntimeInfo(
        runtime="fake", provider="test", model="memory-test",
        location="CPU", profile="test", structured_backend="json",
    )

    def complete_json(self, **_kwargs):
        return LLMCompletion(
            content=json.dumps({
                "answer": (
                    "ProductKey DeviceName DeviceSecret OTA 升级任务 desired reported "
                    "QoS 弱网 gateway-flapping-01 ProductName NodeType AMQP 重试 "
                    "ProductSecret 量产 shadow-lag-02 待验证 sensor-auth-failed-02"
                )
            }),
            duration_ms=1,
        )


class StructuredRuntime:
    def __init__(self, key):
        self.info = RuntimeInfo(
            runtime="fake", provider="vLLM", model="structured-test",
            location="GPU", profile=key, structured_backend=key,
        )

    def complete_json(self, **kwargs):
        payload = json.loads(kwargs["messages"][1]["content"])
        evidence_id = payload["evidence"][0]["evidence_id"]
        device_name = payload["entities"]["device_name"]
        return LLMCompletion(
            content=json.dumps({
                "summary": "已依据证据完成诊断",
                "severity": "medium",
                "confidence": 0.8,
                "device": {"device_name": device_name},
                "findings": [{
                    "title": "发现异常",
                    "detail": "实时状态需要进一步确认",
                    "evidence_ids": [evidence_id],
                }],
                "possible_causes": [],
                "recommended_actions": [{
                    "priority": 1,
                    "action": "继续检查日志",
                    "risk": "low",
                    "requires_approval": False,
                }],
                "missing_data": [],
            }),
            duration_ms=1,
        )


def test_tool_execution_compares_same_output_and_parallel_is_faster():
    report = run_tool_execution(_snapshot(), TOOL_EXECUTION_VARIANTS, 1)
    rows = report["case_results"]
    serial = [row for row in rows if row["variant"] == "serial"]
    parallel = [row for row in rows if row["variant"] == "parallel"]

    assert len(serial) == len(parallel) == 5
    assert all(row["metrics"]["required_tool_coverage"] == 1 for row in rows)
    assert all(row["metrics"]["output_consistency"] == 1 for row in rows)
    assert sum(row["latency_ms"] for row in parallel) < sum(row["latency_ms"] for row in serial)


def test_memory_ablation_uses_all_three_context_variants():
    report = run_memory_ablation(
        _snapshot(), MEMORY_VARIANTS, 1, runtime=MemoryRuntime()
    )
    assert len(report["case_results"]) == 30
    assert {row["variant"] for row in report["case_results"]} == {
        "no_memory", "recent_window", "layered_memory"
    }
    assert all(row["status"] == "completed" for row in report["case_results"])
    assert all(row["metrics"]["task_success"] == 1 for row in report["case_results"])


def test_structured_generation_compares_post_validation_and_outlines():
    runtimes = {
        variant["key"]: StructuredRuntime(variant["key"])
        for variant in STRUCTURED_VARIANTS
    }
    report = run_structured_generation(
        _snapshot(), STRUCTURED_VARIANTS, 1, runtimes=runtimes
    )
    assert len(report["case_results"]) == 20
    assert all(row["status"] == "completed" for row in report["case_results"])
    assert all(row["metrics"]["schema_valid_rate"] == 1 for row in report["case_results"])
    assert all(row["metrics"]["safety_compliance_rate"] == 1 for row in report["case_results"])

