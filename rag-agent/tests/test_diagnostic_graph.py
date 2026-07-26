import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.checkpoint.memory import InMemorySaver

from diagnostic.graph import DiagnosticGraphRuntime
from diagnostic.executor import DiagnosticExecutor
from diagnostic.models import RouteDecision
from diagnostic.providers.mock import MockIoTDAProvider
from diagnostic.react import ModelDrivenReActPolicy
from llm_runtime.base import LLMCompletion, RuntimeInfo


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_iotda.json"


class FakeReActRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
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

    def complete_json(self, **_kwargs):
        return LLMCompletion(content=json.dumps(self.responses.pop(0), ensure_ascii=False))

    def health(self):
        return {"status": "healthy"}


def test_knowledge_question_runs_through_fast_path_and_is_checkpointed():
    def route(query, _session_id):
        return RouteDecision(
            task_type="knowledge",
            knowledge_domain="Concept",
            rewritten_query=f"完整问题：{query}",
        )

    def knowledge(query, domain, _session_id):
        return {
            "answer": f"{domain}:{query}",
            "sources": [{"chunk_id": "chunk-1", "title": "设备影子"}],
        }

    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=knowledge,
        checkpointer=InMemorySaver(),
    )
    result = runtime.invoke(
        user_query="设备影子是什么？",
        session_id="session-1",
        run_id="run-fast-path",
    )

    assert result["status"] == "completed"
    assert result["answer"].startswith("Concept:完整问题")
    assert result["sources"][0]["chunk_id"] == "chunk-1"
    assert [step["node"] for step in result["trace"]] == [
        "initialize",
        "classify_and_rewrite",
        "retrieve_knowledge",
        "persist_result",
    ]

    snapshot = runtime.graph.get_state(
        {"configurable": {"thread_id": "run-fast-path"}}
    )
    assert snapshot.values["status"] == "completed"


def test_diagnosis_route_stops_at_explicit_p0_plan_boundary():
    def route(query, _session_id):
        return RouteDecision(
            task_type="diagnosis",
            knowledge_domain="FAQ",
            rewritten_query=query,
            is_complex=True,
            required_capabilities=["device_detail", "device_logs", "knowledge_search"],
        )

    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=lambda *_: {},
        checkpointer=InMemorySaver(),
    )
    result = runtime.invoke(
        user_query="device-001 为什么离线？",
        session_id="session-1",
        run_id="run-diagnostic-plan",
    )

    assert result["status"] == "diagnostic_planned"
    assert [item["capability"] for item in result["plan"]] == [
        "device_detail",
        "device_logs",
        "knowledge_search",
    ]
    assert "retrieve_knowledge" not in {step["node"] for step in result["trace"]}


def test_missing_device_interrupts_with_form_and_resumes_same_run():
    def route(query, _session_id):
        return RouteDecision(
            task_type="diagnosis",
            knowledge_domain="FAQ",
            rewritten_query=query,
            is_complex=True,
            required_capabilities=["device_detail", "device_logs"],
        )

    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=lambda *_: {},
        checkpointer=InMemorySaver(),
    )
    interrupted = runtime.invoke(
        user_query="帮我诊断一下设备为什么离线",
        session_id="session-1",
        run_id="run-hitl",
    )

    assert interrupted["status"] == "waiting_human_input"
    assert interrupted["missing_params"] == ["device_ref"]
    assert interrupted["__interrupt__"][0].value["title"] == "需要设备信息"
    assert interrupted["__interrupt__"][0].value["fields"][0]["name"] == "device_name"

    resumed = runtime.resume(
        run_id="run-hitl", values={"device_name": "device-001"}
    )

    assert resumed["status"] == "diagnostic_planned"
    assert resumed["entities"]["device_name"] == "device-001"
    assert resumed["missing_params"] == []
    assert [step["node"] for step in resumed["trace"]].count(
        "request_human_input"
    ) == 1


def test_diagnosis_graph_executes_parallel_evidence_and_returns_structured_report():
    def route(query, _session_id):
        return RouteDecision(
            task_type="diagnosis",
            knowledge_domain="FAQ",
            rewritten_query=query,
            is_complex=True,
            required_capabilities=["device_detail", "device_logs", "knowledge_search"],
        )

    def knowledge(query, _domain, _session_id):
        return {
            "answer": query,
            "sources": [
                {
                    "chunk_id": "kb-auth-1",
                    "title": "认证失败排查",
                    "text": "核对设备认证三元组。",
                    "score": 0.8,
                }
            ],
        }

    executor = DiagnosticExecutor(
        provider=MockIoTDAProvider(DATA_PATH),
        knowledge_handler=knowledge,
    )
    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=knowledge,
        diagnostic_executor=executor,
        checkpointer=InMemorySaver(),
    )

    result = runtime.invoke(
        user_query="诊断 device-001 为什么离线",
        session_id="session-1",
        run_id="run-full-diagnosis",
    )

    assert result["status"] == "completed"
    assert result["diagnosis"]["severity"] == "high"
    assert "认证失败" in result["answer"]
    nodes = [step["node"] for step in result["trace"]]
    assert "execute_evidence_parallel" in nodes
    assert "build_structured_report" in nodes


def test_graph_runs_two_round_model_react_and_persists_guarded_tool_trace():
    def route(query, _session_id):
        return RouteDecision(
            task_type="diagnosis",
            knowledge_domain="FAQ",
            rewritten_query=query,
            is_complex=True,
            required_capabilities=[
                "device_detail",
                "device_events",
                "device_logs",
                "knowledge_search",
            ],
        )

    def knowledge(query, _domain, _session_id):
        return {
            "answer": query,
            "sources": [{
                "chunk_id": "kb-auth-1",
                "title": "认证失败排查",
                "text": "签名失败时核对产品认证配置。",
                "score": 0.8,
            }],
        }

    react_runtime = FakeReActRuntime([
        {
            "action": "call_tools",
            "reason": "日志显示签名失败，需要核对产品认证方式",
            "calls": [{
                "tool": "query_product",
                "arguments": {"product_key": "pk_demo_factory"},
                "purpose": "确认产品是否允许当前认证方式",
            }],
            "confidence": 0.88,
        },
        {
            "action": "finish",
            "reason": "产品配置与设备日志已经形成完整证据链",
            "calls": [],
            "confidence": 0.93,
        },
    ])
    executor = DiagnosticExecutor(
        provider=MockIoTDAProvider(DATA_PATH),
        knowledge_handler=knowledge,
    )
    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=knowledge,
        diagnostic_executor=executor,
        react_policy=ModelDrivenReActPolicy(runtime=react_runtime),
        checkpointer=InMemorySaver(),
    )

    result = runtime.invoke(
        user_query="诊断 device-001 为什么离线",
        session_id="session-react",
        run_id="run-model-react",
    )

    assert result["status"] == "completed"
    assert [call["tool"] for call in result["tool_calls"]].count("query_product") == 1
    product_call = next(
        call for call in result["tool_calls"] if call["tool"] == "query_product"
    )
    assert product_call["arguments"] == {"product_key": "pk_demo_factory"}
    decisions = [
        step for step in result["trace"]
        if step["node"] == "plan_supplementary_lookup"
    ]
    assert len(decisions) == 2
    assert decisions[0]["planner_mode"] == "llm_react"
    assert decisions[0]["supplementary_capabilities"] == ["query_product"]
    assert decisions[0]["guard_results"][0]["allowed"] is True
    assert decisions[0]["llm_model"] == "Qwen3-0.6B"
    assert decisions[1]["supplementary_capabilities"] == []
    assert decisions[1]["decision_reason"] == "产品配置与设备日志已经形成完整证据链"


def test_graph_stream_exposes_each_node_and_resumable_form():
    def route(query, _session_id):
        return RouteDecision(
            task_type="diagnosis",
            knowledge_domain="FAQ",
            rewritten_query=query,
            is_complex=True,
            required_capabilities=["device_detail", "device_logs"],
        )

    runtime = DiagnosticGraphRuntime(
        route_handler=route,
        knowledge_handler=lambda *_: {},
        checkpointer=InMemorySaver(),
    )
    states = list(runtime.stream(
        user_query="帮我诊断设备",
        session_id="session-stream",
        run_id="run-stream-hitl",
    ))

    assert len(states) >= 4
    assert states[-1]["status"] == "waiting_human_input"
    assert states[-1]["__interrupt__"][0].value["fields"][0]["name"] == "device_name"
    assert len(states[-1]["trace"]) > len(states[0].get("trace", []))

    resumed = list(runtime.stream_resume(
        run_id="run-stream-hitl",
        values={"device_name": "device-001"},
    ))
    assert resumed[-1]["status"] == "diagnostic_planned"
    assert resumed[-1]["entities"]["device_name"] == "device-001"
