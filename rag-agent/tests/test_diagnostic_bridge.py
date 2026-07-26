import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.bridge import ExistingRAGBridge


class StubRouter:
    def rewrite(self, query, _history):
        return {"intent": "FAQ", "query": f"改写：{query}", "is_complex": False}


class StubAgent:
    def answer(self, query):
        return {"answer": query, "sources": [{"chunk_id": "chunk-1"}]}


def build_engine():
    faq = StubAgent()
    concept = StubAgent()
    return SimpleNamespace(
        _router=StubRouter(),
        _history_text=lambda: "历史",
        _agent_map={"FAQ": faq},
        _concept=concept,
    )


def test_bridge_routes_diagnosis_to_live_capabilities():
    bridge = ExistingRAGBridge(lambda _session_id: build_engine())

    decision = bridge.route("帮我诊断 device-001 为什么离线", "session-1")

    assert decision.task_type == "diagnosis"
    assert decision.is_complex is True
    assert decision.required_capabilities == [
        "device_detail",
        "device_events",
        "device_logs",
        "knowledge_search",
    ]


def test_bridge_reuses_existing_specialist_for_knowledge_fast_path():
    bridge = ExistingRAGBridge(lambda _session_id: build_engine())
    decision = bridge.route("MQTT 认证失败是什么意思", "session-1")
    result = bridge.knowledge(decision.rewritten_query, decision.knowledge_domain, "session-1")

    assert decision.task_type == "knowledge"
    assert result["sources"][0]["chunk_id"] == "chunk-1"


def test_shadow_resource_query_fans_out_to_live_data_and_knowledge():
    bridge = ExistingRAGBridge(lambda _session_id: build_engine())

    decision = bridge.route("查询 device-shadow-lag 影子状态", "session-1")

    assert decision.task_type == "resource_query"
    assert decision.required_capabilities == ["device_shadow", "knowledge_search"]
