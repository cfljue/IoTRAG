import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_trace import AgentRun


def test_trace_merges_sources_and_retains_tool_provenance():
    run = AgentRun("demo", "如何创建产品并调用 MQTT？")
    step_id = run.start_step(
        "tool",
        "检索 API",
        tool="search_api",
        input_summary="创建产品 MQTT API",
    )
    run.add_sources([
        {"chunk_id": "chunk-1", "title": "创建产品", "score": 0.62},
        {"chunk_id": "chunk-2", "title": "MQTT", "score": 0.51},
    ], tool="search_api")
    run.finish_step(step_id, source_count=2, output_summary="命中 2 条 API 文档")
    run.add_sources([
        {"chunk_id": "chunk-1", "title": "创建产品", "score": 0.89},
    ], tool="search_guide")
    run.complete()

    trace = run.to_dict()

    assert trace["status"] == "completed"
    assert trace["steps"][0]["status"] == "completed"
    assert trace["input_summary"] == run.user_query
    assert trace["steps"][0]["input_summary"] == "创建产品 MQTT API"
    assert trace["steps"][0]["output_summary"] == "命中 2 条 API 文档"
    assert trace["sources"][0]["chunk_id"] == "chunk-1"
    assert trace["sources"][0]["score"] == 0.89
    assert trace["sources"][0]["tools"] == ["search_api", "search_guide"]
