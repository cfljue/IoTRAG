import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_trace import AgentRun
from chat_engine import MultiAgentChatEngine
from intent_rewrite import IntentRewriteAgent


def test_orchestrator_normalizes_semantic_rewrites_and_tasks():
    payload = {
        "intent": "API",
        "canonical_query": "CreateProduct API 请求参数及控制台配置",
        "is_complex": True,
        "reason": "同时包含接口参数和控制台配置两个子目标",
        "semantic_queries": ["CreateProduct 接口字段与产品创建配置"],
        "tasks": [
            {
                "tool": "search_api",
                "query": "CreateProduct API 请求参数 响应参数",
                "reason": "回答接口参数部分",
                "semantic_queries": ["CreateProduct 接口字段说明"],
            },
            {
                "tool": "search_guide",
                "query": "CreateProduct 控制台 创建产品 配置步骤",
                "reason": "回答控制台配置部分",
                "semantic_queries": ["阿里云物联网平台创建产品流程"],
            },
        ],
    }

    result = IntentRewriteAgent._normalize(payload, payload["canonical_query"], "call_demo")

    assert result["router_mode"] == "llm_orchestrator"
    assert result["llm_call_id"] == "call_demo"
    assert result["semantic_queries"] == ["CreateProduct 接口字段与产品创建配置"]
    assert [task["tool"] for task in result["tasks"]] == ["search_api", "search_guide"]
    assert result["tasks"][0]["semantic_queries"] == ["CreateProduct 接口字段说明"]


def test_planner_reuses_orchestrator_call_without_second_llm_request():
    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)
    run = AgentRun("demo", "CreateProduct API 参数和控制台配置")
    orchestration = {
        "llm_call_id": "call_demo",
        "llm_model": "deepseek-demo",
        "llm_provider": "DeepSeek",
        "llm_location": "API",
        "tasks": [
            {"tool": "search_api", "query": "CreateProduct API 参数", "reason": "查询参数", "semantic_queries": []},
            {"tool": "search_guide", "query": "CreateProduct 控制台配置", "reason": "查询步骤", "semantic_queries": []},
        ],
    }

    tasks, step_id = engine._plan_complex_tasks(run.user_query, run, orchestration)
    step = next(item for item in run.steps if item["step_id"] == step_id)

    assert len(tasks) == 2
    assert step["planner_mode"] == "llm_orchestrator_reuse"
    assert step["llm_invoked"] is True
    assert step["llm_call_reused"] is True
    assert step["llm_call_id"] == "call_demo"


def test_rule_fallback_never_generates_duplicate_semantic_queries():
    result = IntentRewriteAgent._fast_rewrite("CreateProduct API 参数怎么在控制台配置")

    assert result["is_complex"] is True
    assert [task["tool"] for task in result["tasks"]] == ["search_api", "search_guide"]
    assert result["semantic_queries"] == []
