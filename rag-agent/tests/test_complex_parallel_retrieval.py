import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_trace import AgentRun
from chat_engine import MultiAgentChatEngine
from es_retriever import _retain_exact_title_candidates


class _PlannerLLM:
    calls = 0

    def complete(self, _prompt):
        self.calls += 1
        return """{"tasks":[
          {"tool":"search_api","query":"CreateProduct API 请求参数","reason":"回答接口参数部分"},
          {"tool":"search_guide","query":"控制台创建产品的配置步骤","reason":"回答控制台配置部分"},
          {"tool":"search_api","query":"重复任务","reason":"不应再次执行"}
        ]}"""


def test_complex_planner_lists_deduplicated_tasks_and_reasons():
    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)
    engine._react_llm = _PlannerLLM()
    run = AgentRun("demo", "CreateProduct API有哪些参数，如何在控制台完成对应配置？")

    tasks, step_id = engine._plan_complex_tasks(run.user_query, run)

    assert [task["tool"] for task in tasks] == ["search_api", "search_guide"]
    assert tasks[0]["query"] == "CreateProduct API 请求参数 响应参数"
    assert tasks[1]["query"] == "CreateProduct 控制台 创建产品 配置步骤"
    assert all(task["reason"] for task in tasks)
    step = next(item for item in run.steps if item["step_id"] == step_id)
    assert step["status"] == "completed"
    assert len(step["planned_tasks"]) == 2
    assert step["planner_mode"] == "rules_fast_path"
    assert step["llm_invoked"] is False
    assert step["llm_provider"] == "rules"
    assert engine._react_llm.calls == 0
    assert "规划 2 个可并行任务" in step["output_summary"]
    assert "原因" in step["output_summary"]


def test_independent_retrieval_tasks_run_in_parallel():
    import chat_engine

    original_mode = chat_engine.CHAT_RETRIEVAL_MODE
    chat_engine.CHAT_RETRIEVAL_MODE = "lexical"
    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)

    def retrieve(task, _top_k):
        time.sleep(0.12)
        return [{
            "chunk_id": task["task_id"],
            "title": task["title"],
            "section": "测试",
            "source_url": "",
            "content": "候选文档",
            "score": 1.0,
            "retrieval_score": 1.0,
            "score_type": "bm25",
        }]

    engine._retrieve_task = retrieve
    run = AgentRun("demo", "复合问题")
    plan_step = run.start_step("planner", "规划")
    run.finish_step(plan_step)
    tasks = [
        {"task_id": "task_1", "tool": "search_api", "title": "API 参数检索", "query": "API", "reason": "回答参数"},
        {"task_id": "task_2", "tool": "search_guide", "title": "控制台指南检索", "query": "控制台", "reason": "回答配置"},
    ]

    started = time.perf_counter()
    try:
        candidates, step_ids = engine._parallel_retrieve(tasks, run, plan_step)
    finally:
        chat_engine.CHAT_RETRIEVAL_MODE = original_mode
    elapsed = time.perf_counter() - started

    assert elapsed < 0.22
    assert len(candidates) == 2
    steps = [item for item in run.steps if item["step_id"] in step_ids]
    assert {item["parallel_group"] for item in steps} == {f"parallel_retrieval_{run.run_id}"}
    assert all(item["depends_on"] == [plan_step] for item in steps)
    assert all(item["reason"] for item in steps)
    assert all(len(item["retrieval_candidates"]) == 1 for item in steps)


def test_hybrid_parallel_retrieval_batches_embedding_before_branches(monkeypatch):
    import chat_engine

    monkeypatch.setattr(chat_engine, "CHAT_RETRIEVAL_MODE", "hybrid")
    monkeypatch.setattr(
        chat_engine,
        "encode_queries",
        lambda queries: [[float(index)] * 3 for index, _query in enumerate(queries, 1)],
    )
    monkeypatch.setattr(
        chat_engine,
        "get_embedding_runtime_info",
        lambda: {
            "model": "BAAI/bge-m3",
            "device": "cuda:0",
            "precision": "float16",
            "batch_size": 2,
        },
    )
    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)
    received = {}

    def retrieve(task, _top_k, query_vector=None):
        received[task["task_id"]] = query_vector
        return [{
            "chunk_id": task["task_id"],
            "title": task["title"],
            "content": "候选文档",
            "retrieval_score": 1.0,
            "score_type": "cosine",
        }]

    engine._retrieve_task = retrieve
    run = AgentRun("demo", "复杂问题")
    plan_step = run.start_step("planner", "规划")
    run.finish_step(plan_step)
    tasks = [
        {"task_id": "task_1", "tool": "search_api", "title": "API 参数检索", "query": "API", "reason": "参数"},
        {"task_id": "task_2", "tool": "search_guide", "title": "控制台指南检索", "query": "控制台", "reason": "配置"},
    ]

    candidates, step_ids = engine._parallel_retrieve(tasks, run, plan_step)

    assert len(candidates) == 2
    assert received == {"task_1": [1.0, 1.0, 1.0], "task_2": [2.0, 2.0, 2.0]}
    embedding_step = next(step for step in run.steps if step["type"] == "embedding")
    assert embedding_step["embedding_device"] == "cuda:0"
    assert embedding_step["embedding_precision"] == "float16"
    retrieval_steps = [step for step in run.steps if step["step_id"] in step_ids]
    assert all(step["depends_on"] == [embedding_step["step_id"]] for step in retrieval_steps)
    assert all("retrieval_candidates" in step for step in retrieval_steps)


def test_hybrid_search_marks_bm25_and_bge_m3_recall(monkeypatch):
    import es_retriever

    def hit(chunk_id, title, score):
        return {
            "_score": score,
            "_source": {
                "chunk_id": chunk_id,
                "title": title,
                "section": "测试",
                "content": "候选内容",
                "source_url": "",
                "category": "API",
            },
        }

    class FakeES:
        def msearch(self, body):
            return {"responses": [
                {"hits": {"hits": [hit("both", "CreateProduct", 8.0)]}},
                {"hits": {"hits": []}},
                {"hits": {"hits": [
                    hit("both", "CreateProduct", 0.95),
                    hit("dense", "创建产品", 0.90),
                ]}},
            ]}

    monkeypatch.setattr(es_retriever, "_get_es", lambda: FakeES())
    results = es_retriever.es_hybrid_search(
        "CreateProduct API",
        top_k=3,
        rerank=False,
        query_vector=[0.1, 0.2],
    )

    by_id = {item["chunk_id"]: item for item in results}
    assert by_id["both"]["recall_methods"] == ["BM25", "BGE-M3"]
    assert by_id["both"]["recall_details"]["BM25"][0]["rank"] == 1
    assert by_id["both"]["recall_details"]["BGE-M3"][0]["rank"] == 1
    assert by_id["dense"]["recall_methods"] == ["BGE-M3"]


def test_balanced_rerank_pool_keeps_multiple_tool_domains(monkeypatch):
    import chat_engine

    monkeypatch.setattr(chat_engine, "COMPLEX_RERANK_CANDIDATE_POOL", 2)
    tasks = [
        {"tool": "search_api", "query": "CreateProduct API 请求参数 响应参数"},
        {"tool": "search_guide", "query": "CreateProduct 控制台 创建产品 配置步骤"},
    ]
    candidates = [
        {"chunk_id": "api-1", "title": ".NET SDK", "retrieval_score": 0.9, "tools": ["search_api"]},
        {"chunk_id": "api-2", "title": "CreateProduct", "retrieval_score": 0.8, "tools": ["search_api"]},
        {"chunk_id": "guide-1", "title": "创建产品与设备", "retrieval_score": 0.7, "tools": ["search_guide"]},
        {"chunk_id": "guide-2", "retrieval_score": 0.6, "tools": ["search_guide"]},
    ]

    selected = MultiAgentChatEngine._balanced_rerank_pool(candidates, tasks)

    assert len(selected) == 2
    assert any("search_api" in item["tools"] for item in selected)
    assert any("search_guide" in item["tools"] for item in selected)
    assert {item["chunk_id"] for item in selected}.issuperset({"api-2", "guide-1"})


def test_hybrid_pool_retains_explicit_api_title():
    documents = {
        "consumer": {"title": "CreateConsumerGroup"},
        "tags": {"title": "CreateProductTags"},
        "exact": {"title": "CreateProduct"},
    }
    scores = {"consumer": 0.04, "tags": 0.03, "exact": 0.015}

    selected = _retain_exact_title_candidates(
        sorted(scores.items(), key=lambda item: item[1], reverse=True),
        documents,
        scores,
        "CreateProduct API 请求参数",
        pool_size=2,
    )

    assert {chunk_id for chunk_id, _score in selected} == {"consumer", "exact"}


def test_retrieval_trace_keeps_reranker_node_when_disabled(monkeypatch):
    import chat_engine

    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)
    candidate = {
        "chunk_id": "api-1",
        "title": "CreateProduct",
        "section": "请求参数",
        "content": "候选证据",
        "retrieval_score": 0.8,
        "relevance_score": 0.8,
        "score_type": "cosine",
        "recall_methods": ["BM25", "BGE-M3"],
        "recall_details": {},
    }
    engine._parallel_retrieve = lambda _tasks, _run, _parent: ([candidate], ["step_01"])
    engine._react_llm = type("FakeLLM", (), {"complete": lambda _self, _prompt: "回答"})()
    run = AgentRun("demo", "CreateProduct 有哪些参数？")
    route_step = run.start_step("route", "路由")
    run.finish_step(route_step)

    engine._react_query(
        run.user_query,
        run,
        {},
        {"reranker_enabled": False, "relevance_threshold": 0.3},
        simple_intent="API",
        parent_step_id=route_step,
    )

    step_types = [step["type"] for step in run.steps]
    rerank_step = next(step for step in run.steps if step["type"] == "rerank")
    assert "bm25_recall" in step_types
    assert step_types.index("bm25_recall") < step_types.index("retrieval_fusion")
    assert step_types.index("retrieval_fusion") < step_types.index("rerank")
    assert step_types.index("rerank") < step_types.index("relevance_filter")
    assert step_types.index("relevance_filter") < step_types.index("generation")
    assert rerank_step["title"] == "Reranker 精排（已跳过）"
    assert rerank_step["reranker_enabled"] is False
    assert rerank_step["reranker_status"] == "skipped"
    assert rerank_step["reranker_device"] == "disabled"


def test_retrieval_trace_records_executed_reranker_and_device(monkeypatch):
    import chat_engine

    monkeypatch.setattr(chat_engine, "get_reranker_device", lambda: "cuda:0")
    monkeypatch.setattr(
        chat_engine,
        "rerank_candidates",
        lambda _query, candidates, _top_k: [
            {**candidates[0], "relevance_score": 0.93, "score_type": "reranker"},
        ],
    )
    engine = MultiAgentChatEngine.__new__(MultiAgentChatEngine)
    candidate = {
        "chunk_id": "api-1",
        "title": "CreateProduct",
        "section": "请求参数",
        "content": "候选证据",
        "retrieval_score": 0.8,
        "recall_methods": ["BM25", "BGE-M3"],
        "recall_details": {},
    }
    engine._parallel_retrieve = lambda _tasks, _run, _parent: ([candidate], ["step_01"])
    engine._react_llm = type("FakeLLM", (), {"complete": lambda _self, _prompt: "回答"})()
    run = AgentRun("demo", "CreateProduct 有哪些参数？")
    route_step = run.start_step("route", "路由")
    run.finish_step(route_step)

    engine._react_query(
        run.user_query,
        run,
        {},
        {"reranker_enabled": True, "relevance_threshold": 0.3},
        simple_intent="API",
        parent_step_id=route_step,
    )

    rerank_step = next(step for step in run.steps if step["type"] == "rerank")
    assert rerank_step["reranker_status"] == "executed"
    assert rerank_step["reranker_device"] == "cuda:0"
    assert rerank_step["retrieval_candidates"][0]["relevance_score"] == 0.93
    assert rerank_step["retrieval_candidates"][0]["score_type"] == "reranker"
