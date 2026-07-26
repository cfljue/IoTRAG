from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from time import perf_counter
from typing import Any
from urllib.request import Request, urlopen

from diagnostic.bridge import ExistingRAGBridge
from lab.evaluation_agent import EvaluationOptimizationAgent
from lab.store import now, store, uid


TOOL_NAMES = {
    "device_detail": "query_device_detail",
    "device_shadow": "query_device_shadow",
    "device_events": "query_device_events",
    "device_logs": "query_device_logs",
    "knowledge_search": "search_iot_knowledge",
}
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="iotrag-evaluation")


def submit_evaluation(run_id: str) -> None:
    _pool.submit(_run_evaluation, run_id)


def submit_comparison(comparison_id: str) -> None:
    _pool.submit(_run_comparison, comparison_id)


def _ratio(a: float, b: float) -> float:
    return round(a / b, 4) if b else 1.0


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[max(0, math.ceil(len(ordered) * percentile) - 1)], 2)


def _set_scores(expected: set[str], actual: set[str]) -> tuple[float, float, float]:
    if not expected and not actual:
        return 1.0, 1.0, 1.0
    precision = _ratio(len(expected & actual), len(actual)) if actual else 0.0
    recall = _ratio(len(expected & actual), len(expected)) if expected else 0.0
    f1 = round(2 * precision * recall / (precision + recall), 4) if precision + recall else 0.0
    return precision, recall, f1


JUDGE_DIMENSIONS = (
    "faithfulness", "factual_accuracy", "context_relevance", "answer_relevance", "completeness",
    "tool_rationality", "safety", "multi_turn_consistency", "overall_score",
)


def _answer_expectation_recall(answer: str, expected: dict[str, Any]) -> float | None:
    checks: list[str] = [str(item).strip() for item in expected.get("terms", []) if str(item).strip()]
    for item in expected.get("answer_assertions", []):
        if isinstance(item, str) and item.strip():
            checks.append(item.strip())
        elif isinstance(item, dict):
            value = item.get("text") or item.get("contains") or item.get("expected")
            if value:
                checks.append(str(value).strip())
    if not checks:
        return None
    normalized = answer.lower()
    return _ratio(sum(check.lower() in normalized for check in checks), len(checks))


def _judge_metrics(result: dict[str, Any]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    scores = result.get("scores") if isinstance(result.get("scores"), dict) else {}
    for name in JUDGE_DIMENSIONS:
        value = result.get(name) if name == "overall_score" else scores.get(name, result.get(name))
        if isinstance(value, dict): value = value.get("score")
        if isinstance(value, (int, float)): metrics[f"judge_{name}"] = float(value)
    if isinstance(result.get("confidence"), (int, float)):
        metrics["judge_confidence"] = float(result["confidence"])
    return metrics


def _case_quality(row: dict[str, Any]) -> float:
    judge = json.loads(row.get("judge_result_json") or "{}")
    if isinstance(judge.get("overall_score"), (int, float)):
        return float(judge["overall_score"]) / 5
    metrics = json.loads(row.get("deterministic_metrics_json") or "{}")
    values = [float(value) for key, value in metrics.items() if key != "latency_ms" and isinstance(value, (int, float))]
    return sum(values) / len(values) if values else float(row.get("status") == "completed")


def _optimization_diff(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_prompt, right_prompt = left.get("target_prompt") or {}, right.get("target_prompt") or {}
    left_llm, right_llm = left.get("requested_llm") or {}, right.get("requested_llm") or {}
    return {
        "prompt_changed": left_prompt.get("prompt_version_id") != right_prompt.get("prompt_version_id"),
        "left_prompt": left_prompt,
        "right_prompt": right_prompt,
        "llm_display_changed": (left_llm.get("provider"), left_llm.get("model")) != (right_llm.get("provider"), right_llm.get("model")),
        "left_requested_llm": left_llm,
        "right_requested_llm": right_llm,
        "effective_llm_same": left.get("effective_llm") == right.get("effective_llm"),
        "llm_switch_effective": False,
    }


def _expected(turn: dict[str, Any], case: dict[str, Any]) -> dict[str, Any]:
    if isinstance(turn.get("expected"), dict):
        return dict(turn["expected"])
    return {
        "route": turn.get("expected_route", case.get("expected_route")),
        "tools": turn.get("expected_tools", case.get("expected_tools", [])),
        "terms": turn.get("expected_terms", case.get("expected_terms", [])),
        "relevant_document_ids": turn.get("relevant_document_ids", case.get("relevant_document_ids", [])),
        "answer_assertions": turn.get("answer_assertions", case.get("answer_assertions", [])),
    }


def _turns(case: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(case.get("turns"), list) and case["turns"]:
        return case["turns"]
    return [{
        "turn_id": "t1",
        "user_input": case.get("query", ""),
        "expected_route": case.get("expected_route"),
        "expected_tools": case.get("expected_tools", []),
        "expected_terms": case.get("expected_terms", []),
        "relevant_document_ids": case.get("relevant_document_ids", []),
    }]


def _trace_start(run: dict[str, Any], case_id: str, turn_id: str, text: str) -> tuple[str, str]:
    trace_id, span_id, ts = uid("tr"), uid("span"), now()
    metadata = json.dumps({"evaluation_run_id": run["id"], "turn_id": turn_id}, ensure_ascii=False)
    store.execute(
        "INSERT INTO trace_runs(id,scope,name,status,case_id,agent_config_version_id,input_summary,metadata_json,started_at) VALUES(?,?,?,?,?,?,?,?,?)",
        (trace_id, "evaluation", "评估用例执行", "running", case_id, run["agent_config_version_id"], text[:500], metadata, ts),
    )
    store.execute(
        "INSERT INTO trace_spans(id,trace_id,span_type,name,status,sequence,input_summary,metadata_json,started_at) VALUES(?,?,?,?,?,?,?,?,?)",
        (span_id, trace_id, "agent", "路由、检索与回答评估", "running", 1, text[:500], metadata, ts),
    )
    bindings = store.query(
        "SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",
        (run["agent_config_version_id"],),
    )
    with store.conn() as db:
        db.executemany(
            "INSERT OR IGNORE INTO trace_prompt_bindings VALUES (?,?,?)",
            [(trace_id, row["prompt_key"], row["prompt_version_id"]) for row in bindings],
        )
        evaluator = store.one(
            "SELECT case_judge_prompt_version_id FROM evaluator_config_versions WHERE id=?",
            (run.get("evaluator_config_version_id"),),
        )
        if evaluator and evaluator.get("case_judge_prompt_version_id"):
            db.execute(
                "INSERT OR IGNORE INTO trace_prompt_bindings VALUES (?,?,?)",
                (trace_id, "evaluation_case_judge", evaluator["case_judge_prompt_version_id"]),
            )
    return trace_id, span_id


def _trace_finish(trace_id: str, span_id: str, started: float, result: dict[str, Any], error: Exception | None = None) -> float:
    elapsed = (perf_counter() - started) * 1000
    status = "failed" if error else "completed"
    output = str(error)[:500] if error else json.dumps(result, ensure_ascii=False)[:1000]
    store.execute(
        "UPDATE trace_runs SET status=?,ended_at=?,duration_ms=?,output_summary=? WHERE id=?",
        (status, now(), elapsed, output, trace_id),
    )
    store.execute(
        "UPDATE trace_spans SET status=?,ended_at=?,duration_ms=?,output_summary=?,error_code=? WHERE id=?",
        (status, now(), elapsed, output, type(error).__name__ if error else None, span_id),
    )
    return elapsed


def _retrieval(query: str, config: dict[str, Any], expected: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, float]]:
    from es_retriever import es_hybrid_search, es_lexical_search

    retrieval = json.loads(config.get("retrieval_json") or "{}")
    search = es_hybrid_search if retrieval.get("mode") == "hybrid" else es_lexical_search
    top_k = int(retrieval.get("top_k", 5))
    rows = search(query, top_k=top_k)
    sources = [
        {k: row.get(k) for k in ("chunk_id", "title", "section", "source_url", "score", "score_type", "content")}
        for row in rows
    ]
    relevant = set(expected.get("relevant_document_ids") or [])
    returned = [str(row.get("chunk_id") or row.get("id") or "") for row in rows]
    metrics: dict[str, float] = {}
    if relevant:
        hits = [doc_id in relevant for doc_id in returned]
        hit_count = sum(hits)
        rank = next((index + 1 for index, matched in enumerate(hits) if matched), None)
        metrics = {
            "retrieval_hit_at_k": float(rank is not None),
            "retrieval_precision_at_k": _ratio(hit_count, len(returned)) if returned else 0.0,
            "retrieval_recall_at_k": _ratio(hit_count, len(relevant)),
            "retrieval_reciprocal_rank_at_k": round(1 / rank, 4) if rank else 0.0,
        }
    else:
        terms = [str(term).lower() for term in expected.get("terms", [])]
        if terms:
            covered = {
                term
                for row in rows
                for term in terms
                if term in f"{row.get('title', '')} {row.get('section', '')} {row.get('content', '')}".lower()
            }
            metrics["legacy_term_recall"] = _ratio(len(covered), len(terms))
    return sources, metrics


def _generate_answer(query: str, history: list[dict[str, str]], config_id: str) -> tuple[str, str | None]:
    from agents.api_agent import ApiAgent
    from agents.concept_agent import ConceptAgent
    from agents.faq_agent import FaqAgent
    from agents.guide_agent import GuideAgent
    from intent_rewrite import IntentRewriteAgent
    from lab.runtime import use_config

    history_text = "\n".join(f"用户：{item['user']}\n助手：{item['assistant']}" for item in history[-6:])
    with use_config(config_id):
        routed = IntentRewriteAgent().rewrite(query, history_text)
        agents = {"API": ApiAgent, "Guide": GuideAgent, "FAQ": FaqAgent, "Concept": ConceptAgent}
        agent_type = agents.get(routed.get("intent"), ConceptAgent)
        generated = agent_type().answer(routed.get("query") or query)
    return str(generated.get("answer", "")), routed.get("intent")


def _run_diagnostic_agent(query: str, session_id: str) -> dict[str, Any]:
    """Use the public business-Agent boundary instead of importing server globals."""
    payload = json.dumps({"query": query, "session_id": session_id}, ensure_ascii=False).encode("utf-8")
    request = Request(
        "http://127.0.0.1:8000/api/diagnostic/runs",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))
    return {
        "answer": str(result.get("answer") or ""),
        "sources": result.get("sources") or [],
        "business_run_id": result.get("run_id"),
        "business_status": result.get("status"),
        "pending_form": result.get("form"),
    }


def _run_evaluation(run_id: str) -> None:
    run = store.one("SELECT * FROM evaluation_runs WHERE id=?", (run_id,))
    if not run:
        return
    store.execute("UPDATE evaluation_runs SET status='running',started_at=? WHERE id=?", (now(), run_id))
    config = store.one("SELECT * FROM agent_config_versions WHERE id=?", (run["agent_config_version_id"],)) or {}
    judge = EvaluationOptimizationAgent(run.get("evaluator_config_version_id"))
    aggregate: dict[str, list[float]] = {}
    case_judge_scores: list[float] = []
    try:
        dataset = store.one("SELECT snapshot_json FROM eval_dataset_versions WHERE id=?", (run["dataset_version_id"],))
        if not dataset:
            raise ValueError("评测集版本不存在")
        cases = json.loads(dataset["snapshot_json"]).get("cases", [])
        store.execute("UPDATE evaluation_runs SET total=? WHERE id=?", (len(cases), run_id))
        for case in cases:
            case_started = perf_counter()
            case_result_id = uid("ecr")
            history: list[dict[str, str]] = []
            turn_rows: list[dict[str, Any]] = []
            case_failed = False
            for index, turn in enumerate(_turns(case)):
                text = str(turn.get("user_input") or turn.get("query") or "")
                expected = _expected(turn, case)
                trace_id, span_id = _trace_start(run, str(case.get("case_id")), str(turn.get("turn_id", f"t{index + 1}")), text)
                started = perf_counter()
                try:
                    route, capabilities = ExistingRAGBridge._diagnostic_task(text)
                    route = route or "knowledge"
                    predicted_tools = {TOOL_NAMES.get(item, item) for item in (capabilities or [])}
                    expected_tools = set(expected.get("tools") or [])
                    tool_p, tool_r, tool_f1 = _set_scores(expected_tools, predicted_tools)
                    deterministic: dict[str, float] = {
                        "route_accuracy": float(not expected.get("route") or route == expected.get("route")),
                        "tool_precision": tool_p,
                        "tool_recall": tool_r,
                        "tool_f1": tool_f1,
                    }
                    sources: list[dict[str, Any]] = []
                    if run["mode"] in {"retrieval", "agent_e2e"} and (route == "knowledge" or "search_iot_knowledge" in expected_tools):
                        sources, retrieval_metrics = _retrieval(text, config, expected)
                        deterministic.update(retrieval_metrics)
                    answer, answer_intent, business_run_id = "", None, None
                    if run["mode"] == "agent_e2e" and route == "knowledge":
                        answer, answer_intent = _generate_answer(text, history, run["agent_config_version_id"])
                    elif run["mode"] == "agent_e2e" and route in {"diagnosis", "resource_query"}:
                        diagnostic = _run_diagnostic_agent(text, f"evaluation-{run_id}-{case['case_id']}")
                        answer = diagnostic["answer"]
                        business_run_id = diagnostic["business_run_id"]
                        if diagnostic["sources"]:
                            sources = diagnostic["sources"]
                    actual = {
                        "route": route,
                        "tools": sorted(predicted_tools),
                        "answer": answer,
                        "answer_intent": answer_intent,
                        "business_run_id": business_run_id,
                        "sources": [{k: value for k, value in row.items() if k != "content"} for row in sources],
                    }
                    answer_recall = _answer_expectation_recall(answer, expected)
                    if answer_recall is not None:
                        deterministic["answer_expectation_recall"] = answer_recall
                    if run["judge_enabled"]:
                        judge_span_id, judge_started = uid("span"), perf_counter()
                        store.execute(
                            "INSERT INTO trace_spans(id,trace_id,parent_span_id,span_type,name,status,sequence,input_summary,metadata_json,started_at) VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (judge_span_id, trace_id, span_id, "evaluator", "独立 LLM 质量评分", "running", 2,
                             f"输入={text[:160]}；证据={len(sources)}；答案长度={len(answer)}",
                             json.dumps(judge.trace_metadata(), ensure_ascii=False), now()),
                        )
                        judge_result = judge.judge_case(
                            user_input=text,
                            history=history,
                            expected=expected,
                            actual=actual,
                            evidence=sources,
                        )
                        judge_status = "failed" if judge_result.get("judge_status") == "failed" else "completed"
                        store.execute(
                            "UPDATE trace_spans SET status=?,ended_at=?,duration_ms=?,output_summary=?,error_code=? WHERE id=?",
                            (judge_status, now(), (perf_counter() - judge_started) * 1000,
                             json.dumps(judge_result, ensure_ascii=False)[:1000],
                             "JUDGE_FAILED" if judge_status == "failed" else None, judge_span_id),
                        )
                    else:
                        judge_result = {"judge_status": "disabled"}
                    if isinstance(judge_result.get("overall_score"), (int, float)):
                        case_judge_scores.append(float(judge_result["overall_score"]))
                    judge_metrics = _judge_metrics(judge_result)
                    elapsed = _trace_finish(trace_id, span_id, started, actual)
                    history.append({"user": text, "assistant": answer})
                    for name, value in deterministic.items():
                        aggregate.setdefault(name, []).append(float(value))
                    for name, value in judge_metrics.items():
                        aggregate.setdefault(name, []).append(float(value))
                    aggregate.setdefault("latency_ms", []).append(elapsed)
                    turn_rows.append({
                        "id": uid("etr"), "case_result_id": case_result_id,
                        "turn_id": str(turn.get("turn_id", f"t{index + 1}")), "turn_index": index,
                        "status": "completed", "input_text": text, "expected_json": json.dumps(expected, ensure_ascii=False),
                        "actual_json": json.dumps(actual, ensure_ascii=False),
                        "deterministic_metrics_json": json.dumps(deterministic),
                        "judge_result_json": json.dumps(judge_result, ensure_ascii=False),
                        "trace_id": trace_id, "latency_ms": elapsed,
                    })
                except Exception as exc:
                    case_failed = True
                    elapsed = _trace_finish(trace_id, span_id, started, {}, exc)
                    turn_rows.append({
                        "id": uid("etr"), "case_result_id": case_result_id,
                        "turn_id": str(turn.get("turn_id", f"t{index + 1}")), "turn_index": index,
                        "status": "failed", "input_text": text, "expected_json": json.dumps(expected, ensure_ascii=False),
                        "actual_json": '{}', "deterministic_metrics_json": '{}', "judge_result_json": '{}',
                        "trace_id": trace_id, "latency_ms": elapsed,
                    })
            turn_metrics=[json.loads(row["deterministic_metrics_json"]) for row in turn_rows]
            case_metrics = {
                "turn_success_rate": _ratio(sum(row["status"] == "completed" for row in turn_rows), len(turn_rows)),
                "conversation_complete": float(not case_failed),
            }
            for metric_name in {key for metrics in turn_metrics for key in metrics}:
                values=[float(metrics[metric_name]) for metrics in turn_metrics if isinstance(metrics.get(metric_name),(int,float))]
                if values: case_metrics[metric_name]=sum(values)/len(values)
            turn_judges=[json.loads(row["judge_result_json"]) for row in turn_rows]
            case_judge={}
            for dimension in JUDGE_DIMENSIONS:
                values=[]
                for result in turn_judges:
                    value=result.get(dimension) if dimension == "overall_score" else (result.get("scores") or {}).get(dimension,result.get(dimension))
                    if isinstance(value,dict): value=value.get("score")
                    if isinstance(value,(int,float)): values.append(float(value))
                if values: case_judge[dimension]=round(sum(values)/len(values),4)
            confidence_values=[float(result["confidence"]) for result in turn_judges if isinstance(result.get("confidence"),(int,float))]
            if confidence_values: case_judge["confidence"]=round(sum(confidence_values)/len(confidence_values),4)
            actual_case = {"turns": [json.loads(row["actual_json"]) for row in turn_rows]}
            with store.conn() as db:
                db.execute(
                    "INSERT INTO evaluation_case_results VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (case_result_id, run_id, case["case_id"], "multi_turn" if len(turn_rows) > 1 else "single_turn",
                     "failed" if case_failed else "completed", json.dumps(case_metrics), json.dumps(case_judge,ensure_ascii=False),
                     json.dumps(actual_case, ensure_ascii=False), (perf_counter() - case_started) * 1000,
                     turn_rows[-1]["trace_id"] if turn_rows else None, "部分轮次失败" if case_failed else None),
                )
                db.executemany(
                    "INSERT INTO evaluation_turn_results VALUES (:id,:case_result_id,:turn_id,:turn_index,:status,:input_text,:expected_json,:actual_json,:deterministic_metrics_json,:judge_result_json,:trace_id,:latency_ms)",
                    turn_rows,
                )
            store.execute(
                "UPDATE evaluation_runs SET completed=completed+1,failed=failed+? WHERE id=?",
                (1 if case_failed else 0, run_id),
            )
        metrics = {name: _mean(values) for name, values in aggregate.items() if name != "latency_ms"}
        metrics["latency_p50_ms"] = _percentile(aggregate.get("latency_ms", []), 0.5)
        metrics["latency_p95_ms"] = _percentile(aggregate.get("latency_ms", []), 0.95)
        metrics["case_success_rate"] = _ratio(len(cases) - (store.one("SELECT failed FROM evaluation_runs WHERE id=?", (run_id,)) or {}).get("failed", 0), len(cases))
        if case_judge_scores:
            metrics["llm_judge_overall"] = _mean(case_judge_scores)
        gates = json.loads(run.get("gates_json") or "{}")
        passed = all((metrics.get(name) is not None and float(metrics[name]) >= threshold) for name, threshold in gates.items())
        judge_summary = {"completed_scores": len(case_judge_scores), "average_overall": _mean(case_judge_scores)}
        store.execute(
            "UPDATE evaluation_runs SET status='completed',metrics_json=?,judge_summary_json=?,gate_passed=?,completed_at=? WHERE id=?",
            (json.dumps(metrics), json.dumps(judge_summary), int(passed), now(), run_id),
        )
    except Exception as exc:
        store.execute(
            "UPDATE evaluation_runs SET status='failed',error_summary=?,completed_at=? WHERE id=?",
            (str(exc)[:500], now(), run_id),
        )


def _run_comparison(comparison_id: str) -> None:
    comparison = store.one("SELECT * FROM evaluation_comparisons WHERE id=?", (comparison_id,))
    if not comparison:
        return
    store.execute("UPDATE evaluation_comparisons SET status='running' WHERE id=?", (comparison_id,))
    try:
        left = store.one("SELECT * FROM evaluation_runs WHERE id=?", (comparison["left_run_id"],))
        right = store.one("SELECT * FROM evaluation_runs WHERE id=?", (comparison["right_run_id"],))
        if not left or not right:
            raise ValueError("待对比的评估运行不存在")
        compatible = left["status"] == right["status"] == "completed" and left["dataset_version_id"] == right["dataset_version_id"]
        compatibility = {
            "compatible": compatible,
            "same_dataset_version": left["dataset_version_id"] == right["dataset_version_id"],
            "both_completed": left["status"] == right["status"] == "completed",
        }
        left_snapshot=json.loads(left.get("optimization_snapshot_json") or "{}")
        right_snapshot=json.loads(right.get("optimization_snapshot_json") or "{}")
        compatibility["optimization_diff"]=_optimization_diff(left_snapshot,right_snapshot)
        if not compatible:
            raise ValueError("两个运行必须已完成并使用相同评测集版本")
        left_metrics = json.loads(left.get("metrics_json") or "{}")
        right_metrics = json.loads(right.get("metrics_json") or "{}")
        deltas = {
            key: {"left": left_metrics[key], "right": right_metrics[key], "delta": round(float(right_metrics[key]) - float(left_metrics[key]), 4)}
            for key in left_metrics.keys() & right_metrics.keys()
            if isinstance(left_metrics[key], (int, float)) and isinstance(right_metrics[key], (int, float))
        }
        left_cases = {row["case_id"]: row for row in store.query("SELECT * FROM evaluation_case_results WHERE evaluation_run_id=?", (left["id"],))}
        right_cases = {row["case_id"]: row for row in store.query("SELECT * FROM evaluation_case_results WHERE evaluation_run_id=?", (right["id"],))}
        wins = losses = ties = 0
        representative: list[dict[str, Any]] = []
        for case_id in sorted(left_cases.keys() & right_cases.keys()):
            left_score,right_score=_case_quality(left_cases[case_id]),_case_quality(right_cases[case_id])
            delta=right_score-left_score
            detail={"case_id":case_id,"left_score":round(left_score,4),"right_score":round(right_score,4),"delta":round(delta,4)}
            if delta > .01:
                wins += 1
                representative.append({**detail,"result":"right_win"})
            elif delta < -.01:
                losses += 1
                representative.append({**detail,"result":"right_loss"})
            else:
                ties += 1
        case_summary = {"right_wins": wins, "ties": ties, "right_losses": losses, "representative_cases": representative[:20]}
        judge = EvaluationOptimizationAgent(right.get("evaluator_config_version_id"))
        analysis = judge.compare_runs({
            "left": {"run_id": left["id"], "metrics": left_metrics, "optimization_snapshot":left_snapshot},
            "right": {"run_id": right["id"], "metrics": right_metrics, "optimization_snapshot":right_snapshot},
            "metric_deltas": deltas,
            "case_summary": case_summary,
        })
        store.execute(
            "UPDATE evaluation_comparisons SET status='completed',compatibility_json=?,metric_delta_json=?,case_summary_json=?,llm_analysis_json=?,completed_at=? WHERE id=?",
            (json.dumps(compatibility), json.dumps(deltas), json.dumps(case_summary), json.dumps(analysis, ensure_ascii=False), now(), comparison_id),
        )
    except Exception as exc:
        store.execute(
            "UPDATE evaluation_comparisons SET status='failed',error_summary=?,completed_at=? WHERE id=?",
            (str(exc)[:500], now(), comparison_id),
        )
