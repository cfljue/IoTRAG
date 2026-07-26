from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from time import perf_counter
from typing import Any

from diagnostic.bridge import ExistingRAGBridge
from diagnostic.graph import DEVICE_CAPABILITIES, default_entity_handler
from lab.store import now, store, uid

TOOL_NAMES = {"device_detail":"query_device_detail","device_shadow":"query_device_shadow","device_events":"query_device_events","device_logs":"query_device_logs","knowledge_search":"search_iot_knowledge"}
_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="iotrag-eval")


def ratio(a: float, b: float) -> float: return round(a / b, 4) if b else 1.0


def f1(expected: set[str], actual: set[str]) -> float:
    if not expected and not actual: return 1.0
    p = ratio(len(expected & actual), len(actual)) if actual else 0
    r = ratio(len(expected & actual), len(expected)) if expected else 0
    return round(2*p*r/(p+r), 4) if p+r else 0.0


def submit(run_id: str) -> None: _pool.submit(_run, run_id)


def _config(config_id: str) -> dict[str, Any]:
    row = store.one("SELECT * FROM agent_config_versions WHERE id=?", (config_id,)) or {}
    return {**row, "retrieval": json.loads(row.get("retrieval_json", "{}"))}


def _bind_trace_config(trace_id: str, config_id: str) -> None:
    bindings = store.query(
        "SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",
        (config_id,),
    )
    with store.conn() as db:
        db.executemany(
            "INSERT OR IGNORE INTO trace_prompt_bindings VALUES (?,?,?)",
            [(trace_id, row["prompt_key"], row["prompt_version_id"]) for row in bindings],
        )


def _variant(run_id: str, cases: list[dict], variant: str, config_id: str, mode: str) -> dict[str, float]:
    config = _config(config_id); route_hits=0; tool_scores=[]; ranks=[]; recalls=[]; answer_recalls=[]; latencies=[]; failures=0
    router = None
    agents: dict[str, Any] = {}
    if mode == 'agent_e2e':
        from agents.api_agent import ApiAgent
        from agents.concept_agent import ConceptAgent
        from agents.faq_agent import FaqAgent
        from agents.guide_agent import GuideAgent
        from intent_rewrite import IntentRewriteAgent
        from lab.runtime import use_config
        with use_config(config_id):
            router = IntentRewriteAgent()
            agents = {'API': ApiAgent(), 'Guide': GuideAgent(), 'FAQ': FaqAgent(), 'Concept': ConceptAgent()}
    for case in cases:
        started=perf_counter(); trace_id=uid('tr'); case_failed = False
        store.execute("INSERT INTO trace_runs(id,scope,name,status,experiment_run_id,case_id,variant,agent_config_version_id,input_summary,metadata_json,started_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                      (trace_id,'evaluation','evaluation-case','running',run_id,case['case_id'],variant,config_id,case.get('query','')[:500],'{}',now()))
        _bind_trace_config(trace_id, config_id)
        span_id = uid('span')
        store.execute(
            "INSERT INTO trace_spans(id,trace_id,span_type,name,status,sequence,input_summary,metadata_json,started_at) VALUES(?,?,?,?,?,?,?,?,?)",
            (span_id, trace_id, 'agent', 'route-and-evaluate', 'running', 1, case.get('query','')[:500], '{}', now()),
        )
        try:
            route, capabilities = ExistingRAGBridge._diagnostic_task(case['query']); route = route or 'knowledge'; capabilities = capabilities or []
            route_ok = route == case.get('expected_route'); route_hits += int(route_ok)
            predicted = {TOOL_NAMES.get(x,x) for x in capabilities}
            if 'expected_tools' in case: tool_scores.append(f1(set(case['expected_tools']), predicted))
            result={"predicted_route":route,"route_ok":route_ok,"predicted_tools":sorted(predicted)}; metrics={"route_ok":int(route_ok)}
            if mode in {'retrieval','agent_e2e'} and case.get('category') == 'knowledge':
                from es_retriever import es_hybrid_search, es_lexical_search
                search = es_hybrid_search if config['retrieval'].get('mode') == 'hybrid' else es_lexical_search
                rows=search(case['query'], top_k=int(config['retrieval'].get('top_k',5)))
                terms=[x.lower() for x in case.get('expected_terms',[])]; covered=set(); relevance=[]
                for row in rows:
                    text=f"{row.get('title','')} {row.get('section','')} {row.get('content','')}".lower(); matched={t for t in terms if t in text}; covered |= matched; relevance.append(bool(matched))
                rank=next((i+1 for i,x in enumerate(relevance) if x),None); ranks.append(rank); recalls.append(ratio(len(covered),len(terms)))
                result['sources']=[{k:r.get(k) for k in ('chunk_id','title','section','source_url','score')} for r in rows]
                if mode == 'agent_e2e' and router is not None:
                    from lab.runtime import use_config
                    with use_config(config_id):
                        routed = router.rewrite(case['query'], '')
                        selected = agents.get(routed.get('intent'), agents['Concept'])
                        generated = selected.answer(routed.get('query') or case['query'])
                    answer = str(generated.get('answer', ''))
                    matched = sum(term in answer.lower() for term in terms)
                    answer_recalls.append(ratio(matched, len(terms)))
                    result.update({'answer': answer, 'answer_intent': routed.get('intent')})
            elapsed=(perf_counter()-started)*1000; latencies.append(elapsed)
            store.execute("UPDATE trace_runs SET status='completed',ended_at=?,duration_ms=?,output_summary=? WHERE id=?", (now(),elapsed,json.dumps(result,ensure_ascii=False)[:1000],trace_id))
            store.execute("UPDATE trace_spans SET status='completed',ended_at=?,duration_ms=?,output_summary=? WHERE id=?", (now(),elapsed,json.dumps(result,ensure_ascii=False)[:1000],span_id))
            store.execute("INSERT INTO experiment_case_results VALUES (?,?,?,?,?,?,?,?,?,?)", (uid('ecr'),run_id,case['case_id'],variant,'completed',json.dumps(metrics),json.dumps(result,ensure_ascii=False),elapsed,trace_id,None))
        except Exception as exc:
            failures += 1; case_failed = True; elapsed=(perf_counter()-started)*1000
            store.execute("UPDATE trace_runs SET status='failed',ended_at=?,duration_ms=?,output_summary=? WHERE id=?", (now(),elapsed,str(exc)[:500],trace_id))
            store.execute("UPDATE trace_spans SET status='failed',ended_at=?,duration_ms=?,output_summary=?,error_code=? WHERE id=?", (now(),elapsed,str(exc)[:500],type(exc).__name__,span_id))
            store.execute("INSERT INTO experiment_case_results VALUES (?,?,?,?,?,?,?,?,?,?)", (uid('ecr'),run_id,case['case_id'],variant,'failed','{}','{}',elapsed,trace_id,str(exc)[:500]))
        store.execute("UPDATE experiment_runs SET completed=completed+1,failed=failed+? WHERE id=?", (1 if case_failed else 0,run_id))
    metrics={"route_accuracy":ratio(route_hits,len(cases)),"tool_selection_f1":round(sum(tool_scores)/len(tool_scores),4) if tool_scores else 1.0,"case_success_rate":ratio(len(cases)-failures,len(cases))}
    if ranks:
        rr=[0 if r is None else 1/r for r in ranks]; ordered=sorted(latencies)
        metrics.update({"retrieval_hit_rate_at_5":ratio(sum(r is not None for r in ranks),len(ranks)),"retrieval_mrr_at_5":round(sum(rr)/len(rr),4),"retrieval_recall_at_5":round(sum(recalls)/len(recalls),4),"retrieval_ndcg_at_5":round(sum(rr)/len(rr),4),"retrieval_latency_p50_ms":round(ordered[len(ordered)//2],2),"retrieval_latency_p95_ms":round(ordered[max(0,math.ceil(len(ordered)*.95)-1)],2)})
    if answer_recalls:
        metrics['answer_term_recall'] = round(sum(answer_recalls) / len(answer_recalls), 4)
    return metrics


def _run(run_id: str) -> None:
    row=store.one("""SELECT r.*,e.dataset_version_id,e.config_a_id,e.config_b_id,e.mode,e.gates_json FROM experiment_runs r JOIN experiments e ON e.id=r.experiment_id WHERE r.id=?""",(run_id,))
    if not row: return
    store.execute("UPDATE experiment_runs SET status='running',started_at=? WHERE id=?",(now(),run_id))
    try:
        ds=store.one("SELECT snapshot_json FROM eval_dataset_versions WHERE id=?",(row['dataset_version_id'],)); cases=json.loads(ds['snapshot_json'])['cases']
        variants=1+(1 if row['config_b_id'] else 0); store.execute("UPDATE experiment_runs SET total=? WHERE id=?",(len(cases)*variants,run_id))
        a=_variant(run_id,cases,'A',row['config_a_id'],row['mode']); b=_variant(run_id,cases,'B',row['config_b_id'],row['mode']) if row['config_b_id'] else {}
        comparison={k:{"a":a.get(k),"b":b.get(k),"delta":round(b[k]-a[k],4)} for k in a.keys() & b.keys() if isinstance(a[k],(int,float)) and isinstance(b[k],(int,float))}
        gates=json.loads(row['gates_json'] or '{}'); candidate=b or a; passed=all(candidate.get(k,0)>=v for k,v in gates.items())
        store.execute("UPDATE experiment_runs SET status='completed',metrics_a_json=?,metrics_b_json=?,comparison_json=?,gate_passed=?,completed_at=? WHERE id=?",(json.dumps(a),json.dumps(b),json.dumps(comparison),int(passed),now(),run_id))
    except Exception as exc:
        store.execute("UPDATE experiment_runs SET status='failed',error_summary=?,completed_at=? WHERE id=?",(str(exc)[:500],now(),run_id))
