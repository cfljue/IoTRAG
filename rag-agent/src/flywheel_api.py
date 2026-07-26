from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from time import perf_counter
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import PROJECT_ROOT
from flywheel import cluster_key, generate_candidate, index_candidate, pii_flags, stable_variant
from flywheel_agent import analyze_clusters_parallel, semantic_clusters, validate_candidate_content
from kafka_events import build_event, enqueue_event, kafka_flywheel
from lab.store import now, store, uid


router = APIRouter(tags=["data-flywheel"])
_analysis_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flywheel-analysis")


class FeedbackIn(BaseModel):
    user_id: str = "demo-user"
    session_id: str
    message_id: str = ""
    run_id: str = ""
    rating: str
    reason: str = ""
    comment: str = ""
    question: str = ""
    answer: str = ""
    sources: list[dict[str, Any]] = Field(default_factory=list)


class ReviewIn(BaseModel):
    status: str
    answer: str | None = None
    review_note: str = ""
    actor: str = "demo-reviewer"


class AnalyzeIn(BaseModel):
    threshold: float = Field(default=0.80, ge=0.4, le=0.95)


class ValidationIn(BaseModel):
    dataset_version_id: str | None = None


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _finish_span(span_id: str, started: float, output: Any, status: str = "completed") -> None:
    store.execute(
        "UPDATE trace_spans SET status=?,ended_at=?,duration_ms=?,output_summary=? WHERE id=?",
        (status, now(), round((perf_counter() - started) * 1000, 3), _json(output)[:1500], span_id),
    )


@router.post("/api/feedback")
def submit_feedback(body: FeedbackIn):
    if body.rating not in {"helpful", "unhelpful"}:
        raise HTTPException(422, "反馈只能是 helpful 或 unhelpful")
    feedback_id, ts = uid("fb"), now()
    with store.conn() as db:
        db.execute(
            """INSERT INTO message_feedback(id,user_id,session_id,message_id,run_id,rating,reason,comment,question,answer,sources_json,status,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(user_id,session_id,run_id) DO UPDATE SET rating=excluded.rating,reason=excluded.reason,
            comment=excluded.comment,question=excluded.question,answer=excluded.answer,sources_json=excluded.sources_json,
            status='new',cluster_id=NULL,updated_at=excluded.updated_at""",
            (feedback_id, body.user_id, body.session_id, body.message_id, body.run_id, body.rating,
             body.reason, body.comment, body.question, body.answer, json.dumps(body.sources, ensure_ascii=False), "new", ts, ts),
        )
        row = db.execute("SELECT id FROM message_feedback WHERE user_id=? AND session_id=? AND run_id=?",
                         (body.user_id, body.session_id, body.run_id)).fetchone()
        actual_feedback_id = row[0] if row else feedback_id
        event = build_event(
            "feedback.submitted.v1",
            aggregate_type="message_feedback",
            aggregate_id=actual_feedback_id,
            data={
                "feedback_id": actual_feedback_id,
                "rating": body.rating,
                "user_id": body.user_id,
                "session_id": body.session_id,
                "run_id": body.run_id,
            },
        )
        enqueue_event(db, event)
    return {
        "id": actual_feedback_id,
        "event_id": event["event_id"],
        "event_status": "pending",
        "ok": True,
    }


@router.get("/api/lab/flywheel/overview")
def flywheel_overview():
    counts = {name: store.one(f"SELECT COUNT(*) n FROM {table} WHERE {where}")["n"] for name, table, where in (
        ("feedback", "message_feedback", "rating='unhelpful'"),
        ("unclustered", "message_feedback", "rating='unhelpful' AND cluster_id IS NULL"),
        ("clusters", "bad_case_clusters", "status='open'"),
        ("candidates", "qa_candidates", "status IN ('draft','approved')"),
        ("published", "qa_candidates", "status='published'"),
    )}
    latest = store.one("SELECT * FROM flywheel_analysis_runs ORDER BY started_at DESC LIMIT 1")
    return {"counts": counts, "latest_analysis": latest}


@router.get("/api/lab/flywheel/kafka")
def kafka_status():
    return kafka_flywheel.status()


@router.get("/api/lab/flywheel/feedback")
def list_feedback():
    rows = store.query("SELECT * FROM message_feedback ORDER BY created_at DESC LIMIT 200")
    for row in rows:
        row["sources"] = json.loads(row.pop("sources_json") or "[]")
    return {"items": rows}


@router.post("/api/lab/flywheel/demo-feedback")
def import_demo_feedback():
    payload = json.loads((PROJECT_ROOT / "rag-agent" / "data" / "mock_flywheel_feedback.json").read_text(encoding="utf-8"))
    evidence = payload.get("evidence") or {}
    ts = now()
    with store.conn() as db:
        for item in payload.get("items") or []:
            source = evidence.get(item["topic"]) or {}
            feedback_id = f"fb_{item['id']}"
            db.execute(
                """INSERT INTO message_feedback(
                id,user_id,session_id,message_id,run_id,rating,reason,comment,question,answer,
                sources_json,status,cluster_id,created_at,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(user_id,session_id,run_id) DO UPDATE SET
                reason=excluded.reason,comment=excluded.comment,question=excluded.question,
                answer=excluded.answer,sources_json=excluded.sources_json,status='new',
                cluster_id=NULL,updated_at=excluded.updated_at""",
                (
                    feedback_id, "demo-flywheel", f"session_{item['id']}", f"msg_{item['id']}",
                    f"run_{item['id']}", "unhelpful", item["reason"],
                    "sanitized_synthetic：仅用于演示，不代表真实客户反馈。",
                    item["question"], item["answer"], _json([source]), "new", None, ts, ts,
                ),
            )
    return {
        "imported": len(payload.get("items") or []),
        "provenance": payload.get("provenance") or {},
    }


@router.post("/api/lab/flywheel/cluster")
def cluster_bad_cases():
    rows = store.query("SELECT * FROM message_feedback WHERE rating='unhelpful' AND status!='ignored'")
    ts = now()
    with store.conn() as db:
        for row in rows:
            key, title = cluster_key(row["question"], row["reason"])
            cluster_id = f"cluster_{key}"
            db.execute(
                """INSERT INTO bad_case_clusters(id,cluster_key,title,summary,status,case_count,representative_feedback_id,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT(cluster_key) DO UPDATE SET title=excluded.title,updated_at=excluded.updated_at""",
                (cluster_id, key, title, f"由相似差评问题自动聚类：{title}", "open", 0, row["id"], ts, ts),
            )
            db.execute("UPDATE message_feedback SET cluster_id=?,status='clustered',updated_at=? WHERE id=?", (cluster_id, ts, row["id"]))
        db.execute("UPDATE bad_case_clusters SET case_count=(SELECT COUNT(*) FROM message_feedback WHERE cluster_id=bad_case_clusters.id)")
    return {"clustered": len(rows)}


@router.post("/api/lab/flywheel/analyze")
def queue_bad_case_analysis(body: AnalyzeIn):
    rows = store.query("SELECT * FROM message_feedback WHERE rating='unhelpful' AND status!='ignored' ORDER BY created_at")
    run_id, trace_id, ts = uid("fwa"), uid("tr"), now()
    started = perf_counter()
    store.execute(
        """INSERT INTO flywheel_analysis_runs(id,status,threshold,feedback_count,trace_id,started_at)
        VALUES(?,?,?,?,?,?)""",
        (run_id, "running", body.threshold, len(rows), trace_id, ts),
    )
    store.execute(
        """INSERT INTO trace_runs(id,scope,name,status,input_summary,metadata_json,started_at)
        VALUES(?,?,?,?,?,?,?)""",
        (trace_id, "flywheel", "反馈分析 Agent", "running", f"{len(rows)} 条待分析差评", _json({"analysis_run_id": run_id}), ts),
    )
    root_span = uid("span")
    store.execute(
        """INSERT INTO trace_spans(id,trace_id,span_type,name,status,sequence,input_summary,metadata_json,started_at)
        VALUES(?,?,?,?,?,?,?,?,?)""",
        (root_span, trace_id, "agent", "反馈分析 Agent", "running", 1, f"{len(rows)} 条差评", "{}", ts),
    )
    _analysis_pool.submit(_execute_bad_case_analysis, body, rows, run_id, trace_id, root_span, started)
    return {
        "analysis_run_id": run_id,
        "trace_id": trace_id,
        "status": "queued",
        "feedback_count": len(rows),
    }


def _execute_bad_case_analysis(
    body: AnalyzeIn,
    rows: list[dict[str, Any]],
    run_id: str,
    trace_id: str,
    root_span: str,
    started: float,
) -> None:
    try:
        cluster_started, cluster_span = perf_counter(), uid("span")
        store.execute(
            """INSERT INTO trace_spans(id,trace_id,parent_span_id,span_type,name,status,sequence,input_summary,metadata_json,started_at)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (cluster_span, trace_id, root_span, "retrieval", "BGE-M3 语义聚类", "running", 2, f"相似度阈值 {body.threshold}", "{}", now()),
        )
        clusters, runtime = semantic_clusters(rows, threshold=body.threshold)
        _finish_span(cluster_span, cluster_started, {
            "cluster_count": len(clusters), "method": runtime["method"], "runtime": runtime,
            "clusters": [{"key": item["key"], "size": len(item["feedback"]), "similarity_avg": item["similarity_avg"]} for item in clusters],
        })

        agent_started, analyses = perf_counter(), analyze_clusters_parallel(clusters)
        ts2 = now()
        with store.conn() as db:
            db.execute("UPDATE bad_case_clusters SET status='archived' WHERE status='open'")
            for index, (cluster, analyzed) in enumerate(zip(clusters, analyses), start=1):
                analysis, mode, llm_runtime = analyzed
                cluster_id = f"cluster_{cluster['key']}"
                analysis_payload = analysis.model_dump()
                db.execute(
                    """INSERT INTO bad_case_clusters(
                    id,cluster_key,title,summary,status,case_count,representative_feedback_id,
                    analysis_run_id,clustering_method,similarity_min,similarity_avg,analysis_json,
                    analysis_mode,trace_id,created_at,updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(cluster_key) DO UPDATE SET
                    title=excluded.title,summary=excluded.summary,status='open',case_count=excluded.case_count,
                    representative_feedback_id=excluded.representative_feedback_id,
                    analysis_run_id=excluded.analysis_run_id,clustering_method=excluded.clustering_method,
                    similarity_min=excluded.similarity_min,similarity_avg=excluded.similarity_avg,
                    analysis_json=excluded.analysis_json,analysis_mode=excluded.analysis_mode,
                    trace_id=excluded.trace_id,updated_at=excluded.updated_at""",
                    (
                        cluster_id, cluster["key"], analysis.title, analysis.summary, "open",
                        len(cluster["feedback"]), cluster["representative_feedback_id"], run_id,
                        runtime["method"], cluster["similarity_min"], cluster["similarity_avg"],
                        _json(analysis_payload), mode, trace_id, ts2, ts2,
                    ),
                )
                feedback_ids = [row["id"] for row in cluster["feedback"]]
                db.executemany(
                    "UPDATE message_feedback SET cluster_id=?,status='clustered',updated_at=? WHERE id=?",
                    [(cluster_id, ts2, feedback_id) for feedback_id in feedback_ids],
                )
                span_id = uid("span")
                db.execute(
                    """INSERT INTO trace_spans(
                    id,trace_id,parent_span_id,span_type,name,status,sequence,input_summary,output_summary,
                    metadata_json,started_at,ended_at,duration_ms
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        span_id, trace_id, root_span, "llm", f"根因分析：{analysis.title}", "completed",
                        index + 2, _json({"feedback_ids": feedback_ids}),
                        _json(analysis_payload)[:1500], _json({"mode": mode, **llm_runtime}),
                        ts2, ts2, round((perf_counter() - agent_started) * 1000 / max(1, len(clusters)), 3),
                    ),
                )
        result = {
            "analysis_run_id": run_id,
            "trace_id": trace_id,
            "feedback_count": len(rows),
            "cluster_count": len(clusters),
            "clustering": runtime,
            "analysis_modes": dict(Counter(mode for _, mode, _ in analyses)),
        }
        elapsed = round((perf_counter() - started) * 1000, 3)
        _finish_span(root_span, started, result)
        store.execute(
            """UPDATE trace_runs SET status='completed',output_summary=?,ended_at=?,duration_ms=? WHERE id=?""",
            (_json(result), now(), elapsed, trace_id),
        )
        store.execute(
            """UPDATE flywheel_analysis_runs SET status='completed',clustering_method=?,embedding_model=?,
            cluster_count=?,runtime_json=?,result_json=?,completed_at=?,duration_ms=? WHERE id=?""",
            (runtime["method"], runtime.get("model", ""), len(clusters), _json(runtime), _json(result), now(), elapsed, run_id),
        )
        return
    except Exception as exc:
        elapsed = round((perf_counter() - started) * 1000, 3)
        store.execute("UPDATE trace_runs SET status='failed',output_summary=?,ended_at=?,duration_ms=? WHERE id=?",
                      (str(exc)[:1000], now(), elapsed, trace_id))
        store.execute("UPDATE trace_spans SET status='failed',output_summary=?,ended_at=?,duration_ms=?,error_code=? WHERE id=?",
                      (str(exc)[:1000], now(), elapsed, type(exc).__name__, root_span))
        store.execute("UPDATE flywheel_analysis_runs SET status='failed',error_summary=?,completed_at=?,duration_ms=? WHERE id=?",
                      (str(exc)[:1000], now(), elapsed, run_id))
        raise HTTPException(500, f"反馈分析失败：{exc}") from exc


@router.get("/api/lab/flywheel/analysis-runs")
def list_analysis_runs():
    rows = store.query("SELECT * FROM flywheel_analysis_runs ORDER BY started_at DESC LIMIT 50")
    for row in rows:
        row["runtime"] = json.loads(row.pop("runtime_json") or "{}")
        row["result"] = json.loads(row.pop("result_json") or "{}")
    return {"items": rows}


@router.get("/api/lab/flywheel/clusters")
def list_clusters():
    rows = store.query("SELECT * FROM bad_case_clusters WHERE status!='archived' ORDER BY case_count DESC,updated_at DESC")
    for row in rows:
        row["analysis"] = json.loads(row.pop("analysis_json") or "{}")
    return {"items": rows}


def create_candidate_for_feedback(feedback_id: str) -> dict[str, Any]:
    feedback = store.one("SELECT * FROM message_feedback WHERE id=?", (feedback_id,))
    if not feedback:
        raise ValueError("反馈不存在")
    existing = store.one("SELECT * FROM qa_candidates WHERE source_feedback_id=? ORDER BY created_at DESC LIMIT 1", (feedback_id,))
    if existing:
        return {"id": existing["id"], "status": existing["status"], "reused": True}
    sources = json.loads(feedback["sources_json"] or "[]")
    cluster = store.one("SELECT analysis_json,analysis_mode FROM bad_case_clusters WHERE id=?", (feedback.get("cluster_id"),))
    cluster_analysis = json.loads(cluster["analysis_json"] or "{}") if cluster else {}
    if cluster_analysis.get("candidate_answer"):
        answer, mode = cluster_analysis["candidate_answer"], f"flywheel_agent:{cluster['analysis_mode']}"
    else:
        answer, mode = generate_candidate(feedback["question"], feedback["answer"], sources)
    flags = pii_flags(f"{feedback['question']}\n{answer}")
    candidate_id, ts = uid("qa"), now()
    digest = hashlib.sha256(f"{feedback['question']}\n{answer}".encode()).hexdigest()
    store.execute(
        """INSERT INTO qa_candidates(id,cluster_id,source_feedback_id,question,answer,citations_json,similar_json,pii_flags_json,status,generation_mode,content_sha256,created_at,updated_at)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (candidate_id, feedback.get("cluster_id"), feedback_id, feedback["question"], answer,
         json.dumps(sources, ensure_ascii=False), "[]", json.dumps(flags, ensure_ascii=False), "draft", mode, digest, ts, ts),
    )
    return {"id": candidate_id, "status": "draft", "generation_mode": mode, "pii_flags": flags}


def handle_flywheel_event(event: dict[str, Any]) -> dict[str, Any]:
    if event.get("event_type") != "feedback.submitted.v1":
        return {"status": "ignored", "reason": "unsupported_event_type"}
    data = event.get("data") or {}
    feedback_id = str(data.get("feedback_id") or "")
    if data.get("rating") != "unhelpful":
        return {"status": "consumed", "action": "feedback_recorded", "feedback_id": feedback_id}
    candidate = create_candidate_for_feedback(feedback_id)
    store.execute(
        "UPDATE message_feedback SET status='candidate_created',updated_at=? WHERE id=?",
        (now(), feedback_id),
    )
    return {
        "status": "consumed",
        "action": "draft_candidate_created",
        "feedback_id": feedback_id,
        "candidate_id": candidate["id"],
        "candidate_reused": bool(candidate.get("reused")),
    }


@router.post("/api/lab/flywheel/feedback/{feedback_id}/candidate")
def create_candidate(feedback_id: str):
    try:
        return create_candidate_for_feedback(feedback_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


def _decoded_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    for field in ("citations_json", "similar_json", "pii_flags_json", "validation_metrics_json"):
        candidate[field.removesuffix("_json")] = json.loads(candidate.pop(field) or "[]")
    return candidate


@router.get("/api/lab/flywheel/candidates")
def list_candidates():
    return {"items": [_decoded_candidate(row) for row in store.query("SELECT * FROM qa_candidates ORDER BY updated_at DESC LIMIT 200")]}


@router.patch("/api/lab/flywheel/candidates/{candidate_id}")
def review_candidate(candidate_id: str, body: ReviewIn):
    if body.status not in {"draft", "approved", "rejected"}:
        raise HTTPException(422, "不支持的审核状态")
    candidate = store.one("SELECT * FROM qa_candidates WHERE id=?", (candidate_id,))
    if not candidate:
        raise HTTPException(404, "候选 QA 不存在")
    answer = body.answer.strip() if body.answer is not None else candidate["answer"]
    flags = pii_flags(f"{candidate['question']}\n{answer}")
    digest = hashlib.sha256(f"{candidate['question']}\n{answer}".encode()).hexdigest()
    ts = now()
    validation_changed = digest != candidate["content_sha256"]
    store.execute(
        """UPDATE qa_candidates SET answer=?,pii_flags_json=?,status=?,reviewed_by=?,review_note=?,
        content_sha256=?,validation_status=?,validation_id=?,validated_content_sha256=?,
        validation_metrics_json=?,validated_at=?,updated_at=? WHERE id=?""",
        (
            answer, json.dumps(flags), body.status, body.actor, body.review_note, digest,
            "not_run" if validation_changed else candidate.get("validation_status", "not_run"),
            None if validation_changed else candidate.get("validation_id"),
            None if validation_changed else candidate.get("validated_content_sha256"),
            "{}" if validation_changed else candidate.get("validation_metrics_json", "{}"),
            None if validation_changed else candidate.get("validated_at"), ts, candidate_id,
        ),
    )
    store.execute("INSERT INTO qa_release_events VALUES(?,?,?,?,?,?,?)",
                  (uid("qarel"), candidate_id, candidate["status"], body.status, body.actor, json.dumps({"review_note": body.review_note}, ensure_ascii=False), ts))
    updated = store.one("SELECT * FROM qa_candidates WHERE id=?", (candidate_id,)) or {}
    if body.status == "approved" and not flags:
        index_candidate(updated, production=False)
    return {"id": candidate_id, "status": body.status, "pii_flags": flags}


def _regression_snapshot(version_id: str | None) -> tuple[str | None, list[dict[str, Any]]]:
    if version_id:
        row = store.one("SELECT id,snapshot_json FROM eval_dataset_versions WHERE id=?", (version_id,))
    else:
        row = store.one("SELECT id,snapshot_json FROM eval_dataset_versions ORDER BY created_at DESC LIMIT 1")
    if not row:
        return None, []
    return row["id"], (json.loads(row["snapshot_json"] or "{}").get("cases") or [])


@router.post("/api/lab/flywheel/candidates/{candidate_id}/validate")
def validate_candidate(candidate_id: str, body: ValidationIn):
    candidate = store.one("SELECT * FROM qa_candidates WHERE id=?", (candidate_id,))
    if not candidate:
        raise HTTPException(404, "候选 QA 不存在")
    if candidate["status"] != "approved":
        raise HTTPException(409, "候选 QA 必须先通过人工审核")
    dataset_version_id, cases = _regression_snapshot(body.dataset_version_id)
    validation_id, trace_id, ts = uid("qaval"), uid("tr"), now()
    started = perf_counter()
    decoded = {**candidate, "citations": json.loads(candidate["citations_json"] or "[]")}
    result = validate_candidate_content(decoded, cases)
    elapsed = round((perf_counter() - started) * 1000, 3)
    status = "passed" if result["passed"] else "failed"
    metadata = {"candidate_id": candidate_id, "dataset_version_id": dataset_version_id}
    with store.conn() as db:
        db.execute(
            """INSERT INTO trace_runs(id,scope,name,status,input_summary,output_summary,metadata_json,started_at,ended_at,duration_ms)
            VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (trace_id, "flywheel", "候选知识发布验证", "completed", candidate["question"][:500], _json(result)[:1000], _json(metadata), ts, now(), elapsed),
        )
        root_span = uid("span")
        db.execute(
            """INSERT INTO trace_spans(id,trace_id,span_type,name,status,sequence,input_summary,output_summary,metadata_json,started_at,ended_at,duration_ms)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (root_span, trace_id, "agent", "发布验证门禁", "completed", 1, candidate["content_sha256"], _json(result), _json(metadata), ts, now(), elapsed),
        )
        for sequence, (name, output) in enumerate((
            ("证据忠实度与相关性检查", {"metrics": result["metrics"], "checks": {key: value for key, value in result["checks"].items() if key != "regression_pass_rate"}}),
            ("Golden Dataset 回归扫描", {"regression_pass_rate": result["metrics"]["regression_pass_rate"], "failed_cases": result["failed_cases"]}),
        ), start=2):
            db.execute(
                """INSERT INTO trace_spans(id,trace_id,parent_span_id,span_type,name,status,sequence,input_summary,output_summary,metadata_json,started_at,ended_at,duration_ms)
                VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (uid("span"), trace_id, root_span, "evaluation", name, "completed", sequence, candidate["question"][:500], _json(output), "{}", ts, now(), elapsed / 2),
            )
        db.execute(
            """INSERT INTO qa_candidate_validations(
            id,candidate_id,status,dataset_version_id,content_sha256,metrics_json,checks_json,
            thresholds_json,failed_cases_json,trace_id,created_at,completed_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                validation_id, candidate_id, status, dataset_version_id, candidate["content_sha256"],
                _json(result["metrics"]), _json(result["checks"]), _json(result["thresholds"]),
                _json(result["failed_cases"]), trace_id, ts, now(),
            ),
        )
        db.execute(
            """UPDATE qa_candidates SET validation_status=?,validation_id=?,validated_content_sha256=?,
            validation_metrics_json=?,validated_at=?,updated_at=? WHERE id=?""",
            (status, validation_id, candidate["content_sha256"], _json(result["metrics"]), now(), now(), candidate_id),
        )
    return {"id": validation_id, "status": status, "trace_id": trace_id, **result}


@router.post("/api/lab/flywheel/candidates/{candidate_id}/publish")
def publish_candidate(candidate_id: str):
    candidate = store.one("SELECT * FROM qa_candidates WHERE id=?", (candidate_id,))
    if not candidate:
        raise HTTPException(404, "候选 QA 不存在")
    citations = json.loads(candidate["citations_json"] or "[]")
    flags = json.loads(candidate["pii_flags_json"] or "[]")
    if candidate["status"] != "approved":
        raise HTTPException(409, "候选 QA 必须先通过人工审核")
    if not citations:
        raise HTTPException(409, "候选 QA 缺少可追溯引用，禁止发布")
    if flags:
        raise HTTPException(409, f"候选 QA 存在敏感信息：{','.join(flags)}")
    if candidate.get("validation_status") != "passed":
        raise HTTPException(409, "候选 QA 必须先通过自动回归验证")
    if candidate.get("validated_content_sha256") != candidate["content_sha256"]:
        raise HTTPException(409, "候选内容在验证后发生变化，请重新运行回归验证")
    ts = now()
    published = {**candidate, "published_at": ts}
    index_candidate(published, production=True)
    store.execute("UPDATE qa_candidates SET status='published',published_at=?,updated_at=? WHERE id=?", (ts, ts, candidate_id))
    store.execute("INSERT INTO qa_release_events VALUES(?,?,?,?,?,?,?)", (uid("qarel"), candidate_id, "approved", "published", "demo-reviewer", "{}", ts))
    return {"id": candidate_id, "status": "published"}


@router.get("/api/lab/flywheel/ab-assignment")
def ab_assignment(user_id: str = "demo-user", experiment_key: str = "qa-flywheel-v1"):
    row = store.one("SELECT * FROM ab_assignments WHERE user_id=? AND experiment_key=?", (user_id, experiment_key))
    if not row:
        variant, ts = stable_variant(user_id, experiment_key), now()
        store.execute("INSERT INTO ab_assignments VALUES(?,?,?,?)", (user_id, experiment_key, variant, ts))
        row = {"user_id": user_id, "experiment_key": experiment_key, "variant": variant, "created_at": ts}
    return row
