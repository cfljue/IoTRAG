"""RAG Agent FastAPI 服务 — 包装 MultiAgentChatEngine"""

import asyncio
from contextlib import asynccontextmanager
import json
from datetime import datetime, timezone
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import uvicorn

from agent_trace import AgentRun
from config import RERANK_ENABLED
from session_store import (
    delete_messages as redis_delete_messages,
    get_run as redis_get_run,
    list_runs as redis_list_runs,
    load_messages as redis_load_messages,
    redis_health,
    save_run as redis_save_run,
    save_messages as redis_save_messages,
    save_session_meta as redis_save_session_meta,
    load_session_meta as redis_load_session_meta,
)
from diagnostic.bridge import ExistingRAGBridge
from diagnostic.checkpoint import create_checkpointer
from diagnostic.graph import DiagnosticGraphRuntime
from diagnostic.executor import DiagnosticExecutor
from diagnostic.providers import create_iotda_provider
from diagnostic.react import ControlledReActPolicy, ModelDrivenReActPolicy
from diagnostic.structured_generation import StructuredDiagnosticGenerator
from llm_runtime import create_react_runtime, create_structured_runtime
from lab.api import router as lab_router
from memory_api import router as memory_router
from flywheel_api import handle_flywheel_event, router as flywheel_router
from kafka_events import kafka_flywheel
from scope_guard import OUT_OF_SCOPE_ANSWER


@asynccontextmanager
async def lifespan(_app: FastAPI):
    kafka_flywheel.start(handle_flywheel_event)
    try:
        yield
    finally:
        kafka_flywheel.stop()


app = FastAPI(title="IoTRAG RAG Agent API", lifespan=lifespan)
app.include_router(lab_router)
app.include_router(memory_router)
app.include_router(flywheel_router)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_engines: dict[str, object] = {}
_diagnostic_runtime: DiagnosticGraphRuntime | None = None
_iotda_provider = None
_structured_runtime = None
_react_runtime = None
_background_tasks: set[asyncio.Task] = set()


def _chat_engine_class():
    from chat_engine import MultiAgentChatEngine
    return MultiAgentChatEngine


def _get_engine(session_id: str | None):
    sid = session_id or "_new_"
    if sid not in _engines:
        _engines[sid] = _chat_engine_class()(session_id=sid)
    return _engines[sid]


def _is_transient_session(session_id: str | None) -> bool:
    return not session_id or session_id.startswith("_new_") or session_id == "_new_"


def _promote_transient_engine(engine, first_query: str) -> None:
    old_session_id = engine.session_id
    engine.auto_name(first_query)
    _engines.pop(old_session_id, None)
    _engines[engine.session_id] = engine


def _schedule_memory_summary(engine) -> None:
    task = asyncio.create_task(asyncio.to_thread(engine.summarize_memory))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


def _get_diagnostic_runtime() -> DiagnosticGraphRuntime:
    global _diagnostic_runtime, _iotda_provider, _structured_runtime, _react_runtime
    if _diagnostic_runtime is None:
        from config import (
            LANGGRAPH_CHECKPOINT_BACKEND,
            LANGGRAPH_CHECKPOINT_TTL_MINUTES,
            IOTDA_MOCK_DATA_PATH,
            IOTDA_MOCK_SCENARIO,
            IOTDA_PROVIDER,
            REDIS_REQUIRED,
            REDIS_URL,
            REACT_LLM_ENABLED,
            REACT_MAX_CALLS_PER_ROUND,
            REACT_MAX_PLANNING_DURATION_MS,
            REACT_MAX_ROUNDS,
            REACT_MAX_TOKENS,
            REACT_MAX_TOTAL_CALLS,
            VLLM_STRUCTURED_MAX_ATTEMPTS,
            VLLM_STRUCTURED_MAX_TOKENS,
        )

        bridge = ExistingRAGBridge(_get_engine, use_lightweight_es=True)
        checkpointer = create_checkpointer(
            backend=LANGGRAPH_CHECKPOINT_BACKEND,
            redis_url=REDIS_URL,
            required=REDIS_REQUIRED,
            ttl_minutes=LANGGRAPH_CHECKPOINT_TTL_MINUTES,
        )
        provider = create_iotda_provider(
            provider_name=IOTDA_PROVIDER,
            mock_data_path=IOTDA_MOCK_DATA_PATH,
            mock_scenario=IOTDA_MOCK_SCENARIO,
        )
        _iotda_provider = provider
        executor = DiagnosticExecutor(
            provider=provider,
            knowledge_handler=bridge.knowledge,
        )
        _structured_runtime = create_structured_runtime()
        _react_runtime = create_react_runtime(_structured_runtime)
        report_generator = (
            StructuredDiagnosticGenerator(
                runtime=_structured_runtime,
                fallback_builder=executor.build_report,
                max_tokens=VLLM_STRUCTURED_MAX_TOKENS,
                max_attempts=VLLM_STRUCTURED_MAX_ATTEMPTS,
            )
            if _structured_runtime is not None
            else None
        )
        fallback_react_policy = ControlledReActPolicy(
            max_rounds=REACT_MAX_ROUNDS,
            max_calls_per_round=REACT_MAX_CALLS_PER_ROUND,
            max_total_calls=REACT_MAX_TOTAL_CALLS,
        )
        react_policy = (
            ModelDrivenReActPolicy(
                runtime=_react_runtime,
                fallback=fallback_react_policy,
                max_rounds=REACT_MAX_ROUNDS,
                max_calls_per_round=REACT_MAX_CALLS_PER_ROUND,
                max_total_calls=REACT_MAX_TOTAL_CALLS,
                max_planning_duration_ms=REACT_MAX_PLANNING_DURATION_MS,
                max_tokens=REACT_MAX_TOKENS,
            )
            if REACT_LLM_ENABLED and _react_runtime is not None
            else fallback_react_policy
        )
        _diagnostic_runtime = DiagnosticGraphRuntime(
            route_handler=bridge.route,
            knowledge_handler=bridge.knowledge,
            diagnostic_executor=executor,
            react_policy=react_policy,
            structured_report_generator=report_generator,
            checkpointer=checkpointer,
        )
    return _diagnostic_runtime


@app.get("/api/runtime/profiles")
def runtime_profiles():
    from config import (
        DEEPSEEK_MODEL,
        LLM_LOCATION,
        LLM_PROVIDER,
        REACT_LLM_ENABLED,
        REACT_RUNTIME_PROFILE,
        STRUCTURED_GENERATION_ENABLED,
        VLLM_MODEL,
        VLLM_PROFILE,
        VLLM_STRUCTURED_BACKEND,
    )

    return {
        "chat": {
            "active": True,
            "provider": LLM_PROVIDER,
            "model": DEEPSEEK_MODEL,
            "location": LLM_LOCATION,
            "profile": "default",
        },
        "structured_generation": {
            "active": STRUCTURED_GENERATION_ENABLED,
            "provider": "vLLM",
            "model": VLLM_MODEL,
            "location": "GPU",
            "profile": VLLM_PROFILE,
            "structured_backend": VLLM_STRUCTURED_BACKEND,
            "fallback": "deterministic-pydantic",
        },
        "diagnostic_react": {
            "active": REACT_LLM_ENABLED,
            "provider": (
                "vLLM" if REACT_RUNTIME_PROFILE == "structured-local"
                else LLM_PROVIDER
            ),
            "model": (
                VLLM_MODEL if REACT_RUNTIME_PROFILE == "structured-local"
                else DEEPSEEK_MODEL
            ),
            "location": (
                "GPU" if REACT_RUNTIME_PROFILE == "structured-local"
                else LLM_LOCATION
            ),
            "profile": REACT_RUNTIME_PROFILE,
            "fallback": "controlled-react-policy",
        },
    }


@app.get("/api/runtime/health")
def runtime_health():
    from config import STRUCTURED_GENERATION_ENABLED

    if not STRUCTURED_GENERATION_ENABLED:
        return {
            "status": "disabled",
            "profile": "structured-local",
            "fallback": "deterministic-pydantic",
        }
    _get_diagnostic_runtime()
    return _structured_runtime.health()


def _snapshot_interrupts(snapshot) -> list:
    return [
        item
        for task in getattr(snapshot, "tasks", ())
        for item in getattr(task, "interrupts", ())
    ]


def _diagnostic_response(result: dict) -> dict:
    interrupts = list(result.get("__interrupt__", ()))
    payload = {
        "run_id": result.get("run_id", ""),
        "session_id": result.get("session_id", ""),
        "status": result.get("status", ""),
        "task_type": result.get("task_type", ""),
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "plan": result.get("plan", []),
        "entities": result.get("entities", {}),
        # Return the same dependency-aware topology that is persisted to Redis
        # and SQLite, so direct diagnostic clients also see parallel branches.
        "trace": _diagnostic_agent_run(result).steps,
    }
    if interrupts:
        payload["interrupt_id"] = interrupts[0].id
        payload["form"] = interrupts[0].value
    return payload


def _diagnostic_agent_run(result: dict) -> AgentRun:
    """Convert graph state into the existing safe/auditable AgentRun contract."""
    run = AgentRun(result.get("session_id", "_new_"), result.get("user_query", ""))
    run.run_id = result.get("run_id") or run.run_id
    run.intent = result.get("task_type", "diagnosis")
    run.rewritten_query = result.get("rewritten_query", result.get("user_query", ""))
    run.is_complex = bool(result.get("is_complex", True))
    run.output_summary = str(result.get("answer", ""))[:2000]
    run.status = result.get("status", "running")
    # LangGraph records the coordinator node once, while the executor returns the
    # individual tool calls separately.  Merge both streams into a DAG-shaped
    # trace so observability clients can render the real fan-out/fan-in instead
    # of an inaccurate chronological list.
    run.steps = []
    tool_calls = list(result.get("tool_calls", []))
    tool_cursor = 0
    previous_ids: list[str] = []
    for raw_step in result.get("trace", []):
        step = dict(raw_step)
        step_id = str(step.get("step_id") or f"step_{len(run.steps) + 1:02d}")
        step["step_id"] = step_id
        if previous_ids:
            step["depends_on"] = list(previous_ids)
        run.steps.append(step)

        node = str(step.get("node", ""))
        if node not in {"execute_evidence_parallel", "execute_supplementary_lookup"}:
            previous_ids = [step_id]
            continue

        tool_count = max(0, int(step.get("tool_count", 0) or 0))
        calls = tool_calls[tool_cursor:tool_cursor + tool_count]
        tool_cursor += len(calls)
        parallel_group = f"parallel_{step_id}"
        branch_ids: list[str] = []
        for index, call in enumerate(calls, start=1):
            branch_id = f"{step_id}_tool_{index:02d}"
            branch_ids.append(branch_id)
            status = str(call.get("status") or "completed")
            evidence_count = len(call.get("evidence_ids") or [])
            output_summary = (
                str(call.get("message") or call.get("code") or "工具调用失败")
                if status == "failed"
                else f"调用完成，返回 {evidence_count} 条证据"
            )
            run.steps.append({
                "step_id": branch_id,
                "parent_span_id": step_id,
                "depends_on": [step_id],
                "parallel_group": parallel_group,
                "type": "tool",
                "tool": str(call.get("tool") or f"tool-{index}"),
                "title": str(call.get("tool") or f"工具调用 {index}"),
                "status": status,
                "input_summary": {
                    "query": result.get("rewritten_query") or result.get("user_query", ""),
                    "entities": result.get("entities", {}),
                },
                "output_summary": output_summary,
                "duration_ms": call.get("duration_ms"),
                "completed_at": step.get("completed_at"),
                "provider": call.get("provider", ""),
                "evidence_count": evidence_count,
                "error_code": call.get("code"),
            })
        previous_ids = branch_ids or [step_id]
    # Each diagnostic source already carries its producing tool. Do not attach
    # the knowledge-search tool to live device evidence.
    run.add_sources(result.get("sources", []))
    if result.get("status") == "completed":
        run.complete()
    return run


def _persist_diagnostic_result(result: dict) -> dict:
    """Persist completed diagnosis into the same Redis session/run model as RAG chat."""
    if result.get("status") != "completed" or not result.get("answer"):
        run_payload = _diagnostic_agent_run(result).to_dict()
        interrupts = list(result.get("__interrupt__", ()))
        if interrupts:
            run_payload["interrupt_id"] = interrupts[0].id
            run_payload["form"] = interrupts[0].value
        redis_save_run(run_payload)
        return result

    requested_session = result.get("session_id") or "_new_"
    engine = _engines.get(requested_session)
    if engine is not None and not _is_transient_session(requested_session):
        run = _diagnostic_agent_run(result)
        engine.persist_turn(result.get("user_query", ""), result.get("answer", ""), run)
        result = dict(result)
        result["session_id"] = engine.session_id
        return result

    session_id = requested_session
    if _is_transient_session(session_id):
        device = result.get("entities", {}).get("device_name") or "设备"
        title = f"设备诊断-{device}-{str(result.get('run_id', ''))[-4:]}"
        session_id = f"session_{uuid4().hex}"
        redis_save_session_meta(session_id, title)
        _engines.pop(requested_session, None)
    run = _diagnostic_agent_run(result)
    run.session_id = session_id
    now = datetime.now(timezone.utc).isoformat()
    messages = redis_load_messages(session_id) or []
    messages.extend([
        {
            "message_id": f"msg_{uuid4().hex}",
            "role": "user",
            "content": result.get("user_query", ""),
            "created_at": now,
            "run_id": run.run_id,
            "sources": [],
        },
        {
            "message_id": f"msg_{uuid4().hex}",
            "role": "assistant",
            "content": result.get("answer", ""),
            "created_at": now,
            "run_id": run.run_id,
            "sources": run.sources(),
        },
    ])
    redis_save_messages(session_id, messages)
    run.complete()
    run_payload = run.to_dict()
    redis_save_run(run_payload)
    from lab.trace_adapter import persist_agent_run
    persist_agent_run(
        run_payload,
        input_text=result.get("user_query", ""),
        output_text=result.get("answer", ""),
    )
    result = dict(result)
    result["session_id"] = session_id
    return result


def _diagnostic_stream_events(states):
    """Map cumulative graph states to stable public diagnostic events."""
    emitted_steps: set[str] = set()
    emitted_tools: set[str] = set()
    last: dict = {}
    for state in states:
        last = dict(state)
        for step in state.get("trace", []):
            step_id = str(step.get("step_id", ""))
            if not step_id or step_id in emitted_steps:
                continue
            emitted_steps.add(step_id)
            yield "trace", {"run_id": state.get("run_id", ""), **step}
        for index, call in enumerate(state.get("tool_calls", [])):
            key = f"{call.get('tool')}:{index}"
            if key in emitted_tools:
                continue
            emitted_tools.add(key)
            yield "tool_result", {
                "run_id": state.get("run_id", ""),
                "tool": call.get("tool", ""),
                "status": call.get("status", ""),
                "provider": call.get("provider", ""),
                "call_index": index,
                "duration_ms": call.get("duration_ms", 0),
                "evidence_count": len(call.get("evidence_ids", [])),
                "error_code": call.get("code", ""),
            }

    if not last:
        return
    last = _persist_diagnostic_result(last)
    payload = _diagnostic_response(last)
    if payload.get("form"):
        yield "form_required", payload
    elif payload.get("answer"):
        yield "diagnosis", payload
    yield "done", {
        "run_id": payload.get("run_id", ""),
        "session_id": payload.get("session_id", ""),
        "status": payload.get("status", ""),
        "source_count": len(payload.get("sources", [])),
    }


def _stream_diagnostic(states_factory):
    async def generate():
        queue: asyncio.Queue[tuple[str, dict] | BaseException | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def produce():
            try:
                for event in _diagnostic_stream_events(states_factory()):
                    loop.call_soon_threadsafe(queue.put_nowait, event)
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(produce))
        yield _sse_event("status", {"text": "启动可恢复的设备诊断工作流..."})
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                yield _sse_event("error", {"message": str(item)[:300]})
                break
            event, data = item
            yield _sse_event(event, data)
        await task

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ── Chat (non-streaming) ──

class RetrievalSettings(BaseModel):
    relevance_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    reranker_enabled: bool = RERANK_ENABLED


class ChatRequest(BaseModel):
    query: str
    session_id: str | None = None
    user_id: str = "demo-user"
    retrieval_settings: RetrievalSettings = Field(default_factory=RetrievalSettings)


class RenameSessionRequest(BaseModel):
    title: str = Field(min_length=1, max_length=60)


class DiagnosticStartRequest(ChatRequest):
    run_id: str | None = None


class DiagnosticResumeRequest(BaseModel):
    checkpoint_id: str | None = None
    values: dict[str, str]


def _validate_resume(run_id: str, checkpoint_id: str | None):
    runtime = _get_diagnostic_runtime()
    snapshot = runtime.get_state(run_id)
    interrupts = _snapshot_interrupts(snapshot)
    if interrupts:
        interrupt_id = interrupts[0].id
    else:
        persisted = redis_get_run(run_id) or {}
        if persisted.get("status") != "waiting_human_input" or not persisted.get("form"):
            raise HTTPException(status_code=409, detail="该执行记录当前不处于待补参数状态")
        interrupt_id = persisted.get("interrupt_id")
    if checkpoint_id and interrupt_id and checkpoint_id != interrupt_id:
        raise HTTPException(status_code=409, detail="补参表单已过期，请刷新后重试")
    return runtime


@app.post("/api/diagnostic/preflight")
def diagnostic_preflight(req: ChatRequest):
    """Cheap deterministic gate so the Web UI keeps legacy streaming for knowledge queries."""
    task_type, capabilities = ExistingRAGBridge._diagnostic_task(req.query)
    return {
        "is_diagnostic": task_type in {"diagnosis", "resource_query"},
        "task_type": task_type,
        "required_capabilities": capabilities,
    }


@app.get("/api/diagnostic/demo-cases")
def list_diagnostic_demo_cases():
    _get_diagnostic_runtime()
    if hasattr(_iotda_provider, "list_demo_cases"):
        return {"provider": "mock", "cases": _iotda_provider.list_demo_cases()}
    return {"provider": "aliyun", "cases": []}


@app.post("/api/diagnostic/runs")
def start_diagnostic_run(req: DiagnosticStartRequest):
    """Start the new LangGraph runtime without replacing the legacy chat endpoint yet."""
    runtime = _get_diagnostic_runtime()
    run_id = req.run_id or f"run_{uuid4().hex}"
    result = runtime.invoke(
        user_query=req.query,
        session_id=req.session_id or "_new_",
        run_id=run_id,
    )
    return _diagnostic_response(result)


@app.post("/api/diagnostic/runs/stream")
def stream_diagnostic_run(req: DiagnosticStartRequest):
    runtime = _get_diagnostic_runtime()
    run_id = req.run_id or f"run_{uuid4().hex}"
    return _stream_diagnostic(lambda: runtime.stream(
        user_query=req.query,
        session_id=req.session_id or "_new_",
        run_id=run_id,
    ))


@app.post("/api/runs/{run_id}/resume")
def resume_diagnostic_run(run_id: str, req: DiagnosticResumeRequest):
    runtime = _validate_resume(run_id, req.checkpoint_id)
    try:
        result = runtime.resume(run_id=run_id, values=req.values)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _diagnostic_response(result)


@app.post("/api/runs/{run_id}/resume/stream")
def stream_resume_diagnostic_run(run_id: str, req: DiagnosticResumeRequest):
    runtime = _validate_resume(run_id, req.checkpoint_id)
    return _stream_diagnostic(lambda: runtime.stream_resume(run_id=run_id, values=req.values))


@app.get("/api/runs/{run_id}/pending-form")
def get_pending_diagnostic_form(run_id: str):
    runtime = _get_diagnostic_runtime()
    snapshot = runtime.get_state(run_id)
    interrupts = _snapshot_interrupts(snapshot)
    if not interrupts:
        persisted = redis_get_run(run_id) or {}
        if persisted.get("status") != "waiting_human_input" or not persisted.get("form"):
            raise HTTPException(status_code=404, detail="没有待补参数表单")
        return {
            "run_id": run_id,
            "interrupt_id": persisted.get("interrupt_id", ""),
            "form": persisted["form"],
        }
    return {
        "run_id": run_id,
        "interrupt_id": interrupts[0].id,
        "form": interrupts[0].value,
    }


@app.post("/api/chat")
def chat(req: ChatRequest):
    engine = _get_engine(req.session_id)
    result = engine.chat(req.query, req.retrieval_settings.model_dump(), user_id=req.user_id)

    if _is_transient_session(engine.session_id):
        _promote_transient_engine(engine, req.query)

    return {
        "answer": result["answer"],
        "sources": result.get("sources", []),
        "intent": result.get("intent", ""),
        "rewritten_query": result.get("rewritten_query", req.query),
        "is_complex": result.get("is_complex", False),
        "run_id": result.get("run_id", ""),
        "session_id": engine.session_id,
    }


# ── Chat (SSE streaming) ──

def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _stream_chunks(text: str, chunk_size: int = 16):
    """将文本切分为小块并通过 SSE delta 事件推送。"""
    for i in range(0, len(text), chunk_size):
        yield _sse_event("delta", {"content": text[i:i + chunk_size]})
        await asyncio.sleep(0)


def _save_sources(session_id: str, sources: list[dict]):
    """保存来源到 companion _sources.json 文件"""
    from config import CHAT_HISTORY_DIR
    src_path = CHAT_HISTORY_DIR / f"{session_id}_sources.json"
    data: dict[str, list[dict]] = {}
    if src_path.exists():
        data = json.loads(src_path.read_text(encoding="utf-8"))
    # 读取会话文件获取当前消息总数
    session_path = CHAT_HISTORY_DIR / f"{session_id}.json"
    if session_path.exists():
        raw = json.loads(session_path.read_text(encoding="utf-8")).get("store", {})
        msgs = raw.get("chat_history", [])
        idx = len(msgs) - 1  # assistant 是最后一条
        data[str(idx)] = sources
        src_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def source_list(nodes) -> list[dict]:
    result = []
    for n in nodes:
        meta = n.node.metadata
        result.append({
            "chunk_id": meta.get("chunk_id", ""),
            "title": meta.get("title", ""),
            "section": meta.get("section", ""),
            "source_url": meta.get("source_url", ""),
            "score": (
                round(float(meta["relevance_score"]), 6)
                if meta.get("relevance_score") is not None else None
            ),
            "retrieval_score": round(float(meta.get("retrieval_score", n.score or 0) or 0), 6),
            "score_type": meta.get("score_type"),
            "recall_methods": meta.get("recall_methods", []),
            "recall_details": meta.get("recall_details", {}),
            "matched_queries": meta.get("matched_queries", []),
            "source_type": meta.get("source_type", "knowledge"),
            "text": (n.node.text or "")[:200],
        })
    return result


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest):
    async def generate():
        loop = asyncio.get_running_loop()
        engine = await asyncio.to_thread(_get_engine, req.session_id)
        run: AgentRun = engine.create_run(req.query)
        emitted_steps: set[str] = set()

        def trace(step: dict) -> str:
            emitted_steps.add(step["step_id"])
            return _sse_event("trace", {"run_id": run.run_id, **step})

        # Step 1: memory + intent
        yield _sse_event("status", {"text": "开始理解您的问题..."})
        await asyncio.sleep(0)
        memory_step_id = run.start_step("memory", "读取会话记忆", input_summary=f"session_id={engine.session_id}")
        yield trace(run.steps[-1])
        history_str = engine._history_text(run)
        memory_result = run.memory
        run.finish_step(
            memory_step_id,
            output_summary=f"读取 {memory_result.get('recent_message_count', 0)} 条近期消息"
            f"，{'已使用历史摘要' if memory_result.get('summary_used') else '无需历史摘要'}",
        )
        yield trace(run.steps[-1])

        long_memory_step_id = run.start_step("long_term_memory", "召回用户长期记忆", input_summary=f"user_id={req.user_id}")
        yield trace(run.steps[-1])
        try:
            from long_term_memory import memory_context, search_memories
            memories = await asyncio.to_thread(search_memories, req.user_id, req.query)
            long_memory_context = memory_context(memories)
            history_str += long_memory_context
            run.finish_step(
                long_memory_step_id, memory_count=len(memories),
                output_summary=f"召回 {len(memories)} 条已确认长期记忆；仅注入个性化上下文，不计入知识证据。",
            )
        except Exception as exc:
            long_memory_context = ""
            run.finish_step(long_memory_step_id, memory_count=0, degraded=True,
                            output_summary=f"长期记忆暂不可用，已降级：{str(exc)[:120]}")
        yield trace(run.steps[-1])

        route_step_id = run.start_step("route", "识别意图并选择 Agent", input_summary=req.query[:1000])
        yield trace(run.steps[-1])
        routed = engine._router.rewrite(req.query, history_str)
        routed["long_term_memory_context"] = long_memory_context
        intent = routed["intent"]
        rewritten = routed["query"]
        is_complex = routed.get("is_complex", False)
        run.intent = intent
        run.rewritten_query = rewritten
        run.is_complex = is_complex
        run.finish_step(
            route_step_id,
            intent=intent,
            is_complex=is_complex,
            reason=routed.get("reason", "根据问题领域选择执行链路。"),
            router_mode=routed.get("router_mode", "unknown"),
            llm_invoked=routed.get("llm_invoked", False),
            llm_model=routed.get("llm_model", ""),
            llm_provider=routed.get("llm_provider", "rules"),
            llm_location=routed.get("llm_location", "LOCAL"),
            llm_call_id=routed.get("llm_call_id", ""),
            orchestrator_error=routed.get("orchestrator_error", ""),
            semantic_queries=routed.get("semantic_queries", []),
            planned_tasks=routed.get("tasks", []),
            output_summary=(
                f"识别为超出工作范围，将直接返回能力说明；原因：{routed.get('reason', '')}"
                if intent == "OutOfScope"
                else f"识别为 {intent}，{'进入多工具协同' if is_complex else '进入单 Agent 检索'}；改写问题：{rewritten[:300]}"
            ),
        )
        yield trace(run.steps[-1])

        entities: list[dict] = []

        if intent == "OutOfScope":
            response_step_id = run.start_step(
                "scope_response", "返回系统能力说明",
                input_summary=routed.get("reason", "问题超出工作范围"),
            )
            yield trace(run.steps[-1])
            run.finish_step(response_step_id, output_summary=OUT_OF_SCOPE_ANSWER)
            yield trace(run.steps[-1])
            if _is_transient_session(engine.session_id):
                _promote_transient_engine(engine, req.query)
            run.session_id = engine.session_id
            engine.persist_turn(req.query, OUT_OF_SCOPE_ANSWER, run, summarize=False, user_id=req.user_id)
            yield _sse_event("status", {"text": "已识别问题范围"})
            async for event in _stream_chunks(OUT_OF_SCOPE_ANSWER):
                yield event
            yield _sse_event("delta", {"content": "", "sources": [], "intent": intent})
            yield _sse_event("done", {"session_id": engine.session_id, "run_id": run.run_id, "source_count": 0})
            return

        if is_complex:
            yield _sse_event("status", {"text": "这个问题涉及多个方面，正在综合检索知识库..."})
            await asyncio.sleep(0)
            # Planning, parallel retrieval, reranking and synthesis are
            # synchronous from this endpoint's perspective. Run them in a
            # worker and forward every trace transition immediately.
            loop = asyncio.get_running_loop()
            trace_queue: asyncio.Queue[dict] = asyncio.Queue()
            run.add_listener(
                lambda step: loop.call_soon_threadsafe(trace_queue.put_nowait, step)
            )
            result_task = asyncio.create_task(
                asyncio.to_thread(
                    engine._react_query,
                    rewritten,
                    run,
                    routed,
                    req.retrieval_settings.model_dump(),
                )
            )
            while not result_task.done():
                try:
                    step = await asyncio.wait_for(trace_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                yield trace(step)
            result = await result_task
            answer = result.get("answer", "")
            entities = result.get("sources", [])
            while not trace_queue.empty():
                yield trace(trace_queue.get_nowait())
            for step in run.steps:
                if step["step_id"] not in emitted_steps:
                    yield trace(step)

            if _is_transient_session(engine.session_id):
                _promote_transient_engine(engine, req.query)
            run.session_id = engine.session_id

            engine.persist_turn(req.query, answer, run, summarize=False, user_id=req.user_id)
            _save_sources(engine.session_id, entities)
            _schedule_memory_summary(engine)

            yield _sse_event("status", {"text": "正在为您整理答案..."})
            async for event in _stream_chunks(answer):
                yield event
            yield _sse_event("delta", {"content": "", "sources": entities, "intent": intent})
            yield _sse_event("done", {"session_id": engine.session_id, "run_id": run.run_id, "source_count": len(entities)})
        else:
            # 简单查询也使用与复杂查询相同的可观测检索流水线，避免
            # Embedding / RRF / Reranker 被封装在一个不可解释的黑盒节点中。
            domain = {"API": "API 参考", "Guide": "操作指南", "FAQ": "常见问题", "Concept": "产品概念"}.get(intent, "知识库")
            yield _sse_event("status", {"text": f"正在从{domain}文档中查找相关资料..."})
            await asyncio.sleep(0)

            loop = asyncio.get_running_loop()
            trace_queue: asyncio.Queue[dict] = asyncio.Queue()
            run.add_listener(
                lambda step: loop.call_soon_threadsafe(trace_queue.put_nowait, step)
            )
            result_task = asyncio.create_task(
                asyncio.to_thread(
                    engine._react_query,
                    rewritten,
                    run,
                    routed,
                    req.retrieval_settings.model_dump(),
                    simple_intent=intent,
                    parent_step_id=route_step_id,
                )
            )
            while not result_task.done():
                try:
                    step = await asyncio.wait_for(trace_queue.get(), timeout=0.1)
                except asyncio.TimeoutError:
                    continue
                yield trace(step)
            result = await result_task
            full_answer = result.get("answer", "")
            entities = result.get("sources", [])
            while not trace_queue.empty():
                yield trace(trace_queue.get_nowait())
            for step in run.steps:
                if step["step_id"] not in emitted_steps:
                    yield trace(step)

            if _is_transient_session(engine.session_id):
                _promote_transient_engine(engine, req.query)
            run.session_id = engine.session_id

            engine.persist_turn(req.query, full_answer, run, summarize=False, user_id=req.user_id)
            _save_sources(engine.session_id, entities)
            _schedule_memory_summary(engine)

            yield _sse_event("status", {"text": "正在为您整理答案..."})
            async for event in _stream_chunks(full_answer):
                yield event
            yield _sse_event("delta", {"content": "", "sources": entities, "intent": intent})
            yield _sse_event("done", {"session_id": engine.session_id, "run_id": run.run_id, "source_count": len(entities)})

    return StreamingResponse(generate(), media_type="text/event-stream")


# ── Sessions ──

@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    from config import CHAT_HISTORY_DIR
    path = CHAT_HISTORY_DIR / f"{session_id}.json"
    redis_messages = redis_load_messages(session_id)
    if redis_messages is None and not path.exists():
        raise HTTPException(status_code=404, detail="会话不存在")
    try:
        if redis_messages is not None:
            raw = redis_messages
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            store = data.get("store", data)
            raw = store.get("chat_history", [])
        # Load sources from companion file
        src_path = CHAT_HISTORY_DIR / f"{session_id}_sources.json"
        sources_by_idx: dict[int, list[dict]] = {}
        if src_path.exists():
            sources_by_idx = {int(k): v for k, v in json.loads(src_path.read_text(encoding="utf-8")).items()}
        messages = []
        idx = -1
        for m in raw:
            role = m.get("role", "user")
            if "content" in m:
                content = str(m.get("content", ""))
            else:
                blocks = m.get("blocks", [])
                content = "".join(b.get("text", "") for b in blocks if b.get("block_type") == "text")
            if content.strip():
                idx += 1
                msg = {"role": role, "content": content}
                if m.get("run_id"):
                    msg["run_id"] = m["run_id"]
                if m.get("sources"):
                    msg["sources"] = m["sources"]
                elif role == "assistant" and idx in sources_by_idx:
                    msg["sources"] = sources_by_idx[idx]
                messages.append(msg)
        meta = redis_load_session_meta(session_id) or {}
        return {"session_id": session_id, "title": meta.get("title", "新对话"), "messages": messages}
    except Exception:
        raise HTTPException(status_code=500, detail="读取会话失败")


@app.get("/api/sessions")
def list_sessions():
    return _chat_engine_class().list_session_records()


@app.get("/api/sessions/{session_id}/runs")
def list_session_runs(session_id: str):
    return {"session_id": session_id, "runs": redis_list_runs(session_id)}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    run = redis_get_run(run_id)
    if run is not None:
        return run
    try:
        snapshot = _get_diagnostic_runtime().get_state(run_id)
        if snapshot.values:
            value = dict(snapshot.values)
            value["next"] = list(snapshot.next)
            interrupts = _snapshot_interrupts(snapshot)
            if interrupts:
                value["interrupt_id"] = interrupts[0].id
                value["form"] = interrupts[0].value
            return value
    except Exception:
        pass
    raise HTTPException(status_code=404, detail="执行记录不存在")


@app.post("/api/sessions")
def create_session():
    session_id = f"_new_{uuid4().hex}"
    _engines[session_id] = _chat_engine_class()(session_id=session_id)
    return {"session_id": session_id}


@app.patch("/api/sessions/{session_id}")
def rename_session(session_id: str, req: RenameSessionRequest):
    if _is_transient_session(session_id):
        raise HTTPException(status_code=400, detail="新对话尚未持久化，不能重命名")
    if session_id not in {item["id"] for item in _chat_engine_class().list_session_records()}:
        raise HTTPException(status_code=404, detail="会话不存在")
    engine = _get_engine(session_id)
    try:
        title = engine.rename_session(req.title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True, "session_id": session_id, "title": title}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    _engines.pop(session_id, None)
    redis_delete_messages(session_id)
    from config import CHAT_HISTORY_DIR
    path = CHAT_HISTORY_DIR / f"{session_id}.json"
    if path.exists():
        path.unlink()
    sources_path = CHAT_HISTORY_DIR / f"{session_id}_sources.json"
    if sources_path.exists():
        sources_path.unlink()
    return {"ok": True}


# ── Health ──

@app.get("/api/health")
def health():
    from config import ES_HOST
    from elasticsearch import Elasticsearch

    redis_state = redis_health()
    try:
        es_ok = bool(Elasticsearch(ES_HOST, request_timeout=2).ping())
        es_state = {"ok": es_ok, "url": ES_HOST}
    except Exception as exc:
        es_state = {
            "ok": False,
            "url": ES_HOST,
            "error": f"{type(exc).__name__}: {str(exc)[:160]}",
        }
    kafka_state = kafka_flywheel.status()
    required_ok = bool(redis_state.get("ok")) and es_state["ok"]
    return {
        "status": "ok" if required_ok else "degraded",
        "redis": redis_state,
        "elasticsearch": es_state,
        "kafka": {
            "enabled": kafka_state["enabled"],
            "state": kafka_state["state"],
            "last_error": kafka_state["last_error"],
            "counts": kafka_state["counts"],
        },
    }


def warmup_deepseek():
    """预热 DeepSeek API 连接（TCP/TLS 握手 + 首次 token 延迟）。"""
    from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL
    print("预热 DeepSeek API...")
    import time
    t0 = time.time()
    try:
        from openai import OpenAI
        _client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        _client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[{"role": "user", "content": "1+1=?"}],
            max_tokens=1,
            temperature=0,
        )
        print(f"DeepSeek API 预热完成 ({time.time()-t0:.1f}s)")
    except Exception as e:
        print(f"DeepSeek API 预热失败（不影响使用）: {e}")


if __name__ == "__main__":
    import time as _time
    _start = _time.time()
    from config import STARTUP_WARMUP
    if STARTUP_WARMUP:
        print("预热 ChatEngine 依赖与 Agent...")
        _get_engine("_warmup_")
        from es_retriever import warmup_es
        warmup_es()
        warmup_deepseek()
        print(f"预热全部完成 (总耗时 {_time.time()-_start:.1f}s)")
    else:
        print("已跳过启动预热；Agent 与检索器将在首次请求时按需加载")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
