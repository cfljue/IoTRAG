"""Persist existing AgentRun payloads in the lightweight local trace store."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from lab.store import now, store, uid


def _duration_ms(started_at: str | None, ended_at: str | None) -> float | None:
    if not started_at or not ended_at:
        return None
    try:
        return max(0.0, (datetime.fromisoformat(ended_at) - datetime.fromisoformat(started_at)).total_seconds() * 1000)
    except (TypeError, ValueError):
        return None


def persist_agent_run(run: dict[str, Any], *, input_text: str = "", output_text: str = "") -> bool:
    """Fail open so observability can never break a chat request."""
    try:
        trace_id = str(run.get("run_id") or uid("tr"))
        started_at = str(run.get("started_at") or now())
        ended_at = run.get("completed_at")
        duration = _duration_ms(started_at, ended_at)
        alias = store.one("SELECT config_version_id FROM config_aliases WHERE alias='production'") or {}
        config_id = alias.get("config_version_id")
        metadata = {
            "intent": run.get("intent"),
            "rewritten_query": run.get("rewritten_query"),
            "is_complex": bool(run.get("is_complex")),
            "source_count": len(run.get("sources") or []),
        }
        with store.conn() as db:
            db.execute(
                """INSERT OR REPLACE INTO trace_runs(
                id,scope,name,status,session_id,agent_config_version_id,input_summary,output_summary,
                metadata_json,started_at,ended_at,duration_ms
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    trace_id, "chat", "iotrag-agent-run", run.get("status", "completed"),
                    run.get("session_id"), config_id, input_text[:500], output_text[:1000],
                    json.dumps(metadata, ensure_ascii=False), started_at, ended_at, duration,
                ),
            )
            db.execute("DELETE FROM trace_spans WHERE trace_id=?", (trace_id,))
            span_ids = {
                str(step.get("step_id") or sequence): f"{trace_id}_{step.get('step_id') or sequence}"
                for sequence, step in enumerate(run.get("steps") or [], start=1)
            }
            for sequence, step in enumerate(run.get("steps") or [], start=1):
                step_started = step.get("started_at") or started_at
                step_ended = step.get("completed_at")
                step_key = str(step.get("step_id") or sequence)
                parent_key = str(step.get("parent_span_id") or "")
                db.execute(
                    """INSERT INTO trace_spans(
                    id,trace_id,parent_span_id,span_type,name,status,sequence,input_summary,output_summary,
                    metadata_json,started_at,ended_at,duration_ms,error_code
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        span_ids[step_key], trace_id, span_ids.get(parent_key),
                        "tool" if step.get("type") == "tool" else str(step.get("type") or "agent"),
                        str(step.get("title") or step.get("tool") or "agent-step"),
                        step.get("status", "completed"), sequence,
                        str(step.get("input_summary") or step.get("query") or input_text)[:1000],
                        str(step.get("output_summary") or step.get("result") or step.get("error") or output_text)[:1500],
                        json.dumps(step, ensure_ascii=False),
                        step_started, step_ended, _duration_ms(step_started, step_ended),
                        step.get("error_code"),
                    ),
                )
            if config_id:
                bindings = db.execute(
                    "SELECT prompt_key,prompt_version_id FROM config_prompt_bindings WHERE config_version_id=?",
                    (config_id,),
                ).fetchall()
                db.executemany(
                    "INSERT OR REPLACE INTO trace_prompt_bindings VALUES (?,?,?)",
                    [(trace_id, row["prompt_key"], row["prompt_version_id"]) for row in bindings],
                )
        return True
    except Exception:
        return False
