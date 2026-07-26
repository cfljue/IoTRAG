"""Safe, persistable execution trace for a single Agent run."""

from __future__ import annotations

from datetime import datetime, timezone
import threading
from typing import Callable
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentRun:
    """Records observable agent actions without storing model chain-of-thought."""

    def __init__(self, session_id: str, user_query: str):
        self.run_id = f"run_{uuid4().hex}"
        self.session_id = session_id
        self.user_query = user_query
        self.input_summary = user_query[:1000]
        self.output_summary = ""
        self.status = "running"
        self.started_at = utc_now()
        self.completed_at: str | None = None
        self.intent = ""
        self.rewritten_query = ""
        self.is_complex = False
        self.memory = {"summary_used": False, "recent_message_count": 0}
        self.steps: list[dict] = []
        self._sources: dict[str, dict] = {}
        self._listeners: list[Callable[[dict], None]] = []
        self._lock = threading.RLock()

    def add_listener(self, listener: Callable[[dict], None] | None) -> None:
        if listener is not None:
            with self._lock:
                self._listeners.append(listener)

    def _notify(self, event: dict) -> None:
        with self._lock:
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                # Trace delivery must never break a user request.
                pass

    def start_step(self, step_type: str, title: str, *, tool: str = "", **extra) -> str:
        with self._lock:
            step_id = f"step_{len(self.steps) + 1:02d}"
            step = {
                "step_id": step_id,
                "type": step_type,
                "status": "started",
                "title": title,
                "tool": tool,
                "source_count": 0,
                "started_at": utc_now(),
                **extra,
            }
            self.steps.append(step)
            event = dict(step)
        self._notify(event)
        return step_id

    def finish_step(self, step_id: str, *, source_count: int | None = None, **extra) -> None:
        event = None
        with self._lock:
            for step in reversed(self.steps):
                if step["step_id"] != step_id:
                    continue
                step["status"] = "completed"
                step["completed_at"] = utc_now()
                if source_count is not None:
                    step["source_count"] = source_count
                step.update(extra)
                event = dict(step)
                break
        if event is not None:
            self._notify(event)

    def fail_step(self, step_id: str, error: str) -> None:
        event = None
        with self._lock:
            for step in reversed(self.steps):
                if step["step_id"] != step_id:
                    continue
                step["status"] = "failed"
                step["completed_at"] = utc_now()
                step["error"] = error[:300]
                event = dict(step)
                break
        if event is not None:
            self._notify(event)

    def add_sources(self, sources: list[dict], tool: str = "") -> None:
        with self._lock:
            for source in sources:
                key = source.get("chunk_id") or f"{source.get('title', '')}:{source.get('section', '')}:{source.get('source_url', '')}"
                candidate = dict(source)
                tools = set(candidate.pop("tools", []) or [])
                if tool:
                    tools.add(tool)
                existing = self._sources.get(key)
                if existing is None:
                    candidate["tools"] = sorted(tools)
                    self._sources[key] = candidate
                    continue
                existing["tools"] = sorted(set(existing.get("tools", [])) | tools)
                if float(candidate.get("score", 0) or 0) > float(existing.get("score", 0) or 0):
                    candidate["tools"] = existing["tools"]
                    self._sources[key] = candidate

    def sources(self, limit: int = 8) -> list[dict]:
        with self._lock:
            values = [dict(source) for source in self._sources.values()]
        return sorted(values, key=lambda source: float(source.get("score", 0) or 0), reverse=True)[:limit]

    def complete(self) -> None:
        self.status = "completed"
        self.completed_at = utc_now()

    def fail(self, error: str) -> None:
        self.status = "failed"
        self.completed_at = utc_now()
        self.error = error[:300]

    def to_dict(self) -> dict:
        with self._lock:
            steps = [dict(step) for step in self.steps]
        value = {
            "run_id": self.run_id,
            "session_id": self.session_id,
            "user_query": self.user_query,
            "input_summary": self.input_summary,
            "output_summary": self.output_summary,
            "status": self.status,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "intent": self.intent,
            "rewritten_query": self.rewritten_query,
            "is_complex": self.is_complex,
            "memory": self.memory,
            "steps": steps,
            "sources": self.sources(),
        }
        if hasattr(self, "error"):
            value["error"] = self.error
        return value
