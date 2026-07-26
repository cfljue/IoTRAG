"""Redis-backed session message store with a local-file compatibility fallback."""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any

from config import (
    REDIS_ENABLED,
    REDIS_REQUIRED,
    REDIS_SESSION_TTL,
    REDIS_URL,
    REDIS_KEY_PREFIX,
)

try:
    import redis
except ImportError:  # pragma: no cover - dependency is declared in requirements.txt
    redis = None


_client = None


def _get_client():
    """Create the Redis client lazily so importing the app remains cheap."""
    global _client
    if not REDIS_ENABLED:
        return None
    if redis is None:
        if REDIS_REQUIRED:
            raise RuntimeError("Redis enabled but the 'redis' package is not installed")
        return None
    if _client is None:
        _client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    return _client


def _key(session_id: str) -> str:
    return f"{REDIS_KEY_PREFIX}:session:{session_id}:messages"


def _summary_key(session_id: str) -> str:
    return f"{REDIS_KEY_PREFIX}:session:{session_id}:summary"


def _runs_key(session_id: str) -> str:
    return f"{REDIS_KEY_PREFIX}:session:{session_id}:runs"


def _meta_key(session_id: str) -> str:
    return f"{REDIS_KEY_PREFIX}:session:{session_id}:meta"


def _session_updates_key() -> str:
    return f"{REDIS_KEY_PREFIX}:sessions:updated"


def _run_key(run_id: str) -> str:
    return f"{REDIS_KEY_PREFIX}:run:{run_id}"


def redis_health() -> dict[str, Any]:
    """Return a small readiness payload for health endpoints and startup diagnostics."""
    client = _get_client()
    if client is None:
        return {"enabled": False, "ok": False, "detail": "disabled"}
    try:
        client.ping()
        return {"enabled": True, "ok": True, "url": REDIS_URL}
    except Exception as exc:
        if REDIS_REQUIRED:
            raise RuntimeError(f"Redis is required but unavailable: {exc}") from exc
        return {"enabled": True, "ok": False, "detail": str(exc)}


def load_messages(session_id: str) -> list[dict] | None:
    """Return Redis messages; None means the key is unavailable or does not exist."""
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(_key(session_id))
    except Exception:
        if REDIS_REQUIRED:
            raise
        return None
    if raw is None:
        return None
    try:
        value = json.loads(raw)
        return value if isinstance(value, list) else []
    except json.JSONDecodeError:
        return []


def save_messages(session_id: str, messages: list[dict]) -> bool:
    client = _get_client()
    if client is None:
        if REDIS_REQUIRED:
            raise RuntimeError("Redis is required but not configured")
        return False
    try:
        kwargs = {"ex": REDIS_SESSION_TTL} if REDIS_SESSION_TTL > 0 else {}
        pipe = client.pipeline()
        pipe.set(_key(session_id), json.dumps(messages, ensure_ascii=False), **kwargs)
        pipe.zadd(_session_updates_key(), {session_id: time.time()})
        pipe.execute()
        return True
    except Exception:
        if REDIS_REQUIRED:
            raise
        return False


def save_session_meta(session_id: str, title: str) -> bool:
    """Persist mutable display metadata separately from the immutable ID."""
    client = _get_client()
    if client is None:
        return False
    try:
        payload = {"session_id": session_id, "title": title.strip()[:60] or "新对话"}
        kwargs = {"ex": REDIS_SESSION_TTL} if REDIS_SESSION_TTL > 0 else {}
        client.set(_meta_key(session_id), json.dumps(payload, ensure_ascii=False), **kwargs)
        return True
    except Exception:
        if REDIS_REQUIRED:
            raise
        return False


def load_session_meta(session_id: str) -> dict[str, str] | None:
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(_meta_key(session_id))
        value = json.loads(raw) if raw else None
        return value if isinstance(value, dict) else None
    except Exception:
        if REDIS_REQUIRED:
            raise
        return None


def delete_messages(session_id: str) -> None:
    client = _get_client()
    if client is None:
        return
    try:
        run_ids = client.zrange(_runs_key(session_id), 0, -1)
        pipe = client.pipeline()
        pipe.delete(_key(session_id), _summary_key(session_id), _runs_key(session_id), _meta_key(session_id))
        pipe.zrem(_session_updates_key(), session_id)
        if run_ids:
            pipe.delete(*[_run_key(run_id) for run_id in run_ids])
        pipe.execute()
    except Exception:
        if REDIS_REQUIRED:
            raise


def save_run(run: dict) -> bool:
    """Persist a safe Agent execution trace and index it by session/time."""
    client = _get_client()
    if client is None:
        return False
    try:
        run_id = run["run_id"]
        session_id = run["session_id"]
        kwargs = {"ex": REDIS_SESSION_TTL} if REDIS_SESSION_TTL > 0 else {}
        pipe = client.pipeline()
        pipe.set(_run_key(run_id), json.dumps(run, ensure_ascii=False), **kwargs)
        pipe.zadd(_runs_key(session_id), {run_id: time.time()})
        if REDIS_SESSION_TTL > 0:
            pipe.expire(_runs_key(session_id), REDIS_SESSION_TTL)
        pipe.execute()
        return True
    except Exception:
        if REDIS_REQUIRED:
            raise
        return False


def get_run(run_id: str) -> dict | None:
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(_run_key(run_id))
        return json.loads(raw) if raw else None
    except Exception:
        if REDIS_REQUIRED:
            raise
        return None


def list_runs(session_id: str, limit: int = 20) -> list[dict]:
    client = _get_client()
    if client is None:
        return []
    try:
        run_ids = client.zrevrange(_runs_key(session_id), 0, max(limit - 1, 0))
        return [run for run_id in run_ids if (run := get_run(run_id)) is not None]
    except Exception:
        if REDIS_REQUIRED:
            raise
        return []


def load_summary(session_id: str) -> dict | None:
    client = _get_client()
    if client is None:
        return None
    try:
        raw = client.get(_summary_key(session_id))
        return json.loads(raw) if raw else None
    except Exception:
        if REDIS_REQUIRED:
            raise
        return None


def save_summary(session_id: str, summary: dict) -> bool:
    client = _get_client()
    if client is None:
        return False
    try:
        kwargs = {"ex": REDIS_SESSION_TTL} if REDIS_SESSION_TTL > 0 else {}
        client.set(_summary_key(session_id), json.dumps(summary, ensure_ascii=False), **kwargs)
        return True
    except Exception:
        if REDIS_REQUIRED:
            raise
        return False


def rename_messages(old_session_id: str, new_session_id: str) -> None:
    if old_session_id == new_session_id:
        return
    client = _get_client()
    if client is None:
        return
    try:
        # Capture the run index before moving anything.  Calling
        # delete_messages here would also delete summaries and run payloads.
        messages = load_messages(old_session_id)
        run_ids = client.zrange(_runs_key(old_session_id), 0, -1)
        if messages is not None:
            save_messages(new_session_id, messages)
            client.delete(_key(old_session_id))
            client.zrem(_session_updates_key(), old_session_id)
        for old_key, new_key in [
            (_summary_key(old_session_id), _summary_key(new_session_id)),
            (_runs_key(old_session_id), _runs_key(new_session_id)),
            (_meta_key(old_session_id), _meta_key(new_session_id)),
        ]:
            if client.exists(old_key):
                client.rename(old_key, new_key)
        for run_id in run_ids:
            raw = client.get(_run_key(run_id))
            if not raw:
                continue
            run = json.loads(raw)
            run["session_id"] = new_session_id
            ttl = client.ttl(_run_key(run_id))
            kwargs = {"ex": ttl} if ttl > 0 else {}
            client.set(_run_key(run_id), json.dumps(run, ensure_ascii=False), **kwargs)
    except Exception:
        if REDIS_REQUIRED:
            raise


def list_sessions() -> list[str]:
    return [session_id for session_id, _updated_at in list_sessions_with_updated_at()]


def list_sessions_with_updated_at() -> list[tuple[str, float]]:
    """List Redis sessions newest-first, backfilling legacy sessions from messages."""
    client = _get_client()
    if client is None:
        return []
    prefix = f"{REDIS_KEY_PREFIX}:session:"
    try:
        indexed_updates = {
            str(session_id): float(updated_at)
            for session_id, updated_at in client.zrevrange(
                _session_updates_key(), 0, -1, withscores=True
            )
        }
        updates: dict[str, float] = {}
        for key in client.scan_iter(match=f"{prefix}*:messages"):
            session_id = key[len(prefix):-len(":messages")]
            if session_id in indexed_updates:
                updates[session_id] = indexed_updates[session_id]
                continue
            updated_at = 0.0
            raw = client.get(key)
            if raw:
                try:
                    messages = json.loads(raw)
                    timestamp = messages[-1].get("created_at") if messages else None
                    if timestamp:
                        updated_at = datetime.fromisoformat(timestamp).timestamp()
                except (json.JSONDecodeError, TypeError, ValueError, AttributeError):
                    pass
            updates[session_id] = updated_at
        return sorted(updates.items(), key=lambda item: (-item[1], item[0]))
    except Exception:
        if REDIS_REQUIRED:
            raise
        return []


def serialize_messages(messages) -> list[dict]:
    result = []
    for message in messages:
        role = getattr(message.role, "value", str(message.role)).lower()
        if role.startswith("messagerole."):
            role = role.split(".", 1)[1]
        result.append({"role": role, "content": str(message.content or "")})
    return result
