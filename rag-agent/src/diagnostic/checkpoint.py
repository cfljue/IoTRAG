"""LangGraph checkpointer factory — Redis 主存储 + SQLite 兜底持久化。

Redis 正常时双写（Redis + SQLite），Redis 不可用时自动从 SQLite 恢复。
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

from uuid import uuid4

from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from config import LAB_DB_PATH


_serde = JsonPlusSerializer()


def _new_checkpoint_id() -> str:
    return uuid4().hex

# ── SQLite 持久化 ──────────────────────────────────────────────

@contextmanager
def _cp_conn() -> Iterator[sqlite3.Connection]:
    db = sqlite3.connect(LAB_DB_PATH, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA busy_timeout=5000")
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _save_checkpoint_to_sqlite(
    thread_id: str,
    checkpoint_ns: str,
    checkpoint_id: str,
    parent_checkpoint_id: Optional[str],
    checkpoint: Checkpoint,
    metadata: CheckpointMetadata,
) -> None:
    cp_json = _serde.dumps_typed(checkpoint)
    meta_json = json.dumps(metadata or {}, ensure_ascii=False)
    with _cp_conn() as db:
        db.execute(
            """INSERT OR REPLACE INTO langgraph_checkpoints
               (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                checkpoint_json, metadata_json, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
             cp_json, meta_json, _now()),
        )


def _save_writes_to_sqlite(
    thread_id: str,
    checkpoint_ns: str,
    checkpoint_id: str,
    task_id: str,
    task_path: str,
    writes: Any,
) -> None:
    with _cp_conn() as db:
        db.execute(
            """INSERT OR REPLACE INTO langgraph_checkpoint_writes
               (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
                writes_json, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path,
             _serde.dumps_typed(writes), _now()),
        )


def _load_checkpoint_from_sqlite(
    thread_id: str, checkpoint_ns: str, checkpoint_id: str
) -> Optional[CheckpointTuple]:
    with _cp_conn() as db:
        row = db.execute(
            """SELECT * FROM langgraph_checkpoints
               WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=?
               ORDER BY created_at DESC LIMIT 1""",
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchone()
    if not row:
        return None
    checkpoint = _serde.loads_typed(row["checkpoint_json"])
    metadata = json.loads(row["metadata_json"]) if row["metadata_json"] else {}
    parent_config = None
    if row["parent_checkpoint_id"]:
        parent_config = {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": row["parent_checkpoint_id"],
            }
        }
    return CheckpointTuple(
        config={
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint_id,
            }
        },
        checkpoint=checkpoint,
        metadata=metadata,
        parent_config=parent_config,
    )


def _load_writes_from_sqlite(
    thread_id: str, checkpoint_ns: str, checkpoint_id: str, task_id: str
) -> Optional[Any]:
    with _cp_conn() as db:
        row = db.execute(
            """SELECT writes_json FROM langgraph_checkpoint_writes
               WHERE thread_id=? AND checkpoint_ns=? AND checkpoint_id=? AND task_id=?""",
            (thread_id, checkpoint_ns, checkpoint_id, task_id),
        ).fetchone()
    return _serde.loads_typed(row["writes_json"]) if row else None


def _latest_checkpoint_from_sqlite(
    thread_id: str, checkpoint_ns: str
) -> Optional[CheckpointTuple]:
    with _cp_conn() as db:
        row = db.execute(
            """SELECT * FROM langgraph_checkpoints
               WHERE thread_id=? AND checkpoint_ns=?
               ORDER BY created_at DESC LIMIT 1""",
            (thread_id, checkpoint_ns),
        ).fetchone()
    if not row:
        return None
    return _load_checkpoint_from_sqlite(
        thread_id, checkpoint_ns, row["checkpoint_id"]
    )


def _list_checkpoints_from_sqlite(
    thread_id: str, checkpoint_ns: str, *, limit: Optional[int] = None
) -> list[CheckpointTuple]:
    with _cp_conn() as db:
        sql = """SELECT checkpoint_id FROM langgraph_checkpoints
                 WHERE thread_id=? AND checkpoint_ns=?
                 ORDER BY created_at DESC"""
        params = (thread_id, checkpoint_ns)
        if limit:
            sql += " LIMIT ?"
            params = (thread_id, checkpoint_ns, limit)
        rows = db.execute(sql, params).fetchall()
    return [
        tup
        for row in rows
        if (tup := _load_checkpoint_from_sqlite(
            thread_id, checkpoint_ns, row["checkpoint_id"]
        ))
    ]


# ── 双写 Saver ─────────────────────────────────────────────────

class DualWriteSaver:
    """Redis 主存储 + SQLite 持久化兜底。

    - put / put_writes：先写 Redis，再同步写 SQLite
    - get_tuple：查 Redis，miss 则查 SQLite 自动恢复
    - list：优先 Redis，Redis 失败则查 SQLite

    任一后端写入失败不影响另一端；Redis 完全不可用时自动降级到 SQLite 只读恢复。
    """

    def __init__(self, redis_saver: Any) -> None:
        self._redis = redis_saver
        self._redis_ok = redis_saver is not None

    # ── delegate to Redis ──

    def get_tuple(self, config: dict) -> Optional[CheckpointTuple]:
        if self._redis_ok and self._redis is not None:
            try:
                return self._redis.get_tuple(config)
            except Exception:
                self._redis_ok = False
        # fallback to SQLite
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"].get("checkpoint_id")
        if checkpoint_id:
            return _load_checkpoint_from_sqlite(thread_id, checkpoint_ns, checkpoint_id)
        return _latest_checkpoint_from_sqlite(thread_id, checkpoint_ns)

    def put(
        self,
        config: dict,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: dict,
    ) -> dict:
        result = config
        if self._redis_ok and self._redis is not None:
            try:
                result = self._redis.put(config, checkpoint, metadata, new_versions)
            except Exception:
                self._redis_ok = False

        # normalize: LangGraph wraps config in {"configurable": ...}
        cfg = result.get("configurable", result) if isinstance(result, dict) else config.get("configurable", config)
        thread_id = cfg.get("thread_id", "")
        checkpoint_ns = cfg.get("checkpoint_ns", "")
        checkpoint_id = cfg.get("checkpoint_id") or _new_checkpoint_id()
        parent_id = cfg.get("parent_checkpoint_id")

        # ensure result is well-formed for the caller
        result = {"configurable": {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns, "checkpoint_id": checkpoint_id}}
        if parent_id:
            result["configurable"]["parent_checkpoint_id"] = parent_id
        try:
            _save_checkpoint_to_sqlite(
                thread_id, checkpoint_ns, checkpoint_id, parent_id,
                checkpoint, metadata,
            )
        except Exception:
            pass  # SQLite write failure is non-fatal
        return result

    def put_writes(
        self, config: dict, writes: Any, task_id: str, task_path: str = ""
    ) -> None:
        if self._redis_ok and self._redis is not None:
            try:
                return self._redis.put_writes(config, writes, task_id, task_path)
            except Exception:
                self._redis_ok = False
        # always write to SQLite
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]
        try:
            _save_writes_to_sqlite(
                thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, writes,
            )
        except Exception:
            pass

    def list(
        self,
        config: dict,
        *,
        filter: Optional[dict] = None,
        before: Optional[dict] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        if self._redis_ok and self._redis is not None:
            try:
                yield from self._redis.list(config, filter=filter, before=before, limit=limit)
                return
            except Exception:
                self._redis_ok = False
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        for tup in _list_checkpoints_from_sqlite(thread_id, checkpoint_ns, limit=limit):
            yield tup

    def get(self, config: dict) -> Optional[CheckpointTuple]:
        """Alias for get_tuple."""
        return self.get_tuple(config)


# ── Factory ────────────────────────────────────────────────────

def create_checkpointer(
    *,
    backend: str,
    redis_url: str,
    required: bool,
    ttl_minutes: int = 1440,
) -> Any:
    """Create a checkpointer.

    backend=memory  → InMemorySaver (tests)
    backend=redis   → DualWriteSaver(RedisSaver) + SQLite 兜底持久化
    """
    if backend == "memory":
        return InMemorySaver()
    if backend != "redis":
        raise ValueError(f"不支持的 LangGraph checkpoint backend: {backend}")

    try:
        from langgraph.checkpoint.redis import RedisSaver

        ttl = {"default_ttl": ttl_minutes, "refresh_on_read": True} if ttl_minutes > 0 else None
        redis_saver = RedisSaver(redis_url=redis_url, ttl=ttl)
        redis_saver.setup()
        return DualWriteSaver(redis_saver)
    except Exception as exc:
        if required:
            raise RuntimeError(f"Redis LangGraph checkpoint 初始化失败: {exc}") from exc
        # Redis 完全不可用时，退回到裸 SQLite（只读恢复模式）
        return DualWriteSaver(None)  # type: ignore[arg-type]
