"""LangGraph checkpointer factory with explicit Redis failure semantics."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver


def create_checkpointer(
    *,
    backend: str,
    redis_url: str,
    required: bool,
    ttl_minutes: int = 1440,
) -> Any:
    """Create a checkpointer; tests use memory, runtime uses Redis."""
    if backend == "memory":
        return InMemorySaver()
    if backend != "redis":
        raise ValueError(f"不支持的 LangGraph checkpoint backend: {backend}")

    try:
        from langgraph.checkpoint.redis import RedisSaver

        ttl = {"default_ttl": ttl_minutes, "refresh_on_read": True} if ttl_minutes > 0 else None
        saver = RedisSaver(redis_url=redis_url, ttl=ttl)
        saver.setup()
        return saver
    except Exception as exc:
        if required:
            raise RuntimeError(f"Redis LangGraph checkpoint 初始化失败: {exc}") from exc
        return InMemorySaver()
