from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator

from lab.store import store

_config_id: ContextVar[str | None] = ContextVar("iotrag_lab_config_id", default=None)


@contextmanager
def use_config(config_version_id: str) -> Iterator[None]:
    token = _config_id.set(config_version_id)
    try: yield
    finally: _config_id.reset(token)


def active_config_id(alias: str = "production") -> str | None:
    if value := _config_id.get(): return value
    row = store.one("SELECT config_version_id FROM config_aliases WHERE alias=?", (alias,))
    return row["config_version_id"] if row else None


def resolve_prompt(prompt_key: str, fallback: str) -> tuple[str, str | None]:
    config_id = active_config_id()
    if not config_id: return fallback, None
    row = store.one("""
      SELECT pv.id, pv.template FROM config_prompt_bindings b
      JOIN prompt_versions pv ON pv.id=b.prompt_version_id
      WHERE b.config_version_id=? AND b.prompt_key=?
    """, (config_id, prompt_key))
    return (row["template"], row["id"]) if row else (fallback, None)
