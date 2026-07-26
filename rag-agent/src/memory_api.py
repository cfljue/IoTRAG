from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from config import DEFAULT_USER_ID
from long_term_memory import create_memory, delete_memory, list_memories, update_memory


router = APIRouter(prefix="/api/memories", tags=["long-term-memory"])


class MemoryCreate(BaseModel):
    user_id: str = DEFAULT_USER_ID
    type: str
    content: str = Field(min_length=1, max_length=500)
    expires_at: str | None = None


class MemoryUpdate(BaseModel):
    user_id: str = DEFAULT_USER_ID
    type: str | None = None
    content: str | None = Field(default=None, min_length=1, max_length=500)
    expires_at: str | None = None


@router.get("")
def get_memories(user_id: str = DEFAULT_USER_ID):
    try:
        return {"items": list_memories(user_id)}
    except Exception as exc:
        raise HTTPException(503, f"长期记忆服务不可用：{str(exc)[:160]}") from exc


@router.post("")
def post_memory(body: MemoryCreate):
    try:
        return create_memory(user_id=body.user_id, memory_type=body.type, content=body.content,
                             confirmed=True, expires_at=body.expires_at)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(503, f"长期记忆写入失败：{str(exc)[:160]}") from exc


@router.put("/{memory_id}")
def put_memory(memory_id: str, body: MemoryUpdate):
    try:
        return update_memory(body.user_id, memory_id, content=body.content,
                             memory_type=body.type, expires_at=body.expires_at)
    except KeyError as exc:
        raise HTTPException(404, "长期记忆不存在") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.delete("/{memory_id}")
def remove_memory(memory_id: str, user_id: str = DEFAULT_USER_ID):
    try:
        delete_memory(user_id, memory_id)
        return {"ok": True}
    except KeyError as exc:
        raise HTTPException(404, "长期记忆不存在") from exc
