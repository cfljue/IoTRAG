"""Reusable primitives for Server-Sent Events and traced blocking operations.

The Agent and retrieval implementations are synchronous because their model and
search clients are synchronous.  This module keeps those calls off FastAPI's
event loop while forwarding trace updates to the client as soon as they occur.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from typing import Any, Generic, TypeVar, cast

from agent_trace import AgentRun

ResultT = TypeVar("ResultT")


def sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize one standards-compatible SSE event."""

    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def stream_text_chunks(text: str, chunk_size: int = 16) -> AsyncIterator[str]:
    """Yield answer text as small SSE delta events without blocking the loop."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    for index in range(0, len(text), chunk_size):
        yield sse_event("delta", {"content": text[index : index + chunk_size]})
        await asyncio.sleep(0)


class ThreadedTraceOperation(Generic[ResultT]):
    """Run synchronous work in a worker thread and expose live Agent trace steps.

    Create one instance per operation, iterate over :meth:`stream`, then read
    :attr:`result`.  Keeping the result on the operation avoids mixing control
    messages into the public trace event protocol.
    """

    def __init__(
        self,
        run: AgentRun,
        operation: Callable[..., ResultT],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        self._run = run
        self._operation = operation
        self._args = args
        self._kwargs = kwargs
        self._result: ResultT | None = None
        self._completed = False

    @property
    def result(self) -> ResultT:
        if not self._completed:
            raise RuntimeError("operation has not completed")
        return cast(ResultT, self._result)

    async def stream(self) -> AsyncIterator[dict[str, Any]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._run.add_listener(
            lambda step: loop.call_soon_threadsafe(queue.put_nowait, step)
        )
        task = asyncio.create_task(
            asyncio.to_thread(self._operation, *self._args, **self._kwargs)
        )

        while not task.done():
            try:
                yield await asyncio.wait_for(queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue

        self._result = await task
        self._completed = True

        # Give callbacks scheduled by the worker's final trace notification one
        # event-loop turn to reach the queue before it is drained.
        await asyncio.sleep(0)
        while not queue.empty():
            yield queue.get_nowait()
