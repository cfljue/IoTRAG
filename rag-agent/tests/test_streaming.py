import asyncio
import json

import pytest

from agent_trace import AgentRun
from streaming import ThreadedTraceOperation, sse_event, stream_text_chunks


def test_sse_event_preserves_unicode_and_payload():
    event = sse_event("status", {"text": "正在检索", "count": 2})

    lines = event.strip().splitlines()
    assert lines[0] == "event: status"
    assert json.loads(lines[1].removeprefix("data: ")) == {
        "text": "正在检索",
        "count": 2,
    }


def test_stream_text_chunks_rejects_invalid_size():
    async def collect():
        return [item async for item in stream_text_chunks("answer", 0)]

    with pytest.raises(ValueError, match="greater than zero"):
        asyncio.run(collect())


def test_threaded_trace_operation_forwards_steps_and_result():
    run = AgentRun("session", "query")

    def work():
        step_id = run.start_step("retrieve", "检索知识库")
        run.finish_step(step_id, output_summary="召回 2 条候选")
        return {"answer": "done"}

    async def execute():
        operation = ThreadedTraceOperation(run, work)
        steps = [step async for step in operation.stream()]
        return steps, operation.result

    steps, result = asyncio.run(execute())

    assert result == {"answer": "done"}
    assert [step["status"] for step in steps] == ["started", "completed"]
    assert all(step["type"] == "retrieve" for step in steps)


def test_threaded_trace_operation_result_is_unavailable_before_completion():
    operation = ThreadedTraceOperation(AgentRun("session", "query"), lambda: "done")

    with pytest.raises(RuntimeError, match="not completed"):
        _ = operation.result
