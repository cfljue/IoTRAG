import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_runtime.openai_compatible import OpenAICompatibleRuntime


class FakeCompletions:
    def __init__(self):
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            id="response-1",
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='{"summary":"ok"}'),
                    finish_reason="stop",
                )
            ],
            usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7),
        )


class FakeClient:
    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)
        self.models = SimpleNamespace(
            list=lambda: SimpleNamespace(
                data=[SimpleNamespace(id="qwen3-structured")]
            )
        )


def test_vllm_runtime_uses_current_structured_outputs_contract():
    client = FakeClient()
    runtime = OpenAICompatibleRuntime(
        base_url="http://vllm:8000/v1",
        api_key="local",
        model="qwen3-structured",
        provider="vLLM",
        location="GPU",
        profile="structured-local",
        client=client,
    )

    result = runtime.complete_json(
        messages=[{"role": "user", "content": "test"}],
        json_schema={"type": "object"},
        max_tokens=100,
    )

    assert result.content == '{"summary":"ok"}'
    assert result.prompt_tokens == 11
    assert client.completions.kwargs["extra_body"] == {
        "structured_outputs": {"json": {"type": "object"}},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    assert runtime.info.location == "GPU"
    assert runtime.health()["status"] == "healthy"


def test_vllm_runtime_can_use_legacy_guided_json_contract():
    client = FakeClient()
    runtime = OpenAICompatibleRuntime(
        base_url="http://vllm:8000/v1",
        api_key="local",
        model="qwen3-structured",
        provider="vLLM",
        location="GPU",
        profile="structured-local",
        structured_api="guided_json",
        client=client,
    )

    runtime.complete_json(
        messages=[{"role": "user", "content": "test"}],
        json_schema={"type": "object"},
        max_tokens=100,
    )

    assert client.completions.kwargs["extra_body"]["guided_json"] == {
        "type": "object"
    }
    assert (
        client.completions.kwargs["extra_body"]["guided_decoding_backend"]
        == "outlines"
    )


def test_openai_runtime_can_request_json_object_for_api_planner():
    client = FakeClient()
    runtime = OpenAICompatibleRuntime(
        base_url="https://api.example.test",
        api_key="test",
        model="planner-model",
        provider="DeepSeek",
        location="API",
        profile="react-api",
        structured_backend="json-object+pydantic",
        structured_api="json_object",
        client=client,
    )

    runtime.complete_json(
        messages=[{"role": "user", "content": "return json"}],
        json_schema={"type": "object"},
        max_tokens=100,
    )

    assert client.completions.kwargs["response_format"] == {"type": "json_object"}
    assert "extra_body" not in client.completions.kwargs
    assert runtime.info.location == "API"


def test_vllm_runtime_prompt_only_avoids_outlines_json_object_crash():
    client = FakeClient()
    runtime = OpenAICompatibleRuntime(
        base_url="http://vllm:8000/v1",
        api_key="local",
        model="qwen3-structured",
        provider="vLLM",
        location="GPU",
        profile="structured-baseline",
        structured_backend="prompt+pydantic",
        structured_api="prompt_only",
        client=client,
    )

    runtime.complete_json(
        messages=[{"role": "user", "content": "return json"}],
        json_schema={"type": "object"},
        max_tokens=100,
    )

    assert "response_format" not in client.completions.kwargs
    assert "extra_body" not in client.completions.kwargs
