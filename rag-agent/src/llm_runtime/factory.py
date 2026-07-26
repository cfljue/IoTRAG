"""Runtime factories kept separate from Agent nodes for testability."""

from __future__ import annotations

from llm_runtime.base import LLMRuntime
from llm_runtime.openai_compatible import OpenAICompatibleRuntime


def create_structured_runtime() -> LLMRuntime | None:
    from config import (
        STRUCTURED_GENERATION_ENABLED,
        VLLM_API_KEY,
        VLLM_BASE_URL,
        VLLM_ENABLE_THINKING,
        VLLM_MODEL,
        VLLM_PROFILE,
        VLLM_STRUCTURED_API,
        VLLM_STRUCTURED_BACKEND,
        VLLM_TIMEOUT_SECONDS,
    )

    if not STRUCTURED_GENERATION_ENABLED:
        return None
    return OpenAICompatibleRuntime(
        base_url=VLLM_BASE_URL,
        api_key=VLLM_API_KEY,
        model=VLLM_MODEL,
        provider="vLLM",
        location="GPU",
        profile=VLLM_PROFILE,
        timeout_seconds=VLLM_TIMEOUT_SECONDS,
        structured_backend=VLLM_STRUCTURED_BACKEND,
        structured_api=VLLM_STRUCTURED_API,
        enable_thinking=VLLM_ENABLE_THINKING,
    )


def create_react_runtime(
    local_runtime: LLMRuntime | None = None,
) -> LLMRuntime | None:
    from config import (
        DEEPSEEK_API_KEY,
        DEEPSEEK_BASE_URL,
        DEEPSEEK_MODEL,
        LLM_LOCATION,
        LLM_PROVIDER,
        REACT_LLM_ENABLED,
        REACT_RUNTIME_PROFILE,
        REACT_TIMEOUT_SECONDS,
    )

    if not REACT_LLM_ENABLED:
        return None
    if REACT_RUNTIME_PROFILE == "structured-local":
        return local_runtime
    if not DEEPSEEK_API_KEY:
        return None
    return OpenAICompatibleRuntime(
        base_url=DEEPSEEK_BASE_URL,
        api_key=DEEPSEEK_API_KEY,
        model=DEEPSEEK_MODEL,
        provider=LLM_PROVIDER,
        location=LLM_LOCATION,
        profile=REACT_RUNTIME_PROFILE,
        timeout_seconds=REACT_TIMEOUT_SECONDS,
        structured_backend="json-object+pydantic",
        structured_api="json_object",
    )
