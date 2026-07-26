"""OpenAI-compatible runtime supporting vLLM structured outputs."""

from __future__ import annotations

from time import perf_counter
from typing import Any

from openai import OpenAI

from llm_runtime.base import LLMCompletion, RuntimeInfo


class OpenAICompatibleRuntime:
    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        provider: str,
        location: str,
        profile: str,
        timeout_seconds: float = 30.0,
        structured_backend: str = "outlines",
        structured_api: str = "structured_outputs",
        enable_thinking: bool = False,
        client: Any | None = None,
    ):
        self._info = RuntimeInfo(
            runtime="openai-compatible",
            provider=provider,
            model=model,
            location=location,
            profile=profile,
            structured_backend=structured_backend,
        )
        self._client = client or OpenAI(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            timeout=timeout_seconds,
            max_retries=0,
        )
        self._enable_thinking = enable_thinking
        self._structured_api = structured_api

    @property
    def info(self) -> RuntimeInfo:
        return self._info

    def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMCompletion:
        started = perf_counter()
        if self._structured_api == "guided_json":
            structured_body = {
                "guided_json": json_schema,
                "guided_decoding_backend": self._info.structured_backend,
            }
        elif self._structured_api == "json_object":
            structured_body = {}
        else:
            structured_body = {"structured_outputs": {"json": json_schema}}
        request: dict[str, Any] = {
            "model": self._info.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self._structured_api == "json_object":
            request["response_format"] = {"type": "json_object"}
        elif self._structured_api != "prompt_only":
            request["extra_body"] = {
                **structured_body,
                "chat_template_kwargs": {"enable_thinking": self._enable_thinking},
            }
        response = self._client.chat.completions.create(
            **request,
        )
        choice = response.choices[0]
        usage = getattr(response, "usage", None)
        return LLMCompletion(
            content=choice.message.content or "",
            finish_reason=str(choice.finish_reason or ""),
            duration_ms=max(0, int((perf_counter() - started) * 1000)),
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            raw_metadata={"response_id": str(getattr(response, "id", "") or "")},
        )

    def health(self) -> dict[str, Any]:
        started = perf_counter()
        try:
            models = self._client.models.list()
            model_ids = [str(item.id) for item in getattr(models, "data", [])]
            return {
                "status": "healthy" if self._info.model in model_ids or model_ids else "degraded",
                "models": model_ids,
                "duration_ms": max(0, int((perf_counter() - started) * 1000)),
                **self._info.to_trace(),
            }
        except Exception as exc:
            return {
                "status": "unavailable",
                "error": str(exc)[:300],
                "duration_ms": max(0, int((perf_counter() - started) * 1000)),
                **self._info.to_trace(),
            }
