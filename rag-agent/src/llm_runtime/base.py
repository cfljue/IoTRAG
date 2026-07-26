"""Stable LLM runtime contracts.

The contract deliberately records observable execution metadata, not private
chain-of-thought. Agent nodes may persist the metadata safely in Trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class RuntimeInfo:
    runtime: str
    provider: str
    model: str
    location: str
    profile: str
    structured_backend: str = ""

    def to_trace(self) -> dict[str, str]:
        return {
            "llm_runtime": self.runtime,
            "llm_provider": self.provider,
            "llm_model": self.model,
            "llm_location": self.location,
            "llm_profile": self.profile,
            "structured_backend": self.structured_backend,
        }


@dataclass
class LLMCompletion:
    content: str
    finish_reason: str = ""
    duration_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_metadata: dict[str, Any] = field(default_factory=dict)


class LLMRuntime(Protocol):
    @property
    def info(self) -> RuntimeInfo:
        ...

    def complete_json(
        self,
        *,
        messages: list[dict[str, str]],
        json_schema: dict[str, Any],
        max_tokens: int,
        temperature: float = 0.0,
    ) -> LLMCompletion:
        ...

    def health(self) -> dict[str, Any]:
        ...
