"""Serializable LangGraph state for the IoTDA diagnostic workflow."""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class DiagnosticState(TypedDict, total=False):
    run_id: str
    session_id: str
    user_id: str | None
    user_query: str
    rewritten_query: str
    task_type: str
    knowledge_domain: str
    route_confidence: float
    is_complex: bool
    required_capabilities: list[str]
    entities: dict[str, Any]
    required_params: list[str]
    missing_params: list[str]
    pending_form: dict[str, Any] | None
    plan: list[dict[str, Any]]
    supplementary_capabilities: list[str]
    supplementary_calls: list[dict[str, Any]]
    react_decision: dict[str, Any] | None
    react_elapsed_ms: int
    rag_evidence: Annotated[list[dict[str, Any]], operator.add]
    live_evidence: Annotated[list[dict[str, Any]], operator.add]
    tool_calls: Annotated[list[dict[str, Any]], operator.add]
    tool_errors: Annotated[list[dict[str, Any]], operator.add]
    answer: str
    sources: Annotated[list[dict[str, Any]], operator.add]
    diagnosis: dict[str, Any] | None
    safety_decision: dict[str, Any] | None
    trace: Annotated[list[dict[str, Any]], operator.add]
    retry_count: int
    status: str
