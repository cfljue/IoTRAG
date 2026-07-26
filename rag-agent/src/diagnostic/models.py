"""Stable contracts shared by diagnostic graph nodes, tools and providers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


TaskType = Literal["knowledge", "resource_query", "diagnosis", "action"]
KnowledgeDomain = Literal["API", "Guide", "FAQ", "Concept", "Mixed"]
ToolErrorCode = Literal[
    "INVALID_ARGUMENT",
    "DEVICE_NOT_FOUND",
    "PERMISSION_DENIED",
    "RATE_LIMITED",
    "UPSTREAM_TIMEOUT",
    "UPSTREAM_UNAVAILABLE",
    "INTERNAL_ERROR",
]


class RouteDecision(BaseModel):
    """Structured output of the first-layer Agent router."""

    task_type: TaskType
    knowledge_domain: KnowledgeDomain = "Mixed"
    rewritten_query: str = Field(min_length=1)
    is_complex: bool = False
    required_capabilities: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class QueryDevicesInput(BaseModel):
    """Search filters for read-only device discovery."""

    product_key: str | None = Field(default=None, description="阿里云物联网平台产品 ProductKey")
    device_name: str | None = Field(default=None, description="设备名称，支持精确或模糊匹配")
    status: Literal["online", "offline", "inactive"] | None = Field(
        default=None, description="设备在线状态"
    )
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)


class DeviceRefInput(BaseModel):
    """A unique-enough device reference used by read-only diagnostic tools."""

    device_name: str | None = Field(default=None, description="设备名称")
    device_id: str | None = Field(default=None, description="平台设备 ID")
    product_key: str | None = Field(default=None, description="产品 ProductKey")

    @model_validator(mode="after")
    def validate_device_reference(self):
        if not self.device_name and not self.device_id:
            raise ValueError("device_name 或 device_id 至少提供一个")
        return self


class DeviceTimelineInput(DeviceRefInput):
    """Device reference plus an optional observation time range."""

    start_time: datetime | None = Field(default=None, description="查询开始时间，ISO 8601")
    end_time: datetime | None = Field(default=None, description="查询结束时间，ISO 8601")

    @model_validator(mode="after")
    def validate_time_range(self):
        if self.start_time and self.end_time and self.start_time > self.end_time:
            raise ValueError("start_time 不能晚于 end_time")
        return self


class DeviceLogsInput(DeviceTimelineInput):
    """Filters for device connection, authentication and message logs."""

    level: Literal["debug", "info", "warning", "error"] | None = None
    keyword: str | None = Field(default=None, max_length=100)
    limit: int = Field(default=50, ge=1, le=200)


class ProductInput(BaseModel):
    """A product reference for read-only product lookup."""

    product_key: str | None = Field(default=None, description="产品 ProductKey")
    product_name: str | None = Field(default=None, description="产品名称")

    @model_validator(mode="after")
    def validate_product_reference(self):
        if not self.product_key and not self.product_name:
            raise ValueError("product_key 或 product_name 至少提供一个")
        return self


class KnowledgeSearchInput(BaseModel):
    """Input contract for the existing Elasticsearch RAG capability."""

    query: str = Field(min_length=1, description="完整、无歧义的知识检索问题")
    domain: KnowledgeDomain = "Mixed"
    top_k: int = Field(default=5, ge=1, le=10)


class HumanInputField(BaseModel):
    name: str
    label: str
    type: Literal["text", "select"] = "text"
    required: bool = True
    placeholder: str = ""
    options: list[dict[str, str]] = Field(default_factory=list)


class PendingForm(BaseModel):
    form_id: str = Field(default_factory=lambda: f"form_{uuid4().hex}")
    title: str
    description: str
    fields: list[HumanInputField]


class ToolError(BaseModel):
    code: ToolErrorCode
    message: str
    retryable: bool = False


class Evidence(BaseModel):
    evidence_id: str = Field(default_factory=lambda: f"ev_{uuid4().hex}")
    type: Literal["knowledge", "live_data", "memory"]
    source: str
    title: str
    content_summary: str
    observed_at: datetime = Field(default_factory=utc_now)
    relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    freshness: Literal["realtime", "static"]
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Provider-neutral, serializable tool result envelope."""

    ok: bool
    tool_call_id: str = Field(default_factory=lambda: f"tool_{uuid4().hex}")
    tool: str
    observed_at: datetime = Field(default_factory=utc_now)
    duration_ms: int = Field(default=0, ge=0)
    provider: str
    data: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    error: ToolError | None = None

    @model_validator(mode="after")
    def validate_result(self):
        if self.ok and self.error is not None:
            raise ValueError("成功结果不能包含 error")
        if not self.ok and self.error is None:
            raise ValueError("失败结果必须包含 error")
        return self


class DiagnosticFinding(BaseModel):
    title: str
    detail: str
    evidence_ids: list[str] = Field(min_length=1)


class PossibleCause(BaseModel):
    cause: str
    probability: Literal["high", "medium", "low"]
    evidence_ids: list[str] = Field(min_length=1)


class RecommendedAction(BaseModel):
    priority: int = Field(ge=1)
    action: str
    risk: Literal["low", "medium", "high"]
    requires_approval: bool = False


class DiagnosticReport(BaseModel):
    summary: str
    severity: Literal["info", "low", "medium", "high", "critical"]
    confidence: float = Field(ge=0.0, le=1.0)
    device: dict[str, Any] = Field(default_factory=dict)
    findings: list[DiagnosticFinding] = Field(default_factory=list)
    possible_causes: list[PossibleCause] = Field(default_factory=list)
    recommended_actions: list[RecommendedAction] = Field(default_factory=list)
    missing_data: list[str] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
