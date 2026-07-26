"""LangChain @tool adapters exposing read-only IoTDA capabilities."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.tools import BaseTool, tool

from diagnostic.models import (
    DeviceLogsInput,
    DeviceRefInput,
    DeviceTimelineInput,
    KnowledgeSearchInput,
    ProductInput,
    QueryDevicesInput,
    ToolResult,
)
from diagnostic.providers.base import IoTDAProvider


KnowledgeSearch = Callable[[KnowledgeSearchInput], ToolResult | Awaitable[ToolResult]]


def _json_result(result: ToolResult) -> dict[str, Any]:
    return result.model_dump(mode="json")


async def _resolve(value: ToolResult | Awaitable[ToolResult]) -> ToolResult:
    if isinstance(value, ToolResult):
        return value
    return await value


def build_diagnostic_tools(
    provider: IoTDAProvider,
    knowledge_search: KnowledgeSearch | None = None,
) -> list[BaseTool]:
    """Build a provider-bound tool registry without global mutable state."""

    @tool(args_schema=QueryDevicesInput)
    async def query_devices(
        product_key: str | None = None,
        device_name: str | None = None,
        status: str | None = None,
        page: int = 1,
        page_size: int = 20,
    ) -> dict[str, Any]:
        """只读搜索阿里云物联网平台设备。用于设备定位或列表查询，不修改设备。"""
        request = QueryDevicesInput(
            product_key=product_key,
            device_name=device_name,
            status=status,
            page=page,
            page_size=page_size,
        )
        return _json_result(await provider.query_devices(request))

    @tool(args_schema=DeviceRefInput)
    async def query_device_detail(
        device_name: str | None = None,
        device_id: str | None = None,
        product_key: str | None = None,
    ) -> dict[str, Any]:
        """只读查询设备基础信息、激活状态、在线状态和最后上线时间。"""
        request = DeviceRefInput(
            device_name=device_name, device_id=device_id, product_key=product_key
        )
        return _json_result(await provider.query_device_detail(request))

    @tool(args_schema=DeviceRefInput)
    async def query_device_shadow(
        device_name: str | None = None,
        device_id: str | None = None,
        product_key: str | None = None,
    ) -> dict[str, Any]:
        """只读查询设备影子的 desired/reported 状态。仅在已确定目标设备时调用。"""
        request = DeviceRefInput(
            device_name=device_name, device_id=device_id, product_key=product_key
        )
        return _json_result(await provider.query_device_shadow(request))

    @tool(args_schema=DeviceTimelineInput)
    async def query_device_events(
        device_name: str | None = None,
        device_id: str | None = None,
        product_key: str | None = None,
        start_time=None,
        end_time=None,
    ) -> dict[str, Any]:
        """只读查询设备上下线、告警和属性变化事件，用于定位故障时间线。"""
        request = DeviceTimelineInput(
            device_name=device_name,
            device_id=device_id,
            product_key=product_key,
            start_time=start_time,
            end_time=end_time,
        )
        return _json_result(await provider.query_device_events(request))

    @tool(args_schema=DeviceLogsInput)
    async def query_device_logs(
        device_name: str | None = None,
        device_id: str | None = None,
        product_key: str | None = None,
        start_time=None,
        end_time=None,
        level: str | None = None,
        keyword: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """只读查询设备连接、认证、消息和规则日志。日志错误不能直接等同于根因。"""
        request = DeviceLogsInput(
            device_name=device_name,
            device_id=device_id,
            product_key=product_key,
            start_time=start_time,
            end_time=end_time,
            level=level,
            keyword=keyword,
            limit=limit,
        )
        return _json_result(await provider.query_device_logs(request))

    @tool(args_schema=ProductInput)
    async def query_product(
        product_key: str | None = None,
        product_name: str | None = None,
    ) -> dict[str, Any]:
        """只读查询阿里云物联网平台产品、节点类型和认证方式。"""
        request = ProductInput(product_key=product_key, product_name=product_name)
        return _json_result(await provider.query_product(request))

    tools: list[BaseTool] = [
        query_devices,
        query_device_detail,
        query_device_shadow,
        query_device_events,
        query_device_logs,
        query_product,
    ]

    if knowledge_search is not None:
        @tool(args_schema=KnowledgeSearchInput)
        async def search_iot_knowledge(
            query: str,
            domain: str = "Mixed",
            top_k: int = 5,
        ) -> dict[str, Any]:
            """检索阿里云物联网平台知识库，为诊断补充官方原理、限制和排查步骤。"""
            request = KnowledgeSearchInput(query=query, domain=domain, top_k=top_k)
            return _json_result(await _resolve(knowledge_search(request)))

        tools.append(search_iot_knowledge)

    for item in tools:
        item.metadata = {
            **(item.metadata or {}),
            "read_only": True,
            "idempotent": True,
            "cacheable": item.name != "search_iot_knowledge",
        }
    return tools
