"""Provider boundary between Agent tools and Alibaba Cloud/Mock IoTDA data."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from diagnostic.models import (
    DeviceLogsInput,
    DeviceRefInput,
    DeviceTimelineInput,
    ProductInput,
    QueryDevicesInput,
    ToolResult,
)


@runtime_checkable
class IoTDAProvider(Protocol):
    """Read-only IoTDA capability contract used by LangChain tools."""

    name: str

    async def query_devices(self, request: QueryDevicesInput) -> ToolResult: ...

    async def query_device_detail(self, request: DeviceRefInput) -> ToolResult: ...

    async def query_device_shadow(self, request: DeviceRefInput) -> ToolResult: ...

    async def query_device_events(self, request: DeviceTimelineInput) -> ToolResult: ...

    async def query_device_logs(self, request: DeviceLogsInput) -> ToolResult: ...

    async def query_product(self, request: ProductInput) -> ToolResult: ...
