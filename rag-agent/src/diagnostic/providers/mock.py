"""Deterministic read-only IoTDA provider for demos and integration tests."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from diagnostic.models import (
    DeviceLogsInput,
    DeviceRefInput,
    DeviceTimelineInput,
    Evidence,
    ProductInput,
    QueryDevicesInput,
    ToolError,
    ToolResult,
)


class MockIoTDAProvider:
    """Serve stable IoTDA-like data without requiring an Alibaba Cloud account."""

    name = "mock"

    def __init__(self, data_path: str | Path, scenario: str = "default"):
        self._data_path = Path(data_path)
        self._data = json.loads(self._data_path.read_text(encoding="utf-8"))
        scenarios = self._data.get("scenarios", {})
        if scenario not in scenarios:
            raise ValueError(f"未知 Mock IoTDA 场景: {scenario}")
        self.scenario = scenario
        self._fail_tools = scenarios[scenario].get("fail_tools", {})

    def _failure(self, tool: str, error: dict[str, Any], started: float) -> ToolResult:
        return ToolResult(
            ok=False,
            tool=tool,
            provider=self.name,
            duration_ms=max(0, int((perf_counter() - started) * 1000)),
            error=ToolError.model_validate(error),
        )

    def _preflight(self, tool: str, started: float) -> ToolResult | None:
        error = self._fail_tools.get(tool)
        return self._failure(tool, error, started) if error else None

    def _success(
        self,
        tool: str,
        data: dict[str, Any],
        evidence: list[Evidence],
        started: float,
    ) -> ToolResult:
        return ToolResult(
            ok=True,
            tool=tool,
            provider=self.name,
            duration_ms=max(0, int((perf_counter() - started) * 1000)),
            data=deepcopy(data),
            evidence=evidence,
        )

    def _find_device(self, request: DeviceRefInput) -> dict[str, Any] | None:
        for device in self._data.get("devices", []):
            if request.device_id and device.get("device_id") != request.device_id:
                continue
            if request.device_name and device.get("device_name") != request.device_name:
                continue
            if request.product_key and device.get("product_key") != request.product_key:
                continue
            return device
        return None

    def list_demo_cases(self) -> list[dict[str, Any]]:
        """Return interview-ready prompts without exposing implementation internals."""
        return deepcopy(self._data.get("demo_cases", []))

    def _device_not_found(self, tool: str, started: float) -> ToolResult:
        return self._failure(
            tool,
            {"code": "DEVICE_NOT_FOUND", "message": "未找到匹配的设备", "retryable": False},
            started,
        )

    @staticmethod
    def _within_range(value: str | None, request: DeviceTimelineInput) -> bool:
        if not value:
            return True
        observed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if request.start_time and observed < request.start_time:
            return False
        if request.end_time and observed > request.end_time:
            return False
        return True

    async def query_devices(self, request: QueryDevicesInput) -> ToolResult:
        tool = "query_devices"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        devices = []
        for device in self._data.get("devices", []):
            if request.product_key and device.get("product_key") != request.product_key:
                continue
            if request.device_name and request.device_name not in device.get("device_name", ""):
                continue
            if request.status and device.get("status") != request.status:
                continue
            devices.append(device)
        total = len(devices)
        offset = (request.page - 1) * request.page_size
        page = devices[offset:offset + request.page_size]
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title="IoTDA 设备查询结果",
                content_summary=f"匹配 {total} 台设备，本页返回 {len(page)} 台",
                freshness="realtime",
                metadata={"total": total},
            )
        ]
        return self._success(
            tool,
            {"items": page, "total": total, "page": request.page, "page_size": request.page_size},
            evidence,
            started,
        )

    async def query_device_detail(self, request: DeviceRefInput) -> ToolResult:
        tool = "query_device_detail"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        device = self._find_device(request)
        if device is None:
            return self._device_not_found(tool, started)
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title=f"{device['device_name']} 设备状态",
                content_summary=(
                    f"status={device['status']}, active={device['active']}, "
                    f"last_online_at={device.get('last_online_at')}"
                ),
                freshness="realtime",
                metadata={"device_id": device["device_id"]},
            )
        ]
        return self._success(tool, {"device": device}, evidence, started)

    async def query_device_shadow(self, request: DeviceRefInput) -> ToolResult:
        tool = "query_device_shadow"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        device = self._find_device(request)
        if device is None:
            return self._device_not_found(tool, started)
        shadow = self._data.get("shadows", {}).get(device["device_id"], {})
        desired_version = shadow.get("desired", {}).get("version")
        reported_version = shadow.get("reported", {}).get("version")
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title=f"{device['device_name']} 设备影子",
                content_summary=(
                    f"desired.version={desired_version}, reported.version={reported_version}"
                ),
                freshness="realtime",
                metadata={"device_id": device["device_id"]},
            )
        ]
        return self._success(tool, {"device": device, "shadow": shadow}, evidence, started)

    async def query_device_events(self, request: DeviceTimelineInput) -> ToolResult:
        tool = "query_device_events"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        device = self._find_device(request)
        if device is None:
            return self._device_not_found(tool, started)
        events = [
            item for item in self._data.get("events", {}).get(device["device_id"], [])
            if self._within_range(item.get("occurred_at"), request)
        ]
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title=f"{device['device_name']} 最近事件",
                content_summary=f"查询到 {len(events)} 条事件",
                freshness="realtime",
                metadata={"device_id": device["device_id"], "event_count": len(events)},
            )
        ]
        return self._success(tool, {"device": device, "events": events}, evidence, started)

    async def query_device_logs(self, request: DeviceLogsInput) -> ToolResult:
        tool = "query_device_logs"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        device = self._find_device(request)
        if device is None:
            return self._device_not_found(tool, started)
        logs = []
        for item in self._data.get("logs", {}).get(device["device_id"], []):
            if not self._within_range(item.get("occurred_at"), request):
                continue
            if request.level and item.get("level") != request.level:
                continue
            if request.keyword:
                haystack = f"{item.get('code', '')} {item.get('message', '')}".lower()
                if request.keyword.lower() not in haystack:
                    continue
            logs.append(item)
        logs = logs[:request.limit]
        codes = sorted({item.get("code", "") for item in logs if item.get("code")})
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title=f"{device['device_name']} 设备日志",
                content_summary=f"查询到 {len(logs)} 条日志，错误码：{', '.join(codes) or '无'}",
                freshness="realtime",
                metadata={"device_id": device["device_id"], "log_count": len(logs)},
            )
        ]
        return self._success(tool, {"device": device, "logs": logs}, evidence, started)

    async def query_product(self, request: ProductInput) -> ToolResult:
        tool = "query_product"
        started = perf_counter()
        if failed := self._preflight(tool, started):
            return failed
        product = next(
            (
                item for item in self._data.get("products", [])
                if (not request.product_key or item.get("product_key") == request.product_key)
                and (not request.product_name or request.product_name in item.get("product_name", ""))
            ),
            None,
        )
        if product is None:
            return self._failure(
                tool,
                {"code": "INVALID_ARGUMENT", "message": "未找到匹配的产品", "retryable": False},
                started,
            )
        evidence = [
            Evidence(
                type="live_data",
                source=tool,
                title=f"{product['product_name']} 产品信息",
                content_summary=(
                    f"node_type={product['node_type']}, auth_type={product['auth_type']}"
                ),
                freshness="realtime",
                metadata={"product_key": product["product_key"]},
            )
        ]
        return self._success(tool, {"product": product}, evidence, started)
