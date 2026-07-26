"""IoTDA provider selection."""

from __future__ import annotations

from pathlib import Path

from diagnostic.providers.base import IoTDAProvider
from diagnostic.providers.mock import MockIoTDAProvider


def create_iotda_provider(
    *,
    provider_name: str,
    mock_data_path: str | Path,
    mock_scenario: str = "default",
) -> IoTDAProvider:
    if provider_name == "mock":
        return MockIoTDAProvider(mock_data_path, scenario=mock_scenario)
    if provider_name == "aliyun":
        raise NotImplementedError("AliyunIoTDAProvider 将在真实 OpenAPI 接入阶段实现")
    raise ValueError(f"不支持的 IoTDA provider: {provider_name}")
