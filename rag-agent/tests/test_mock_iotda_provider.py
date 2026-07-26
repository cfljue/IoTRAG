import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.models import (
    DeviceLogsInput,
    DeviceRefInput,
    ProductInput,
    QueryDevicesInput,
)
from diagnostic.providers.base import IoTDAProvider
from diagnostic.providers.mock import MockIoTDAProvider
from diagnostic.tools import build_diagnostic_tools


DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "mock_iotda.json"


def run(coro):
    return asyncio.run(coro)


def test_provider_supports_device_discovery_detail_logs_shadow_and_product():
    provider = MockIoTDAProvider(DATA_PATH)
    assert isinstance(provider, IoTDAProvider)

    devices = run(provider.query_devices(QueryDevicesInput(status="offline")))
    assert devices.ok is True
    assert devices.data["total"] == 3
    assert devices.data["items"][0]["device_name"] == "device-001"

    detail = run(
        provider.query_device_detail(DeviceRefInput(device_name="device-001"))
    )
    assert detail.data["device"]["status"] == "offline"
    assert detail.evidence[0].freshness == "realtime"

    logs = run(
        provider.query_device_logs(DeviceLogsInput(device_name="device-001", level="error"))
    )
    assert {item["code"] for item in logs.data["logs"]} == {
        "IOT_AUTH_SIGNATURE_MISMATCH"
    }

    shadow = run(
        provider.query_device_shadow(DeviceRefInput(device_name="device-shadow-lag"))
    )
    assert shadow.data["shadow"]["desired"]["version"] == 8
    assert shadow.data["shadow"]["reported"]["version"] == 5

    product = run(
        provider.query_product(ProductInput(product_key="pk_demo_factory"))
    )
    assert product.data["product"]["auth_type"] == "device_secret"


def test_mock_dataset_has_batch_scale_and_reproducible_demo_cases():
    provider = MockIoTDAProvider(DATA_PATH)
    all_devices = run(provider.query_devices(QueryDevicesInput(page_size=100)))
    offline = run(provider.query_devices(QueryDevicesInput(status="offline", page_size=100)))
    inactive = run(provider.query_devices(QueryDevicesInput(status="inactive", page_size=100)))
    cases = provider.list_demo_cases()

    assert all_devices.data["total"] == 12
    assert offline.data["total"] == 3
    assert inactive.data["total"] == 1
    assert len(cases) == 10
    assert {case["case_id"] for case in cases} >= {
        "auth_signature_failed",
        "network_flapping",
        "shadow_lag",
        "rule_forward_failed",
        "ota_stuck",
    }


def test_provider_returns_stable_not_found_and_timeout_errors():
    provider = MockIoTDAProvider(DATA_PATH)
    missing = run(
        provider.query_device_detail(DeviceRefInput(device_name="missing-device"))
    )
    assert missing.ok is False
    assert missing.error.code == "DEVICE_NOT_FOUND"
    assert missing.error.retryable is False

    timeout_provider = MockIoTDAProvider(DATA_PATH, scenario="upstream_timeout")
    timeout = run(
        timeout_provider.query_device_logs(DeviceLogsInput(device_name="device-001"))
    )
    assert timeout.ok is False
    assert timeout.error.code == "UPSTREAM_TIMEOUT"
    assert timeout.error.retryable is True


def test_langchain_tools_execute_against_mock_provider():
    provider = MockIoTDAProvider(DATA_PATH)
    tools = build_diagnostic_tools(provider)
    detail = next(item for item in tools if item.name == "query_device_detail")

    value = run(detail.ainvoke({"device_name": "device-001"}))

    assert value["ok"] is True
    assert value["data"]["device"]["device_id"] == "iot-device-001"
    assert value["evidence"][0]["source"] == "query_device_detail"
