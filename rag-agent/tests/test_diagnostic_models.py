import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.models import DeviceRefInput, ToolError, ToolResult


def test_device_reference_requires_name_or_id():
    with pytest.raises(ValidationError):
        DeviceRefInput()

    assert DeviceRefInput(device_name="device-001").device_name == "device-001"
    assert DeviceRefInput(device_id="iot-001").device_id == "iot-001"


def test_tool_result_enforces_error_envelope():
    success = ToolResult(ok=True, tool="query_device_detail", provider="mock")
    assert success.error is None

    failure = ToolResult(
        ok=False,
        tool="query_device_detail",
        provider="mock",
        error=ToolError(code="DEVICE_NOT_FOUND", message="设备不存在"),
    )
    assert failure.error.code == "DEVICE_NOT_FOUND"

    with pytest.raises(ValidationError):
        ToolResult(ok=False, tool="query_device_detail", provider="mock")
