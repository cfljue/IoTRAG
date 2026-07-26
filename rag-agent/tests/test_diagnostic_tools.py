import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from diagnostic.models import Evidence, ToolResult
from diagnostic.tools import build_diagnostic_tools


class StubProvider:
    name = "stub"

    def __init__(self):
        self.calls = []

    async def _result(self, tool, request):
        self.calls.append((tool, request))
        return ToolResult(
            ok=True,
            tool=tool,
            provider=self.name,
            data={"device_name": getattr(request, "device_name", None)},
            evidence=[
                Evidence(
                    type="live_data",
                    source=tool,
                    title="stub evidence",
                    content_summary="stub",
                    freshness="realtime",
                )
            ],
        )

    async def query_devices(self, request):
        return await self._result("query_devices", request)

    async def query_device_detail(self, request):
        return await self._result("query_device_detail", request)

    async def query_device_shadow(self, request):
        return await self._result("query_device_shadow", request)

    async def query_device_events(self, request):
        return await self._result("query_device_events", request)

    async def query_device_logs(self, request):
        return await self._result("query_device_logs", request)

    async def query_product(self, request):
        return await self._result("query_product", request)


def test_tools_have_stable_names_schemas_and_read_only_metadata():
    provider = StubProvider()
    tools = build_diagnostic_tools(provider)
    names = {item.name for item in tools}

    assert names == {
        "query_devices",
        "query_device_detail",
        "query_device_shadow",
        "query_device_events",
        "query_device_logs",
        "query_product",
    }
    for item in tools:
        assert item.metadata["read_only"] is True
        assert item.metadata["idempotent"] is True
        assert item.args_schema is not None

    detail = next(item for item in tools if item.name == "query_device_detail")
    value = asyncio.run(detail.ainvoke({"device_name": "device-001"}))

    assert value["ok"] is True
    assert value["provider"] == "stub"
    assert provider.calls[0][0] == "query_device_detail"
    assert provider.calls[0][1].device_name == "device-001"


def test_knowledge_search_is_exposed_as_langchain_tool():
    provider = StubProvider()

    async def knowledge_search(request):
        return ToolResult(
            ok=True,
            tool="search_iot_knowledge",
            provider="elasticsearch",
            data={"query": request.query, "domain": request.domain},
        )

    tools = build_diagnostic_tools(provider, knowledge_search)
    knowledge = next(item for item in tools if item.name == "search_iot_knowledge")
    value = asyncio.run(
        knowledge.ainvoke({"query": "MQTT 如何接入", "domain": "Guide"})
    )

    assert value["data"]["domain"] == "Guide"
    assert knowledge.metadata["read_only"] is True
