"""P0 LangGraph skeleton: runnable knowledge fast path and diagnostic plan boundary."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone
import re
from typing import Any
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from diagnostic.models import HumanInputField, PendingForm, RouteDecision
from diagnostic.executor import DiagnosticExecutor
from diagnostic.state import DiagnosticState
from diagnostic.react import ControlledReActPolicy, GuardedReActPlan
from diagnostic.structured_generation import StructuredDiagnosticGenerator


RouteHandler = Callable[[str, str], RouteDecision | dict[str, Any]]
KnowledgeHandler = Callable[[str, str, str], dict[str, Any]]
EntityHandler = Callable[[str, list[str]], dict[str, Any]]


DEVICE_CAPABILITIES = {
    "device_detail",
    "device_shadow",
    "device_events",
    "device_logs",
    "query_device_detail",
    "query_device_shadow",
    "query_device_events",
    "query_device_logs",
}


def default_entity_handler(query: str, _capabilities: list[str]) -> dict[str, Any]:
    """Conservative deterministic extraction; an LLM extractor can be injected later."""
    entities: dict[str, Any] = {}
    device_match = re.search(
        r"\b(?:iot-)?(?:device|sensor|gateway|rule|ota|message|shadow)[-_][A-Za-z0-9_-]+\b",
        query,
        re.IGNORECASE,
    )
    if device_match:
        value = device_match.group(0)
        if value.lower().startswith("iot-device-"):
            entities["device_id"] = value
        else:
            entities["device_name"] = value
    product_match = re.search(r"\bpk_[A-Za-z0-9_-]+\b", query)
    if product_match:
        entities["product_key"] = product_match.group(0)
    return entities


def _trace(node: str, title: str, **extra) -> dict[str, Any]:
    if node == "initialize":
        output_summary = "诊断运行上下文初始化完成"
    elif node == "classify_and_rewrite":
        output_summary = f"任务识别为 {extra.get('task_type', 'unknown')}，已生成标准化查询"
    elif node == "retrieve_knowledge":
        output_summary = f"RAG 快路径返回 {extra.get('source_count', 0)} 条来源"
    elif node == "extract_and_validate_params":
        missing = extra.get("missing_params", [])
        output_summary = f"缺少参数：{', '.join(missing)}" if missing else "诊断参数完整，可以继续执行"
    elif node == "request_human_input":
        output_summary = "人工补充参数已接收并通过校验"
    elif node == "plan_diagnostic":
        output_summary = f"已生成 {extra.get('capability_count', 0)} 项诊断能力计划"
    elif node == "execute_evidence_parallel":
        output_summary = f"并行执行 {extra.get('tool_count', 0)} 个工具，失败 {extra.get('error_count', 0)} 个"
    elif node == "plan_supplementary_lookup":
        capabilities = extra.get("supplementary_capabilities", [])
        reason = extra.get("decision_reason", "")
        output_summary = (
            f"决定补充调用：{', '.join(capabilities)}；原因：{reason}"
            if capabilities
            else f"停止补查；原因：{reason or '现有证据充分'}"
        )
    elif node == "execute_supplementary_lookup":
        output_summary = f"补充执行 {extra.get('tool_count', 0)} 个工具调用"
    elif node == "build_structured_report":
        output_summary = f"基于 {extra.get('evidence_count', 0)} 条证据生成报告，置信度 {extra.get('confidence', 0)}"
    elif node == "persist_result":
        output_summary = "诊断结果和执行轨迹已持久化"
    else:
        output_summary = f"{title}执行完成"
    return {
        "step_id": f"step_{uuid4().hex}",
        "type": "graph_node",
        "node": node,
        "status": "completed",
        "title": title,
        "output_summary": output_summary,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **extra,
    }


class DiagnosticGraphRuntime:
    """Dependency-injected graph so routing/RAG can be tested without external services."""

    def __init__(
        self,
        *,
        route_handler: RouteHandler,
        knowledge_handler: KnowledgeHandler,
        entity_handler: EntityHandler | None = None,
        diagnostic_executor: DiagnosticExecutor | None = None,
        react_policy: Any | None = None,
        structured_report_generator: StructuredDiagnosticGenerator | None = None,
        checkpointer=None,
    ):
        self._route_handler = route_handler
        self._knowledge_handler = knowledge_handler
        self._entity_handler = entity_handler or default_entity_handler
        self._diagnostic_executor = diagnostic_executor
        self._react_policy = react_policy or ControlledReActPolicy()
        self._structured_report_generator = structured_report_generator
        self.graph = self._build().compile(
            checkpointer=checkpointer,
            name="iotda_diagnostic_agent",
        )

    def _build(self) -> StateGraph:
        builder = StateGraph(DiagnosticState)
        builder.add_node("initialize", self._initialize)
        builder.add_node("classify_and_rewrite", self._classify_and_rewrite)
        builder.add_node("retrieve_knowledge", self._retrieve_knowledge)
        builder.add_node("extract_and_validate_params", self._extract_and_validate_params)
        builder.add_node("request_human_input", self._request_human_input)
        builder.add_node("plan_diagnostic", self._plan_diagnostic)
        if self._diagnostic_executor is not None:
            builder.add_node("execute_evidence_parallel", self._execute_evidence_parallel)
            builder.add_node("plan_supplementary_lookup", self._plan_supplementary_lookup)
            builder.add_node("execute_supplementary_lookup", self._execute_supplementary_lookup)
            builder.add_node("build_structured_report", self._build_structured_report)
        builder.add_node("persist_result", self._persist_result)

        builder.add_edge(START, "initialize")
        builder.add_edge("initialize", "classify_and_rewrite")
        builder.add_conditional_edges(
            "classify_and_rewrite",
            self._next_after_route,
            {
                "knowledge": "retrieve_knowledge",
                "diagnostic": "extract_and_validate_params",
            },
        )
        builder.add_conditional_edges(
            "extract_and_validate_params",
            self._next_after_validation,
            {"human": "request_human_input", "plan": "plan_diagnostic"},
        )
        builder.add_edge("request_human_input", "extract_and_validate_params")
        builder.add_edge("retrieve_knowledge", "persist_result")
        if self._diagnostic_executor is None:
            builder.add_edge("plan_diagnostic", "persist_result")
        else:
            builder.add_edge("plan_diagnostic", "execute_evidence_parallel")
            builder.add_edge("execute_evidence_parallel", "plan_supplementary_lookup")
            builder.add_conditional_edges(
                "plan_supplementary_lookup",
                self._next_after_supplementary_plan,
                {"execute": "execute_supplementary_lookup", "report": "build_structured_report"},
            )
            builder.add_edge("execute_supplementary_lookup", "plan_supplementary_lookup")
            builder.add_edge("build_structured_report", "persist_result")
        builder.add_edge("persist_result", END)
        return builder

    @staticmethod
    def _initialize(state: DiagnosticState) -> dict[str, Any]:
        return {
            "run_id": state.get("run_id") or f"run_{uuid4().hex}",
            "retry_count": 0,
            "react_elapsed_ms": 0,
            "supplementary_calls": [],
            "react_decision": None,
            "status": "running",
            "trace": [_trace("initialize", "初始化诊断上下文")],
        }

    def _classify_and_rewrite(self, state: DiagnosticState) -> dict[str, Any]:
        decision = RouteDecision.model_validate(
            self._route_handler(state["user_query"], state.get("session_id", ""))
        )
        return {
            "task_type": decision.task_type,
            "knowledge_domain": decision.knowledge_domain,
            "rewritten_query": decision.rewritten_query,
            "route_confidence": decision.confidence,
            "is_complex": decision.is_complex,
            "required_capabilities": decision.required_capabilities,
            "trace": [
                _trace(
                    "classify_and_rewrite",
                    "识别任务类型并改写问题",
                    task_type=decision.task_type,
                )
            ],
        }

    @staticmethod
    def _next_after_route(state: DiagnosticState) -> str:
        return "knowledge" if state["task_type"] == "knowledge" else "diagnostic"

    def _retrieve_knowledge(self, state: DiagnosticState) -> dict[str, Any]:
        result = self._knowledge_handler(
            state["rewritten_query"],
            state.get("knowledge_domain", "Mixed"),
            state.get("session_id", ""),
        )
        return {
            "answer": str(result.get("answer", "")),
            "sources": list(result.get("sources", [])),
            "status": "answer_ready",
            "trace": [
                _trace(
                    "retrieve_knowledge",
                    "通过现有 RAG 快路径生成答案",
                    source_count=len(result.get("sources", [])),
                )
            ],
        }

    def _extract_and_validate_params(self, state: DiagnosticState) -> dict[str, Any]:
        extracted = self._entity_handler(
            state["rewritten_query"], state.get("required_capabilities", [])
        )
        entities = {**extracted, **state.get("entities", {})}
        needs_device = any(
            capability in DEVICE_CAPABILITIES
            for capability in state.get("required_capabilities", [])
        )
        missing = []
        if needs_device and not (entities.get("device_name") or entities.get("device_id")):
            missing.append("device_ref")

        pending_form = None
        if "device_ref" in missing:
            pending_form = PendingForm(
                title="需要设备信息",
                description="执行实时设备诊断前，需要确定目标设备。",
                fields=[
                    HumanInputField(
                        name="device_name",
                        label="设备名称",
                        placeholder="例如 device-001",
                    )
                ],
            ).model_dump(mode="json")

        return {
            "entities": entities,
            "required_params": ["device_ref"] if needs_device else [],
            "missing_params": missing,
            "pending_form": pending_form,
            "status": "waiting_human_input" if missing else "parameters_ready",
            "trace": [
                _trace(
                    "extract_and_validate_params",
                    "提取并校验诊断参数",
                    missing_params=missing,
                )
            ],
        }

    @staticmethod
    def _next_after_validation(state: DiagnosticState) -> str:
        return "human" if state.get("missing_params") else "plan"

    @staticmethod
    def _request_human_input(state: DiagnosticState) -> dict[str, Any]:
        values = interrupt(state["pending_form"])
        if not isinstance(values, dict):
            raise ValueError("Human Feedback resume value 必须是字段字典")
        clean_values = {
            key: str(value).strip()
            for key, value in values.items()
            if key in {"device_name", "device_id", "product_key"} and str(value).strip()
        }
        return {
            "entities": {**state.get("entities", {}), **clean_values},
            "pending_form": None,
            "status": "human_input_received",
            "trace": [_trace("request_human_input", "接收并校验人工补充参数")],
        }

    @staticmethod
    def _plan_diagnostic(state: DiagnosticState) -> dict[str, Any]:
        capabilities = state.get("required_capabilities", [])
        return {
            "plan": [
                {"capability": capability, "status": "pending"}
                for capability in capabilities
            ],
            "status": "diagnostic_planned",
            "trace": [
                _trace(
                    "plan_diagnostic",
                    "生成诊断能力计划",
                    capability_count=len(capabilities),
                )
            ],
        }

    def _execute_evidence_parallel(self, state: DiagnosticState) -> dict[str, Any]:
        assert self._diagnostic_executor is not None
        result = self._diagnostic_executor.execute(
            query=state["rewritten_query"],
            domain=state.get("knowledge_domain", "Mixed"),
            session_id=state.get("session_id", ""),
            entities=state.get("entities", {}),
            capabilities=state.get("required_capabilities", []),
        )
        tool_count = len(result.get("tool_calls", []))
        return {
            **result,
            "status": "evidence_ready",
            "trace": [
                _trace(
                    "execute_evidence_parallel",
                    "并行查询知识库与实时设备数据" if tool_count > 1 else "查询实时设备数据",
                    tool_count=tool_count,
                    error_count=len(result.get("tool_errors", [])),
                )
            ],
        }

    def _build_structured_report(self, state: DiagnosticState) -> dict[str, Any]:
        assert self._diagnostic_executor is not None
        generation_trace: dict[str, Any] = {
            "llm_runtime": "deterministic",
            "llm_provider": "application",
            "llm_model": "rule-based-fallback",
            "llm_location": "CPU",
            "llm_profile": "default",
            "structured_backend": "pydantic",
            "schema_name": "DiagnosticReport",
            "structured_valid": True,
            "generation_degraded": False,
            "retry_count": 0,
        }
        if self._structured_report_generator is None:
            report = self._diagnostic_executor.build_report(state)
        else:
            report, generation_trace = self._structured_report_generator.generate(state)
        return {
            "diagnosis": report.model_dump(mode="json"),
            "answer": self._diagnostic_executor.render_report(report),
            "status": "diagnosis_ready",
            "trace": [
                _trace(
                    "build_structured_report",
                    "基于 Evidence 生成结构化诊断报告",
                    evidence_count=len(report.evidence),
                    confidence=report.confidence,
                    **generation_trace,
                )
            ],
        }

    def _plan_supplementary_lookup(self, state: DiagnosticState) -> dict[str, Any]:
        if hasattr(self._react_policy, "plan"):
            plan = self._react_policy.plan(state)
        else:
            capabilities = self._react_policy.decide(state)
            plan = GuardedReActPlan(
                calls=[
                    {
                        "tool": capability,
                        "arguments": ControlledReActPolicy.arguments_for(capability, state),
                        "purpose": "兼容策略建议的补充查询",
                    }
                    for capability in capabilities
                ],
            )
        capabilities = plan.capabilities
        decision = plan.to_trace()
        return {
            "supplementary_capabilities": capabilities,
            "supplementary_calls": plan.calls,
            "react_decision": decision,
            "react_elapsed_ms": int(state.get("react_elapsed_ms", 0))
            + plan.decision_duration_ms,
            "trace": [_trace(
                "plan_supplementary_lookup",
                "Observe / Decide / Policy Guard",
                react_round=state.get("retry_count", 0),
                supplementary_capabilities=capabilities,
                **decision,
            )],
        }

    @staticmethod
    def _next_after_supplementary_plan(state: DiagnosticState) -> str:
        return "execute" if state.get("supplementary_capabilities") else "report"

    def _execute_supplementary_lookup(self, state: DiagnosticState) -> dict[str, Any]:
        assert self._diagnostic_executor is not None
        entities = dict(state.get("entities", {}))
        for call in reversed(state.get("tool_calls", [])):
            if call.get("tool") == "query_device_detail":
                device = call.get("data", {}).get("device", {})
                if device.get("product_key"):
                    entities.setdefault("product_key", device["product_key"])
                break
        for planned_call in state.get("supplementary_calls", []):
            for key in ("device_name", "device_id", "product_key"):
                value = planned_call.get("arguments", {}).get(key)
                if value:
                    entities.setdefault(key, value)
        result = self._diagnostic_executor.execute(
            query=state["rewritten_query"],
            domain=state.get("knowledge_domain", "Mixed"),
            session_id=state.get("session_id", ""),
            entities=entities,
            capabilities=state.get("supplementary_capabilities", []),
        )
        return {
            **result,
            "entities": entities,
            "retry_count": int(state.get("retry_count", 0)) + 1,
            "supplementary_capabilities": [],
            "supplementary_calls": [],
            "trace": [_trace(
                "execute_supplementary_lookup",
                "执行受预算约束的补充工具调用",
                tool_count=len(result.get("tool_calls", [])),
                calls=state.get("supplementary_calls", []),
            )],
        }

    @staticmethod
    def _persist_result(state: DiagnosticState) -> dict[str, Any]:
        final_status = "completed" if state.get("answer") else state.get("status", "completed")
        return {
            "status": final_status,
            "trace": [_trace("persist_result", "完成图运行并生成可持久化状态")],
        }

    def invoke(
        self,
        *,
        user_query: str,
        session_id: str,
        run_id: str | None = None,
    ) -> DiagnosticState:
        config = {"configurable": {"thread_id": run_id or f"run_{uuid4().hex}"}}
        return self.graph.invoke(
            {
                "run_id": run_id or config["configurable"]["thread_id"],
                "session_id": session_id,
                "user_query": user_query,
                "trace": [],
                "rag_evidence": [],
                "live_evidence": [],
                "tool_calls": [],
                "tool_errors": [],
                "sources": [],
            },
            config,
        )

    def stream(
        self,
        *,
        user_query: str,
        session_id: str,
        run_id: str | None = None,
    ):
        """Yield cumulative, JSON-serializable state after every graph node."""
        thread_id = run_id or f"run_{uuid4().hex}"
        config = {"configurable": {"thread_id": thread_id}}
        return self.graph.stream(
            {
                "run_id": thread_id,
                "session_id": session_id,
                "user_query": user_query,
                "trace": [],
                "rag_evidence": [],
                "live_evidence": [],
                "tool_calls": [],
                "tool_errors": [],
                "sources": [],
            },
            config,
            stream_mode="values",
        )

    def resume(self, *, run_id: str, values: dict[str, Any]) -> DiagnosticState:
        """Resume a paused run using the same thread/run identifier."""
        config = {"configurable": {"thread_id": run_id}}
        return self.graph.invoke(Command(resume=values), config)

    def stream_resume(self, *, run_id: str, values: dict[str, Any]):
        """Resume a paused run and yield cumulative state after every node."""
        config = {"configurable": {"thread_id": run_id}}
        return self.graph.stream(
            Command(resume=values),
            config,
            stream_mode="values",
        )

    def get_state(self, run_id: str):
        return self.graph.get_state({"configurable": {"thread_id": run_id}})
