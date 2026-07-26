"""Parallel evidence execution and deterministic diagnostic report synthesis."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from typing import Any

from diagnostic.models import (
    DeviceLogsInput,
    DeviceRefInput,
    DeviceTimelineInput,
    DiagnosticFinding,
    DiagnosticReport,
    Evidence,
    PossibleCause,
    RecommendedAction,
    ToolResult,
    ProductInput,
)
from diagnostic.providers.base import IoTDAProvider


KnowledgeHandler = Callable[[str, str, str], dict[str, Any]]


class DiagnosticExecutor:
    """Execute independent RAG/live-data branches concurrently with bounded fan-out."""

    def __init__(
        self,
        *,
        provider: IoTDAProvider,
        knowledge_handler: KnowledgeHandler,
        max_workers: int = 4,
    ):
        self._provider = provider
        self._knowledge_handler = knowledge_handler
        self._max_workers = max(1, max_workers)

    @staticmethod
    def _device_ref(entities: dict[str, Any]) -> dict[str, Any]:
        return {
            key: entities.get(key)
            for key in ("device_name", "device_id", "product_key")
            if entities.get(key)
        }

    @staticmethod
    def _run_async(coro):
        return asyncio.run(coro)

    def _jobs(
        self,
        *,
        query: str,
        domain: str,
        session_id: str,
        entities: dict[str, Any],
        capabilities: list[str],
    ) -> dict[str, Callable[[], Any]]:
        ref = self._device_ref(entities)
        jobs: dict[str, Callable[[], Any]] = {}
        for capability in dict.fromkeys(capabilities):
            if capability in {"device_detail", "query_device_detail"}:
                jobs["query_device_detail"] = lambda ref=ref: self._run_async(
                    self._provider.query_device_detail(DeviceRefInput(**ref))
                )
            elif capability in {"device_shadow", "query_device_shadow"}:
                jobs["query_device_shadow"] = lambda ref=ref: self._run_async(
                    self._provider.query_device_shadow(DeviceRefInput(**ref))
                )
            elif capability in {"device_events", "query_device_events"}:
                jobs["query_device_events"] = lambda ref=ref: self._run_async(
                    self._provider.query_device_events(DeviceTimelineInput(**ref))
                )
            elif capability in {"device_logs", "query_device_logs"}:
                jobs["query_device_logs"] = lambda ref=ref: self._run_async(
                    self._provider.query_device_logs(DeviceLogsInput(**ref))
                )
            elif capability in {"knowledge_search", "search_iot_knowledge"}:
                jobs["search_iot_knowledge"] = lambda: self._knowledge_handler(
                    query, domain, session_id
                )
            elif capability in {"product", "query_product"}:
                product_key = entities.get("product_key")
                if not product_key:
                    # Detail lookup can enrich entities only in the next graph round;
                    # callers should skip this capability until a key is known.
                    continue
                jobs["query_product"] = lambda product_key=product_key: self._run_async(
                    self._provider.query_product(ProductInput(product_key=product_key))
                )
        return jobs

    @classmethod
    def _job_arguments(
        cls,
        *,
        query: str,
        domain: str,
        entities: dict[str, Any],
        job_names: list[str],
    ) -> dict[str, dict[str, Any]]:
        ref = cls._device_ref(entities)
        arguments: dict[str, dict[str, Any]] = {}
        for name in job_names:
            if name in {
                "query_device_detail",
                "query_device_shadow",
                "query_device_events",
                "query_device_logs",
            }:
                arguments[name] = ref
            elif name == "query_product":
                arguments[name] = {"product_key": entities.get("product_key")}
            elif name == "search_iot_knowledge":
                arguments[name] = {"query": query, "domain": domain}
        return arguments

    @staticmethod
    def _knowledge_evidence(result: dict[str, Any]) -> list[Evidence]:
        evidence = []
        for source in result.get("sources", []):
            raw_score = float(source.get("score", 0) or 0)
            evidence.append(
                Evidence(
                    evidence_id=f"ev_kb_{source.get('chunk_id') or len(evidence) + 1}",
                    type="knowledge",
                    source="search_iot_knowledge",
                    title=source.get("title", "知识库文档"),
                    content_summary=source.get("text", "")[:300] or source.get("section", ""),
                    relevance=min(max(raw_score, 0.0), 1.0),
                    freshness="static",
                    metadata={
                        "chunk_id": source.get("chunk_id", ""),
                        "section": source.get("section", ""),
                        "source_url": source.get("source_url", ""),
                    },
                )
            )
        return evidence

    def execute(
        self,
        *,
        query: str,
        domain: str,
        session_id: str,
        entities: dict[str, Any],
        capabilities: list[str],
        execution_mode: str = "parallel",
    ) -> dict[str, Any]:
        jobs = self._jobs(
            query=query,
            domain=domain,
            session_id=session_id,
            entities=entities,
            capabilities=capabilities,
        )
        job_arguments = self._job_arguments(
            query=query,
            domain=domain,
            entities=entities,
            job_names=list(jobs),
        )
        if not jobs:
            return {
                "rag_evidence": [],
                "live_evidence": [],
                "tool_calls": [],
                "tool_errors": [],
                "sources": [],
            }

        rag_evidence: list[dict[str, Any]] = []
        live_evidence: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_errors: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []

        if execution_mode not in {"serial", "parallel"}:
            raise ValueError(f"不支持的工具执行模式: {execution_mode}")

        outcomes: list[tuple[str, int, Any | None, Exception | None]] = []
        if execution_mode == "serial":
            for name, job in jobs.items():
                started = perf_counter()
                try:
                    result = job()
                    outcomes.append((name, max(0, int((perf_counter() - started) * 1000)), result, None))
                except Exception as exc:
                    outcomes.append((name, max(0, int((perf_counter() - started) * 1000)), None, exc))
        else:
            started_at = {name: perf_counter() for name in jobs}
            with ThreadPoolExecutor(max_workers=min(self._max_workers, len(jobs))) as pool:
                futures = {pool.submit(job): name for name, job in jobs.items()}
                for future in as_completed(futures):
                    name = futures[future]
                    duration_ms = max(0, int((perf_counter() - started_at[name]) * 1000))
                    try:
                        outcomes.append((name, duration_ms, future.result(), None))
                    except Exception as exc:
                        outcomes.append((name, duration_ms, None, exc))

        for name, duration_ms, result, failure in outcomes:
            if failure is not None:
                error = {
                    "tool": name,
                    "code": "INTERNAL_ERROR",
                    "message": str(failure)[:300],
                    "retryable": False,
                }
                tool_errors.append(error)
                tool_calls.append(
                    {
                        "tool": name,
                        "arguments": job_arguments.get(name, {}),
                        "status": "failed",
                        "duration_ms": duration_ms,
                        **error,
                    }
                )
                continue

            if isinstance(result, ToolResult):
                call = {
                    "tool": name,
                    "arguments": job_arguments.get(name, {}),
                    "status": "completed" if result.ok else "failed",
                    "duration_ms": result.duration_ms or duration_ms,
                    "provider": result.provider,
                    "data": result.data if result.ok else {},
                    "evidence_ids": [item.evidence_id for item in result.evidence],
                }
                if result.error:
                    error = {"tool": name, **result.error.model_dump(mode="json")}
                    tool_errors.append(error)
                    call.update(error)
                else:
                    live_evidence.extend(
                        item.model_dump(mode="json") for item in result.evidence
                    )
                    sources.extend({
                        "chunk_id": item.evidence_id,
                        "title": item.title,
                        "section": name,
                        "source_url": "",
                        "text": item.content_summary,
                        "tools": [name],
                        "source_type": "live_data",
                        "freshness": item.freshness,
                    } for item in result.evidence)
                tool_calls.append(call)
                continue

            sources.extend(result.get("sources", []))
            evidence = self._knowledge_evidence(result)
            rag_evidence.extend(item.model_dump(mode="json") for item in evidence)
            tool_calls.append(
                {
                    "tool": name,
                    "arguments": job_arguments.get(name, {}),
                    "status": "completed",
                    "duration_ms": duration_ms,
                    "provider": "elasticsearch",
                    "evidence_ids": [item.evidence_id for item in evidence],
                }
            )

        return {
            "rag_evidence": rag_evidence,
            "live_evidence": live_evidence,
            "tool_calls": tool_calls,
            "tool_errors": tool_errors,
            "sources": sources,
        }

    @staticmethod
    def build_report(state: dict[str, Any]) -> DiagnosticReport:
        tool_data = {
            call.get("tool"): call.get("data", {})
            for call in state.get("tool_calls", [])
            if call.get("status") == "completed"
        }
        all_evidence = [
            Evidence.model_validate(item)
            for item in state.get("rag_evidence", []) + state.get("live_evidence", [])
        ]
        evidence_ids = [item.evidence_id for item in all_evidence]

        device = tool_data.get("query_device_detail", {}).get("device", {})
        logs = tool_data.get("query_device_logs", {}).get("logs", [])
        shadow = tool_data.get("query_device_shadow", {}).get("shadow", {})
        log_codes = {item.get("code") for item in logs}

        findings: list[DiagnosticFinding] = []
        causes: list[PossibleCause] = []
        actions: list[RecommendedAction] = []
        summary = "已完成设备诊断，但当前证据不足以确定唯一根因"
        severity = "medium"
        confidence = 0.55 if all_evidence else 0.2

        live_ids = [item.evidence_id for item in all_evidence if item.type == "live_data"]
        knowledge_ids = [item.evidence_id for item in all_evidence if item.type == "knowledge"]

        if device:
            findings.append(
                DiagnosticFinding(
                    title=f"设备当前状态为 {device.get('status', 'unknown')}",
                    detail=f"最后上线时间：{device.get('last_online_at') or '未知'}",
                    evidence_ids=live_ids[:1] or evidence_ids[:1],
                )
            )

        if "IOT_AUTH_SIGNATURE_MISMATCH" in log_codes:
            ids = live_ids + knowledge_ids
            findings.append(
                DiagnosticFinding(
                    title="设备连接认证连续失败",
                    detail="实时日志出现 IOT_AUTH_SIGNATURE_MISMATCH。",
                    evidence_ids=ids[:3],
                )
            )
            causes.append(
                PossibleCause(
                    cause="设备端认证参数或签名与平台登记信息不一致",
                    probability="high",
                    evidence_ids=ids[:3],
                )
            )
            actions.append(
                RecommendedAction(
                    priority=1,
                    action="核对设备端 ProductKey、DeviceName 和 DeviceSecret，并重新计算连接签名",
                    risk="low",
                )
            )
            summary = "设备离线的主要证据指向 MQTT 连接认证失败"
            severity = "high"
            confidence = 0.88 if knowledge_ids else 0.78

        if "IOT_DYNAMIC_REGISTER_AUTH_FAILED" in log_codes:
            ids = (live_ids + knowledge_ids)[:3]
            causes.append(
                PossibleCause(
                    cause="一型一密动态注册凭据或预注册配置不一致",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="核对产品动态注册开关、ProductSecret 和设备预注册状态",
                    risk="low",
                )
            )
            summary = "设备未激活的主要证据指向一型一密动态注册认证失败"
            severity = "high"
            confidence = 0.86 if knowledge_ids else 0.76

        if {"IOT_MQTT_KEEPALIVE_TIMEOUT", "IOT_NETWORK_UNSTABLE"} & log_codes:
            ids = (live_ids + knowledge_ids)[:3]
            causes.append(
                PossibleCause(
                    cause="网络链路波动或 MQTT KeepAlive 配置不合理",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="检查设备网络 RTT/丢包，并核对 MQTT KeepAlive 与重连退避参数",
                    risk="low",
                )
            )
            summary = "设备频繁掉线与心跳超时和网络波动高度相关"
            severity = "high"
            confidence = 0.84 if knowledge_ids else 0.74

        if device and not device.get("active", True):
            ids = live_ids[:2] or evidence_ids[:1]
            causes.append(
                PossibleCause(
                    cause="设备注册后从未完成首次连接激活",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="确认设备已烧录正确认证信息，并检查首次 MQTT 建连日志",
                    risk="low",
                )
            )
            summary = "设备处于未激活状态，尚未完成首次连接"
            severity = "medium"
            confidence = 0.9

        if "IOT_RULE_DESTINATION_UNAVAILABLE" in log_codes:
            ids = (live_ids + knowledge_ids)[:3]
            causes.append(
                PossibleCause(
                    cause="规则引擎下游目标服务不可用",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="检查规则目标地址、下游服务健康状态和重试/死信配置",
                    risk="low",
                )
            )
            summary = "设备上报正常，但规则引擎向下游服务转发失败"
            severity = "high"
            confidence = 0.87 if knowledge_ids else 0.77

        if "IOT_OTA_PROGRESS_TIMEOUT" in log_codes:
            ids = (live_ids + knowledge_ids)[:3]
            causes.append(
                PossibleCause(
                    cause="OTA 下载或安装阶段长时间未上报进度",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="检查设备网络、升级包可达性、剩余存储空间和 OTA 进度上报逻辑",
                    risk="low",
                )
            )
            summary = "OTA 任务停滞在 60%，已触发进度超时"
            severity = "medium"
            confidence = 0.84 if knowledge_ids else 0.74

        if "IOT_QOS1_ACK_TIMEOUT" in log_codes:
            ids = (live_ids + knowledge_ids)[:3]
            causes.append(
                PossibleCause(
                    cause="QoS 1 消息未及时收到 PUBACK",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="检查连接稳定性、消息重传窗口和客户端 inflight 配置",
                    risk="low",
                )
            )
            summary = "消息异常与 QoS 1 PUBACK 超时相关"
            severity = "medium"
            confidence = 0.82 if knowledge_ids else 0.72

        desired_version = shadow.get("desired", {}).get("version")
        reported_version = shadow.get("reported", {}).get("version")
        if desired_version is not None and reported_version is not None and desired_version > reported_version:
            ids = live_ids[:2] or evidence_ids[:1]
            findings.append(
                DiagnosticFinding(
                    title="设备影子期望版本领先于上报版本",
                    detail=f"desired.version={desired_version}, reported.version={reported_version}",
                    evidence_ids=ids,
                )
            )
            causes.append(
                PossibleCause(
                    cause="设备未及时消费或上报最新影子配置",
                    probability="high",
                    evidence_ids=ids,
                )
            )
            actions.append(
                RecommendedAction(
                    priority=len(actions) + 1,
                    action="检查设备影子订阅、网络连接和 reported 属性上报逻辑",
                    risk="low",
                )
            )
            if summary.startswith("已完成设备诊断"):
                summary = "设备影子 desired 与 reported 版本存在明显滞后"
                confidence = max(confidence, 0.8)

        if not actions:
            actions.append(
                RecommendedAction(
                    priority=1,
                    action="补充设备日志、事件和最近配置变更后重新诊断",
                    risk="low",
                )
            )

        missing_data = list(dict.fromkeys(
            error.get("tool", "unknown")
            for error in state.get("tool_errors", [])
        ))
        if missing_data:
            confidence = max(0.0, confidence - 0.2)

        return DiagnosticReport(
            summary=summary,
            severity=severity,
            confidence=confidence,
            device=device,
            findings=findings,
            possible_causes=causes,
            recommended_actions=actions,
            missing_data=missing_data,
            evidence=all_evidence,
        )

    @staticmethod
    def render_report(report: DiagnosticReport) -> str:
        lines = [
            "## 诊断结论",
            "",
            report.summary,
            "",
            f"- 严重程度：{report.severity}",
            f"- 证据充分度：{report.confidence:.0%}",
        ]
        if report.findings:
            lines.extend(["", "## 关键发现"])
            for index, finding in enumerate(report.findings, 1):
                lines.append(f"{index}. **{finding.title}**：{finding.detail}")
        if report.possible_causes:
            lines.extend(["", "## 可能原因"])
            for index, cause in enumerate(report.possible_causes, 1):
                lines.append(f"{index}. {cause.cause}（{cause.probability}）")
        lines.extend(["", "## 建议操作"])
        for action in sorted(report.recommended_actions, key=lambda item: item.priority):
            lines.append(f"{action.priority}. {action.action}")
        if report.missing_data:
            lines.extend(["", f"> 未获取的数据：{', '.join(report.missing_data)}，结论可信度已降低。"])
        return "\n".join(lines)
