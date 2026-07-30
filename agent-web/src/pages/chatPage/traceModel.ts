import type { TimedThoughtChainItem } from "./types"

export function validTimestamp(value: unknown): string | undefined {
  if (typeof value !== "string" || !value.trim()) return undefined
  return Number.isNaN(new Date(value).getTime()) ? undefined : value
}
export function durationBetween(
  startedAt?: string,
  completedAt?: string,
): number | undefined {
  if (!startedAt || !completedAt) return undefined
  const value = new Date(completedAt).getTime() - new Date(startedAt).getTime()
  return Number.isFinite(value) ? Math.max(0, value) : undefined
}

export function formatStepTime(value?: string): string {
  if (!value) return "未记录"
  return new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    fractionalSecondDigits: 3,
    hour12: false,
  }).format(new Date(value))
}

export function formatStepDuration(value?: number): string {
  if (value == null || !Number.isFinite(value)) return "耗时未记录"
  return value < 1000
    ? `${Math.round(value)} ms`
    : `${(value / 1000).toFixed(value < 10000 ? 2 : 1)} s`
}

export function mergeTrace(
  chain: TimedThoughtChainItem[],
  data: Record<string, unknown>,
): TimedThoughtChainItem[] {
  const traceId = String(data.step_id || "")
  const status = data.status === "failed"
    ? "error"
    : data.status === "completed" ? "success" : "loading"
  const title = String(data.title || "执行 Agent 步骤")
  const reason = String(data.reason || "").trim()
  const resultText = (() => {
    if (status === "loading") {
      return reason ? `操作原因：${reason}\n执行中…` : "执行中…"
    }
    if (status === "error") {
      const error = String(data.error || data.error_code || "执行失败")
      return reason ? `操作原因：${reason}\n${error}` : error
    }
    if (data.output_summary) {
      const output = String(data.output_summary)
      return reason ? `操作原因：${reason}\n${output}` : output
    }
    const type = String(data.type || "")
    if (type === "route" && data.intent) {
      return `路由结果：${String(data.intent)}${data.is_complex ? "，进入多工具协同" : "，进入单 Agent 检索"}`
    }
    if (
      (type === "retrieve" || type === "tool")
      && typeof data.source_count === "number"
    ) {
      return `执行完成，获得 ${data.source_count} 条有效结果`
    }
    return reason ? `操作原因：${reason}\n执行完成` : "执行完成"
  })()
  const runtime = data.llm_invoked === true
    ? `LLM：${String(data.llm_model || "未记录")} · ${String(data.llm_provider || "未记录")} · ${String(data.llm_location || "未记录")}`
    : data.reranker_device
      ? `Reranker：${String(data.reranker || "Qwen3-Reranker")} · ${String(data.reranker_device)}`
      : ""
  const result = runtime ? `${resultText}\n${runtime}` : resultText
  const existing = chain.findIndex((item) => item.traceId === traceId)
  const previous = existing >= 0 ? chain[existing] : undefined
  const completedAt = validTimestamp(data.completed_at || data.ended_at)
    || (status === "loading" ? undefined : new Date().toISOString())
  const startedAt = validTimestamp(data.started_at) || previous?.startedAt
    || (status === "loading" ? new Date().toISOString() : completedAt)
  const reportedDuration = Number(data.duration_ms)
  const durationMs = Number.isFinite(reportedDuration) && reportedDuration >= 0
    ? reportedDuration
    : durationBetween(startedAt, completedAt)
  const next: TimedThoughtChainItem = {
    key: traceId,
    title,
    description: result,
    status,
    traceId,
    startedAt,
    completedAt,
    durationMs,
  }
  if (existing < 0) return [...chain, next]
  return chain.map((item, index) => index === existing ? { ...item, ...next } : item)
}

export function mergeToolResult(
  chain: TimedThoughtChainItem[],
  data: Record<string, unknown>,
): TimedThoughtChainItem[] {
  const tool = String(data.tool || "诊断工具")
  const key = `tool:${tool}:${String(data.call_index ?? chain.length)}`
  const failed = data.status === "failed"
  const duration = Number(data.duration_ms || 0)
  const evidenceCount = Number(data.evidence_count || 0)
  const description = failed
    ? `调用失败：${String(data.error_code || "未知错误")}，工作流已按降级策略继续`
    : `调用成功，返回 ${evidenceCount} 条证据${duration > 0 ? `，耗时 ${Math.round(duration)} ms` : ""}`
  const existing = chain.findIndex((entry) => entry.key === key)
  const previous = existing >= 0 ? chain[existing] : undefined
  const completedAt = validTimestamp(data.completed_at || data.ended_at)
    || new Date().toISOString()
  const startedAt = validTimestamp(data.started_at) || previous?.startedAt
    || (duration > 0
      ? new Date(new Date(completedAt).getTime() - duration).toISOString()
      : completedAt)
  const item: TimedThoughtChainItem = {
    key,
    title: `调用 ${tool}`,
    description,
    status: failed ? "error" : "success",
    startedAt,
    completedAt,
    durationMs: duration || durationBetween(startedAt, completedAt),
  }
  return existing < 0
    ? [...chain, item]
    : chain.map((entry, index) => index === existing ? item : entry)
}
