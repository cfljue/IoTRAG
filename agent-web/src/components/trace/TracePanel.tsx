import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react"
import { Alert, Button, Empty, Spin, Tag } from "antd"
import {
  ApiOutlined,
  BranchesOutlined,
  CheckOutlined,
  ClockCircleOutlined,
  DatabaseOutlined,
  FilterOutlined,
  HistoryOutlined,
  NodeIndexOutlined,
  PlayCircleOutlined,
  SafetyCertificateOutlined,
  SortAscendingOutlined,
  ToolOutlined,
} from "@ant-design/icons"
import "./TracePanel.css"
import "./TracePanelSummary.css"

type JsonValue = string | number | boolean | null | Record<string, unknown> | unknown[]

export interface TraceSpan {
  id?: string
  step_id?: string
  parent_span_id?: string
  depends_on?: string[] | string
  parallel_group?: string
  name?: string
  node?: string
  title?: string
  span_type?: string
  type?: string
  status: string
  sequence?: number
  duration_ms?: number
  started_at?: string
  completed_at?: string
  ended_at?: string
  input_summary?: JsonValue
  output_summary?: JsonValue
  input?: JsonValue
  output?: JsonValue
  query?: string
  result?: JsonValue
  metadata_json?: string | Record<string, unknown>
  error?: string
  error_code?: string
  tool?: string
  retrieval_candidates?: unknown
  ranked_candidates?: unknown
  rerank_candidates?: unknown
  source_count?: number
  [key: string]: unknown
}

export interface TraceData {
  id?: string
  run_id?: string
  name?: string
  scope?: string
  status: string
  started_at?: string
  completed_at?: string
  ended_at?: string
  duration_ms?: number
  user_query?: string
  rewritten_query?: string
  input_summary?: JsonValue
  output_summary?: JsonValue
  metadata_json?: string | Record<string, unknown>
  intent?: string
  spans?: TraceSpan[]
  steps?: TraceSpan[]
  prompts?: Array<{ prompt_key: string; prompt_version_id: string; version: number }>
}

interface GraphNode {
  id: string
  title: string
  type: string
  status: string
  duration?: number
  startedAt?: string
  completedAt?: string
  llmInvoked?: boolean
  llmModel?: string
  llmProvider?: string
  llmLocation?: string
  llmCallReused?: boolean
  runtimeKind?: string
  runtimeModel?: string
  runtimeLocation?: string
  retrievalCandidates: RetrievalCandidate[]
  input: JsonValue
  output: JsonValue
  metadata: Record<string, unknown>
  reason?: string
  dependsOn: string[]
  parallelGroup?: string
  order: number
}

interface RetrievalCandidate {
  chunk_id?: string
  title?: string
  section?: string
  recall_methods?: string[]
  recall_details?: Record<string, Array<Record<string, unknown>>>
  retrieval_score?: number
  relevance_score?: number
  score_type?: string
  matched_queries?: string[]
}

interface GraphStage {
  level: number
  nodes: GraphNode[]
  parallel: boolean
}

const EMPTY_INPUT = "该节点沿用 Trace 请求上下文，旧记录未单独保存节点输入。"
const EMPTY_OUTPUT = "节点执行完成，未产生额外结构化输出。"

function timestamp(value: unknown): string | undefined {
  if (typeof value !== "string" || !value.trim()) return undefined
  return Number.isNaN(new Date(value).getTime()) ? undefined : value
}

function elapsedMs(startedAt?: string, completedAt?: string): number | undefined {
  if (!startedAt || !completedAt) return undefined
  const duration = new Date(completedAt).getTime() - new Date(startedAt).getTime()
  return Number.isFinite(duration) ? Math.max(0, duration) : undefined
}

function formatTime(value?: string): string {
  if (!value) return "未记录"
  return new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 3,
    hour12: false,
  }).format(new Date(value))
}

function formatDuration(value?: number): string {
  if (value == null || !Number.isFinite(value)) return "—"
  if (value < 1000) return `${Math.round(value)} ms`
  return `${(value / 1000).toFixed(value < 10000 ? 2 : 1)} s`
}

function formatTotalDuration(value?: number): string {
  if (value == null || !Number.isFinite(value)) return "未记录"
  return `${Math.max(0.1, value / 1000).toFixed(1)} 秒`
}

function parseJson(value: unknown): unknown {
  if (typeof value !== "string") return value
  const trimmed = value.trim()
  if (!trimmed || !["{", "["].includes(trimmed[0])) return value
  try { return JSON.parse(trimmed) } catch { return value }
}

function displayValue(value: unknown): string {
  const parsed = parseJson(value)
  if (parsed == null || parsed === "") return "—"
  if (typeof parsed === "string") return parsed
  return JSON.stringify(parsed, null, 2)
}

function retrievalCandidates(value: unknown): RetrievalCandidate[] {
  const parsed = parseJson(value)
  if (!Array.isArray(parsed)) return []
  return parsed.filter((item): item is RetrievalCandidate => !!item && typeof item === "object")
}

function recallSummary(candidate: RetrievalCandidate): string {
  const details = candidate.recall_details || {}
  return (candidate.recall_methods || []).map(method => {
    const hits = details[method] || []
    const best = [...hits].sort((left, right) => Number(left.rank || 999) - Number(right.rank || 999))[0]
    if (!best) return method
    const similarity = best.cosine_similarity != null ? ` · 相似度 ${Number(best.cosine_similarity).toFixed(4)}` : ""
    return `${method} #${String(best.rank || "—")}${similarity}`
  }).join(" / ")
}

function spanMetadata(span: TraceSpan): Record<string, unknown> {
  const parsed = parseJson(span.metadata_json)
  const metadata = parsed && typeof parsed === "object" && !Array.isArray(parsed)
    ? { ...(parsed as Record<string, unknown>) }
    : {}
  const excluded = new Set([
    "id", "step_id", "parent_span_id", "name", "node", "title", "span_type", "type", "status",
    "sequence", "duration_ms", "input_summary", "output_summary", "input", "output", "metadata_json",
    "started_at", "completed_at", "ended_at", "error", "error_code",
  ])
  Object.entries(span).forEach(([key, value]) => {
    if (!excluded.has(key) && value !== undefined && value !== "") metadata[key] = value
  })
  return metadata
}

function nodeIcon(type: string): ReactNode {
  const value = type.toLowerCase()
  if (value === "request") return <PlayCircleOutlined />
  if (value === "response") return <CheckOutlined />
  if (value.includes("tool")) return <ToolOutlined />
  if (value.includes("rerank")) return <SortAscendingOutlined />
  if (value.includes("fusion")) return <BranchesOutlined />
  if (value.includes("filter")) return <FilterOutlined />
  if (value.includes("embedding") || value.includes("vector")) return <NodeIndexOutlined />
  if (value.includes("retriev") || value.includes("knowledge") || value.includes("recall")) return <DatabaseOutlined />
  if (value.includes("route") || value.includes("graph")) return <BranchesOutlined />
  if (value.includes("memory")) return <HistoryOutlined />
  if (value.includes("critic") || value.includes("safety")) return <SafetyCertificateOutlined />
  return <ApiOutlined />
}

function idList(value: unknown): string[] {
  if (Array.isArray(value)) return value.map(String).filter(Boolean)
  if (typeof value === "string" && value.trim()) {
    return value.split(",").map(item => item.trim()).filter(Boolean)
  }
  return []
}

function normalizeTrace(trace: TraceData): GraphNode[] {
  const spans = trace.spans ?? trace.steps ?? []
  const traceStartedAt = timestamp(trace.started_at)
  const traceCompletedAt = timestamp(trace.completed_at || trace.ended_at)
  const traceInput = trace.input_summary || trace.user_query || trace.rewritten_query || EMPTY_INPUT
  const traceOutput = trace.output_summary || EMPTY_OUTPUT
  const rootMetadata = parseJson(trace.metadata_json)
  const nodes: GraphNode[] = [{
    id: "trace-request",
    title: "请求进入",
    type: "request",
    status: "completed",
    startedAt: traceStartedAt,
    completedAt: timestamp(spans[0]?.started_at) || traceStartedAt,
    duration: elapsedMs(traceStartedAt, timestamp(spans[0]?.started_at) || traceStartedAt),
    input: traceInput,
    output: trace.rewritten_query
      ? { rewritten_query: trace.rewritten_query, intent: trace.intent || undefined }
      : "Trace 上下文已创建，开始执行 Agent 工作流。",
    metadata: rootMetadata && typeof rootMetadata === "object" && !Array.isArray(rootMetadata)
      ? rootMetadata as Record<string, unknown>
      : {},
    retrievalCandidates: [],
    reason: "接收用户问题并创建可审计的执行上下文。",
    dependsOn: [],
    order: 0,
  }]

  const aliases = new Map<string, string>([["trace-request", "trace-request"]])
  spans.forEach((span, index) => {
    const id = String(span.id || span.step_id || `trace-node-${index}`)
    const metadata = spanMetadata(span)
    aliases.set(id, id)
    if (span.step_id) aliases.set(String(span.step_id), id)
    if (metadata.step_id) aliases.set(String(metadata.step_id), id)
  })

  spans.forEach((span, index) => {
    const metadata = spanMetadata(span)
    const startedAt = timestamp(span.started_at)
    const completedAt = timestamp(span.completed_at || span.ended_at)
    const rerankerDevice = String(span.reranker_device || metadata.reranker_device || "")
    const embeddingDevice = String(span.embedding_device || metadata.embedding_device || "")
    const runtimeKind = rerankerDevice ? "Reranker" : embeddingDevice ? "Embedding" : ""
    const runtimeModel = rerankerDevice
      ? String(span.reranker || metadata.reranker || "Qwen3-Reranker-0.6B").replace(/\s*\([^)]*\)\s*$/, "")
      : embeddingDevice ? String(span.embedding_model || metadata.embedding_model || "BGE-M3") : ""
    const type = String(span.span_type || span.type || "agent")
    const input = span.input_summary || span.input || span.query || trace.rewritten_query || traceInput || EMPTY_INPUT
    let output: JsonValue = span.output_summary || span.output || span.result || span.error || ""
    if (!output && Object.keys(metadata).length) output = metadata
    if (!output) output = span.status === "failed" ? "节点执行失败，未返回输出。" : EMPTY_OUTPUT
    const id = String(span.id || span.step_id || `trace-node-${index}`)
    const declaredDependencies = idList(span.depends_on ?? metadata.depends_on)
    const parent = String(span.parent_span_id || metadata.parent_span_id || "")
    let dependsOn = [...declaredDependencies, ...(parent ? [parent] : [])]
      .map(dependency => aliases.get(dependency) || dependency)
      .filter((dependency, position, all) => dependency !== id && all.indexOf(dependency) === position)
    if (!dependsOn.length) dependsOn = [nodes[nodes.length - 1]?.id || "trace-request"]
    nodes.push({
      id,
      title: String(span.name || span.title || span.node || `Agent 节点 ${index + 1}`),
      type,
      status: span.status || "completed",
      duration: span.duration_ms ?? elapsedMs(startedAt, completedAt),
      startedAt,
      completedAt,
      llmInvoked: metadata.llm_invoked === true || span.llm_invoked === true,
      llmModel: String(span.llm_model || metadata.llm_model || "") || undefined,
      llmProvider: String(span.llm_provider || metadata.llm_provider || "") || undefined,
      llmLocation: String(span.llm_location || metadata.llm_location || "") || undefined,
      llmCallReused: span.llm_call_reused === true || metadata.llm_call_reused === true,
      runtimeKind: runtimeKind || undefined,
      runtimeModel: runtimeModel || undefined,
      runtimeLocation: (rerankerDevice || embeddingDevice) || undefined,
      retrievalCandidates: retrievalCandidates(
        span.retrieval_candidates
        || metadata.retrieval_candidates
        || span.ranked_candidates
        || metadata.ranked_candidates
        || span.rerank_candidates
        || metadata.rerank_candidates
      ),
      input,
      output,
      metadata,
      reason: String(span.reason || metadata.reason || "") || undefined,
      dependsOn,
      parallelGroup: String(span.parallel_group || metadata.parallel_group || "") || undefined,
      order: index + 1,
    })
  })

  const dependedUpon = new Set(nodes.flatMap(node => node.dependsOn))
  const leaves = nodes.filter(node => node.id !== "trace-request" && !dependedUpon.has(node.id))
  nodes.push({
    id: "trace-response",
    title: "响应完成",
    type: "response",
    status: trace.status,
    duration: trace.duration_ms ?? elapsedMs(traceStartedAt, traceCompletedAt),
    startedAt: traceStartedAt,
    completedAt: traceCompletedAt,
    retrievalCandidates: [],
    input: spans.length ? "汇总所有节点输出并生成最终响应。" : traceInput,
    output: traceOutput,
    metadata: { trace_id: trace.id || trace.run_id, scope: trace.scope, started_at: trace.started_at },
    reason: "汇总已完成节点的结果并返回最终响应。",
    dependsOn: leaves.length ? leaves.map(node => node.id) : [nodes[nodes.length - 1]?.id || "trace-request"],
    order: nodes.length,
  })
  return nodes
}

function buildStages(nodes: GraphNode[]): GraphStage[] {
  const byId = new Map(nodes.map(node => [node.id, node]))
  const levels = new Map<string, number>()
  const visiting = new Set<string>()
  const levelOf = (node: GraphNode): number => {
    const cached = levels.get(node.id)
    if (cached != null) return cached
    if (visiting.has(node.id)) return 0
    visiting.add(node.id)
    const parents = node.dependsOn.map(id => byId.get(id)).filter((item): item is GraphNode => !!item)
    const level = parents.length ? Math.max(...parents.map(levelOf)) + 1 : 0
    visiting.delete(node.id)
    levels.set(node.id, level)
    return level
  }
  const grouped = new Map<number, GraphNode[]>()
  nodes.forEach(node => {
    const level = levelOf(node)
    grouped.set(level, [...(grouped.get(level) || []), node])
  })
  return [...grouped.entries()]
    .sort(([left], [right]) => left - right)
    .map(([level, stageNodes]) => ({
      level,
      nodes: stageNodes.sort((left, right) => left.order - right.order),
      parallel: stageNodes.length > 1,
    }))
}

export default function TracePanel({ apiUrl, trace: initial }: { apiUrl?: string; trace?: TraceData }) {
  const [trace, setTrace] = useState<TraceData | undefined>(initial)
  const [selectedId, setSelectedId] = useState("")
  const [loading, setLoading] = useState(!!apiUrl)
  const [error, setError] = useState("")

  const load = useCallback(async () => {
    if (!apiUrl) return
    setLoading(true); setError("")
    try {
      const response = await fetch(apiUrl)
      if (!response.ok) throw new Error("Trace 加载失败")
      setTrace(await response.json())
      setSelectedId("")
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Trace 加载失败")
    } finally { setLoading(false) }
  }, [apiUrl])

  useEffect(() => { void load() }, [load])
  const nodes = useMemo(() => trace ? normalizeTrace(trace) : [], [trace])
  const stages = useMemo(() => buildStages(nodes), [nodes])
  const selected = nodes.find(node => node.id === selectedId) || nodes[0]
  const nodeStarts = nodes.map(node => node.startedAt ? new Date(node.startedAt).getTime() : NaN).filter(Number.isFinite)
  const nodeEnds = nodes.map(node => node.completedAt ? new Date(node.completedAt).getTime() : NaN).filter(Number.isFinite)
  const nodeBoundaryDuration = nodeStarts.length && nodeEnds.length
    ? Math.max(0, Math.max(...nodeEnds) - Math.min(...nodeStarts))
    : undefined
  const totalDuration = trace?.duration_ms
    ?? elapsedMs(timestamp(trace?.started_at), timestamp(trace?.completed_at) || timestamp(trace?.ended_at))
    ?? nodeBoundaryDuration

  if (loading) return <div className="trace-loading"><Spin size="small" /> 正在构建执行图</div>
  if (error) return <Alert type="warning" message={error} action={<Button size="small" onClick={load}>重试</Button>} />
  if (!trace) return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无 Trace" />

  return <div className="trace-panel">
    <header className="trace-viz-head">
      <div><span className="trace-kicker">EXECUTION GRAPH</span><b>{trace.name || "Agent Run"}</b><small>{trace.scope || "chat"} · {nodes.length} nodes</small></div>
      <div className="trace-head-summary">
        <span className="trace-total-time"><ClockCircleOutlined /> 总用时 <b>{formatTotalDuration(totalDuration)}</b></span>
        <Tag color={trace.status === "completed" ? "success" : trace.status === "failed" ? "error" : "processing"}>{trace.status}</Tag>
      </div>
    </header>

    {!!trace.prompts?.length && <div className="trace-viz-prompts">
      {trace.prompts.map(prompt => <Tag key={prompt.prompt_key}>{prompt.prompt_key} · v{prompt.version}</Tag>)}
    </div>}

    <div className="trace-workbench">
      <div className="trace-graph" role="list" aria-label="Agent 执行节点图">
        {stages.map((stage, stageIndex) => <div className={`trace-stage ${stage.parallel ? "parallel" : ""}`} key={stage.level}>
          {stageIndex > 0 && <div className={`trace-connector ${stage.parallel ? "fan-out" : stages[stageIndex - 1].parallel ? "fan-in" : "linear"}`} aria-hidden="true"><i /><span>{stage.parallel ? `PARALLEL × ${stage.nodes.length}` : ""}</span></div>}
          <div className="trace-stage-nodes">
            {stage.nodes.map(node => <button
              type="button"
              role="listitem"
              key={node.id}
              className={`trace-node ${selected?.id === node.id ? "selected" : ""} ${node.status}`}
              onClick={() => setSelectedId(node.id)}
            >
              <span className="trace-node-index">{String(node.order + 1).padStart(2, "0")}</span>
              <span className={`trace-node-icon ${node.type}`}>{nodeIcon(node.type)}</span>
              <span className="trace-node-copy">
                <b>{node.title}</b>
                <small>{node.type}</small>
                <span className="trace-node-time"><ClockCircleOutlined /> {formatTime(node.startedAt)} · {formatDuration(node.duration)}</span>
                {node.llmInvoked
                  ? <span className="trace-node-runtime">{node.llmModel} · {node.llmLocation}</span>
                  : node.runtimeModel && <span className="trace-node-runtime local">{node.runtimeModel} · {node.runtimeLocation}</span>}
              </span>
              <span className={`trace-node-status ${node.status}`} />
            </button>)}
          </div>
        </div>)}
      </div>

      {selected && <section className="trace-inspector" aria-live="polite">
        <div className="trace-inspector-head">
          <div><span>NODE DETAIL</span><h3>{selected.title}</h3></div>
          <div className="trace-node-meta"><Tag>{selected.type}</Tag><small><ClockCircleOutlined /> {formatDuration(selected.duration)}</small></div>
        </div>
        <div className="trace-timing" aria-label="节点执行时间">
          <div><span>开始时间</span><b>{formatTime(selected.startedAt)}</b></div>
          <i />
          <div><span>结束时间</span><b>{formatTime(selected.completedAt)}</b></div>
          <i />
          <div><span>执行耗时</span><b>{formatDuration(selected.duration)}</b></div>
        </div>
        {selected.llmInvoked && <div className="trace-runtime" aria-label="LLM 运行信息">
          <div><span>LLM 模型</span><b>{selected.llmModel || "未记录"}</b></div>
          <div><span>服务提供方</span><b>{selected.llmProvider || "未记录"}</b></div>
          <Tag color={selected.llmLocation === "API" ? "blue" : selected.llmLocation === "GPU" ? "green" : "default"}>
            运行位置 · {selected.llmLocation || "未记录"}
          </Tag>
          {selected.llmCallReused && <Tag color="purple">复用同一次编排调用</Tag>}
        </div>}
        {!selected.llmInvoked && selected.runtimeModel && <div className="trace-runtime local" aria-label="本地模型运行信息">
          <div><span>模型类型</span><b>{selected.runtimeKind}</b></div>
          <div><span>模型名称</span><b>{selected.runtimeModel}</b></div>
          <Tag color={selected.runtimeLocation?.startsWith("cuda") ? "green" : "default"}>
            运行位置 · {selected.runtimeLocation}
          </Tag>
        </div>}
        {!!selected.retrievalCandidates.length && <section className="trace-candidates">
          <div className="trace-section-title"><span>RECALL</span><b>检索候选</b><em>{selected.retrievalCandidates.length}</em></div>
          <div className="trace-candidate-list">
            {selected.retrievalCandidates.map((candidate, index) => <article className="trace-candidate" key={candidate.chunk_id || `${candidate.title}-${index}`}>
              <span className="trace-candidate-rank">{String(index + 1).padStart(2, "0")}</span>
              <div>
                <b>{candidate.title || "未命名文档"}</b>
                <small>{candidate.section || candidate.chunk_id || "—"}</small>
                <span>{recallSummary(candidate) || "召回方式未记录"}</span>
                {!!candidate.matched_queries?.length && <small>命中查询：{candidate.matched_queries.join(" / ")}</small>}
              </div>
              <div className="trace-recall-tags">
                {candidate.score_type === "reranker" && candidate.relevance_score != null && (
                  <Tag color="green">相关度 {(Number(candidate.relevance_score) * 100).toFixed(1)}%</Tag>
                )}
                {(candidate.recall_methods || []).map(method => <Tag color={method === "BGE-M3" ? "cyan" : "gold"} key={method}>{method}</Tag>)}
              </div>
            </article>)}
          </div>
        </section>}
        {selected.reason && <div className="trace-reason"><b>操作原因</b><span>{selected.reason}</span></div>}
        <div className="trace-io-block input">
          <div className="trace-io-label"><span>IN</span><b>节点输入</b></div>
          <pre>{displayValue(selected.input)}</pre>
        </div>
        <div className="trace-io-arrow"><span>↓</span></div>
        <div className={`trace-io-block output ${selected.status === "failed" ? "failed" : ""}`}>
          <div className="trace-io-label"><span>OUT</span><b>节点输出</b></div>
          <pre>{displayValue(selected.output)}</pre>
        </div>
        <details className="trace-metadata">
          <summary>原始元数据 <span>{Object.keys(selected.metadata).length}</span></summary>
          <pre>{displayValue(selected.metadata)}</pre>
        </details>
      </section>}
    </div>
  </div>
}
