import { useEffect, useRef, useState, useCallback } from "react"
import { Bubble, Conversations, Sender, Think, ThoughtChain, XProvider } from "@ant-design/x"
import type { BubbleListProps, ThoughtChainItemType } from "@ant-design/x"
import XMarkdown from "@ant-design/x-markdown"
import { useXConversations } from "@ant-design/x-sdk"
import { Avatar, GetRef, Tag, Button, Drawer, Tooltip, Input, Modal, Popover, Slider, Switch, Select, Popconfirm } from "antd"
import { AimOutlined, CheckOutlined, ClockCircleOutlined, CopyOutlined, DeleteOutlined, DownOutlined, EditOutlined, ExperimentOutlined, LoadingOutlined, MoreOutlined, ReloadOutlined, RightOutlined, SafetyCertificateOutlined, SearchOutlined, SettingOutlined, LikeOutlined, DislikeOutlined } from "@ant-design/icons"
import { createStyles } from "antd-style"
import { useNavigate, useParams } from "react-router-dom"
import TracePanel from "../components/trace/TracePanel"
import "@ant-design/x-markdown/themes/light.css"

import { type ChatMessage, type Source } from "./chatPage/IoTRAGProvider"

interface MessageItem {
  id: string
  message: ChatMessage
  status: "local" | "loading" | "updating" | "success" | "error" | "abort"
  chain?: TimedThoughtChainItem[]
  think?: string
  pendingForm?: PendingForm
  runId?: string
  interruptId?: string
}

type TimedThoughtChainItem = ThoughtChainItemType & {
  traceId?: string
  startedAt?: string
  completedAt?: string
  durationMs?: number
}

interface FormField {
  name: string
  label: string
  type: "text" | "select"
  required: boolean
  placeholder?: string
  options?: Array<{ label: string; value: string }>
}

interface PendingForm {
  form_id: string
  title: string
  description: string
  fields: FormField[]
}

interface DiagnosticRunResponse {
  run_id: string
  session_id: string
  status: string
  task_type: string
  answer?: string
  sources?: Source[]
  trace?: Array<{ step_id: string; title: string; status: string }>
  interrupt_id?: string
  form?: PendingForm
}

interface RetrievalSettings {
  relevanceThreshold: number
  rerankerEnabled: boolean
}

interface LongTermMemory {
  memory_id: string
  type: "preference" | "environment" | "resolved_case"
  content: string
  updated_at: string
}

interface SessionItem {
  id: string
  title: string
  updated_at?: number
}

const USER_ID = "demo-user"
const MEMORY_TYPE_OPTIONS = [
  { value: "preference", label: "使用偏好" },
  { value: "environment", label: "环境事实" },
  { value: "resolved_case", label: "已解决案例" },
]

const DEFAULT_RETRIEVAL_SETTINGS: RetrievalSettings = {
  relevanceThreshold: 0.3,
  rerankerEnabled: false,
}

function loadRetrievalSettings(): RetrievalSettings {
  try {
    return { ...DEFAULT_RETRIEVAL_SETTINGS, ...JSON.parse(localStorage.getItem("iotrag_retrieval_settings") || "{}") }
  } catch {
    return DEFAULT_RETRIEVAL_SETTINGS
  }
}

interface SseMessage {
  event: string
  data: Record<string, unknown>
}

async function* readSse(response: Response): AsyncGenerator<SseMessage> {
  if (!response.ok || !response.body) throw new Error("流式请求失败")
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ""
  while (true) {
    const { done, value } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })
    const blocks = buffer.split(/\n\n|\r\n\r\n/)
    buffer = blocks.pop() || ""
    for (const block of blocks) {
      let event = "message"
      let raw = ""
      for (const line of block.split(/\r?\n/)) {
        if (line.startsWith("event:")) event = line.slice(6).trim()
        if (line.startsWith("data:")) raw += line.slice(5).trim()
      }
      if (!raw) continue
      try {
        yield { event, data: JSON.parse(raw) as Record<string, unknown> }
      } catch { /* ignore malformed event */ }
    }
  }
}

function validTimestamp(value: unknown): string | undefined {
  if (typeof value !== "string" || !value.trim()) return undefined
  return Number.isNaN(new Date(value).getTime()) ? undefined : value
}

function durationBetween(startedAt?: string, completedAt?: string): number | undefined {
  if (!startedAt || !completedAt) return undefined
  const value = new Date(completedAt).getTime() - new Date(startedAt).getTime()
  return Number.isFinite(value) ? Math.max(0, value) : undefined
}

function formatStepTime(value?: string): string {
  if (!value) return "未记录"
  return new Intl.DateTimeFormat("zh-CN", {
    hour: "2-digit", minute: "2-digit", second: "2-digit", fractionalSecondDigits: 3,
    hour12: false,
  }).format(new Date(value))
}

function formatStepDuration(value?: number): string {
  if (value == null || !Number.isFinite(value)) return "耗时未记录"
  return value < 1000 ? `${Math.round(value)} ms` : `${(value / 1000).toFixed(value < 10000 ? 2 : 1)} s`
}

function mergeTrace(
  chain: TimedThoughtChainItem[],
  data: Record<string, unknown>,
): TimedThoughtChainItem[] {
  const traceId = String(data.step_id || "")
  const status = data.status === "failed" ? "error" : data.status === "completed" ? "success" : "loading"
  const title = String(data.title || "执行 Agent 步骤")
  const reason = String(data.reason || "").trim()
  const resultText = (() => {
    if (status === "loading") return reason ? `操作原因：${reason}\n执行中…` : "执行中…"
    if (status === "error") {
      const error = String(data.error || data.error_code || "执行失败")
      return reason ? `操作原因：${reason}\n${error}` : error
    }
    if (data.output_summary) {
      const output = String(data.output_summary)
      return reason ? `操作原因：${reason}\n${output}` : output
    }
    const type = String(data.type || "")
    if (type === "route" && data.intent) return `路由结果：${String(data.intent)}${data.is_complex ? "，进入多工具协同" : "，进入单 Agent 检索"}`
    if ((type === "retrieve" || type === "tool") && typeof data.source_count === "number") return `执行完成，获得 ${data.source_count} 条有效结果`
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
  const completedAt = validTimestamp(data.completed_at || data.ended_at) || (status === "loading" ? undefined : new Date().toISOString())
  const startedAt = validTimestamp(data.started_at) || previous?.startedAt
    || (status === "loading" ? new Date().toISOString() : completedAt)
  const reportedDuration = Number(data.duration_ms)
  const durationMs = Number.isFinite(reportedDuration) && reportedDuration >= 0
    ? reportedDuration
    : durationBetween(startedAt, completedAt)
  const next: TimedThoughtChainItem = { key: traceId, title, description: result, status, traceId, startedAt, completedAt, durationMs }
  if (existing < 0) return [...chain, next]
  return chain.map((item, index) => index === existing ? { ...item, ...next } : item)
}

function mergeToolResult(chain: TimedThoughtChainItem[], data: Record<string, unknown>): TimedThoughtChainItem[] {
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
  const completedAt = validTimestamp(data.completed_at || data.ended_at) || new Date().toISOString()
  const startedAt = validTimestamp(data.started_at) || previous?.startedAt
    || (duration > 0 ? new Date(new Date(completedAt).getTime() - duration).toISOString() : completedAt)
  const item: TimedThoughtChainItem = {
    key, title: `调用 ${tool}`, description, status: failed ? "error" : "success",
    startedAt, completedAt, durationMs: duration || durationBetween(startedAt, completedAt),
  }
  return existing < 0 ? [...chain, item] : chain.map((entry, index) => index === existing ? item : entry)
}

function ExecutionSteps({
  items,
  running,
  className,
}: {
  items: TimedThoughtChainItem[]
  running: boolean
  className: string
}) {
  const [expanded, setExpanded] = useState(running)
  const [now, setNow] = useState(Date.now())
  const previousRunning = useRef(running)

  useEffect(() => {
    if (running) setExpanded(true)
    else if (previousRunning.current) setExpanded(false)
    previousRunning.current = running
  }, [running])

  useEffect(() => {
    if (!running) return
    const timer = window.setInterval(() => setNow(Date.now()), 250)
    return () => window.clearInterval(timer)
  }, [running])

  const timedItems: ThoughtChainItemType[] = items.map((item) => {
    const active = item.status === "loading"
    const liveDuration = item.durationMs ?? (item.startedAt
      ? Math.max(0, (item.completedAt ? new Date(item.completedAt).getTime() : now) - new Date(item.startedAt).getTime())
      : undefined)
    return {
      ...item,
      description: <div className="execution-description">
        <span>{item.description}</span>
        <span className="execution-time">
          <ClockCircleOutlined />
          {formatStepTime(item.startedAt)}
          {item.completedAt ? ` → ${formatStepTime(item.completedAt)}` : active ? " · 执行中" : " · 结束时间未记录"}
          <b>{liveDuration == null && active ? "执行中" : formatStepDuration(liveDuration)}</b>
        </span>
      </div>,
    }
  })
  const startedTimes = items.map((item) => item.startedAt ? new Date(item.startedAt).getTime() : NaN).filter(Number.isFinite)
  const completedTimes = items.map((item) => item.completedAt ? new Date(item.completedAt).getTime() : NaN).filter(Number.isFinite)
  const boundaryDuration = startedTimes.length && completedTimes.length
    ? Math.max(0, Math.max(...completedTimes) - Math.min(...startedTimes))
    : undefined
  const reportedDurations = items.map((item) => item.durationMs).filter((value): value is number => value != null && Number.isFinite(value))
  const totalDuration = boundaryDuration ?? (reportedDurations.length ? reportedDurations.reduce((sum, value) => sum + value, 0) : 0)
  const completedLabel = `已处理（用时 ${Math.max(0.1, totalDuration / 1000).toFixed(1)} 秒）`

  return <section className={className} data-expanded={expanded}>
    <button type="button" className="execution-header" aria-expanded={expanded} onClick={() => setExpanded((value) => !value)}>
      <span className="execution-state">{running ? <LoadingOutlined spin /> : <span className="execution-done">✓</span>}</span>
      <span className="execution-copy"><b>{running ? "正在处理" : completedLabel}</b></span>
      {expanded ? <DownOutlined /> : <RightOutlined />}
    </button>
    {expanded ? <div className="execution-body"><ThoughtChain items={timedItems} /></div> : null}
  </section>
}
let _id = 0
function nextId() { return `m${++_id}` }

const useStyles = createStyles(({ css }) => ({
  layout: css`
    width: 100%; height: 100vh; display: flex;
    background: #fff; overflow: hidden;
  `,
  side: css`
    width: 268px; height: 100%; display: flex; flex-direction: column;
    background: #f9f9f9; padding: 0 10px 10px; box-sizing: border-box;
    border-right: 1px solid #ececec;
  `,
  logo: css`
    display: flex; align-items: center; gap: 8px;
    padding: 0 10px; margin: 18px 0 10px; height: 36px;
    &::before {
      content: ""; width: 10px; height: 10px; border-radius: 999px;
      background: #10a37f; box-shadow: 0 0 0 4px rgba(16,163,127,.10);
    }
    > span { flex: 1; font-weight: 600; color: #202123; font-size: 14px; letter-spacing: -.01em; }
    .logo-actions { display: flex; align-items: center; }
    .logo-actions .ant-btn { width: 28px; height: 28px; color: #565656; border: 0; box-shadow: none; background: transparent; }
    .logo-actions .ant-btn:hover { color: #111 !important; background: #ececec !important; }
  `,
  sideFooter: css`
    padding: 9px 0 0; border-top: 1px solid #e9e9e7;
    .user-trigger {
      width: 100%; min-width: 0; display: flex; align-items: center; gap: 10px;
      padding: 8px; border: 0; border-radius: 10px; background: transparent;
      color: #202123; text-align: left; cursor: pointer; transition: background .16s ease;
    }
    .user-trigger:hover, .user-trigger[aria-expanded="true"] { background: #ececea; }
    .user-avatar { flex: 0 0 auto; background: #dcebe5; color: #087f62; font-weight: 700; }
    .user-copy { min-width: 0; flex: 1; display: grid; gap: 1px; }
    .user-copy b { overflow: hidden; font-size: 13px; font-weight: 600; text-overflow: ellipsis; white-space: nowrap; }
    .user-copy small { color: #8a8d8b; font-size: 10px; }
    .user-more { flex: 0 0 auto; color: #747876; font-size: 15px; transform: rotate(90deg); transform-origin: center center;}
  `,
  userMenu: css`
    width: 210px; display: grid; gap: 3px; padding: 3px;
    .user-menu-item {
      width: 100%; display: flex; align-items: center; gap: 10px; padding: 9px 10px;
      border: 0; border-radius: 8px; background: transparent; color: #303230;
      font-size: 13px; text-align: left; cursor: pointer;
    }
    .user-menu-item:hover { background: #f1f1ef; color: #111; }
    .user-menu-item svg { color: #656966; }
  `,
  convList: css`
    flex: 1; overflow-y: auto;
    &::-webkit-scrollbar { width: 4px; }
    &::-webkit-scrollbar-track { background: transparent; }
    &::-webkit-scrollbar-thumb {
      background: transparent;
      border-radius: 2px;
    }
    &:hover::-webkit-scrollbar-thumb {
      background: rgba(0,0,0,0.18);
    }
    .ant-conversations-item { border-radius: 9px; margin-block: 2px; }
    .ant-conversations-item-active { background: #ececec !important; }
  `,
  executionSteps: css`
    width: min(100%, 720px); margin: 0 0 14px; overflow: hidden;
    border: 1px solid #e5e7e5; border-radius: 12px; background: #fafbfa;
    .execution-header { width: 100%; display: grid; grid-template-columns: 26px 1fr 16px; align-items: center; gap: 8px; border: 0; padding: 10px 12px; background: transparent; color: #303431; text-align: left; cursor: pointer; }
    .execution-header:hover { background: #f4f6f4; }
    .execution-state { width: 24px; height: 24px; display: grid; place-items: center; border-radius: 7px; color: #0d8f70; background: #e8f5f0; font-size: 12px; }
    .execution-done { font-weight: 800; }
    .execution-copy { display: grid; gap: 1px; }
    .execution-copy b { font-size: 12px; font-weight: 650; }
    .execution-copy small { color: #858a87; font-size: 10px; }
    .execution-header > svg { color: #929894; font-size: 10px; }
    .execution-body { padding: 5px 14px 12px; border-top: 1px solid #eceeec; background: #fff; }
    .ant-thought-chain-item-title { font-size: 12px; font-weight: 600; }
    .ant-thought-chain-item-description { color: #717773; font-size: 11px; line-height: 1.55; }
    .execution-description { display: grid; gap: 5px; }
    .execution-time { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; color: #8a918d; font: 500 9px/1.3 "IBM Plex Mono", "Noto Sans Mono", monospace; }
    .execution-time svg { font-size: 9px; }
    .execution-time b { margin-left: 3px; padding: 2px 5px; border-radius: 5px; background: #edf6f2; color: #0b8065; font-size: 9px; font-weight: 650; }
  `,
  chat: css`
    position: relative; height: 100%; width: 0; flex: 1;
    display: flex; flex-direction: column; overflow: hidden; background: #fff;
  `,
  bubbleList: css`
    flex: 1; overflow-y: auto; padding: 0 76px 20px 24px;
    scroll-behavior: smooth;
    &::-webkit-scrollbar { width: 6px; }
    &::-webkit-scrollbar-track { background: transparent; }
    &::-webkit-scrollbar-thumb {
      background: transparent;
      border-radius: 2px;
    }
    &:hover::-webkit-scrollbar-thumb {
      background: rgba(0,0,0,0.18);
    }
    .ant-bubble-list {
      overflow-y: visible !important;
    }
    .bubble-assistant .ant-bubble-content-filled {
      background: transparent;
    }
    .bubble-user .ant-bubble-content-filled {
      background: #f4f4f4;
      color: #0d0d0d;
      border-radius: 18px;
      padding: 10px 16px;
      box-shadow: none;
    }
    .bubble-user .ant-bubble-footer {
      margin-top: 4px;
      justify-content: flex-start;
    }
    .user-message-actions {
      min-height: 20px; display: flex; align-items: center; gap: 4px;
      padding: 3px 3px 0; opacity: 0; transform: translateY(-2px);
      pointer-events: none; transition: opacity .14s ease, transform .14s ease;
    }
    .bubble-user:hover .user-message-actions,
    .bubble-user:focus-within .user-message-actions {
      opacity: 1; transform: translateY(0); pointer-events: auto;
    }
    .user-copy-button.ant-btn {
      width: 25px; height: 25px; border: 0; border-radius: 7px;
      background: transparent; color: #777; box-shadow: none;
    }
    .user-copy-button.ant-btn:hover,
    .user-copy-button.ant-btn:focus-visible {
      color: #161616 !important; background: #ededed !important;
    }
    .user-copy-button.is-copied.ant-btn { color: #0d8f70; }
    .ant-bubble-content { color: #0d0d0d; }
  `,
  sender: css`
    position: relative; z-index: 3; padding: 10px 76px 16px 24px;
    border-top: 0; background: linear-gradient(180deg, rgba(255,255,255,0), #fff 32%);
    .ant-sender {
      max-width: 820px; margin: 0 auto; border-radius: 24px;
      border: 1px solid #d9d9d9; background: #fff;
      box-shadow: 0 2px 12px rgba(0,0,0,.08);
    }
    .ant-sender:focus-within { border-color: #b7b7b7; box-shadow: 0 3px 16px rgba(0,0,0,.10); }
    .ai-disclaimer { max-width: 820px; margin: 7px auto 0; color: #8b8b8b; font-size: 11px; line-height: 1.4; text-align: center; }
    textarea { outline: none; }
    textarea:focus-visible { outline: none; }
  `,
  welcome: css`
    display: flex; flex-direction: column; align-items: center;
    justify-content: center; height: 100%; color: #6b6b6b;
    &::before {
      content: "IoT"; display: grid; place-items: center; width: 52px; height: 52px;
      margin-bottom: 18px; border-radius: 16px; background: #0d0d0d; color: #fff;
      font-weight: 650; font-size: 14px; letter-spacing: .02em;
    }
  `,
  turnLocator: css`
    position: absolute; z-index: 5; right: 18px; top: 50%; transform: translateY(-50%);
    display: flex; flex-direction: column; align-items: center; gap: 6px;
    width: 38px; max-height: 58vh; padding: 10px 6px;
    overflow-y: auto; border: 1px solid #e5e5e5; border-radius: 18px;
    background: rgba(249,249,249,.92); box-shadow: 0 4px 18px rgba(0,0,0,.06);
    backdrop-filter: blur(12px);
    &::-webkit-scrollbar { display: none; }
  `,
  locatorIcon: css`
    display: grid; place-items: center; width: 24px; height: 24px;
    color: #8e8e8e; font-size: 12px; border-bottom: 1px solid #e8e8e8;
    padding-bottom: 6px; margin-bottom: 2px;
  `,
  locatorButton: css`
    appearance: none; display: grid; place-items: center; width: 25px; height: 25px;
    padding: 0; border: 0; border-radius: 999px; background: transparent;
    color: #777; font: 600 11px/1 inherit; cursor: pointer;
    transition: background .16s ease, color .16s ease, transform .16s ease;
    &:hover { color: #0d0d0d; background: #e7e7e7; transform: scale(1.06); }
    &[data-active="true"] { color: #fff; background: #10a37f; }
  `,
  formCard: css`
    width: min(560px, 100%); margin-top: 14px; padding: 18px;
    border: 1px solid #dedede; border-radius: 16px; background: #fafafa;
    box-shadow: 0 1px 2px rgba(0,0,0,.03);
    .form-kicker { display: flex; align-items: center; gap: 7px; color: #10a37f; font-size: 12px; font-weight: 650; }
    .form-title { margin-top: 8px; color: #171717; font-size: 15px; font-weight: 650; }
    .form-description { margin: 4px 0 14px; color: #6b6b6b; font-size: 13px; line-height: 1.55; }
    .form-field { margin-top: 10px; }
    .form-label { display: block; margin-bottom: 6px; color: #424242; font-size: 12px; font-weight: 600; }
    .ant-input { height: 40px; border-radius: 10px; background: #fff; }
    .form-actions { display: flex; justify-content: flex-end; margin-top: 14px; }
    .ant-btn-primary { background: #10a37f; box-shadow: none; }
    .ant-btn-primary:hover { background: #0d8f70 !important; }
  `,
}))

function HumanFeedbackCard({
  form,
  loading,
  className,
  onSubmit,
}: {
  form: PendingForm
  loading: boolean
  className: string
  onSubmit: (values: Record<string, string>) => void
}) {
  const [values, setValues] = useState<Record<string, string>>({})
  const valid = form.fields.every((field) => !field.required || values[field.name]?.trim())

  return (
    <section className={className} aria-label={form.title}>
      <div className="form-kicker"><SafetyCertificateOutlined /> Human Feedback</div>
      <div className="form-title">{form.title}</div>
      <div className="form-description">{form.description}</div>
      {form.fields.map((field) => (
        <div className="form-field" key={field.name}>
          <label className="form-label" htmlFor={`${form.form_id}-${field.name}`}>
            {field.label}{field.required ? " *" : ""}
          </label>
          <Input
            id={`${form.form_id}-${field.name}`}
            value={values[field.name] ?? ""}
            placeholder={field.placeholder}
            disabled={loading}
            onChange={(event) => setValues((current) => ({
              ...current,
              [field.name]: event.target.value,
            }))}
            onPressEnter={() => { if (valid && !loading) onSubmit(values) }}
          />
        </div>
      ))}
      <div className="form-actions">
        <Button type="primary" loading={loading} disabled={!valid} onClick={() => onSubmit(values)}>
          补充信息并继续
        </Button>
      </div>
    </section>
  )
}

function SourcesButton({ sources, onOpen }: { sources?: Source[]; onOpen: () => void }) {
  if (!sources || sources.length === 0) return null
  return (
    <Button
      size="small"
      shape="round"
      onClick={onOpen}
      style={{
        fontSize: 12,
        padding: "0 12px",
        height: 28,
        color: "#4b4b4b",
        background: "#f7f7f7",
        border: "1px solid #e4e4e4",
      }}
    >
      📖 证据来源 ({sources.length})
    </Button>
  )
}

function SourcesDrawer({ sources, open, onClose }: { sources?: Source[]; open: boolean; onClose: () => void }) {
  return (
    <Drawer
      title={`证据来源 (${sources?.length ?? 0})`}
      open={open}
      onClose={onClose}
      width={420}
    >
      <div className="space-y-2">
        {(sources ?? []).map((s, i) => (
          <div
            key={i}
            className="p-3 rounded-lg border border-gray-100 cursor-pointer transition-colors hover:bg-neutral-50 hover:border-neutral-300"
            onClick={() => { if (s.source_url) window.open(s.source_url, "_blank", "noopener") }}
          >
            <div className="font-medium text-sm mb-1">
              [{i + 1}] {s.title}
              {s.section && <span className="text-gray-400 font-normal"> | {s.section}</span>}
            </div>
            {s.text && (
              <div className="text-xs text-gray-400 mb-1 line-clamp-2">{s.text}</div>
            )}
            {s.tools && s.tools.length > 0 && (
              <div className="mb-1 flex gap-1 flex-wrap">
                {s.tools.map((tool) => <Tag key={tool} color="green">{tool}</Tag>)}
              </div>
            )}
            {s.source_type !== "live_data" && s.score != null && s.score_type === "reranker" && (
              <div className="text-xs text-gray-400">
                相关度: {(s.score * 100).toFixed(1)}%
              </div>
            )}
          </div>
        ))}
      </div>
    </Drawer>
  )
}

function TurnLocator({
  turns,
  activeTurn,
  onJump,
  classNames,
}: {
  turns: Array<{ id: string; label: string }>
  activeTurn: number
  onJump: (index: number) => void
  classNames: { rail: string; icon: string; button: string }
}) {
  if (turns.length < 2) return null
  return (
    <nav className={classNames.rail} aria-label="对话问题定位">
      <span className={classNames.icon}><AimOutlined /></span>
      {turns.map((turn, index) => (
        <Tooltip key={turn.id} title={`${index + 1}. ${turn.label}`} placement="left">
          <button
            type="button"
            className={classNames.button}
            data-active={activeTurn === index}
            aria-label={`定位到第 ${index + 1} 个问题：${turn.label}`}
            onClick={() => onJump(index)}
          >
            {index + 1}
          </button>
        </Tooltip>
      ))}
    </nav>
  )
}

export default function ChatPage() {
  const { styles } = useStyles()
  const navigate = useNavigate()
  const { sessionId } = useParams<{ sessionId: string }>()
  const senderRef = useRef<GetRef<typeof Sender>>(null)
  const listRef = useRef<HTMLDivElement>(null)

  // ── Session ──
  const [drawerSources, setDrawerSources] = useState<Source[] | null>(null)
  const [traceRunId, setTraceRunId] = useState<string | null>(null)
  const [sessions, setSessions] = useState<SessionItem[]>([])
  const [retrievalSettings, setRetrievalSettings] = useState<RetrievalSettings>(loadRetrievalSettings)
  const [sessionSearch, setSessionSearch] = useState("")
  const [renameTarget, setRenameTarget] = useState<string | null>(null)
  const [renameTitle, setRenameTitle] = useState("")
  const [renaming, setRenaming] = useState(false)
  const [userMenuOpen, setUserMenuOpen] = useState(false)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [memoryOpen, setMemoryOpen] = useState(false)
  const [memories, setMemories] = useState<LongTermMemory[]>([])
  const [memoryDraft, setMemoryDraft] = useState("")
  const [memoryDraftType, setMemoryDraftType] = useState<LongTermMemory["type"]>("preference")
  const [memoryLoading, setMemoryLoading] = useState(false)
  const [messageFeedback, setMessageFeedback] = useState<Record<string, "helpful" | "unhelpful">>({})
  const sessionRef = useRef(`_new_${crypto.randomUUID()}`)

  useEffect(() => {
    localStorage.setItem("iotrag_retrieval_settings", JSON.stringify(retrievalSettings))
  }, [retrievalSettings])

  const fetchSessions = useCallback(async () => {
    const res = await fetch("/api/sessions")
    if (res.ok) {
      const items = await res.json() as Array<SessionItem | string>
      setSessions(items.map(item => typeof item === "string" ? { id: item, title: item } : item))
    }
  }, [])

  const loadMemories = useCallback(async () => {
    setMemoryLoading(true)
    try {
      const response = await fetch(`/api/memories?user_id=${USER_ID}`)
      if (!response.ok) throw new Error((await response.json()).detail || "加载失败")
      setMemories((await response.json()).items || [])
    } catch (error) {
      Modal.error({ title: "无法读取长期记忆", content: (error as Error).message })
    } finally {
      setMemoryLoading(false)
    }
  }, [])

  const createMemory = async () => {
    if (!memoryDraft.trim()) return
    const response = await fetch("/api/memories", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ user_id: USER_ID, type: memoryDraftType, content: memoryDraft.trim() }) })
    if (!response.ok) return Modal.error({ title: "无法保存长期记忆", content: (await response.json()).detail || "保存失败" })
    setMemoryDraft("")
    await loadMemories()
  }

  const saveMemory = async (item: LongTermMemory) => {
    const response = await fetch(`/api/memories/${item.memory_id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ user_id: USER_ID, type: item.type, content: item.content }) })
    if (!response.ok) Modal.error({ title: "无法修改长期记忆", content: (await response.json()).detail || "修改失败" })
    else await loadMemories()
  }

  const removeMemory = async (memoryId: string) => {
    const response = await fetch(`/api/memories/${memoryId}?user_id=${USER_ID}`, { method: "DELETE" })
    if (response.ok) await loadMemories()
  }

  const submitMessageFeedback = async (index: number, rating: "helpful" | "unhelpful") => {
    const item = messages[index]
    const question = [...messages.slice(0, index)].reverse().find(message => message.message.role === "user")?.message.content || ""
    const response = await fetch("/api/feedback", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        user_id: USER_ID, session_id: sessionRef.current, message_id: item.id,
        run_id: item.runId || item.id, rating, question, answer: item.message.content,
        sources: item.message.sources || [],
      }),
    })
    if (response.ok) setMessageFeedback(current => ({ ...current, [item.id]: rating }))
  }

  useEffect(() => { fetchSessions() }, [fetchSessions])

  // ── Conversations ──
  const { conversations, setConversations } = useXConversations({ defaultConversations: [] })
  const activeKey = sessionId ?? ""

  // Sync server sessions into conversation list
  useEffect(() => {
    setConversations(sessions.map((session) => ({ key: session.id, label: session.title })))
  }, [sessions, setConversations])

  const adoptPersistedSession = useCallback((value: unknown) => {
    const sid = String(value || "")
    if (!sid || sid.startsWith("_") || sid.startsWith("new")) return
    sessionRef.current = sid
    setSessions((current) => current.some(item => item.id === sid) ? current : [...current, { id: sid, title: "新对话" }])
    navigate(`/chat/${encodeURIComponent(sid)}`, { replace: true })
  }, [navigate])

  // ── Chat (manual SSE + flushSync to bypass React 18 batching) ──
  const [messages, setMessages] = useState<MessageItem[]>([])
  const [isRequesting, setIsRequesting] = useState(false)
  const [activeTurn, setActiveTurn] = useState(0)
  const [copiedMessageId, setCopiedMessageId] = useState<string | null>(null)
  const abortRef = useRef<AbortController | null>(null)
  const copyResetRef = useRef<number | null>(null)

  useEffect(() => () => {
    if (copyResetRef.current != null) window.clearTimeout(copyResetRef.current)
  }, [])

  const copyUserMessage = useCallback(async (messageId: string, content: string) => {
    try {
      await navigator.clipboard.writeText(content)
      setCopiedMessageId(messageId)
      if (copyResetRef.current != null) window.clearTimeout(copyResetRef.current)
      copyResetRef.current = window.setTimeout(() => {
        setCopiedMessageId((current) => current === messageId ? null : current)
      }, 1600)
    } catch {
      Modal.error({ title: "复制失败", content: "浏览器未允许访问剪贴板，请检查页面权限后重试。" })
    }
  }, [])

  const userTurns = messages
    .filter((item) => item.message.role === "user")
    .map((item) => ({ id: item.id, label: item.message.content.slice(0, 42) }))

  const send = useCallback(async (text: string) => {
    const q = text.trim()
    if (!q || isRequesting) return
    setIsRequesting(true)

    const userMsg: MessageItem = { id: nextId(), message: { content: q, role: "user" }, status: "local" }
    const asstId = nextId()
    const acceptedAt = performance.now()
    const requestStartedAt = new Date().toISOString()
    let requestChain: TimedThoughtChainItem[] = [{
      key: `request:${asstId}`,
      title: "接收用户问题",
      description: "请求已接收，正在选择执行路径",
      status: "loading",
      traceId: `request:${asstId}`,
      startedAt: requestStartedAt,
    }]
    const asstMsg: MessageItem = {
      id: asstId,
      message: { content: "", role: "assistant" },
      status: "loading",
      chain: requestChain,
    }
    setMessages((prev) => [...prev, userMsg, asstMsg])

    // Let React commit the local acknowledgement before any network work starts.
    await new Promise<void>((resolve) => requestAnimationFrame(() => resolve()))

    const ctrl = new AbortController()
    abortRef.current = ctrl

    try {
      // Keep the existing true-streaming RAG path. Only diagnostic/resource
      // queries enter the resumable LangGraph workflow.
      const preflightRes = await fetch("/api/diagnostic/preflight", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q, session_id: sessionRef.current, user_id: USER_ID }),
        signal: ctrl.signal,
      })
      if (preflightRes.ok) {
        const preflight = await preflightRes.json() as { is_diagnostic?: boolean; task_type?: string }
        const preflightMs = Math.max(1, Math.round(performance.now() - acceptedAt))
        const requestCompletedAt = new Date().toISOString()
        requestChain = requestChain.map((step) => ({
          ...step,
          status: "success" as const,
          description: `请求分类完成（${preflightMs} ms），进入${preflight.is_diagnostic ? "设备诊断工作流" : "知识库问答工作流"}`,
          completedAt: requestCompletedAt,
          durationMs: preflightMs,
        }))
        setMessages((prev) => prev.map((item) => item.id === asstId ? {
          ...item,
          status: "updating",
          chain: requestChain,
        } : item))
        if (preflight.is_diagnostic) {
          setMessages((prev) => prev.map((item) => item.id === asstId
            ? {
              ...item,
              status: "updating",
              chain: requestChain,
            }
            : item))
          const diagnosticRes = await fetch("/api/diagnostic/runs/stream", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ query: q, session_id: sessionRef.current, user_id: USER_ID }),
            signal: ctrl.signal,
          })
          let diagnosticChain: TimedThoughtChainItem[] = requestChain
          let diagnosticContent = ""
          let diagnosticSources: Source[] = []
          let diagnosticIntent = "diagnosis"
          let pendingForm: PendingForm | undefined
          let diagnosticRunId = ""
          let interruptId: string | undefined
          for await (const { event, data } of readSse(diagnosticRes)) {
            if (event === "trace") {
              diagnosticChain = mergeTrace(diagnosticChain, data)
            } else if (event === "tool_result") {
              diagnosticChain = mergeToolResult(diagnosticChain, data)
            } else if (event === "form_required" || event === "diagnosis") {
              const result = data as unknown as DiagnosticRunResponse
              diagnosticContent = event === "form_required" ? "继续诊断前，请补充下面的必要信息。" : result.answer ?? ""
              diagnosticSources = result.sources ?? []
              diagnosticIntent = result.task_type || diagnosticIntent
              pendingForm = result.form
              diagnosticRunId = result.run_id
              interruptId = result.interrupt_id
            } else if (event === "done") {
              const sid = String(data.session_id || "")
              adoptPersistedSession(sid)
              if (sid && !sid.startsWith("_")) fetchSessions()
            } else if (event === "error") {
              throw new Error(String(data.message || "诊断执行失败"))
            }
            setMessages((prev) => prev.map((item) => item.id === asstId ? {
              ...item,
              message: { content: diagnosticContent, role: "assistant", sources: diagnosticSources, intent: diagnosticIntent },
              status: event === "done" || event === "form_required" ? "success" : "updating",
              chain: diagnosticChain,
              pendingForm,
              runId: diagnosticRunId || item.runId,
              interruptId,
            } : item))
          }
          return
        }
      }

      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          session_id: sessionRef.current,
          user_id: USER_ID,
          retrieval_settings: {
            relevance_threshold: retrievalSettings.relevanceThreshold,
            reranker_enabled: retrievalSettings.rerankerEnabled,
          },
        }),
        signal: ctrl.signal,
      })
      if (!res.ok || !res.body) throw new Error("请求失败")

      const reader = res.body.getReader()
      const dec = new TextDecoder()
      let buf = ""
      let content = ""
      let sources: Source[] = []
      let intent = ""
      let chain: TimedThoughtChainItem[] = requestChain
      let think = ""
      let thinkDone = false
      let runId = ""

      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        buf += dec.decode(value, { stream: true })
        const parts = buf.split(/\n\n|\r\n\r\n/)
        buf = parts.pop() || ""

        let changed = false; let isDone = false
        for (const part of parts) {
          const lines = part.split(/\r?\n/)
          let ev = ""; let ds = ""
          for (const l of lines) {
            const t = l.trim()
            if (t.startsWith("event:")) ev = t.slice(6).trim()
            if (t.startsWith("data:")) ds = t.slice(5).trim()
          }
          if (!ds) continue
          let data: Record<string, unknown> = {}
          try { data = JSON.parse(ds) } catch { continue }

          if (ev === "trace") {
            chain = mergeTrace(chain, data)
            if (data.run_id) runId = String(data.run_id)
            changed = true
          } else if (ev === "think") {
            think += data.content as string
            changed = true
          } else if (ev === "delta") {
            if (!thinkDone) thinkDone = true
            if (typeof data.content === "string") content += data.content
            if (data.sources) sources = data.sources as Source[]
            if (data.intent) intent = data.intent as string
            changed = true
          } else if (ev === "done") {
            changed = true; isDone = true
            if (data.run_id) runId = String(data.run_id)
            const completedAt = new Date().toISOString()
            chain = chain.map((item) => ({
              ...item,
              status: "success" as const,
              completedAt: item.completedAt || completedAt,
              durationMs: item.durationMs ?? durationBetween(item.startedAt, item.completedAt || completedAt),
            }))
            if (data.session_id && !String(data.session_id).startsWith("_") && !String(data.session_id).startsWith("new")) {
              const sid = data.session_id as string
              fetchSessions()
              // 持久化思考数据到 localStorage
              try {
                const hist = JSON.parse(localStorage.getItem("think_meta") || "{}")
                hist[sid] = { chain, think }
                localStorage.setItem("think_meta", JSON.stringify(hist))
              } catch { /* ignore */ }
              adoptPersistedSession(sid)
            }
          }
        }
        if (changed) {
          const status: MessageItem["status"] = isDone ? "success" : "updating"
          setMessages((prev) =>
            prev.map((m) =>
              m.id === asstId ? { ...m, message: { content, role: "assistant", sources, intent }, status, chain, think, runId: runId || m.runId } : m,
            ),
          )
        }
      }
    } catch (err) {
      if ((err as Error).name === "AbortError") return
      setMessages((prev) =>
        prev.map((m) =>
          m.id === asstId ? { ...m, message: { content: "请求失败，请重试", role: "assistant" }, status: "error" } : m,
        ),
      )
    } finally {
      setIsRequesting(false)
      abortRef.current = null
      if (sessionRef.current.startsWith("_new_")) fetchSessions()
    }
  }, [isRequesting, fetchSessions, adoptPersistedSession, retrievalSettings])

  const resumeDiagnostic = useCallback(async (
    messageId: string,
    runId: string,
    interruptId: string | undefined,
    form: PendingForm,
    values: Record<string, string>,
  ) => {
    if (isRequesting) return
    setIsRequesting(true)
    setMessages((prev) => prev.map((item) => item.id === messageId
      ? {
        ...item,
        status: "updating",
        pendingForm: undefined,
        chain: [
          ...(item.chain ?? []).map((step) => ({ ...step, status: "success" as const })),
          {
            title: "已接收设备信息，从 checkpoint 恢复诊断",
            status: "loading" as const,
            startedAt: new Date().toISOString(),
          },
        ],
      }
      : item))
    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(runId)}/resume/stream`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ checkpoint_id: interruptId, values }),
      })
      let chain: TimedThoughtChainItem[] = []
      let result: DiagnosticRunResponse | undefined
      for await (const { event, data } of readSse(res)) {
        if (event === "trace") chain = mergeTrace(chain, data)
        if (event === "tool_result") {
          chain = mergeToolResult(chain, data)
        }
        if (event === "diagnosis" || event === "form_required") result = data as unknown as DiagnosticRunResponse
        if (event === "error") throw new Error(String(data.message || "恢复诊断失败"))
        setMessages((prev) => prev.map((item) => item.id === messageId ? {
          ...item,
          message: result ? {
            content: result.answer ?? "诊断已完成。",
            role: "assistant",
            sources: result.sources ?? [],
            intent: result.task_type,
          } : item.message,
          status: event === "done" ? "success" : "updating",
          chain,
          pendingForm: result?.form,
          runId: result?.run_id ?? item.runId,
          interruptId: result?.interrupt_id,
        } : item))
        if (event === "done") {
          const sid = String(data.session_id || "")
          adoptPersistedSession(sid)
        }
      }
    } catch {
      setMessages((prev) => prev.map((item) => item.id === messageId
        ? {
          ...item,
          message: { ...item.message, content: "恢复诊断失败，请刷新待补表单后重试。" },
          status: "error",
          pendingForm: form,
        }
        : item))
    } finally {
      setIsRequesting(false)
    }
  }, [isRequesting, adoptPersistedSession])

  // After each response, refresh sessions from server
  const [wasRequesting, setWasRequesting] = useState(false)
  useEffect(() => {
    if (wasRequesting && !isRequesting) {
      fetchSessions()
    }
    setWasRequesting(isRequesting)
  }, [isRequesting, wasRequesting, fetchSessions])

  // Auto-scroll & focus
  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: "smooth" })
  }, [messages])

  const jumpToTurn = useCallback((turnIndex: number) => {
    const userBubbles = listRef.current?.querySelectorAll<HTMLElement>(".bubble-user")
    userBubbles?.[turnIndex]?.scrollIntoView({ behavior: "smooth", block: "start" })
    setActiveTurn(turnIndex)
  }, [])

  useEffect(() => {
    const container = listRef.current
    if (!container) return
    const updateActiveTurn = () => {
      const userBubbles = container.querySelectorAll<HTMLElement>(".bubble-user")
      if (userBubbles.length === 0) return
      const marker = container.getBoundingClientRect().top + 150
      let current = 0
      userBubbles.forEach((bubble, index) => {
        if (bubble.getBoundingClientRect().top <= marker) current = index
      })
      setActiveTurn(current)
    }
    container.addEventListener("scroll", updateActiveTurn, { passive: true })
    updateActiveTurn()
    return () => container.removeEventListener("scroll", updateActiveTurn)
  }, [messages.length])

  useEffect(() => { senderRef.current?.focus({ cursor: "end" }) }, [])

  const handleSend = (text: string) => {
    send(text)
    // 手动清空输入框 (Sender 组件默认不清空)
    setTimeout(() => {
      const el = document.querySelector(".ant-sender textarea") as HTMLTextAreaElement | null
      if (el) { el.value = ""; el.dispatchEvent(new Event("input", { bubbles: true })) }
    }, 0)
  }

  const handleNewConv = () => {
    abortRef.current?.abort()
    sessionRef.current = `_new_${crypto.randomUUID()}`
    setIsRequesting(false)
    setMessages([])
    setTraceRunId(null)
    navigate("/chat")
  }

  const handleSwitchConv = (key: string) => {
    abortRef.current?.abort()
    setIsRequesting(false)
    setTraceRunId(null)
    sessionRef.current = key
    navigate(`/chat/${encodeURIComponent(key)}`)
  }

  // Load history after conversation switch (useEffect to avoid useXChat internal reset race)
  useEffect(() => {
    if (!sessionId) {
      sessionRef.current = `_new_${crypto.randomUUID()}`
      setMessages([])
      return
    }
    sessionRef.current = sessionId
    setMessages([])
    let cancelled = false
    fetch(`/api/sessions/${encodeURIComponent(sessionId)}`)
      .then(async (response) => {
        if (!response.ok) throw new Error(response.status === 404 ? "SESSION_NOT_FOUND" : "SESSION_LOAD_FAILED")
        return response.json()
      })
      .then((data) => {
        if (cancelled) return
        const history: Array<{ role: string; content: string; sources?: Source[]; run_id?: string }> = data.messages ?? []
        // 恢复思考数据
        let thinkMeta: Record<string, { chain?: TimedThoughtChainItem[]; think?: string }> = {}
        try { thinkMeta = JSON.parse(localStorage.getItem("think_meta") || "{}") } catch { /* */ }
        const saved = thinkMeta[sessionId]
        let id = 0; let asstIdx = 0
        setMessages(
          history.map((m) => {
            id++
            const role = m.role as "user" | "assistant"
            if (role === "assistant") asstIdx++
            // 只给最后一条 assistant 消息附加思考数据
            const isLastAsst = role === "assistant" && asstIdx === history.filter((h) => h.role === "assistant").length
            return {
              id: `hist_${sessionId}_${id}`,
              message: { content: m.content, role, sources: m.sources },
              status: "success" as const,
              chain: isLastAsst ? saved?.chain : undefined,
              think: isLastAsst ? saved?.think : undefined,
              runId: m.run_id,
            }
          }),
        )
      })
      .catch(() => {
        if (cancelled) return
        setMessages([])
        sessionRef.current = `_new_${crypto.randomUUID()}`
        navigate("/chat", { replace: true })
      })
    return () => { cancelled = true }
  }, [sessionId, navigate])

  const handleDeleteConv = (key: string) => {
    if (key !== "_new_" && !key.startsWith("_new_")) {
      fetch(`/api/sessions/${encodeURIComponent(key)}`, { method: "DELETE" })
    }
    setSessions((current) => current.filter((session) => session.id !== key))
    if (key === activeKey) {
      sessionRef.current = `_new_${crypto.randomUUID()}`
      setMessages([])
      navigate("/chat", { replace: true })
    }
    fetchSessions()
  }

  const openRename = (key: string) => {
    setRenameTarget(key)
    setRenameTitle(sessions.find(session => session.id === key)?.title || "")
  }

  const handleRenameConv = async () => {
    const sessionKey = renameTarget
    const title = renameTitle.trim()
    if (!sessionKey || !title) {
      setRenameTarget(null)
      return
    }
    setRenaming(true)
    try {
      const response = await fetch(`/api/sessions/${encodeURIComponent(sessionKey)}`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title }),
      })
      if (!response.ok) {
        const error = await response.json().catch(() => ({})) as { detail?: string }
        throw new Error(error.detail || "重命名失败")
      }
      const result = await response.json() as { session_id: string; title: string }
      setSessions((current) => current.map((item) => item.id === sessionKey ? { ...item, title: result.title } : item))
      setRenameTarget(null)
      fetchSessions()
    } catch (error) {
      Modal.error({ title: "无法重命名对话", content: (error as Error).message })
    } finally {
      setRenaming(false)
    }
  }

  // ── Bubble role config ──
  const role: BubbleListProps["role"] = {
    assistant: {
      placement: "start",
      className: "bubble-assistant",
      contentRender: (content, { status, extraInfo }) => {
        const text = String(content)
        const extra = (extraInfo || {}) as {
          chain?: TimedThoughtChainItem[]
          think?: string
          pendingForm?: PendingForm
          runId?: string
          interruptId?: string
          messageId?: string
        }
        const hasChain = !!(extra.chain && extra.chain.length > 0)
        return (
          <div>
            {hasChain && (
              <ExecutionSteps
                items={extra.chain ?? []}
                running={status === "loading" || status === "updating"}
                className={styles.executionSteps}
              />
            )}
            {extra.think && (
              <div className="mb-3">
                <Think
                  title={String(content).length > 0 ? "已思考" : "思考中..."}
                  defaultExpanded={true}
                  loading={String(content).length === 0}
                >
                  <div className="text-sm text-gray-500 whitespace-pre-wrap">{extra.think}</div>
                </Think>
              </div>
            )}
            {!text && (status === "loading" || status === "updating") ? (
              <span className="text-gray-400 text-sm animate-pulse">…</span>
            ) : status === "updating" || status === "loading" ? (
              <div className="text-sm leading-relaxed whitespace-pre-wrap">{text}</div>
            ) : text ? (
              <XMarkdown paragraphTag="div" className="x-markdown-light text-sm leading-relaxed">{text}</XMarkdown>
            ) : null}
            {extra.pendingForm && extra.runId && extra.messageId && (
              <HumanFeedbackCard
                form={extra.pendingForm}
                loading={isRequesting}
                className={styles.formCard}
                onSubmit={(values) => resumeDiagnostic(
                  extra.messageId!, extra.runId!, extra.interruptId, extra.pendingForm!, values,
                )}
              />
            )}
          </div>
        )
      },
      footer: (_content, { key, status: msgStatus }) => {
        if (!key) return null
        const idx = messages.findIndex((m) => m.id === key)
        if (idx < 0) return null
        const msg = messages[idx].message as ChatMessage
        const runId = messages[idx].runId

        if (msgStatus === "error" || msgStatus === "abort") {
          return (
            <Button
              size="small"
              type="link"
              icon={<ReloadOutlined />}
              className="text-xs"
              onClick={() => {
                const userIdx = [...messages].reverse().findIndex(
                  (m) => m.status !== "error" && m.status !== "abort" && (m.message as ChatMessage).role === "user",
                )
                const userMsg = userIdx >= 0 ? [...messages].reverse()[userIdx].message as ChatMessage : null
                if (userMsg) send(userMsg.content)
              }}
            >
              重试
            </Button>
          )
        }

        return (
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
            <SourcesButton sources={msg.sources} onOpen={() => setDrawerSources(msg.sources ?? null)} />
            {runId && (
              <Button
                size="small"
                shape="round"
                onClick={() => setTraceRunId(runId)}
                style={{
                  fontSize: 12,
                  padding: "0 12px",
                  height: 28,
                  color: "#4b4b4b",
                  background: "#f7f7f7",
                  border: "1px solid #e4e4e4",
                }}
              >
                Trace
              </Button>
            )}
            <Tooltip title="回答有帮助"><Button size="small" shape="circle" type={messageFeedback[String(key)] === "helpful" ? "primary" : "default"} icon={<LikeOutlined />} onClick={() => void submitMessageFeedback(idx, "helpful")} /></Tooltip>
            <Tooltip title="回答需要改进"><Button size="small" shape="circle" danger={messageFeedback[String(key)] === "unhelpful"} icon={<DislikeOutlined />} onClick={() => void submitMessageFeedback(idx, "unhelpful")} /></Tooltip>
          </div >
        )
      },
    },
    user: {
      placement: "end",
      className: "bubble-user",
      footer: (_content, { key }) => {
        const messageId = String(key || "")
        const content = messages.find((item) => item.id === messageId)?.message.content
        if (!messageId || !content) return null
        const copied = copiedMessageId === messageId
        return (
          <div className="user-message-actions">
            <Tooltip title={copied ? "已复制" : "复制"}>
              <Button
                type="text"
                size="small"
                aria-label={copied ? "已复制用户消息" : "复制用户消息"}
                className={`user-copy-button${copied ? " is-copied" : ""}`}
                icon={copied ? <CheckOutlined /> : <CopyOutlined />}
                onClick={() => void copyUserMessage(messageId, content)}
              />
            </Tooltip>
          </div>
        )
      },
    },
  }

  return (
    <XProvider>
      <div className={styles.layout}>
        {/* Sidebar */}
        <div className={styles.side}>
          <div className={styles.logo}>
            <span>IoT 智能助手</span>
            <div className="logo-actions">
              <Popover
                trigger="click"
                placement="bottomLeft"
                content={<Input
                  allowClear
                  autoFocus
                  prefix={<SearchOutlined />}
                  placeholder="搜索历史对话"
                  value={sessionSearch}
                  onChange={(event) => setSessionSearch(event.target.value)}
                  style={{ width: 250 }}
                />}
              >
                <Tooltip><Button shape="circle" icon={<SearchOutlined />} /></Tooltip>
              </Popover>
            </div>
          </div>
          <Conversations
            className={styles.convList}
            creation={{ onClick: handleNewConv }}
            items={conversations
              .filter(({ key, label }) => `${key} ${label}`.toLowerCase().includes(sessionSearch.trim().toLowerCase()))
              .map(({ key, label }) => ({
                key,
                label: key === activeKey && isRequesting ? `⏳ ${label}` : label,
              }))}
            activeKey={activeKey || undefined}
            onActiveChange={handleSwitchConv}
            menu={(conv) => ({
              items: [
                {
                  label: "重命名",
                  key: "rename",
                  icon: <EditOutlined />,
                  onClick: () => openRename(conv.key),
                },
                {
                  label: "删除",
                  key: "delete",
                  icon: <DeleteOutlined />,
                  danger: true,
                  onClick: () => handleDeleteConv(conv.key),
                },
              ],
            })}
          />
          <div className={styles.sideFooter}>
            <Popover
              placement="topLeft"
              trigger="click"
              open={userMenuOpen}
              onOpenChange={setUserMenuOpen}
              content={<div className={styles.userMenu}>
                <button type="button" className="user-menu-item" onClick={() => { setUserMenuOpen(false); setSettingsOpen(true) }}><SettingOutlined /> 对话设置</button>
                <button type="button" className="user-menu-item" onClick={() => { setUserMenuOpen(false); navigate("/lab/overview") }}><ExperimentOutlined /> Agent 评估优化</button>
              </div>}
            >
              <button type="button" className="user-trigger" aria-expanded={userMenuOpen}>
                <Avatar size={32} className="user-avatar">I</Avatar>
                <span className="user-copy"><b>演示用户</b><small>IoT 智能助手</small></span>
                <MoreOutlined className="user-more" />
              </button>
            </Popover>
          </div>
        </div>

        <Modal title="对话设置" open={settingsOpen} onCancel={() => setSettingsOpen(false)} footer={<Button type="primary" onClick={() => setSettingsOpen(false)}>完成</Button>} width={480}>
          <div style={{ display: "grid", gap: 24, padding: "8px 0 4px" }}>
            <div>
              <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 8 }}>
                <span>相关度阈值</span>
                <b>{retrievalSettings.relevanceThreshold.toFixed(2)}</b>
              </div>
              <Slider
                min={0}
                max={1}
                step={0.05}
                value={retrievalSettings.relevanceThreshold}
                onChange={(value) => setRetrievalSettings((current) => ({ ...current, relevanceThreshold: value }))}
              />
              <div style={{ color: "#8a8a8a", fontSize: 12 }}>低于阈值的知识证据不会进入答案生成。</div>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 24 }}>
              <div><div>启用 Reranker</div><small style={{ color: "#8a8a8a" }}>使用本地模型精排候选证据，实际设备以 Trace 为准</small></div>
              <Switch
                checked={retrievalSettings.rerankerEnabled}
                onChange={(checked) => setRetrievalSettings((current) => ({ ...current, rerankerEnabled: checked }))}
              />
            </div>
          </div>
        </Modal>

        <Modal title="长期记忆" open={memoryOpen} onCancel={() => setMemoryOpen(false)} footer={null} width={720}>
          <p style={{ color: "#737373", marginTop: 0 }}>只保存你明确确认的偏好、环境事实和已解决案例；这些内容用于个性化上下文，不会伪装成知识库证据。</p>
          <div style={{ display: "flex", gap: 8, marginBottom: 18 }}>
            <Select style={{ width: 130 }} value={memoryDraftType} options={MEMORY_TYPE_OPTIONS} onChange={setMemoryDraftType} />
            <Input value={memoryDraft} maxLength={500} placeholder="输入一条已确认的信息" onChange={event => setMemoryDraft(event.target.value)} onPressEnter={() => void createMemory()} />
            <Button type="primary" disabled={!memoryDraft.trim()} onClick={() => void createMemory()}>添加</Button>
          </div>
          <div style={{ display: "grid", gap: 10, maxHeight: 420, overflow: "auto" }}>
            {!memoryLoading && memories.length === 0 && <div style={{ color: "#8a8a8a", textAlign: "center", padding: 36 }}>暂无长期记忆</div>}
            {memories.map(item => <div key={item.memory_id} style={{ display: "grid", gridTemplateColumns: "130px 1fr auto auto", gap: 8, alignItems: "center", padding: 10, border: "1px solid #e5e5e5", borderRadius: 10 }}>
              <Select value={item.type} options={MEMORY_TYPE_OPTIONS} onChange={type => setMemories(current => current.map(memory => memory.memory_id === item.memory_id ? { ...memory, type } : memory))} />
              <Input value={item.content} maxLength={500} onChange={event => setMemories(current => current.map(memory => memory.memory_id === item.memory_id ? { ...memory, content: event.target.value } : memory))} />
              <Button onClick={() => void saveMemory(item)}>保存</Button>
              <Popconfirm title="删除这条长期记忆？" onConfirm={() => void removeMemory(item.memory_id)}><Button danger icon={<DeleteOutlined />} /></Popconfirm>
            </div>)}
          </div>
        </Modal>

        {/* Chat */}
        <div className={styles.chat}>
          <div className={styles.bubbleList} ref={listRef}>
            {messages.length === 0 ? (
              <div className={styles.welcome}>
                <p className="text-lg font-medium mb-1">IoT 智能助手</p>
                <p className="text-sm text-gray-400">输入问题，获取基于知识库文档的 AI 回答</p>
              </div>
            ) : (
              <Bubble.List
                style={{ maxWidth: 900, margin: "16px auto" }}
                items={messages.map((m) => ({
                  ...m.message,
                  key: m.id,
                  status: m.status,
                  extraInfo: m.message.role === "assistant"
                    ? {
                      chain: m.chain,
                      think: m.think,
                      pendingForm: m.pendingForm,
                      runId: m.runId,
                      interruptId: m.interruptId,
                      messageId: m.id,
                    }
                    : undefined,
                }))}
                role={role}
              />
            )}
          </div>
          <TurnLocator
            turns={userTurns}
            activeTurn={activeTurn}
            onJump={jumpToTurn}
            classNames={{
              rail: styles.turnLocator,
              icon: styles.locatorIcon,
              button: styles.locatorButton,
            }}
          />
          <div className={styles.sender}>
            <Sender
              ref={senderRef}
              loading={isRequesting}
              onSubmit={handleSend}
              onCancel={() => { abortRef.current?.abort(); setIsRequesting(false) }}
              placeholder="输入问题，Enter 发送"
              autoSize={{ minRows: 2, maxRows: 6 }}
            />
            <div className="ai-disclaimer">内容由 AI 生成，请仔细甄别</div>
          </div>
        </div>
      </div>
      <SourcesDrawer
        sources={drawerSources ?? undefined}
        open={drawerSources !== null}
        onClose={() => setDrawerSources(null)}
      />
      <Drawer title="Agent Trace" width={620} open={traceRunId !== null} onClose={() => setTraceRunId(null)}>
        {traceRunId && <TracePanel apiUrl={`/api/runs/${encodeURIComponent(traceRunId)}`} />}
      </Drawer>
      <Modal
        title="重命名对话"
        open={renameTarget !== null}
        okText="保存"
        cancelText="取消"
        confirmLoading={renaming}
        okButtonProps={{ disabled: !renameTitle.trim() }}
        onOk={handleRenameConv}
        onCancel={() => setRenameTarget(null)}
      >
        <Input
          autoFocus
          maxLength={60}
          showCount
          value={renameTitle}
          onChange={(event) => setRenameTitle(event.target.value)}
          onPressEnter={handleRenameConv}
          placeholder="输入新的对话标题"
        />
      </Modal>
    </XProvider>
  )
}
