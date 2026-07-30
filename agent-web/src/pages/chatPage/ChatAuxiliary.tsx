import { useEffect, useRef, useState } from "react"
import { ThoughtChain } from "@ant-design/x"
import type { ThoughtChainItemType } from "@ant-design/x"
import { Button, Drawer, Input, Tag, Tooltip } from "antd"
import {
  AimOutlined,
  ClockCircleOutlined,
  DownOutlined,
  LoadingOutlined,
  RightOutlined,
  SafetyCertificateOutlined,
} from "@ant-design/icons"

import type { Source } from "./IoTRAGProvider"
import type { PendingForm, TimedThoughtChainItem } from "./types"
import {
  formatStepDuration,
  formatStepTime,
} from "./traceModel"

export function ExecutionSteps({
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
      ? Math.max(
        0,
        (item.completedAt ? new Date(item.completedAt).getTime() : now)
          - new Date(item.startedAt).getTime(),
      )
      : undefined)
    return {
      ...item,
      description: <div className="execution-description">
        <span>{item.description}</span>
        <span className="execution-time">
          <ClockCircleOutlined />
          {formatStepTime(item.startedAt)}
          {item.completedAt
            ? ` → ${formatStepTime(item.completedAt)}`
            : active ? " · 执行中" : " · 结束时间未记录"}
          <b>
            {liveDuration == null && active
              ? "执行中"
              : formatStepDuration(liveDuration)}
          </b>
        </span>
      </div>,
    }
  })
  const startedTimes = items
    .map((item) => item.startedAt ? new Date(item.startedAt).getTime() : NaN)
    .filter(Number.isFinite)
  const completedTimes = items
    .map((item) => item.completedAt ? new Date(item.completedAt).getTime() : NaN)
    .filter(Number.isFinite)
  const boundaryDuration = startedTimes.length && completedTimes.length
    ? Math.max(0, Math.max(...completedTimes) - Math.min(...startedTimes))
    : undefined
  const reportedDurations = items
    .map((item) => item.durationMs)
    .filter((value): value is number => value != null && Number.isFinite(value))
  const totalDuration = boundaryDuration
    ?? (reportedDurations.length
      ? reportedDurations.reduce((sum, value) => sum + value, 0)
      : 0)
  const completedLabel = `已处理（用时 ${Math.max(0.1, totalDuration / 1000).toFixed(1)} 秒）`

  return <section className={className} data-expanded={expanded}>
    <button
      type="button"
      className="execution-header"
      aria-expanded={expanded}
      onClick={() => setExpanded((value) => !value)}
    >
      <span className="execution-state">
        {running
          ? <LoadingOutlined spin />
          : <span className="execution-done">✓</span>}
      </span>
      <span className="execution-copy">
        <b>{running ? "正在处理" : completedLabel}</b>
      </span>
      {expanded ? <DownOutlined /> : <RightOutlined />}
    </button>
    {expanded
      ? <div className="execution-body"><ThoughtChain items={timedItems} /></div>
      : null}
  </section>
}
export function HumanFeedbackCard({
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
  const valid = form.fields.every(
    (field) => !field.required || values[field.name]?.trim(),
  )

  return (
    <section className={className} aria-label={form.title}>
      <div className="form-kicker">
        <SafetyCertificateOutlined /> Human Feedback
      </div>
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
            onPressEnter={() => {
              if (valid && !loading) onSubmit(values)
            }}
          />
        </div>
      ))}
      <div className="form-actions">
        <Button
          type="primary"
          loading={loading}
          disabled={!valid}
          onClick={() => onSubmit(values)}
        >
          补充信息并继续
        </Button>
      </div>
    </section>
  )
}

export function SourcesButton({
  sources,
  onOpen,
}: {
  sources?: Source[]
  onOpen: () => void
}) {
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

export function SourcesDrawer({
  sources,
  open,
  onClose,
}: {
  sources?: Source[]
  open: boolean
  onClose: () => void
}) {
  return (
    <Drawer
      title={`证据来源 (${sources?.length ?? 0})`}
      open={open}
      onClose={onClose}
      width={420}
    >
      <div className="space-y-2">
        {(sources ?? []).map((source, index) => (
          <div
            key={`${source.chunk_id ?? source.title}-${index}`}
            className="p-3 rounded-lg border border-gray-100 cursor-pointer transition-colors hover:bg-neutral-50 hover:border-neutral-300"
            onClick={() => {
              if (source.source_url) {
                window.open(source.source_url, "_blank", "noopener")
              }
            }}
          >
            <div className="font-medium text-sm mb-1">
              [{index + 1}] {source.title}
              {source.section
                && <span className="text-gray-400 font-normal"> | {source.section}</span>}
            </div>
            {source.text
              && <div className="text-xs text-gray-400 mb-1 line-clamp-2">{source.text}</div>}
            {source.tools && source.tools.length > 0
              && <div className="mb-1 flex gap-1 flex-wrap">
                {source.tools.map((tool) => <Tag key={tool} color="green">{tool}</Tag>)}
              </div>}
            {source.source_type !== "live_data"
              && source.score != null
              && source.score_type === "reranker"
              && <div className="text-xs text-gray-400">
                相关度: {(source.score * 100).toFixed(1)}%
              </div>}
          </div>
        ))}
      </div>
    </Drawer>
  )
}

export function TurnLocator({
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
        <Tooltip
          key={turn.id}
          title={`${index + 1}. ${turn.label}`}
          placement="left"
        >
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
