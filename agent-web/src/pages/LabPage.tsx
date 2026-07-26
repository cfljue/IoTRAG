import { useCallback, useEffect, useMemo, useState } from "react"
import { Link, useNavigate, useParams } from "react-router-dom"
import {
  App,
  Button,
  Card,
  Col,
  Descriptions,
  Drawer,
  Empty,
  Form,
  Input,
  InputNumber,
  Modal,
  Progress,
  Row,
  Select,
  Space,
  Statistic,
  Switch,
  Table,
  Tag,
  Typography,
} from "antd"
import {
  ApiOutlined,
  ArrowLeftOutlined,
  BarChartOutlined,
  BranchesOutlined,
  DatabaseOutlined,
  DownloadOutlined,
  FileTextOutlined,
  PlayCircleOutlined,
  PlusOutlined,
  SwapOutlined,
} from "@ant-design/icons"
import TracePanel from "../components/trace/TracePanel"
import "./lab.css"
import "./lab-optimization.css"

// The optimization APIs intentionally return heterogeneous records across panels.
// Keep this boundary dynamic; panel renderers narrow the fields they consume.
// eslint-disable-next-line @typescript-eslint/no-explicit-any
type AnyRow = Record<string, any>

type MetricDelta = {
  delta: number
  left: number
  right: number
}

type BenchmarkMetricResult = {
  labeled_query_count?: number
  sample_count?: number
  metrics?: Record<string, number>
}

const LAB_SECTIONS = new Set(["overview", "prompts", "datasets", "runs", "comparisons", "benchmarks", "traces", "flywheel"])

const api = async (url: string, init?: RequestInit) => {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  })
  if (!response.ok) {
    throw new Error((await response.json().catch(() => ({}))).detail || "请求失败")
  }
  return response.json()
}

const STATUS: Record<string, string> = {
  queued: "等待执行",
  running: "执行中",
  completed: "已完成",
  failed: "失败",
  cancelled: "已取消",
  released: "已发布",
  candidate: "候选",
  skipped: "已跳过",
  disabled: "未启用",
  new: "待处理",
  clustered: "已聚类",
  draft: "待审核",
  approved: "审核通过",
  rejected: "已驳回",
  published: "已发布",
  passed: "验证通过",
  not_run: "待验证",
}

const METRICS: Record<string, string> = {
  route_accuracy: "路由准确率",
  tool_precision: "工具精确率",
  tool_recall: "工具召回率",
  tool_f1: "工具 F1",
  retrieval_hit_at_k: "检索命中率@K",
  retrieval_precision_at_k: "检索精确率@K",
  retrieval_recall_at_k: "检索召回率@K",
  retrieval_reciprocal_rank_at_k: "平均倒数排名@K",
  legacy_term_recall: "旧版术语召回率",
  answer_expectation_recall: "答案要点覆盖率",
  case_success_rate: "用例成功率",
  llm_judge_overall: "LLM 综合评分",
  judge_faithfulness: "忠实度",
  judge_factual_accuracy: "事实准确性",
  judge_confidence: "评估置信度",
  judge_context_relevance: "上下文相关性",
  judge_answer_relevance: "答案相关性",
  judge_completeness: "完整性",
  judge_tool_rationality: "工具合理性",
  judge_safety: "安全性",
  judge_multi_turn_consistency: "多轮一致性",
  judge_overall_score: "LLM 综合评分",
  latency_p50_ms: "耗时 P50",
  latency_p95_ms: "耗时 P95",
  hit_rate_at_1: "命中率@1",
  hit_rate_at_3: "命中率@3",
  hit_rate_at_5: "命中率@5",
  precision_at_5: "精确率@5",
  recall_at_5: "召回率@5",
  mrr_at_5: "MRR@5",
  ndcg_at_5: "nDCG@5",
  tool_success_rate: "工具成功率",
  required_tool_coverage: "必需工具覆盖率",
  output_consistency: "结果一致率",
  evidence_count: "平均证据数",
  parallel_speedup: "并行加速比",
  latency_reduction_rate: "耗时降低率",
  context_claim_recall: "上下文要点覆盖率",
  forbidden_claim_rate: "记忆污染率",
  task_success: "多轮任务完成率",
  json_syntax_valid_rate: "JSON 语法合规率",
  schema_valid_rate: "Schema 合规率",
  evidence_reference_valid_rate: "证据引用合规率",
  safety_compliance_rate: "安全约束合规率",
  degradation_rate: "降级率",
  retry_count: "平均重试次数",
}

const BENCHMARK_TYPES = [
  { value: "retrieval", label: "检索策略对比" },
  { value: "tool_execution", label: "串行 / 并行工具调用" },
  { value: "memory_ablation", label: "多层记忆消融" },
  { value: "structured_generation", label: "结构化生成约束" },
]

const BENCHMARK_HELP: Record<string, string> = {
  retrieval: "比较 BM25、混合检索与 Reranker；只统计具有 Golden Doc ID 的问题。",
  tool_execution: "同一批工具、同一输入、同一 Mock 数据，比较串行和并行执行的结果一致性、成功率与加速比。",
  memory_ablation: "同一 LLM 分别使用无记忆、近期窗口、摘要+近期窗口，比较多轮任务完成率、要点覆盖和记忆污染。",
  structured_generation: "同一 vLLM 比较 Prompt JSON+Pydantic 后验校验与 Outlines FSM Schema 约束，统计合规、重试、降级和延迟。",
}

const MODE_OPTIONS = [
  { value: "contract", label: "规则与契约" },
  { value: "retrieval", label: "检索评估" },
  { value: "agent_e2e", label: "Agent 全链路" },
]

const LLM_OPTIONS = [
  { value: "deepseek-v4-flash", label: "DeepSeek V4 Flash（当前实际运行）", provider: "DeepSeek", location: "API" },
  { value: "qwen3-32b", label: "Qwen3-32B（方案展示）", provider: "阿里云", location: "API" },
  { value: "gpt-4.1", label: "GPT-4.1（方案展示）", provider: "OpenAI", location: "API" },
]

const statusTag = (status: string) => (
  <Tag color={status === "completed" || status === "released" ? "success" : status === "failed" ? "error" : "processing"}>
    {STATUS[status] || status || "未知"}
  </Tag>
)

const metricValue = (name: string, value: unknown) => {
  if (typeof value !== "number") return "—"
  if (name === "judge_confidence") return `${(value * 100).toFixed(1)}%`
  if (name.includes("latency")) return `${Math.round(value)} ms`
  if (name === "parallel_speedup") return `${value.toFixed(2)}×`
  if (name === "evidence_count" || name === "retry_count") return value.toFixed(2)
  if (name === "llm_judge_overall" || name.startsWith("judge_")) return `${value.toFixed(2)} / 5`
  return `${(value * 100).toFixed(1)}%`
}

const promptOf = (snapshot?: AnyRow) => snapshot?.target_prompt || {}
const llmOf = (snapshot?: AnyRow) => snapshot?.requested_llm || {}
const optimizationLabel = (run: AnyRow) => {
  const prompt = promptOf(run.optimization_snapshot)
  return prompt.prompt_name ? `${prompt.prompt_name} v${prompt.version} · ${llmOf(run.optimization_snapshot).model || "当前模型"}` : run.config_name
}

const judgeSummary = (value?: AnyRow) => {
  if (value?.overall_score == null) return STATUS[value?.judge_status] || value?.reason || "—"
  const scores = value.scores || {}
  return <div className="inline-metrics">
    <Tag color="blue">综合 {Number(value.overall_score).toFixed(2)} / 5</Tag>
    {scores.faithfulness != null && <Tag>忠实度 {Number(scores.faithfulness).toFixed(2)} / 5</Tag>}
    {scores.factual_accuracy != null && <Tag>事实准确性 {Number(scores.factual_accuracy).toFixed(2)} / 5</Tag>}
    {value.confidence != null && <Tag color="gold">评估置信度 {(Number(value.confidence) * 100).toFixed(1)}%</Tag>}
    <span>{value.summary || ""}</span>
  </div>
}

function OptimizationSnapshot({ snapshot, title }: { snapshot?: AnyRow, title?: string }) {
  const prompt = promptOf(snapshot)
  const requested = llmOf(snapshot)
  const effective = snapshot?.effective_llm || {}
  if (!snapshot || !prompt.prompt_version_id) return <div className="form-note">此记录来自旧版评估，未保存 Prompt 优化快照。</div>
  return <Card size="small" className="optimization-card" title={title}>
    <Descriptions size="small" column={2} items={[
      { key: "prompt", label: "目标 Prompt", children: <b>{prompt.prompt_name} · v{prompt.version}</b> },
      { key: "key", label: "绑定位置", children: <code>{prompt.prompt_key}</code> },
      { key: "hash", label: "内容哈希", children: <code>{prompt.content_sha256?.slice(0, 12)}</code> },
      { key: "note", label: "版本说明", children: prompt.change_note || "无" },
      { key: "requested", label: "选择的 LLM 方案", children: `${requested.provider || "—"} / ${requested.model || "—"}` },
      { key: "effective", label: "实际执行 LLM", children: `${effective.provider || "—"} / ${effective.model || "—"} / ${effective.location || "—"}` },
    ]} />
  </Card>
}

function MetricGrid({ metrics }: { metrics?: AnyRow }) {
  const entries = Object.entries(metrics || {}).filter(([, value]) => typeof value === "number")
  if (!entries.length) return <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无指标" />
  return (
    <Row gutter={[12, 12]} className="report-metrics">
      {entries.map(([name, value]) => (
        <Col xs={12} md={8} xl={6} key={name}>
          <Card size="small" className="report-metric">
            <Statistic title={METRICS[name] || name} value={metricValue(name, value)} />
          </Card>
        </Col>
      ))}
    </Row>
  )
}

function ComparisonConclusion({ analysis }: { analysis?: AnyRow }) {
  if (!analysis || analysis.judge_status === "skipped" || analysis.judge_status === "failed") {
    return <div className="form-note">{analysis?.reason || "评估优化 Agent 尚未生成结论"}</div>
  }
  const winner: Record<string, string> = { left: "基准运行", right: "候选运行", tie: "两者持平", inconclusive: "证据不足" }
  const risk: Record<string, string> = { low: "低", medium: "中", high: "高" }
  const recommendation: Record<string, string> = { release: "可以发布", hold: "暂缓发布", rerun: "建议复跑", fix_and_rerun: "修复后复跑" }
  return <div className="analysis-card comparison-conclusion">
    <Descriptions size="small" column={3} items={[
      { key: "winner", label: "总体结论", children: winner[analysis.winner] || analysis.winner || "—" },
      { key: "risk", label: "风险等级", children: risk[analysis.risk_level] || analysis.risk_level || "—" },
      { key: "recommendation", label: "发布建议", children: recommendation[analysis.recommendation] || analysis.recommendation || "—" },
    ]} />
    <p>{analysis.summary}</p>
    {!!analysis.strengths?.length && <><b>主要优势</b><ul>{analysis.strengths.map((item: string) => <li key={item}>{item}</li>)}</ul></>}
    {!!analysis.regressions?.length && <><b>退化与风险</b><ul>{analysis.regressions.map((item: string) => <li key={item}>{item}</li>)}</ul></>}
  </div>
}

export default function LabPage() {
  const { message } = App.useApp()
  const navigate = useNavigate()
  const { section } = useParams<{ section: string }>()
  const tab = section && LAB_SECTIONS.has(section) ? section : "overview"
  const [data, setData] = useState<AnyRow>({})
  const [traceUrl, setTraceUrl] = useState("")
  const [flywheelBusy, setFlywheelBusy] = useState(false)

  const [promptEdit, setPromptEdit] = useState<AnyRow>()
  const [promptHistory, setPromptHistory] = useState<AnyRow>()
  const [promptVersion, setPromptVersion] = useState<AnyRow>()
  const [datasetDetail, setDatasetDetail] = useState<AnyRow>()
  const [datasetVersion, setDatasetVersion] = useState<AnyRow>()
  const [runDetail, setRunDetail] = useState<AnyRow>()
  const [comparisonDetail, setComparisonDetail] = useState<AnyRow>()
  const [benchmarkDetail, setBenchmarkDetail] = useState<AnyRow>()
  const [runPromptDetail, setRunPromptDetail] = useState<AnyRow>()

  const [datasetImportOpen, setDatasetImportOpen] = useState(false)
  const [runCreateOpen, setRunCreateOpen] = useState(false)
  const [comparisonCreateOpen, setComparisonCreateOpen] = useState(false)
  const [benchmarkCreateOpen, setBenchmarkCreateOpen] = useState(false)

  const [promptForm] = Form.useForm()
  const [datasetForm] = Form.useForm()
  const [runForm] = Form.useForm()
  const [comparisonForm] = Form.useForm()
  const [benchmarkForm] = Form.useForm()
  const benchmarkSuiteType = Form.useWatch("suite_type", benchmarkForm) || "retrieval"

  const refresh = useCallback(async () => {
    try {
      const [overview, prompts, datasets, configs, evaluators, runs, comparisons, benchmarks, traces, flywheel, kafka, feedback, clusters, candidates, assignment, analysisRuns] = await Promise.all([
        api("/api/lab/overview"),
        api("/api/lab/prompts"),
        api("/api/lab/datasets"),
        api("/api/lab/configs"),
        api("/api/lab/evaluator-configs"),
        api("/api/lab/evaluation-runs"),
        api("/api/lab/evaluation-comparisons"),
        api("/api/lab/benchmark-runs"),
        api("/api/lab/traces"),
        api("/api/lab/flywheel/overview"),
        api("/api/lab/flywheel/kafka"),
        api("/api/lab/flywheel/feedback"),
        api("/api/lab/flywheel/clusters"),
        api("/api/lab/flywheel/candidates"),
        api("/api/lab/flywheel/ab-assignment"),
        api("/api/lab/flywheel/analysis-runs"),
      ])
      setData({
        overview,
        prompts: prompts.items,
        datasets: datasets.items,
        configs: configs.items,
        evaluators: evaluators.items,
        runs: runs.items,
        comparisons: comparisons.items,
        benchmarks: benchmarks.items,
        traces: traces.items,
        flywheel,
        kafka,
        feedback: feedback.items,
        clusters: clusters.items,
        candidates: candidates.items,
        assignment,
        analysisRuns: analysisRuns.items,
      })
    } catch (error) {
      message.error(error instanceof Error ? error.message : "加载失败")
    }
  }, [message])

  useEffect(() => { void refresh() }, [refresh])
  useEffect(() => {
    if (!section || !LAB_SECTIONS.has(section)) navigate("/lab/overview", { replace: true })
  }, [section, navigate])
  useEffect(() => {
    const active = [...(data.runs || []), ...(data.comparisons || []), ...(data.benchmarks || []), ...(data.analysisRuns || [])].some((item: AnyRow) => ["queued", "running"].includes(item.status))
      || Number(data.kafka?.counts?.outbox_pending || 0) > 0
    if (!active) return
    const timer = setTimeout(() => void refresh(), 1800)
    return () => clearTimeout(timer)
  }, [data.runs, data.comparisons, data.benchmarks, data.analysisRuns, data.kafka, refresh])

  const production = data.configs?.find((config: AnyRow) => String(config.aliases || "").includes("production"))
  const completedRuns = data.runs?.filter((run: AnyRow) => run.status === "completed") || []

  const openPromptEdit = async (row: AnyRow, template?: string) => {
    const detail = row.versions ? row : await api(`/api/lab/prompts/${row.id}`)
    setPromptEdit(detail)
    promptForm.setFieldsValue({ template: template || detail.draft?.template || detail.versions?.[0]?.template, change_note: "" })
  }

  const openPromptHistory = async (row: AnyRow) => {
    const detail = await api(`/api/lab/prompts/${row.id}`)
    setPromptHistory(detail)
    if (detail.versions?.[0]) setPromptVersion(await api(`/api/lab/prompt-versions/${detail.versions[0].id}`))
  }

  const selectPromptVersion = async (versionId: string) => {
    setPromptVersion(await api(`/api/lab/prompt-versions/${versionId}`))
  }

  const savePrompt = async () => {
    if (!promptEdit) return
    try {
      const values = await promptForm.validateFields()
      const version = await api(`/api/lab/prompts/${promptEdit.id}/versions`, { method: "POST", body: JSON.stringify(values) })
      await api("/api/lab/configs/from-prompt-version", {
        method: "POST",
        body: JSON.stringify({ prompt_key: promptEdit.prompt_key, prompt_version_id: version.id, change_note: values.change_note }),
      })
      message.success(`已保存 v${version.version}，并生成候选 Agent 配置`)
      setPromptEdit(undefined)
      await refresh()
    } catch (error) {
      if (error instanceof Error) message.error(error.message)
    }
  }

  const openDataset = async (row: AnyRow) => {
    const detail = await api(`/api/lab/datasets/${row.id}`)
    setDatasetDetail(detail)
    if (detail.versions?.[0]) setDatasetVersion(await api(`/api/lab/dataset-versions/${detail.versions[0].id}`))
  }

  const selectDatasetVersion = async (versionId: string) => {
    setDatasetVersion(await api(`/api/lab/dataset-versions/${versionId}`))
  }

  const importDataset = async () => {
    try {
      const values = await datasetForm.validateFields()
      const parsed = JSON.parse(values.cases_json)
      await api("/api/lab/datasets", {
        method: "POST",
        body: JSON.stringify({
          name: values.name,
          description: values.description,
          schema_version: parsed.schema_version || "2.0",
          version: parsed.version || "1.0.0",
          metrics_version: parsed.metrics_version,
          review_status: parsed.review_status,
          target_distribution: parsed.target_distribution || {},
          governance: parsed.governance || {},
          cases: Array.isArray(parsed) ? parsed : parsed.cases,
        }),
      })
      message.success("评测集已导入")
      setDatasetImportOpen(false)
      datasetForm.resetFields()
      await refresh()
    } catch (error) {
      message.error(error instanceof Error ? error.message : "JSON 格式错误")
    }
  }

  const createRun = async () => {
    try {
      const values = await runForm.validateFields()
      const selectedLlm = LLM_OPTIONS.find(item => item.value === values.llm_model) || LLM_OPTIONS[0]
      const gates: AnyRow = values.judge_enabled ? { llm_judge_overall: values.score_gate ?? 3.5 } : {}
      const run = await api("/api/lab/evaluation-runs", {
        method: "POST",
        body: JSON.stringify({
          name: values.name,
          dataset_version_id: values.dataset_version_id,
          prompt_version_id: values.prompt_version_id,
          base_config_version_id: production?.id,
          evaluator_config_version_id: values.evaluator_config_version_id,
          judge_enabled: values.judge_enabled,
          mode: "agent_e2e",
          model_profile: { model: selectedLlm.value, provider: selectedLlm.provider, location: selectedLlm.location, label: selectedLlm.label, selection_mode: "display_only" },
          gates,
        }),
      })
      message.success(`评估已进入队列：${run.id}`)
      setRunCreateOpen(false)
      runForm.resetFields()
      setRunPromptDetail(undefined)
      navigate("/lab/runs")
      await refresh()
    } catch (error) {
      message.error(error instanceof Error ? error.message : "创建失败")
    }
  }

  const openRun = async (runId: string) => setRunDetail(await api(`/api/lab/evaluation-runs/${runId}`))

  const selectRunPrompt = async (promptId: string) => {
    const detail = await api(`/api/lab/prompts/${promptId}`)
    setRunPromptDetail(detail)
    runForm.setFieldValue("prompt_version_id", detail.versions?.[0]?.id)
  }

  const createComparison = async () => {
    try {
      const values = await comparisonForm.validateFields()
      const comparison = await api("/api/lab/evaluation-comparisons", { method: "POST", body: JSON.stringify(values) })
      message.success(`版本对比已创建：${comparison.id}`)
      setComparisonCreateOpen(false)
      comparisonForm.resetFields()
      navigate("/lab/comparisons")
      await refresh()
    } catch (error) {
      message.error(error instanceof Error ? error.message : "创建失败")
    }
  }

  const openComparison = async (id: string) => setComparisonDetail(await api(`/api/lab/evaluation-comparisons/${id}`))

  const createBenchmark = async () => {
    try {
      const values = await benchmarkForm.validateFields()
      const run = await api("/api/lab/benchmark-runs", { method: "POST", body: JSON.stringify(values) })
      message.success(`专项基准已进入队列：${run.id}`)
      setBenchmarkCreateOpen(false)
      benchmarkForm.resetFields()
      navigate("/lab/benchmarks")
      await refresh()
    } catch (error) {
      message.error(error instanceof Error ? error.message : "创建失败")
    }
  }

  const openBenchmark = async (id: string) => setBenchmarkDetail(await api(`/api/lab/benchmark-runs/${id}`))

  const analyzeBadCases = async () => {
    try {
      setFlywheelBusy(true)
      const result = await api("/api/lab/flywheel/analyze", {
        method: "POST",
        body: JSON.stringify({ threshold: 0.80 }),
      })
      message.success(`分析任务已创建，将在后台处理 ${result.feedback_count} 条反馈`)
      await refresh()
      setTraceUrl(`/api/lab/traces/${result.trace_id}`)
    } catch (error) {
      message.error(error instanceof Error ? error.message : "反馈分析失败")
    } finally {
      setFlywheelBusy(false)
    }
  }

  const importDemoFeedback = async () => {
    try {
      const result = await api("/api/lab/flywheel/demo-feedback", { method: "POST" })
      message.success(`已导入 ${result.imported} 条脱敏合成反馈`)
      await refresh()
    } catch (error) {
      message.error(error instanceof Error ? error.message : "导入演示反馈失败")
    }
  }

  const createQaCandidate = async (feedbackId: string) => {
    const result = await api(`/api/lab/flywheel/feedback/${feedbackId}/candidate`, { method: "POST" })
    message.success(result.reused ? "该反馈已有候选 QA" : "候选 QA 已生成，等待人工审核")
    await refresh()
  }

  const reviewQaCandidate = async (candidate: AnyRow, status: "approved" | "rejected") => {
    await api(`/api/lab/flywheel/candidates/${candidate.id}`, { method: "PATCH", body: JSON.stringify({ status, answer: candidate.answer, actor: "demo-reviewer" }) })
    message.success(status === "approved" ? "已审核通过并进入 staging 索引" : "已驳回")
    await refresh()
  }

  const publishQaCandidate = async (candidateId: string) => {
    await api(`/api/lab/flywheel/candidates/${candidateId}/publish`, { method: "POST" })
    message.success("已发布到生产 QA 索引与活动别名")
    await refresh()
  }

  const validateQaCandidate = async (candidateId: string) => {
    try {
      const result = await api(`/api/lab/flywheel/candidates/${candidateId}/validate`, {
        method: "POST",
        body: JSON.stringify({}),
      })
      if (result.passed) message.success("自动回归验证通过，可以发布")
      else message.warning("自动回归验证未通过，请查看指标和 Trace")
      await refresh()
      setTraceUrl(`/api/lab/traces/${result.trace_id}`)
    } catch (error) {
      message.error(error instanceof Error ? error.message : "自动回归验证失败")
    }
  }

  const runColumns = [
    { title: "评估名称", dataIndex: "name" },
    { title: "优化对象", render: (_: unknown, row: AnyRow) => <div className="name-cell"><b>{promptOf(row.optimization_snapshot).prompt_name || "旧版 Agent 配置"} {promptOf(row.optimization_snapshot).version ? `v${promptOf(row.optimization_snapshot).version}` : ""}</b><small>{llmOf(row.optimization_snapshot).model || row.config_name}</small></div> },
    { title: "评测集", render: (_: unknown, row: AnyRow) => `${row.dataset_name} · v${row.dataset_version}` },
    { title: "模式", dataIndex: "mode", render: (value: string) => MODE_OPTIONS.find(item => item.value === value)?.label || value },
    { title: "状态", dataIndex: "status", render: statusTag },
    { title: "进度", render: (_: unknown, row: AnyRow) => <Progress size="small" percent={row.total ? Math.round(row.completed / row.total * 100) : 0} /> },
    { title: "质量门禁", dataIndex: "gate_passed", render: (value: unknown) => value == null ? "—" : <Tag color={value ? "success" : "error"}>{value ? "通过" : "发生退化"}</Tag> },
    { title: "操作", render: (_: unknown, row: AnyRow) => <Button size="small" onClick={() => void openRun(row.id)}>查看报告</Button> },
  ]

  const overview = (
    <>
      <div className="lab-hero">
        <div>
          <span className="eyebrow">AGENT QUALITY CONTROL</span>
          <h1>评估不是终点，优化才是</h1>
          <p>用版本、评测集、确定性指标、LLM Judge 和执行链路建立可复现的优化闭环。</p>
        </div>
        <Button type="primary" icon={<PlayCircleOutlined />} onClick={() => setRunCreateOpen(true)}>新建评估</Button>
      </div>
      <Row gutter={[14, 14]}>
        {[
          ["Prompt", data.overview?.counts?.prompts, FileTextOutlined],
          ["Prompt 版本", data.overview?.counts?.prompt_versions, BranchesOutlined],
          ["评测集", data.overview?.counts?.eval_datasets, DatabaseOutlined],
          ["评估运行", data.overview?.counts?.evaluation_runs, PlayCircleOutlined],
        ].map(([title, value, Icon]) => (
          <Col xs={12} lg={6} key={title}>
            <Card className="metric-card"><Icon /><Statistic title={title} value={value || 0} /></Card>
          </Col>
        ))}
      </Row>
      <Card className="production-card">
        <div>
          <span className="eyebrow">线上使用版本</span>
          <h3>{data.overview?.production?.name || "未配置"} · v{data.overview?.production?.version || "—"}</h3>
          <p>每次评估都会冻结 Agent、Prompt、检索和 Judge 配置，历史结论不受后续发布影响。</p>
        </div>
        <Tag color="success">使用中</Tag>
      </Card>
      <Card title="最近评估运行"><Table size="small" rowKey="id" pagination={false} columns={runColumns} dataSource={data.runs?.slice(0, 5) || []} /></Card>
    </>
  )

  const promptColumns = [
    { title: "Prompt", dataIndex: "name", render: (name: string, row: AnyRow) => <div className="name-cell"><b>{name}</b><small>{row.prompt_key}</small></div> },
    { title: "最新版本", dataIndex: "latest_version", render: (value: number) => <Tag>v{value}</Tag> },
    { title: "历史版本数", dataIndex: "version_count" },
    { title: "使用位置", dataIndex: "fallback_source" },
    { title: "操作", render: (_: unknown, row: AnyRow) => <Space><Button size="small" onClick={() => void openPromptEdit(row)}>修改</Button><Button size="small" onClick={() => void openPromptHistory(row)}>版本</Button></Space> },
  ]

  const prompts = (
    <>
      <div className="section-head"><div><h2>Prompt 管理</h2><p>修改产生新版本，历史版本始终只读并可追溯到 Agent 配置。</p></div></div>
      <Table rowKey="id" columns={promptColumns} dataSource={data.prompts || []} pagination={false} />
    </>
  )

  const datasets = (
    <>
      <div className="section-head"><div><h2>评测集</h2><p>查看每个单轮和多轮用例的实际输入、预期路由、工具与证据。</p></div><Button icon={<PlusOutlined />} onClick={() => setDatasetImportOpen(true)}>导入评测集</Button></div>
      <div className="card-grid">
        {data.datasets?.map((dataset: AnyRow) => (
          <Card key={dataset.id} className="dataset-card" hoverable onClick={() => void openDataset(dataset)}>
            <Tag>版本 {dataset.current_version}</Tag>
            <h3>{dataset.name}</h3>
            <p>{dataset.description}</p>
            <b>{dataset.case_count} 个用例</b>
            <small>内容哈希 {dataset.content_sha256?.slice(0, 12)}</small>
          </Card>
        ))}
      </div>
    </>
  )

  const runs = (
    <>
      <div className="section-head"><div><h2>评估器</h2><p>每次冻结目标 Prompt、页面选择的 LLM 方案和实际运行模型，结果可复现、可归因。</p></div><Button type="primary" icon={<PlayCircleOutlined />} onClick={() => setRunCreateOpen(true)}>新建评估</Button></div>
      <Table rowKey="id" columns={runColumns} dataSource={data.runs || []} />
    </>
  )

  const comparisons = (
    <>
      <div className="section-head"><div><h2>版本对比</h2><p>选择两个使用相同评测集版本的已完成运行，分析指标变化和代表性退化。</p></div><Button type="primary" icon={<SwapOutlined />} onClick={() => setComparisonCreateOpen(true)}>新建对比</Button></div>
      <Table rowKey="id" dataSource={data.comparisons || []} columns={[
        { title: "对比名称", dataIndex: "name" },
        { title: "基准运行", dataIndex: "left_run_name" },
        { title: "候选运行", dataIndex: "right_run_name" },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "操作", render: (_: unknown, row: AnyRow) => <Button size="small" onClick={() => void openComparison(row.id)}>查看结论</Button> },
      ]} />
    </>
  )

  const benchmarks = (
    <>
      <div className="section-head"><div><h2>专项基准</h2><p>以固定 Dataset Version 和运行快照验证检索、工具并行、对话记忆与结构化生成，保留逐 Case 证据。</p></div><Button type="primary" icon={<BarChartOutlined />} onClick={() => setBenchmarkCreateOpen(true)}>新建专项基准</Button></div>
      <Table rowKey="id" dataSource={data.benchmarks || []} columns={[
        { title: "基准名称", dataIndex: "suite_name" },
        { title: "专项类型", dataIndex: "suite_type", render: (value: string) => BENCHMARK_TYPES.find(item => item.value === value)?.label || value },
        { title: "评测集", render: (_: unknown, row: AnyRow) => `${row.dataset_name} · v${row.dataset_version}` },
        { title: "重复次数", dataIndex: "repeat_count" },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "Git", dataIndex: "git_commit", render: (value: string) => value ? <code>{value.slice(0, 8)}</code> : "—" },
        { title: "操作", render: (_: unknown, row: AnyRow) => <Button size="small" onClick={() => void openBenchmark(row.id)}>查看报告</Button> },
      ]} />
    </>
  )

  const traces = (
    <>
      <div className="section-head"><div><h2>执行链路</h2><p>对话、诊断与评估共用同一套图形化 Trace，每个节点均可查看输入输出。</p></div></div>
      <Table rowKey="id" dataSource={data.traces || []} columns={[
        { title: "名称", dataIndex: "name" },
        { title: "来源", dataIndex: "scope", render: (value: string) => <Tag>{value === "evaluation" ? "评估" : value === "chat" ? "对话" : value === "diagnostic" ? "诊断" : value}</Tag> },
        { title: "用例", dataIndex: "case_id" },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "耗时", dataIndex: "duration_ms", render: (value: number) => value ? `${Math.round(value)} ms` : "—" },
        { title: "操作", render: (_: unknown, row: AnyRow) => <Button size="small" onClick={() => setTraceUrl(`/api/lab/traces/${row.id}`)}>查看链路</Button> },
      ]} />
    </>
  )

  const flywheel = (
    <>
      <div className="section-head"><div><h2>数据闭环</h2><p>反馈分析 Agent 使用 BGE-M3 聚类差评并分析根因；候选知识必须依次通过人工审核和自动回归门禁。</p></div><Space><Button onClick={() => void importDemoFeedback()}>导入 20 条脱敏演示反馈</Button><Button type="primary" loading={flywheelBusy} onClick={() => void analyzeBadCases()}>运行反馈分析 Agent</Button></Space></div>
      <Row gutter={[14, 14]}>
        {[["差评问题", data.flywheel?.counts?.feedback], ["待聚类", data.flywheel?.counts?.unclustered], ["问题簇", data.flywheel?.counts?.clusters], ["候选 QA", data.flywheel?.counts?.candidates], ["已发布", data.flywheel?.counts?.published]].map(([label, value]) => <Col xs={12} md={8} lg={4} key={label}><Card size="small"><Statistic title={label} value={value || 0} /></Card></Col>)}
      </Row>
      <Card
        className="kafka-card"
        title={<div className="kafka-title"><span className={`kafka-pulse ${data.kafka?.state === "running" ? "running" : ""}`} /><div><b>Kafka 事件通道</b><small>事务 Outbox → Kafka → 幂等 Consumer → 待审核 QA</small></div></div>}
        extra={<Tag color={data.kafka?.state === "running" ? "success" : data.kafka?.state === "degraded" ? "warning" : "default"}>{data.kafka?.state === "running" ? "运行中" : data.kafka?.state === "degraded" ? "降级重试" : "未启动"}</Tag>}
        style={{ marginTop: 14 }}
      >
        <div className="kafka-metrics">
          {[
            ["待发送", data.kafka?.counts?.outbox_pending],
            ["已发布", data.kafka?.counts?.outbox_published],
            ["已消费", data.kafka?.counts?.inbox_consumed],
            ["消费失败", data.kafka?.counts?.inbox_failed],
          ].map(([label, value]) => <div key={String(label)}><span>{label}</span><b>{Number(value || 0)}</b></div>)}
        </div>
        <Descriptions size="small" column={3} items={[
          { key: "topic", label: "Topic", children: data.kafka?.topic || "—" },
          { key: "group", label: "Consumer Group", children: data.kafka?.consumer_group || "—" },
          { key: "last", label: "最近消费", children: data.kafka?.last_consumed_at ? new Date(data.kafka.last_consumed_at).toLocaleString() : "—" },
        ]} />
        {!!data.kafka?.last_error && <div className="kafka-error">当前采用 Outbox 降级重试：{data.kafka.last_error}</div>}
        <Table rowKey="event_id" size="small" pagination={false} dataSource={data.kafka?.recent_events || []} columns={[
          { title: "事件", dataIndex: "event_type", render: (value: string) => <span className="event-name">{value}</span> },
          { title: "状态", dataIndex: "status", render: statusTag },
          { title: "消费动作", render: (_: unknown, row: AnyRow) => row.result?.action === "draft_candidate_created" ? "生成待审核 QA" : row.result?.action === "feedback_recorded" ? "记录正向反馈" : row.result?.action || "—" },
          { title: "候选 ID", render: (_: unknown, row: AnyRow) => row.result?.candidate_id || "—" },
          { title: "消费时间", dataIndex: "consumed_at", render: (value: string) => value ? new Date(value).toLocaleString() : "—" },
        ]} />
      </Card>
      <Card title="在线 A/B 分桶" style={{ marginTop: 14 }}><Descriptions size="small" column={3} items={[
        { key: "user", label: "演示用户", children: data.assignment?.user_id || "demo-user" },
        { key: "experiment", label: "试验键", children: data.assignment?.experiment_key || "qa-flywheel-v1" },
        { key: "variant", label: "稳定分组", children: <Tag color={data.assignment?.variant === "candidate" ? "blue" : "default"}>{data.assignment?.variant === "candidate" ? "候选知识组" : "基准组"}</Tag> },
      ]} /></Card>
      <Typography.Title level={4}>分析运行</Typography.Title>
      <Table rowKey="id" size="small" pagination={false} dataSource={data.analysisRuns || []} columns={[
        { title: "开始时间", dataIndex: "started_at", render: (value: string) => value ? new Date(value).toLocaleString() : "—" },
        { title: "聚类引擎", dataIndex: "clustering_method", render: (value: string, row: AnyRow) => <div className="name-cell"><b>{value || "—"}</b><small>{row.embedding_model || row.runtime?.model}</small></div> },
        { title: "反馈 / 问题簇", render: (_: unknown, row: AnyRow) => `${row.feedback_count} / ${row.cluster_count}` },
        { title: "相似度阈值", dataIndex: "threshold" },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "耗时", dataIndex: "duration_ms", render: (value: number) => value != null ? `${(value / 1000).toFixed(2)} 秒` : "—" },
        { title: "操作", render: (_: unknown, row: AnyRow) => row.trace_id ? <Button size="small" onClick={() => setTraceUrl(`/api/lab/traces/${row.trace_id}`)}>查看 Trace</Button> : "—" },
      ]} />
      <Typography.Title level={4}>用户反馈</Typography.Title>
      <Table rowKey="id" size="small" dataSource={data.feedback || []} expandable={{ expandedRowRender: (row: AnyRow) => <div><p><b>问题：</b>{row.question || "—"}</p><p><b>回答：</b>{row.answer || "—"}</p><p><b>反馈：</b>{row.reason || row.comment || "仅提交了评分"}</p></div> }} columns={[
        { title: "评分", dataIndex: "rating", render: (value: string) => <Tag color={value === "helpful" ? "success" : "error"}>{value === "helpful" ? "有帮助" : "需改进"}</Tag> },
        { title: "问题", dataIndex: "question", ellipsis: true },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "问题簇", dataIndex: "cluster_id", render: (value: string) => value || "待聚类" },
        { title: "操作", render: (_: unknown, row: AnyRow) => row.rating === "unhelpful" ? <Button size="small" onClick={() => void createQaCandidate(row.id)}>生成候选 QA</Button> : "—" },
      ]} />
      <Typography.Title level={4}>Bad Case 问题簇</Typography.Title>
      <Table rowKey="id" size="small" pagination={false} dataSource={data.clusters || []} expandable={{ expandedRowRender: (row: AnyRow) => <div style={{ display: "grid", gap: 10 }}>
        <Descriptions size="small" column={3} items={[
          { key: "method", label: "聚类方式", children: row.clustering_method || "—" },
          { key: "min", label: "簇内最低相似度", children: row.similarity_min == null ? "—" : `${(Number(row.similarity_min) * 100).toFixed(1)}%` },
          { key: "avg", label: "簇内平均相似度", children: row.similarity_avg == null ? "—" : `${(Number(row.similarity_avg) * 100).toFixed(1)}%` },
          { key: "mode", label: "分析方式", children: row.analysis_mode === "llm" ? "根因分析 LLM（API）" : "确定性回退（CPU）" },
          { key: "confidence", label: "分析置信度", children: row.analysis?.confidence == null ? "—" : `${(Number(row.analysis.confidence) * 100).toFixed(1)}%` },
          { key: "trace", label: "执行链路", children: row.trace_id ? <Button size="small" onClick={() => setTraceUrl(`/api/lab/traces/${row.trace_id}`)}>查看 Trace</Button> : "—" },
        ]} />
        <div><b>根因</b><ul>{(row.analysis?.root_causes || []).map((item: string) => <li key={item}>{item}</li>)}</ul></div>
        <div><b>影响场景</b><ul>{(row.analysis?.affected_scenarios || []).map((item: string) => <li key={item}>{item}</li>)}</ul></div>
        <div><b>修复建议</b><ul>{(row.analysis?.remediation || []).map((item: string) => <li key={item}>{item}</li>)}</ul></div>
      </div> }} columns={[
        { title: "问题簇", dataIndex: "title" }, { title: "分析摘要", dataIndex: "summary" },
        { title: "用例数", dataIndex: "case_count" },
        { title: "分析引擎", dataIndex: "analysis_mode", render: (value: string) => value === "llm" ? <Tag color="blue">LLM Agent</Tag> : <Tag>规则回退</Tag> },
        { title: "状态", dataIndex: "status", render: statusTag },
      ]} />
      <Typography.Title level={4}>候选 QA 审核与发布</Typography.Title>
      <Table rowKey="id" size="small" dataSource={data.candidates || []} expandable={{ expandedRowRender: (row: AnyRow) => <div style={{ display: "grid", gap: 10 }}>
        <div><b>原始问题</b><p>{row.question}</p></div>
        <div><b>候选答案（审核前可修改）</b><Input.TextArea autoSize={{ minRows: 4, maxRows: 12 }} value={row.answer} onChange={event => setData((current: AnyRow) => ({ ...current, candidates: current.candidates.map((item: AnyRow) => item.id === row.id ? { ...item, answer: event.target.value } : item) }))} /></div>
        <div><b>引用证据</b><pre className="json-code">{JSON.stringify(row.citations || [], null, 2)}</pre></div>
        <div><b>自动回归指标</b>{Object.keys(row.validation_metrics || {}).length ? <MetricGrid metrics={row.validation_metrics} /> : <div className="form-note">人工审核通过后运行自动回归验证。</div>}</div>
        {!!row.pii_flags?.length && <Tag color="error">敏感信息：{row.pii_flags.join("、")}</Tag>}
      </div> }} columns={[
        { title: "问题", dataIndex: "question", ellipsis: true },
        { title: "生成方式", dataIndex: "generation_mode", render: (value: string) => value === "llm" ? "候选 QA Agent" : "原答案回退" },
        { title: "引用", dataIndex: "citations", render: (value: unknown[]) => value?.length || 0 },
        { title: "自动验证", dataIndex: "validation_status", render: (value: string) => <Tag color={value === "passed" ? "success" : value === "failed" ? "error" : "default"}>{STATUS[value] || value}</Tag> },
        { title: "状态", dataIndex: "status", render: statusTag },
        { title: "操作", render: (_: unknown, row: AnyRow) => <Space>{row.status === "draft" && <><Button size="small" type="primary" onClick={() => void reviewQaCandidate(row, "approved")}>审核通过</Button><Button size="small" danger onClick={() => void reviewQaCandidate(row, "rejected")}>驳回</Button></>}{row.status === "approved" && <><Button size="small" onClick={() => void validateQaCandidate(row.id)}>自动验证</Button><Button size="small" type="primary" disabled={row.validation_status !== "passed"} onClick={() => void publishQaCandidate(row.id)}>发布</Button></>}</Space> },
      ]} />
    </>
  )

  const items = useMemo(() => [
    { key: "overview", label: "总览", icon: <ApiOutlined /> },
    { key: "prompts", label: "Prompt 管理", icon: <FileTextOutlined /> },
    { key: "datasets", label: "评测集", icon: <DatabaseOutlined /> },
    { key: "runs", label: "评估器", icon: <PlayCircleOutlined /> },
    { key: "comparisons", label: "版本对比", icon: <SwapOutlined /> },
    // { key: "benchmarks", label: "基准评估", icon: <BarChartOutlined /> },
    { key: "traces", label: "执行链路", icon: <BranchesOutlined /> },
    { key: "flywheel", label: "数据闭环", icon: <DatabaseOutlined /> },
  ], [])

  const page = tab === "overview" ? overview : tab === "prompts" ? prompts : tab === "datasets" ? datasets : tab === "runs" ? runs : tab === "comparisons" ? comparisons : tab === "benchmarks" ? benchmarks : tab === "traces" ? traces : flywheel

  return (
    <div className="lab-shell">
      <aside className="lab-rail">
        <Link to="/chat" className="back"><ArrowLeftOutlined /> 返回对话</Link>
        <div className="lab-brand"><span>评</span><div><b>Agent 评估优化中心</b><small>IoTRAG 质量控制面</small></div></div>
        <nav>{items.map(item => <button key={item.key} className={tab === item.key ? "active" : ""} onClick={() => navigate(`/lab/${item.key}`)}>{item.icon}{item.label}</button>)}</nav>
        <div className="rail-foot"><span className="online" /> SQLite + Redis<br /><small>轻量本地运行</small></div>
      </aside>
      <main className="lab-main">{page}</main>

      <Drawer width={760} title={`${promptEdit?.name || "Prompt"} · 修改`} open={!!promptEdit} onClose={() => setPromptEdit(undefined)} extra={<Button type="primary" onClick={() => void savePrompt()}>保存为新版本</Button>}>
        <Form form={promptForm} layout="vertical">
          <Form.Item name="template" label="Prompt 内容" rules={[{ required: true }]}><Input.TextArea className="prompt-editor" autoSize={{ minRows: 18, maxRows: 30 }} /></Form.Item>
          <Form.Item name="change_note" label="变更说明" rules={[{ required: true }]}><Input placeholder="说明修改原因和预期优化目标" /></Form.Item>
        </Form>
      </Drawer>

      <Drawer width={820} title={`${promptHistory?.name || "Prompt"} · 历史版本`} open={!!promptHistory} onClose={() => { setPromptHistory(undefined); setPromptVersion(undefined) }} extra={promptVersion && promptHistory ? <Button onClick={() => { const template = promptVersion.template; const prompt = promptHistory; setPromptHistory(undefined); setPromptVersion(undefined); void openPromptEdit(prompt, template) }}>基于此版本修改</Button> : null}>
        <Form layout="vertical"><Form.Item label="选择版本"><Select value={promptVersion?.id} onChange={value => void selectPromptVersion(value)} options={promptHistory?.versions?.map((version: AnyRow) => ({ value: version.id, label: `v${version.version} · ${STATUS[version.status] || version.status} · ${new Date(version.created_at).toLocaleString()}` }))} /></Form.Item></Form>
        {promptVersion && <>
          <Descriptions size="small" column={2} className="detail-descriptions" items={[
            { key: "status", label: "状态", children: statusTag(promptVersion.status) },
            { key: "creator", label: "创建人", children: promptVersion.created_by },
            { key: "note", label: "变更说明", children: promptVersion.change_note || "无" },
            { key: "hash", label: "内容哈希", children: <code>{promptVersion.content_sha256?.slice(0, 16)}</code> },
          ]} />
          <Typography.Title level={5}>完整 Prompt</Typography.Title><pre className="readonly-code">{promptVersion.template}</pre>
          <Typography.Title level={5}>变量与模型参数</Typography.Title><pre className="json-code">{JSON.stringify({ variables: promptVersion.variables_schema, model_defaults: promptVersion.model_defaults }, null, 2)}</pre>
          <Typography.Title level={5}>被以下 Agent 配置引用</Typography.Title><Space wrap>{promptVersion.references?.length ? promptVersion.references.map((ref: AnyRow) => <Tag key={ref.id}>{ref.name} v{ref.version}</Tag>) : <span className="muted">暂无引用</span>}</Space>
        </>}
      </Drawer>

      <Drawer width={980} title={`${datasetDetail?.name || "评测集"} · 用例内容`} open={!!datasetDetail} onClose={() => { setDatasetDetail(undefined); setDatasetVersion(undefined) }}>
        <Form layout="vertical"><Form.Item label="评测集版本"><Select value={datasetVersion?.id} onChange={value => void selectDatasetVersion(value)} options={datasetDetail?.versions?.map((version: AnyRow) => ({ value: version.id, label: `版本 ${version.version} · ${new Date(version.created_at).toLocaleString()}` }))} /></Form.Item></Form>
        {datasetVersion && <>
          <div className="dataset-stats">{[["用例", "case_count"], ["总轮次", "turn_count"], ["多轮用例", "multi_turn_count"], ["重复问题", "duplicate_count"]].map(([label, key]) => <div key={key}><span>{label}</span><b>{datasetVersion.stats?.[key] ?? "—"}</b></div>)}</div>
          <Space wrap style={{ marginBottom: 16 }}>{Object.entries(datasetVersion.stats?.category_counts || {}).map(([category, count]) => <Tag key={category}>{category} · {String(count)}</Tag>)}</Space>
          <Table rowKey="case_id" size="small" dataSource={datasetVersion.cases || []} expandable={{ expandedRowRender: (record: AnyRow) => record.turns?.length ? <div className="turn-stack">{record.turns.map((turn: AnyRow, index: number) => <div className="turn-card" key={turn.turn_id || index}><span>第 {index + 1} 轮</span><b>{turn.user_input}</b><pre>{JSON.stringify(turn.expected || {}, null, 2)}</pre></div>)}</div> : <pre className="json-code">{JSON.stringify(record, null, 2)}</pre> }} columns={[
            { title: "用例 ID", dataIndex: "case_id" },
            { title: "类型", render: (_: unknown, row: AnyRow) => <Tag>{row.turns?.length > 1 ? "多轮" : "单轮"}</Tag> },
            { title: "分类", dataIndex: "category" },
            { title: "问题", render: (_: unknown, row: AnyRow) => row.title || row.query || row.turns?.[0]?.user_input || "—" },
            { title: "轮数", render: (_: unknown, row: AnyRow) => Math.max(1, row.turns?.length || 0) },
          ]} />
        </>}
      </Drawer>

      <Modal title="导入评测集" open={datasetImportOpen} onCancel={() => setDatasetImportOpen(false)} onOk={() => void importDataset()} width={760}>
        <Form form={datasetForm} layout="vertical">
          <Form.Item name="name" label="名称" rules={[{ required: true }]}><Input /></Form.Item>
          <Form.Item name="description" label="说明"><Input /></Form.Item>
          <Form.Item name="cases_json" label="评测集 JSON" rules={[{ required: true }]}><Input.TextArea autoSize={{ minRows: 14, maxRows: 22 }} placeholder='{"schema_version":"2.0","cases":[...]}' /></Form.Item>
        </Form>
      </Modal>

      <Modal title="新建 Prompt 优化评估" open={runCreateOpen} onCancel={() => { setRunCreateOpen(false); setRunPromptDetail(undefined) }} onOk={() => void createRun()} width={760}>
        <Form form={runForm} layout="vertical" initialValues={{ evaluator_config_version_id: data.evaluators?.[0]?.id, judge_enabled: true, score_gate: 3.5, llm_model: "deepseek-v4-flash" }}>
          <Form.Item name="name" label="评估名称" rules={[{ required: true }]}><Input placeholder="例如：API 回答 Prompt v3 完整性优化" /></Form.Item>
          <Row gutter={12}><Col span={12}><Form.Item name="prompt_id" label="要优化的 Prompt" rules={[{ required: true }]}><Select onChange={value => void selectRunPrompt(value)} options={data.prompts?.filter((prompt: AnyRow) => prompt.evaluable).map((prompt: AnyRow) => ({ value: prompt.id, label: `${prompt.name} · ${prompt.prompt_key}` }))} /></Form.Item></Col><Col span={12}><Form.Item name="prompt_version_id" label="执行的 Prompt 版本" rules={[{ required: true }]}><Select disabled={!runPromptDetail} options={runPromptDetail?.versions?.map((version: AnyRow) => ({ value: version.id, label: `v${version.version} · ${version.change_note || "无变更说明"}` }))} /></Form.Item></Col></Row>
          <Row gutter={12}><Col span={12}><Form.Item name="dataset_version_id" label="评测集版本" rules={[{ required: true }]}><Select options={data.datasets?.map((dataset: AnyRow) => ({ value: dataset.latest_version_id, label: `${dataset.name} · 版本 ${dataset.current_version} · ${dataset.case_count} 个用例` }))} /></Form.Item></Col><Col span={12}><Form.Item name="llm_model" label="LLM 方案"><Select options={LLM_OPTIONS.map(item => ({ value: item.value, label: item.label }))} /></Form.Item></Col></Row>
          <Row gutter={12}><Col span={12}><Form.Item name="evaluator_config_version_id" label="评估优化 Agent"><Select options={data.evaluators?.map((config: AnyRow) => ({ value: config.id, label: `${config.name} v${config.version}` }))} /></Form.Item></Col><Col span={6}><Form.Item name="judge_enabled" label="启用 LLM 评分" valuePropName="checked"><Switch /></Form.Item></Col><Col span={6}><Form.Item name="score_gate" label="综合评分门禁"><InputNumber min={0} max={5} step={0.1} /></Form.Item></Col></Row>
          <div className="form-note">Prompt 版本会真实绑定到 Agent 全链路执行，并冻结到本次记录。LLM 方案可以选择和对比展示，但实际模型不会切换；报告会同时标明“选择方案”和“实际执行模型”，避免错误归因。</div>
        </Form>
      </Modal>

      <Drawer width={1060} title="评估运行报告" open={!!runDetail} onClose={() => setRunDetail(undefined)}>
        {runDetail && <>
          <div className="report-head"><Space>{statusTag(runDetail.status)}{runDetail.gate_passed != null && <Tag color={runDetail.gate_passed ? "success" : "error"}>{runDetail.gate_passed ? "质量门禁通过" : "质量门禁未通过"}</Tag>}</Space><h2>{runDetail.name}</h2><p>{runDetail.dataset_name} 版本 {runDetail.dataset_version} · Prompt 全链路评估</p></div>
          <OptimizationSnapshot snapshot={runDetail.optimization_snapshot} title="本次优化变量" />
          <Typography.Title level={5}>综合指标</Typography.Title><MetricGrid metrics={runDetail.metrics} />
          <Typography.Title level={5}>用例结果</Typography.Title>
          <Table rowKey="id" className="case-table" size="small" dataSource={runDetail.cases || []} expandable={{ expandedRowRender: (record: AnyRow) => <Table rowKey="id" size="small" pagination={false} dataSource={record.turns || []} columns={[
            { title: "轮次", dataIndex: "turn_index", render: (value: number) => `第 ${value + 1} 轮` },
            { title: "输入", dataIndex: "input_text" },
            { title: "确定性指标", dataIndex: "deterministic_metrics", render: (value: AnyRow) => <div className="inline-metrics">{Object.entries(value || {}).map(([key, score]) => <Tag key={key}>{METRICS[key] || key} {metricValue(key, score)}</Tag>)}</div> },
            { title: "LLM 评分", dataIndex: "judge_result", render: judgeSummary },
            { title: "执行链路", render: (_: unknown, turn: AnyRow) => <Button size="small" onClick={() => setTraceUrl(`/api/lab/traces/${turn.trace_id}`)}>查看</Button> },
          ]} /> }} columns={[
            { title: "用例", dataIndex: "case_id" },
            { title: "类型", dataIndex: "case_type", render: (value: string) => <Tag>{value === "multi_turn" ? "多轮" : "单轮"}</Tag> },
            { title: "状态", dataIndex: "status", render: statusTag },
            { title: "耗时", dataIndex: "latency_ms", render: (value: number) => `${Math.round(value)} ms` },
            { title: "轮数", dataIndex: "turns", render: (value: unknown[]) => value?.length || 0 },
          ]} />
        </>}
      </Drawer>

      <Modal title="新建版本对比" open={comparisonCreateOpen} onCancel={() => setComparisonCreateOpen(false)} onOk={() => void createComparison()} width={680}>
        <Form form={comparisonForm} layout="vertical">
          <Form.Item name="name" label="对比名称" rules={[{ required: true }]}><Input placeholder="例如：线上版本与候选 Prompt v3 对比" /></Form.Item>
          <Row gutter={12}><Col span={12}><Form.Item name="left_run_id" label="基准运行" rules={[{ required: true }]}><Select options={completedRuns.map((run: AnyRow) => ({ value: run.id, label: `${run.name} · ${optimizationLabel(run)}` }))} /></Form.Item></Col><Col span={12}><Form.Item name="right_run_id" label="候选运行" rules={[{ required: true }]}><Select options={completedRuns.map((run: AnyRow) => ({ value: run.id, label: `${run.name} · ${optimizationLabel(run)}` }))} /></Form.Item></Col></Row>
          <div className="form-note">只有使用相同评测集版本且均已完成的运行可以比较。对比不会重新执行 Agent。</div>
        </Form>
      </Modal>

      <Drawer width={900} title="版本对比结论" open={!!comparisonDetail} onClose={() => setComparisonDetail(undefined)}>
        {comparisonDetail && <>
          <div className="report-head">{statusTag(comparisonDetail.status)}<h2>{comparisonDetail.name}</h2><p>{comparisonDetail.left_run_name} → {comparisonDetail.right_run_name}</p></div>
          <Typography.Title level={5}>优化变量对照</Typography.Title>
          <Row gutter={[12, 12]} className="optimization-compare"><Col span={12}><OptimizationSnapshot snapshot={comparisonDetail.left_snapshot} title="基准版本" /></Col><Col span={12}><OptimizationSnapshot snapshot={comparisonDetail.right_snapshot} title="候选版本" /></Col></Row>
          <div className="form-note comparison-note">本次对比：Prompt {comparisonDetail.compatibility?.optimization_diff?.prompt_changed ? "版本发生变化" : "版本未变化"}；LLM 方案 {comparisonDetail.compatibility?.optimization_diff?.llm_display_changed ? "选择不同" : "选择相同"}。LLM 实际未切换，因此结果差异只归因于真实执行的 Prompt/系统变化。</div>
          <Typography.Title level={5}>指标变化</Typography.Title>
          <Row gutter={[12, 12]}>{Object.entries(comparisonDetail.metric_delta || {}).map(([key, rawItem]) => {
            const item = rawItem as MetricDelta
            return <Col xs={12} md={8} key={key}><Card size="small" className="delta-card"><span>{METRICS[key] || key}</span><b className={item.delta > 0 ? "positive" : item.delta < 0 ? "negative" : ""}>{item.delta > 0 ? "+" : ""}{key.includes("latency") ? `${Math.round(item.delta)} ms` : key === "judge_confidence" ? `${(item.delta * 100).toFixed(1)}%` : key === "llm_judge_overall" || key.startsWith("judge_") ? item.delta.toFixed(2) : `${(item.delta * 100).toFixed(1)}%`}</b><small>{metricValue(key, item.left)} → {metricValue(key, item.right)}</small></Card></Col>
          })}</Row>
          <Typography.Title level={5}>用例胜负</Typography.Title><div className="dataset-stats"><div><span>候选胜出</span><b>{comparisonDetail.case_summary?.right_wins || 0}</b></div><div><span>持平</span><b>{comparisonDetail.case_summary?.ties || 0}</b></div><div><span>候选退化</span><b>{comparisonDetail.case_summary?.right_losses || 0}</b></div></div>
          <Typography.Title level={5}>评估优化 Agent 结论</Typography.Title><ComparisonConclusion analysis={comparisonDetail.llm_analysis} />
        </>}
      </Drawer>

      <Modal title="新建专项基准" open={benchmarkCreateOpen} onCancel={() => setBenchmarkCreateOpen(false)} onOk={() => void createBenchmark()} width={680}>
        <Form form={benchmarkForm} layout="vertical" initialValues={{ name: "可复现专项对比", suite_type: "retrieval", dataset_version_id: "dsv_enterprise_golden_v3", repeat_count: 1 }}>
          <Form.Item name="name" label="基准名称" rules={[{ required: true }]}><Input /></Form.Item>
          <Form.Item name="suite_type" label="专项类型" rules={[{ required: true }]}><Select options={BENCHMARK_TYPES} /></Form.Item>
          <Row gutter={12}><Col span={16}><Form.Item name="dataset_version_id" label="评测集版本" rules={[{ required: true }]}><Select options={data.datasets?.flatMap((dataset: AnyRow) => dataset.latest_version_id ? [{ value: dataset.latest_version_id, label: `${dataset.name} · v${dataset.current_version} · ${dataset.case_count} Case` }] : [])} /></Form.Item></Col><Col span={8}><Form.Item name="repeat_count" label="重复次数" rules={[{ required: true }]}><InputNumber min={1} max={5} style={{ width: "100%" }} /></Form.Item></Col></Row>
          <div className="form-note">{BENCHMARK_HELP[benchmarkSuiteType]}</div>
        </Form>
      </Modal>

      <Drawer width={1080} title="专项基准报告" open={!!benchmarkDetail} onClose={() => setBenchmarkDetail(undefined)}>
        {benchmarkDetail && <>
          <div className="report-head">{statusTag(benchmarkDetail.status)}<h2>{benchmarkDetail.suite_name}</h2><p>{benchmarkDetail.dataset_name} · v{benchmarkDetail.dataset_version} · 重复 {benchmarkDetail.repeat_count} 次</p></div>
          {benchmarkDetail.status === "completed" && <Button icon={<DownloadOutlined />} href={`/api/lab/benchmark-runs/${benchmarkDetail.id}/report`} download>下载可复现报告</Button>}
          <Descriptions size="small" column={2} className="detail-descriptions" items={[
            { key: "dataset", label: "Dataset SHA", children: <code>{benchmarkDetail.dataset_sha256}</code> },
            { key: "git", label: "Git Commit", children: <code>{benchmarkDetail.git_commit || "—"}</code> },
            { key: "hardware", label: "运行硬件", children: benchmarkDetail.runtime_snapshot?.hardware?.gpu || (benchmarkDetail.runtime_snapshot?.hardware?.cuda_available ? "CUDA" : "CPU") },
            { key: "report", label: "报告文件", children: benchmarkDetail.report_path || "运行完成后生成" },
          ]} />
          {benchmarkDetail.status === "failed" && <div className="form-note">失败原因：{benchmarkDetail.error_summary}</div>}
          <Typography.Title level={5}>方案指标</Typography.Title>
          <Row gutter={[12, 12]}>{Object.entries(benchmarkDetail.metrics || {}).map(([variant, rawResult]) => {
            const result = rawResult as BenchmarkMetricResult
            return <Col xs={24} xl={8} key={variant}><Card title={benchmarkDetail.variant_specs?.find((item: AnyRow) => item.key === variant)?.label || variant}><p>Case {result.labeled_query_count || 0} · 执行样本 {result.sample_count || 0}</p><MetricGrid metrics={result.metrics || {}} /></Card></Col>
          })}</Row>
          <Typography.Title level={5}>逐 Case 执行证据</Typography.Title>
          <Table rowKey={(row: AnyRow) => `${row.case_id}-${row.turn_id}-${row.variant}-${row.repeat_index}`} size="small" dataSource={benchmarkDetail.cases || []} expandable={{ expandedRowRender: (row: AnyRow) => <pre className="json-code">{JSON.stringify({ result: benchmarkDetail.suite_type === "retrieval" ? row.ranked_doc_ids : row.output, metrics: row.metrics }, null, 2)}</pre> }} columns={[
            { title: "Case", dataIndex: "case_id" }, { title: "轮次", dataIndex: "turn_id" },
            { title: "Variant", dataIndex: "variant" }, { title: "重复", dataIndex: "repeat_index" },
            { title: "状态", dataIndex: "status", render: statusTag },
            { title: "耗时", dataIndex: "latency_ms", render: (value: number) => `${Math.round(value)} ms` },
          ]} />
        </>}
      </Drawer>

      <Drawer width={680} title="执行链路" open={!!traceUrl} onClose={() => setTraceUrl("")}><TracePanel apiUrl={traceUrl || undefined} /></Drawer>
    </div>
  )
}
