import type { ThoughtChainItemType } from "@ant-design/x"

import type { ChatMessage, Source } from "./IoTRAGProvider"

export interface MessageItem {
  id: string
  message: ChatMessage
  status: "local" | "loading" | "updating" | "success" | "error" | "abort"
  chain?: TimedThoughtChainItem[]
  think?: string
  pendingForm?: PendingForm
  runId?: string
  interruptId?: string
}
export type TimedThoughtChainItem = ThoughtChainItemType & {
  traceId?: string
  startedAt?: string
  completedAt?: string
  durationMs?: number
}

export interface FormField {
  name: string
  label: string
  type: "text" | "select"
  required: boolean
  placeholder?: string
  options?: Array<{ label: string; value: string }>
}

export interface PendingForm {
  form_id: string
  title: string
  description: string
  fields: FormField[]
}

export interface DiagnosticRunResponse {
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

export interface RetrievalSettings {
  relevanceThreshold: number
  rerankerEnabled: boolean
}

export interface LongTermMemory {
  memory_id: string
  type: "preference" | "environment" | "resolved_case"
  content: string
  updated_at: string
}

export interface SessionItem {
  id: string
  title: string
  updated_at?: number
}
