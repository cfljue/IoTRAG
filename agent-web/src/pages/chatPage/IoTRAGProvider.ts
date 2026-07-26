import { AbstractChatProvider, XRequest } from "@ant-design/x-sdk"
import type { TransformMessage, XRequestOptions } from "@ant-design/x-sdk"

export interface Source {
  chunk_id?: string
  title: string
  section: string
  source_url: string
  score?: number | null
  retrieval_score?: number
  score_type?: "bm25" | "cosine" | "reranker" | "rrf" | string
  source_type?: "knowledge" | "live_data" | string
  text?: string
  tools?: string[]
}

export interface ChatMessage {
  content: string
  role: "user" | "assistant"
  sources?: Source[]
  intent?: string
}

interface ChatInput {
  messages?: { role: string; content: string }[]
  query?: string
  session_id?: string
}

interface SSEDelta {
  content?: string
  sources?: Source[]
  intent?: string
  text?: string
}

export function createChatProvider(getSessionId: () => string) {
  return new IoTRAGChatProvider({
    request: XRequest<ChatInput, SSEDelta>("/api/chat/stream", { manual: true }),
    getSessionId,
  })
}

export class IoTRAGChatProvider extends AbstractChatProvider<ChatMessage, ChatInput, SSEDelta> {
  private _getSessionId: () => string

  constructor(opts: {
    request: ReturnType<typeof XRequest<ChatInput, SSEDelta>>
    getSessionId: () => string
  }) {
    super(opts)
    this._getSessionId = opts.getSessionId
  }

  transformParams(
    requestParams: Partial<ChatInput>,
    _options: XRequestOptions<ChatInput, SSEDelta, ChatMessage>,
  ): ChatInput {
    const msgs = requestParams.messages ?? []
    const query = msgs[msgs.length - 1]?.content ?? ""
    return { query, session_id: this._getSessionId() }
  }

  transformLocalMessage(requestParams: Partial<ChatInput>): ChatMessage {
    const msgs = requestParams.messages ?? []
    const last = msgs[msgs.length - 1]
    return { content: last?.content ?? "", role: "user" as const }
  }

  transformMessage(info: TransformMessage<ChatMessage, SSEDelta>): ChatMessage {
    const prev = info.originMessage?.content ?? ""
    const prevSources = info.originMessage?.sources
    const prevIntent = info.originMessage?.intent
    const raw = info.chunk as Record<string, unknown> | undefined

    // XStream stores SSE data field as a raw JSON string; parse it
    const parsed: Record<string, unknown> = raw
      ? (typeof raw.data === "string" ? JSON.parse(raw.data) : raw)
      : {}

    // Status event: accumulate as a checklist (✓ done, … pending)
    if (typeof parsed.text === "string" && !parsed.content && !parsed.sources) {
      const lines = prev ? prev.split("\n") : []
      // Mark all previous pending items as done
      const done = lines.map((l) => (l.startsWith("…") ? l.replace("…", "✓") : l))
      done.push(`… ${parsed.text}`)
      return { content: done.join("\n"), role: "assistant" }
    }

    // Final delta with metadata or empty chunk (done): preserve sources + intent
    const newSources = (parsed.sources as ChatMessage["sources"]) || prevSources
    const newIntent = (parsed.intent as string) || prevIntent

    if (parsed.sources || parsed.intent) {
      return { content: prev, role: "assistant", sources: newSources, intent: newIntent }
    }

    // Regular delta: first delta replaces status list, subsequent accumulate
    const delta = typeof parsed.content === "string" ? parsed.content : ""
    const hasStatus = prev.includes("…") || prev.includes("✓")
    if (hasStatus && delta) {
      // First real content: replace status list entirely
      return { content: delta, role: "assistant", sources: prevSources, intent: prevIntent }
    }
    return { content: prev + delta, role: "assistant", sources: prevSources, intent: prevIntent }
  }
}
