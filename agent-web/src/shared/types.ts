export interface Source {
  chunk_id?: string
  title: string
  section: string
  source_url: string
  score?: number | null
  retrieval_score?: number
  score_type?: "bm25" | "cosine" | "reranker" | "rrf" | string
  source_type?: "knowledge" | "live_data" | string
  tools?: string[]
}

export interface ChatResponse {
  answer: string
  sources: Source[]
  intent: string
  rewritten_query: string
  is_complex: boolean
  session_id: string
}

export interface ChatMessage {
  role: "user" | "assistant"
  content: string
  sources?: Source[]
  intent?: string
}
