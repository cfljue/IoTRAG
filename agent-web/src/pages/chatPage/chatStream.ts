export interface SseMessage {
  event: string
  data: Record<string, unknown>
}
/** Parse a fetch response as SSE without coupling transport logic to ChatPage. */
export async function* readSse(response: Response): AsyncGenerator<SseMessage> {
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
      } catch {
        // A malformed event must not terminate an otherwise healthy stream.
      }
    }
  }
}
