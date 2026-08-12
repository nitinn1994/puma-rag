// Streams POST /answer's Server-Sent Events by hand.
//
// EventSource can't issue a POST, so this parses the stream over fetch's
// ReadableStream instead of adding an SSE client dependency. The backend
// writes each event as `event: <name>\ndata: <json>\n\n` (see
// puma_rag/api.py's `_sse`), so blocks are separated by a blank line and each
// block carries exactly one event/data pair.

const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

async function detailOf(response) {
  let body
  try {
    body = await response.json()
  } catch {
    return `Answer failed (${response.status})`
  }
  const detail = body?.detail
  if (detail == null) return `Answer failed (${response.status})`
  return typeof detail === 'string' ? detail : JSON.stringify(detail)
}

function dispatch(block, handlers) {
  let event = null
  let data = ''
  for (const line of block.split('\n')) {
    if (line.startsWith('event:')) event = line.slice('event:'.length).trim()
    else if (line.startsWith('data:')) data += line.slice('data:'.length).trim()
  }
  if (!event || !data) return

  let payload
  try {
    payload = JSON.parse(data)
  } catch {
    return
  }

  switch (event) {
    case 'context':
      handlers.onContext?.(payload)
      break
    case 'token':
      handlers.onToken?.(payload)
      break
    case 'citations':
      handlers.onCitations?.(payload)
      break
    case 'error':
      handlers.onError?.(payload)
      break
    case 'done':
      handlers.onDone?.(payload)
      break
    default:
      // Unknown event names are ignored so adding an event server-side never
      // breaks an older page.
      break
  }
}

/**
 * Streams a POST /answer request, invoking `handlers` as SSE events arrive:
 * onContext({mode, chunks}), onToken({text}), onCitations({citations}),
 * onError({detail}), onDone({}). Throws if the initial request itself fails
 * (non-2xx before the stream opens).
 */
export async function answerStream(body, handlers) {
  const response = await fetch(new URL('/answer', API_BASE), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  })
  if (!response.ok) throw new Error(await detailOf(response))

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''

  while (true) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    // SSE blocks are separated by a blank line; the trailing fragment stays
    // in the buffer until its terminator arrives.
    const blocks = buffer.split('\n\n')
    buffer = blocks.pop()
    for (const block of blocks) dispatch(block, handlers)
  }

  // Defensive: dispatch any final block left in the buffer in case the
  // connection closed right after it without a trailing blank line.
  if (buffer.trim()) dispatch(buffer, handlers)
}
