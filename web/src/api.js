const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

async function unwrap(response) {
  if (!response.ok) {
    let body
    try {
      body = await response.json()
    } catch {
      throw new Error(`Search failed (${response.status})`)
    }
    const detail = body?.detail
    const message =
      detail == null
        ? `Search failed (${response.status})`
        : typeof detail === 'string'
          ? detail
          : JSON.stringify(detail)
    throw new Error(message)
  }
  return response.json()
}

export async function search(query, { limit, mode, alpha, contentType } = {}) {
  const url = new URL('/search', API_BASE)
  url.searchParams.set('q', query)
  url.searchParams.set('limit', String(limit))
  if (mode) url.searchParams.set('mode', mode)
  // The API rejects alpha entirely under mode=semantic, so omit it there.
  if (mode === 'hybrid' && alpha != null) url.searchParams.set('alpha', String(alpha))
  if (contentType) url.searchParams.set('content_type', contentType)

  const response = await fetch(url)
  return unwrap(response)
}

export async function compare(query, { limit, alpha, contentType } = {}) {
  const url = new URL('/search/compare', API_BASE)
  url.searchParams.set('q', query)
  url.searchParams.set('limit', String(limit))
  if (alpha != null) url.searchParams.set('alpha', String(alpha))
  if (contentType) url.searchParams.set('content_type', contentType)

  const response = await fetch(url)
  return unwrap(response)
}
