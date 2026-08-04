const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

export async function search(query, limit) {
  const url = new URL('/search', API_BASE)
  url.searchParams.set('q', query)
  url.searchParams.set('limit', String(limit))

  const response = await fetch(url)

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
