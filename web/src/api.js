const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'

export async function search(query, limit) {
  const url = new URL('/search', API_BASE)
  url.searchParams.set('q', query)
  url.searchParams.set('limit', String(limit))

  const response = await fetch(url)
  const body = await response.json()

  if (!response.ok) {
    throw new Error(body.detail ?? `Search failed (${response.status})`)
  }
  return body
}
