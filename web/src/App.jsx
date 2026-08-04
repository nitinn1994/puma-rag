import { useState } from 'react'
import { search } from './api.js'

export default function App() {
  const [query, setQuery] = useState('')
  const [limit, setLimit] = useState(10)
  const [results, setResults] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    try {
      setResults(await search(query.trim(), limit))
    } catch (err) {
      setError(err.message)
      setResults(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <main>
      <h1>puma-rag search</h1>
      <p>
        Retrieval only — shows the ranked chunks Weaviate finds for a query.
        No generated answer.
      </p>
      <form onSubmit={handleSubmit}>
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask a product or care question…"
        />
        <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}>
          <option value={5}>5 results</option>
          <option value={10}>10 results</option>
          <option value={25}>25 results</option>
        </select>
        <button type="submit" disabled={loading || !query.trim()}>
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      {error && <p className="error">{error}</p>}
      {results && results.length === 0 && <p>No matches.</p>}

      <ul className="results">
        {results?.map((r) => (
          <li key={r.chunk_id}>
            <h2>
              <a href={r.url} target="_blank" rel="noreferrer">
                {r.title}
              </a>{' '}
              — {r.heading}
            </h2>
            <p>{r.text}</p>
            <div className="tags">
              <span className="tag">{r.content_type}</span>
              {[...r.franchises, ...r.technologies, ...r.sports].map((tag) => (
                <span className="tag" key={tag}>
                  {tag}
                </span>
              ))}
            </div>
            <small>distance: {r.distance.toFixed(4)}</small>
          </li>
        ))}
      </ul>
    </main>
  )
}
