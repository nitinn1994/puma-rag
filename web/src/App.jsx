import { useState } from 'react'
import { search, compare } from './api.js'
import { answerStream } from './answerStream.js'

const CONTENT_TYPES = ['care_guide', 'buying_guide', 'product_tech', 'styling', 'heritage']
const STRATEGIES = ['semantic', 'hybrid', 'compare']
const ANSWER_STRATEGIES = ['semantic', 'hybrid']
const ANSWER_STRATEGY_DEFAULT = 'hybrid'
const RANK_CHANGES_SHOWN = 5

function ChunkCard({ chunk, marker }) {
  const hasDistance = chunk.distance != null
  const hasScore = chunk.score != null
  return (
    <li className={marker ? `chunk-card chunk-card--${marker}` : 'chunk-card'}>
      <h2>
        <a href={chunk.url} target="_blank" rel="noreferrer">
          {chunk.title}
        </a>{' '}
        — {chunk.heading}
      </h2>
      {marker && <span className="unique-badge">only in {marker}</span>}
      <p>{chunk.text}</p>
      <div className="tags">
        <span className="tag">{chunk.content_type}</span>
        {[...chunk.franchises, ...chunk.technologies, ...chunk.sports].map((tag) => (
          <span className="tag" key={tag}>
            {tag}
          </span>
        ))}
      </div>
      {hasDistance && <small>distance: {chunk.distance.toFixed(4)}</small>}
      {!hasDistance && hasScore && <small>score: {chunk.score.toFixed(4)}</small>}
    </li>
  )
}

function RankChanges({ rankChanges }) {
  if (!rankChanges?.length) return null
  const biggest = [...rankChanges]
    .sort((a, b) => Math.abs(b.delta) - Math.abs(a.delta))
    .slice(0, RANK_CHANGES_SHOWN)

  return (
    <div className="rank-changes">
      <h3>Biggest rank changes</h3>
      <ul>
        {biggest.map((row) => (
          <li key={row.chunk_id}>
            <code>{row.chunk_id}</code>: semantic #{row.semantic_rank} → hybrid #
            {row.hybrid_rank} ({row.delta > 0 ? '+' : ''}
            {row.delta})
          </li>
        ))}
      </ul>
    </div>
  )
}

function Citations({ citations }) {
  if (!citations?.length) return null
  return (
    <ol className="citations">
      {citations.map((c) => (
        <li key={c.n}>
          <a href={c.url} target="_blank" rel="noreferrer">
            [{c.n}] {c.title} — {c.heading}
          </a>
        </li>
      ))}
    </ol>
  )
}

export default function App() {
  const [answerQuery, setAnswerQuery] = useState('')
  const [answerStrategy, setAnswerStrategy] = useState(ANSWER_STRATEGY_DEFAULT)
  const [answerLoading, setAnswerLoading] = useState(false)
  const [thinking, setThinking] = useState(false)
  const [answerText, setAnswerText] = useState('')
  const [citations, setCitations] = useState(null)
  const [contextChunks, setContextChunks] = useState(null)
  const [answerError, setAnswerError] = useState(null)

  async function handleAnswerSubmit(event) {
    event.preventDefault()
    const trimmed = answerQuery.trim()
    if (!trimmed) return

    setAnswerLoading(true)
    setThinking(true)
    setAnswerError(null)
    setAnswerText('')
    setCitations(null)
    setContextChunks(null)
    try {
      await answerStream(
        { q: trimmed, mode: answerStrategy },
        {
          onContext: (payload) => setContextChunks(payload.chunks),
          onToken: (payload) => {
            setThinking(false)
            setAnswerText((prev) => prev + payload.text)
          },
          onCitations: (payload) => setCitations(payload.citations),
          onError: (payload) => setAnswerError(payload.detail),
        },
      )
    } catch (err) {
      setAnswerError(err.message)
    } finally {
      setThinking(false)
      setAnswerLoading(false)
    }
  }

  const [query, setQuery] = useState('')
  const [limit, setLimit] = useState(10)
  const [strategy, setStrategy] = useState('semantic')
  const [contentType, setContentType] = useState('')
  const [alpha, setAlpha] = useState(0.5)
  const [results, setResults] = useState(null)
  const [compareData, setCompareData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)
    try {
      const trimmed = query.trim()
      const contentTypeParam = contentType || undefined
      if (strategy === 'compare') {
        setCompareData(await compare(trimmed, { limit, alpha, contentType: contentTypeParam }))
        setResults(null)
      } else {
        setResults(
          await search(trimmed, { limit, mode: strategy, alpha, contentType: contentTypeParam }),
        )
        setCompareData(null)
      }
    } catch (err) {
      setError(err.message)
      setResults(null)
      setCompareData(null)
    } finally {
      setLoading(false)
    }
  }

  const showAlpha = strategy === 'hybrid' || strategy === 'compare'
  const onlySemanticSet = new Set(compareData?.comparison.only_semantic ?? [])
  const onlyHybridSet = new Set(compareData?.comparison.only_hybrid ?? [])

  return (
    <main>
      <h1>puma-rag</h1>

      <section className="answer-panel">
        <h2>Ask a question</h2>
        <p>Generates a grounded answer from the retrieved chunks, with citations.</p>
        <form onSubmit={handleAnswerSubmit}>
          <input
            value={answerQuery}
            onChange={(e) => setAnswerQuery(e.target.value)}
            placeholder="Ask a product or care question…"
          />
          <button type="submit" disabled={answerLoading || !answerQuery.trim()}>
            {answerLoading ? 'Asking…' : 'Ask'}
          </button>
        </form>

        <div className="strategy-toggle" role="group" aria-label="answer strategy">
          {ANSWER_STRATEGIES.map((s) => (
            <button
              key={s}
              type="button"
              className={
                s === answerStrategy ? 'strategy-btn strategy-btn--active' : 'strategy-btn'
              }
              onClick={() => setAnswerStrategy(s)}
            >
              {s}
            </button>
          ))}
        </div>

        {answerError && <p className="error">{answerError}</p>}

        {thinking && <p className="thinking">thinking…</p>}

        {(answerText || citations?.length > 0) && (
          <div className="answer-result">
            {answerText && <p className="answer-text">{answerText}</p>}
            <Citations citations={citations} />
          </div>
        )}

        {contextChunks?.length > 0 && (
          <ul className="results answer-context">
            {contextChunks.map((c) => (
              <ChunkCard key={c.chunk_id} chunk={c} />
            ))}
          </ul>
        )}
      </section>

      <hr />

      <h2>Search chunks</h2>
      <p>
        Shows the ranked chunks Weaviate finds for a query — the same
        retrieval the answer panel above is built on.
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
        <select value={contentType} onChange={(e) => setContentType(e.target.value)}>
          <option value="">all intents</option>
          {CONTENT_TYPES.map((ct) => (
            <option key={ct} value={ct}>
              {ct}
            </option>
          ))}
        </select>
        {showAlpha && (
          <input
            type="number"
            min="0"
            max="1"
            step="0.05"
            value={alpha}
            onChange={(e) => setAlpha(Number(e.target.value))}
            title="alpha (0 = pure keyword, 1 = pure vector)"
          />
        )}
        <button type="submit" disabled={loading || !query.trim()}>
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      <div className="strategy-toggle" role="group" aria-label="strategy">
        {STRATEGIES.map((s) => (
          <button
            key={s}
            type="button"
            className={s === strategy ? 'strategy-btn strategy-btn--active' : 'strategy-btn'}
            onClick={() => setStrategy(s)}
          >
            {s}
          </button>
        ))}
      </div>

      {error && <p className="error">{error}</p>}

      {strategy !== 'compare' && (
        <>
          {results && results.length === 0 && <p>No matches.</p>}
          <ul className="results">
            {results?.map((r) => (
              <ChunkCard key={r.chunk_id} chunk={r} />
            ))}
          </ul>
        </>
      )}

      {strategy === 'compare' && compareData && (
        <div className="compare-view">
          <div className="compare-summary">
            <span>
              top1 agreement: <strong>{compareData.comparison.top1_agreement ? 'yes' : 'no'}</strong>
            </span>
            <span>
              overlap: <strong>{compareData.comparison.overlap_count}</strong>
            </span>
            <span>
              jaccard: <strong>{compareData.comparison.jaccard}</strong>
            </span>
            <span>
              alpha: <strong>{compareData.alpha}</strong>
            </span>
          </div>

          <div className="compare-columns">
            <div className="compare-column">
              <h2>Semantic</h2>
              <ul className="results">
                {compareData.semantic.map((r) => (
                  <ChunkCard
                    key={r.chunk_id}
                    chunk={r}
                    marker={onlySemanticSet.has(r.chunk_id) ? 'semantic' : null}
                  />
                ))}
              </ul>
            </div>

            <div className="compare-column">
              <h2>Hybrid</h2>
              <ul className="results">
                {compareData.hybrid.map((r) => (
                  <ChunkCard
                    key={r.chunk_id}
                    chunk={r}
                    marker={onlyHybridSet.has(r.chunk_id) ? 'hybrid' : null}
                  />
                ))}
              </ul>
            </div>
          </div>

          <RankChanges rankChanges={compareData.comparison.rank_changes} />
        </div>
      )}
    </main>
  )
}
