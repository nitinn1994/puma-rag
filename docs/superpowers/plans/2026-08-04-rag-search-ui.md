# RAG Search Tester Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a retrieval-only tester for the puma-rag corpus: a FastAPI `/search` endpoint over Weaviate's `PumaChunk` collection, and a small Vite + React page that calls it, so a human can type a question and see the ranked chunks the pipeline actually retrieves — no answer generation.

**Architecture:** `web/` (Vite + React, run via `npm run dev` on the host) calls `GET /search?q=...&limit=...` on a new `puma_rag/api.py` FastAPI app (run via a new `api` service in `docker-compose.yml`, alongside the existing `app`/`weaviate`/`ollama` services). The endpoint runs `near_text` against `PumaChunk` (embedding the query via the already-configured `text2vec-ollama` module) and returns shaped JSON sorted by distance.

**Tech Stack:** FastAPI + uvicorn (backend), Vite + React 18 (frontend, plain JS, no TypeScript), weaviate-client v4 (already a project dependency).

## Global Constraints

- Retrieval only — no answer generation, no LLM call, no chat UI. (spec §1, §8)
- No authentication anywhere in this stack. (spec §8)
- `GET /search` — `q` missing or blank → `400 {"detail": "q is required"}`. Weaviate unreachable → `503 {"detail": "Weaviate is unavailable: <reason>"}`. Never a bare 500. (spec §3)
- `limit` defaults to `10`, capped at `50`. (spec §3)
- Results are returned in the order Weaviate's `near_text` gives them (ascending distance) — never re-sorted client- or server-side. (spec §3)
- CORS: API allows only `http://localhost:5173` (the Vite dev server origin). (spec §3)
- `puma_rag/api.py` must import `weaviate` lazily inside the request handler, not at module level — mirrors the existing pattern in `puma_rag/cli.py`'s `_cmd_load` (`puma_rag/cli.py:106`), and is required so the module (and its tests) import cleanly without `weaviate-client` installed. (spec §3, existing codebase pattern)
- No frontend test framework — this is a manual-testing tool, not shipped product code. (spec §7, §8)
- No filtering UI (by `content_type`, `source`, etc.) in v1. (spec §8)

---

## File Structure

- **`pyproject.toml`** — modified: new `api` optional-dependency group (`fastapi`, `uvicorn`).
- **`puma_rag/api.py`** — new: the FastAPI app. One pure function (`shape_result`, converts one Weaviate result object to the API's JSON shape) and one route (`GET /search`, does validation + the live Weaviate call + error mapping).
- **`tests/test_api.py`** — new: tests `shape_result` offline (no weaviate needed) and `/search`'s validation/success/error paths via `TestClient`, with a fake `weaviate` module injected into `sys.modules` — same technique `tests/test_weaviate_loader.py` already uses (`tests/test_weaviate_loader.py:177-213`).
- **`Dockerfile`** — modified: installs `.[weaviate,api]` instead of `.[weaviate]`, so the one built image serves both the `app` and `api` compose services.
- **`docker-compose.yml`** — modified: new `api` service, same image as `app`, `uvicorn` command override.
- **`README.md`** — modified: document the new `api` service and how to run/query it.
- **`web/package.json`, `web/vite.config.js`, `web/index.html`** — new: Vite project scaffold.
- **`web/src/main.jsx`** — new: React entry point.
- **`web/src/api.js`** — new: one function, `search(query, limit)`, wraps `fetch` to the backend.
- **`web/src/App.jsx`** — new: the single page — search form, loading/empty/error states, result cards.
- **`web/src/index.css`** — new: minimal styling.
- **`README.md`** — modified again: document the `web/` app.

---

### Task 1: FastAPI `/search` endpoint

**Files:**
- Modify: `pyproject.toml`
- Create: `puma_rag/api.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes: `Chunk` field names from `puma_rag/schema.py:66-85` (`chunk_id`, `text`, `heading`, `title`, `url`, `content_type`, `franchises`, `technologies`, `sports`) — these are exactly the property names Weaviate stores per `puma_rag/weaviate_loader.py`'s `_CHUNK_PROPS`, so `shape_result` reads them straight off `obj.properties` with no renaming.
- Produces: `puma_rag.api.app` (a `fastapi.FastAPI` instance, importable by uvicorn as `puma_rag.api:app`) and `puma_rag.api.shape_result(obj) -> dict`, both used only within this task's own tests — no other task in this plan imports from `api.py` directly (the frontend talks to it over HTTP, and the Dockerfile/compose changes in Task 2 reference it only as a string, `"puma_rag.api:app"`).

- [ ] **Step 1: Add the `api` optional-dependency group**

In `pyproject.toml`, add a new entry alongside the existing `weaviate` and `dev` groups:

```toml
[project.optional-dependencies]
weaviate = ["weaviate-client>=4.6,<5"]
dev = ["pytest>=8.0"]
api = ["fastapi>=0.110", "uvicorn>=0.29"]
```

- [ ] **Step 2: Install the new dependencies locally**

Run: `pip install -e '.[dev,weaviate,api]'`

- [ ] **Step 3: Write the failing tests**

Create `tests/test_api.py`:

```python
import types

import pytest
from fastapi.testclient import TestClient

from puma_rag.api import app, shape_result


class _FakeObj:
    def __init__(self, properties, distance):
        self.properties = properties
        self.metadata = types.SimpleNamespace(distance=distance)


def _chunk_props(**overrides):
    props = {
        "chunk_id": "eu_puma:x#0",
        "text": "chunk text",
        "heading": "Heading",
        "title": "Title",
        "url": "https://example.com",
        "content_type": "care_guide",
        "franchises": [],
        "technologies": [],
        "sports": [],
    }
    props.update(overrides)
    return props


def test_shape_result_extracts_expected_fields():
    obj = _FakeObj(_chunk_props(franchises=["Suede"]), distance=0.12)

    assert shape_result(obj) == {
        **_chunk_props(franchises=["Suede"]),
        "distance": 0.12,
    }


@pytest.fixture
def client():
    return TestClient(app)


def test_search_rejects_missing_query(client):
    response = client.get("/search")
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


def test_search_rejects_blank_query(client):
    response = client.get("/search", params={"q": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


# --- fakes for the live-client path -----------------------------------------
#
# weaviate-client is a real dependency here (unlike test_weaviate_loader.py,
# which treats it as optional), but api.py still imports it lazily inside the
# request handler, so injecting a fake module into sys.modules is enough to
# avoid a real network call.

class _FakeResponse:
    def __init__(self, objects):
        self.objects = objects


class _FakeQuery:
    def __init__(self, objects):
        self._objects = objects
        self.last_call = None

    def near_text(self, query, limit, return_metadata):
        self.last_call = {"query": query, "limit": limit}
        return _FakeResponse(self._objects)


class _FakeCollection:
    def __init__(self, objects):
        self.query = _FakeQuery(objects)


class _FakeCollections:
    def __init__(self, mapping):
        self._mapping = mapping

    def get(self, name):
        return self._mapping[name]


class _FakeClient:
    def __init__(self, chunk_collection):
        self.collections = _FakeCollections({"PumaChunk": chunk_collection})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def stub_weaviate(monkeypatch):
    """Install a minimal fake `weaviate` package for the duration of a test.

    `state["client"]` is what `connect_to_local` returns; set `state["error"]`
    instead to make it raise, simulating an unreachable Weaviate.
    """
    import sys

    class MetadataQuery:
        def __init__(self, distance=False):
            self.distance = distance

    weaviate = types.ModuleType("weaviate")
    classes = types.ModuleType("weaviate.classes")
    query_module = types.ModuleType("weaviate.classes.query")
    query_module.MetadataQuery = MetadataQuery
    classes.query = query_module
    weaviate.classes = classes

    state = {"client": None, "error": None}

    def connect_to_local(host="localhost"):
        if state["error"] is not None:
            raise state["error"]
        return state["client"]

    weaviate.connect_to_local = connect_to_local

    for name, module in (
        ("weaviate", weaviate),
        ("weaviate.classes", classes),
        ("weaviate.classes.query", query_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    return state


def test_search_returns_shaped_results_in_weaviate_order(client, stub_weaviate):
    objects = [
        _FakeObj(_chunk_props(chunk_id="a"), distance=0.1),
        _FakeObj(_chunk_props(chunk_id="b"), distance=0.4),
    ]
    stub_weaviate["client"] = _FakeClient(_FakeCollection(objects))

    response = client.get("/search", params={"q": "clean shoes"})

    assert response.status_code == 200
    body = response.json()
    assert [r["chunk_id"] for r in body] == ["a", "b"]
    assert body[0]["distance"] == 0.1


def test_search_defaults_limit_to_ten(client, stub_weaviate):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "shoes"})

    assert fake_collection.query.last_call == {"query": "shoes", "limit": 10}


def test_search_caps_limit_at_fifty(client, stub_weaviate):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "shoes", "limit": 999})

    assert fake_collection.query.last_call["limit"] == 50


def test_search_returns_503_when_weaviate_unreachable(client, stub_weaviate):
    stub_weaviate["error"] = RuntimeError("connection refused")

    response = client.get("/search", params={"q": "shoes"})

    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]
```

- [ ] **Step 4: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'puma_rag.api'` (the module doesn't exist yet).

- [ ] **Step 5: Write the implementation**

Create `puma_rag/api.py`:

```python
"""FastAPI search endpoint over the PumaChunk collection.

Retrieval only: embeds the query and ranks chunks via Weaviate's near_text.
No answer generation happens here or anywhere else in this project yet.
"""
from __future__ import annotations

import os
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

MAX_LIMIT = 50
DEFAULT_LIMIT = 10

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


def shape_result(obj: Any) -> dict:
    """Convert one Weaviate near_text result object into the API's JSON shape."""
    props = obj.properties
    return {
        "chunk_id": props["chunk_id"],
        "text": props["text"],
        "heading": props["heading"],
        "title": props["title"],
        "url": props["url"],
        "content_type": props["content_type"],
        "franchises": props["franchises"],
        "technologies": props["technologies"],
        "sports": props["sports"],
        "distance": obj.metadata.distance,
    }


@app.get("/search")
def search(q: str = "", limit: int = DEFAULT_LIMIT) -> list[dict]:
    q = q.strip()
    if not q:
        raise HTTPException(status_code=400, detail="q is required")
    limit = max(1, min(limit, MAX_LIMIT))

    import weaviate
    from weaviate.classes.query import MetadataQuery

    try:
        with weaviate.connect_to_local(
            host=os.environ.get("WEAVIATE_HOST", "localhost")
        ) as client:
            collection = client.collections.get("PumaChunk")
            response = collection.query.near_text(
                query=q, limit=limit, return_metadata=MetadataQuery(distance=True)
            )
            return [shape_result(obj) for obj in response.objects]
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=503, detail=f"Weaviate is unavailable: {exc}"
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_api.py -v`
Expected: PASS (7 tests)

- [ ] **Step 7: Run the full test suite to check for regressions**

Run: `python3 -m pytest -q`
Expected: all previously-passing tests still pass, plus the 7 new ones.

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml puma_rag/api.py tests/test_api.py
git commit -m "feat: add retrieval-only /search endpoint over PumaChunk"
```

---

### Task 2: Wire the `api` service into Docker

**Files:**
- Modify: `Dockerfile`
- Modify: `docker-compose.yml`
- Modify: `README.md`

**Interfaces:**
- Consumes: `puma_rag.api:app` (Task 1) as a string passed to uvicorn — no Python-level import.
- Produces: an `api` service reachable at `http://localhost:8000/search` from the host, and at `http://api:8000/search` from other containers on the compose network (not used by anything else in this plan, but consistent with how `weaviate`/`ollama` are already addressed by service name).

- [ ] **Step 1: Update the Dockerfile to install the `api` extra**

In `Dockerfile`, change:

```dockerfile
RUN pip install --no-cache-dir -e '.[weaviate]'
```

to:

```dockerfile
RUN pip install --no-cache-dir -e '.[weaviate,api]'
```

- [ ] **Step 2: Add the `api` service to docker-compose.yml**

In `docker-compose.yml`, add a new service after `app:` (before `weaviate:`):

```yaml
  api:
    build: .
    command: ["uvicorn", "puma_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
    ports:
      - "8000:8000"
    depends_on:
      - weaviate
    environment:
      WEAVIATE_HOST: weaviate
```

- [ ] **Step 3: Validate the compose file**

Run: `docker compose config --quiet`
Expected: no output, exit code 0.

- [ ] **Step 4: Build and smoke-test the api service**

Run: `docker compose build api && docker compose up -d weaviate api`

Wait for `ollama-pull` to finish (first run only — pulls `nomic-embed-text`), then run:

```bash
curl -s "http://localhost:8000/search?q=clean+shoes" | head -c 500
```

Expected: either a `200` with a JSON array (if `load` has already been run against this Weaviate instance) or a `200` with `[]` (if the corpus hasn't been loaded yet) — either way, not a connection error and not a `503`.

Also verify the validation path:

```bash
curl -s -o /dev/null -w "%{http_code}\n" "http://localhost:8000/search"
```

Expected: `400`.

Tear down: `docker compose down`

- [ ] **Step 5: Document the API in README.md**

In `README.md`, add a new section after the existing "Usage (Docker)" section (after its "Rebuilding after a code change" subsection, before "## Tests"):

```markdown
## Search API (retrieval tester)

Once the corpus is loaded (`docker compose run --rm app load`), start the
search API:

    docker compose up -d api

This also brings up `weaviate` and `ollama` as dependencies if they aren't
already running. Query it directly:

    curl "http://localhost:8000/search?q=how+do+I+clean+suede+shoes"

Returns a JSON array of the closest-matching chunks, ranked by distance
(closest first) — `chunk_id`, `text`, `heading`, `title`, `url`,
`content_type`, `franchises`, `technologies`, `sports`, `distance`. `q` is
required (400 if missing or blank); `limit` defaults to 10 and is capped at
50. This is retrieval only — it returns the chunks the pipeline finds, not
a generated answer. See the `web/` app below for a UI over this endpoint.
```

- [ ] **Step 6: Commit**

```bash
git add Dockerfile docker-compose.yml README.md
git commit -m "feat: add api service serving /search over docker compose"
```

---

### Task 3: React search UI

**Files:**
- Create: `web/package.json`
- Create: `web/vite.config.js`
- Create: `web/index.html`
- Create: `web/src/main.jsx`
- Create: `web/src/api.js`
- Create: `web/src/App.jsx`
- Create: `web/src/index.css`
- Modify: `README.md`

**Interfaces:**
- Consumes: `GET /search?q=&limit=` from Task 2, response shape `{chunk_id, text, heading, title, url, content_type, franchises, technologies, sports, distance}[]` as defined by `shape_result` in Task 1 — `web/src/api.js`'s `search()` function is the only place that shape is referenced, so a future backend field change only requires updating `App.jsx`'s render, not `api.js`.
- Produces: nothing consumed by other tasks — this is the last task in the plan.

- [ ] **Step 1: Scaffold the Vite project files**

Create `web/package.json`:

```json
{
  "name": "puma-rag-search-ui",
  "private": true,
  "type": "module",
  "scripts": {
    "dev": "vite",
    "build": "vite build",
    "preview": "vite preview"
  },
  "dependencies": {
    "react": "^18.3.1",
    "react-dom": "^18.3.1"
  },
  "devDependencies": {
    "@vitejs/plugin-react": "^4.3.1",
    "vite": "^5.4.0"
  }
}
```

Create `web/vite.config.js`:

```js
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: { port: 5173 },
})
```

Create `web/index.html`:

```html
<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <title>puma-rag search</title>
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="/src/main.jsx"></script>
  </body>
</html>
```

- [ ] **Step 2: Write the API client**

Create `web/src/api.js`:

```js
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
```

- [ ] **Step 3: Write the page component**

Create `web/src/App.jsx`:

```jsx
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
```

Create `web/src/main.jsx`:

```jsx
import React from 'react'
import ReactDOM from 'react-dom/client'
import App from './App.jsx'
import './index.css'

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
)
```

- [ ] **Step 4: Add minimal styling**

Create `web/src/index.css`:

```css
body {
  font-family: system-ui, sans-serif;
  max-width: 720px;
  margin: 2rem auto;
  padding: 0 1rem;
}

form {
  display: flex;
  gap: 0.5rem;
  margin-bottom: 1.5rem;
}

input {
  flex: 1;
  padding: 0.5rem;
}

.error {
  color: #b00020;
}

.results {
  list-style: none;
  padding: 0;
}

.results li {
  border-bottom: 1px solid #ddd;
  padding: 1rem 0;
}

.tags {
  display: flex;
  gap: 0.4rem;
  flex-wrap: wrap;
  margin: 0.5rem 0;
}

.tag {
  background: #eee;
  border-radius: 4px;
  padding: 0.1rem 0.5rem;
  font-size: 0.8rem;
}
```

- [ ] **Step 5: Install dependencies**

Run: `cd web && npm install`
Expected: exits 0, creates `web/node_modules` and `web/package-lock.json`.

- [ ] **Step 6: Manually verify the golden path**

With the backend already up (`docker compose up -d api` from Task 2, plus a loaded corpus — `docker compose run --rm app load`), run:

Run: `cd web && npm run dev`

Open `http://localhost:5173` in a browser and verify:
1. Typing "how do I clean suede shoes" and clicking Search shows a non-empty list of result cards, each with a title/heading link, chunk text, tag badges, and a distance value.
2. Clicking a result's title link opens the source URL in a new tab.
3. The Search button is disabled when the input is empty.

- [ ] **Step 7: Manually verify the error and empty states**

With `web` still running:
1. Run `docker compose down` (stops the `api` backend), then search again — the page must show the error banner with the backend's message, not a blank page or an unhandled exception in the console.
2. Restart the backend (`docker compose up -d api`), search for something nonsensical (e.g. `"zzzzxyxyzzz"`) — Weaviate's `near_text` still returns its nearest matches (it doesn't return zero results for an unmatched query), so to see the actual empty-state render, temporarily edit `web/src/App.jsx`'s `setResults(await search(...))` line to `setResults([])` and confirm "No matches." renders, then revert that temporary edit.

- [ ] **Step 8: Document the web app in README.md**

In `README.md`, add a new section immediately after the "Search API (retrieval tester)" section added in Task 2:

```markdown
### Search UI

A small React page over the search API, for manually testing retrieval
quality. Requires Node.js and the `api` service running (see above).

    cd web
    npm install
    npm run dev

Open the printed `localhost:5173` URL, type a question, and see the ranked
chunks the corpus actually retrieves. This shows retrieval only — there is
no generated answer, by design (see
`docs/superpowers/specs/2026-08-04-rag-search-ui-design.md`).
```

- [ ] **Step 9: Add web/node_modules to .gitignore**

In `.gitignore`, add:

```
web/node_modules/
```

- [ ] **Step 10: Commit**

```bash
git add web README.md .gitignore
git commit -m "feat: add React search UI over the retrieval API"
```
