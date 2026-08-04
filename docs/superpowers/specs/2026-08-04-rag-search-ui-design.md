# RAG Search Tester — API & UI Design

**Date:** 2026-08-04
**Status:** Approved
**Scope:** A retrieval-only tester for the puma-rag corpus — a search box that shows ranked `PumaChunk` results straight from Weaviate. No LLM, no answer generation, no auth. Validates the assumption the whole project rests on: that scraping + embedding + retrieval actually surfaces the right content for a question a customer might ask.

---

## 1. Why retrieval-only

`puma_rag` currently has zero query/retrieval code — only ingestion (`scrape` / `validate` / `load`). The README frames the end goal as a customer-facing "product and care assistant," which implies generation eventually, but that's a separate, larger problem (choosing a chat-capable model, prompt design, evaluating answer quality) that hasn't been touched yet. Building a full chat UI now would bolt an untested generation layer onto an untested retrieval layer, making it impossible to tell which one is wrong when an answer looks bad. This scopes to retrieval only: prove the corpus and embeddings work before layering generation on top.

## 2. Architecture

Two new pieces, both reusing the existing Docker stack introduced in `docker-compose.yml`:

```
┌─────────────┐   fetch('/search?q=...')   ┌──────────────┐   near_text()   ┌───────────┐
│  web/ (Vite  │ ─────────────────────────> │  api (FastAPI)│ ──────────────>│ weaviate  │
│  + React)    │ <───────────────────────── │  container    │ <──────────────│ container │
└─────────────┘      JSON results           └──────────────┘   ranked chunks └───────────┘
  runs via `npm                                runs in compose,                 embeds query
  run dev` on host                             WEAVIATE_HOST=weaviate           via ollama
```

- **`puma_rag/api.py`** — a new FastAPI app, one endpoint. Added as an `api` service in `docker-compose.yml`, next to `app`/`weaviate`/`ollama`. Connects to Weaviate the same way `_cmd_load` does (`weaviate.connect_to_local(host=os.environ.get("WEAVIATE_HOST", "localhost"))`).
- **`web/`** — a small Vite + React app at the repo root. Runs on the host via `npm run dev`, not containerized — frontend iteration doesn't need a Docker rebuild loop, and this is a dev tool, not a shipped product.

## 3. API contract

**`GET /search?q=<string>&limit=<int>`**

- `q` — required, non-empty. Missing or blank → `400 {"detail": "q is required"}`.
- `limit` — optional, default `10`, capped at `50`.
- Success → `200`, JSON array of:
  ```json
  {
    "chunk_id": "eu_puma:how-to-clean-your-gym-bag#2",
    "text": "...",
    "heading": "Step 1: Empty everything out",
    "title": "How to Clean Your Gym Bag",
    "url": "https://eu.puma.com/...",
    "content_type": "care_guide",
    "franchises": [],
    "technologies": [],
    "sports": [],
    "distance": 0.1823
  }
  ```
  Sorted by `distance` ascending (closest match first) — this is exactly the order Weaviate returns from `near_text`, not a re-sort.
- Weaviate unreachable → `503 {"detail": "Weaviate is unavailable: <reason>"}`. Never a bare 500 — the UI needs a message it can show, not a stack trace.

Query construction: `client.collections.get("PumaChunk").query.near_text(query=q, limit=limit, return_metadata=MetadataQuery(distance=True))`. This is the only part of `api.py` that touches a live client; everything else (request validation, response shaping) is a pure function, unit-tested offline the same way `weaviate_loader.py`'s property-building functions are.

**CORS:** the API allows the Vite dev server's origin (`http://localhost:5173`) — this is a local dev tool, not a public deployment, so a permissive local CORS policy is fine and no auth is added.

## 4. Frontend

Single page, three pieces:
1. A search box + submit (search-as-you-submit, not search-as-you-type — avoids hammering Weaviate on every keystroke).
2. A result-count control (defaults to 10).
3. A list of result cards, each showing: heading + title (linked to `url`), the chunk `text`, `content_type` and any `franchises`/`technologies`/`sports` tags as small badges, and the distance score.

States: loading (spinner/disabled button), empty results ("no matches"), and an error banner when the API returns non-2xx (shows the `detail` message from the API, e.g. "Weaviate is unavailable").

## 5. Docker Compose changes

New `api` service:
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
Reuses the same `Dockerfile` image as `app` (same dependencies), just with a different entrypoint override for this one service.

## 6. New dependency

`pyproject.toml` gets a new optional-dependency group:
```toml
api = ["fastapi>=0.110", "uvicorn>=0.29"]
```
Kept separate from `weaviate`/`dev` because the CLI (`scrape`/`validate`/`load`) never imports FastAPI — this extra documents that only the search API needs it. The `Dockerfile` installs `.[weaviate,api]`, so the one built image serves both the `app` and `api` compose services (the CLI container carries a few unused MB of FastAPI/uvicorn — an acceptable trade for not maintaining two Dockerfiles for one small repo).

## 7. Testing

- `tests/test_api.py` — FastAPI `TestClient`, Weaviate client mocked/monkeypatched the same way `test_weaviate_loader.py` mocks `create_collections`/`load`'s client argument. Covers: valid query → 200 with shaped JSON, missing `q` → 400, simulated connection failure → 503.
- No frontend test framework — this is a manual-testing tool for a human to type queries into, not shipped product code, consistent with the "no half-finished implementations, don't build beyond what's needed" principle already applied elsewhere in this repo.

## 8. Non-goals

- No answer generation / LLM chat.
- No authentication.
- No production deployment story for the frontend (no build/serve step documented beyond `npm run dev`).
- No filtering UI (by `content_type`, `source`, etc.) — `near_text` ranking alone is the thing being validated; filters can be added later if ranking-only proves insufficient.
