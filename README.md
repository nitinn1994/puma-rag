# puma-rag

Scrapes PUMA editorial content into a Weaviate corpus for a customer-facing
product and care assistant.

- Design: `docs/superpowers/specs/2026-07-31-puma-rag-taxonomy-design.md`
- Plan: `docs/superpowers/plans/2026-07-31-puma-rag-scraper.md`
- Design: `docs/superpowers/specs/2026-08-12-rag-answer-generation-design.md` —
  dual-strategy retrieval (semantic vs. hybrid), strategy comparison, and
  streaming answer generation over the search API

## How it works

The pipeline runs in three independent stages, each a subcommand of the
`puma_rag.cli` module:

1. **`scrape`** — reads a list of article URLs from `urls.txt`, fetches each
   page, parses it with the source-specific adapter
   (`puma_rag/sources/eu_puma.py` or `puma_rag/sources/catchup.py`), enriches
   it with derived taxonomy (`puma_rag/enrich.py`,
   `puma_rag/taxonomy/`), splits it into chunks
   (`puma_rag/chunking.py`), and writes `data/articles.jsonl` and
   `data/chunks.jsonl`. A single dead URL is logged and skipped, not fatal.
2. **`validate`** — checks the JSONL corpus for structural problems
   (`puma_rag/validate.py`) and refuses to pass a broken or empty corpus
   through to loading. This is a gate, not a formatter: it never mutates the
   data.
3. **`load`** — reads the validated JSONL files and upserts them into
   Weaviate: one `PumaArticle` object per article, one `PumaChunk` object per
   chunk (embedded via Weaviate's `text2vec-ollama` module, running Nomic
   Embed v1.5 locally as Ollama's `nomic-embed-text` model), linked by a
   `fromArticle` reference (`puma_rag/weaviate_loader.py`).

Because these are separate stages, a schema change or a re-embedding run
never requires re-fetching PUMA's servers, and a re-scrape never requires
touching Weaviate until you're ready to reload.

## Usage (local, without Docker)

    pip install -e '.[dev,weaviate,api]'

    python3 -m puma_rag.cli scrape      # -> data/articles.jsonl, data/chunks.jsonl
    python3 -m puma_rag.cli validate    # gate before loading
    python3 -m puma_rag.cli load        # ingest into a local Weaviate

`load` connects to Weaviate on `localhost` by default. If Weaviate is
running elsewhere, point it there with `WEAVIATE_HOST=<host>`. You still
need a running Weaviate instance with the `text2vec-ollama` module enabled
and an Ollama server serving `nomic-embed-text` for `load` to work — see
the Docker section below for the easiest way to get both.

## Usage (Docker)

This repo ships a `Dockerfile` for the CLI and a `docker-compose.yml` that
also stands up Weaviate and its embedding model. Four containers come up:

| Service       | What it is                                                                 |
|---------------|-----------------------------------------------------------------------------|
| `app`         | The `puma_rag` CLI, built from `Dockerfile`. Not a server — you run it on demand. |
| `weaviate`    | The vector database that stores `PumaArticle` and `PumaChunk` objects. Embeds `PumaChunk` text via the `text2vec-ollama` module. |
| `ollama`      | Runs Nomic Embed v1.5 locally (Ollama's `nomic-embed-text` model) — no API key, no external calls, embeddings never leave your machine. |
| `ollama-pull` | A one-shot job that pulls the `nomic-embed-text` model into `ollama` on first start, then exits. Runs once; the model persists in a volume after that. |

### 1. Start the infrastructure

    docker compose up -d weaviate

This also brings up `ollama` and `ollama-pull` as dependencies. First start
downloads the `nomic-embed-text` model (a few hundred MB) — check progress
with:

    docker compose logs -f ollama-pull
    docker compose logs -f weaviate

### 2. Run the pipeline

Each stage is a one-off command against the `app` service — nothing stays
running afterwards:

    docker compose run --rm app scrape
    docker compose run --rm app validate
    docker compose run --rm app load

`urls.txt` and the `data/` directory are bind-mounted into the container, so
`data/articles.jsonl` and `data/chunks.jsonl` land on your host filesystem
exactly as they would running the CLI locally — nothing is trapped inside
the container.

Pass CLI flags the same way, e.g. a custom URL list:

    docker compose run --rm app scrape --urls other_urls.txt

### 3. Tear down

    docker compose down          # stop containers, keep the Weaviate data volume
    docker compose down -v       # also delete the Weaviate data volume (full reset)

### Rebuilding after a code change

`docker compose run` uses whatever image was last built. After editing
`puma_rag/`, rebuild before running again. `app` and `api` are both built
from the same Dockerfile, so rebuild both:

    docker compose build app api

## Search API

Once the corpus is loaded (`docker compose run --rm app load`), start the
search API:

    docker compose up -d api

This also brings up `weaviate` and `ollama` as dependencies if they aren't
already running. Query it directly:

    curl "http://localhost:8000/search?q=how+do+I+clean+suede+shoes"

Returns a JSON array of the closest-matching chunks — `chunk_id`, `text`,
`heading`, `title`, `url`, `content_type`, `franchises`, `technologies`,
`sports`, plus one ranking field. `q` is required (400 if missing or blank);
`limit` defaults to 10 and is capped at 50.

Retrieval runs one of two strategies, selected with `mode`:

- `mode=semantic` (default) — Weaviate's `near_text`, pure vector search.
  Results carry a `distance` (lower is closer; results are ordered
  closest-first).
- `mode=hybrid` — BM25 keyword scoring blended with vector search via
  Weaviate's `hybrid` API. Results carry a `score` (higher is better)
  instead of `distance` — the two are different quantities on different
  scales and are never unified into one field. `alpha` (`0.0`–`1.0`,
  default `0.5`) weights vector vs. keyword; `0.0` is pure BM25, `1.0` pure
  vector. `alpha` is rejected with `mode=semantic` (400), since it has no
  effect there.

Hybrid exists because BM25 recovers exact brand tokens (`NITRO`,
`PUMAGRIP`, `FUZIONFIT`) that embeddings blur together into paraphrase-ish
neighbours — semantic search is stronger on natural-language questions with
no exact keyword overlap. `content_type` optionally filters either mode to
one of the five values in `puma_rag/schema.py` (400 if not one of them).
See `docs/superpowers/specs/2026-08-12-rag-answer-generation-design.md` §2
for the full rationale.

### Strategy comparison

`GET /search/compare` runs both strategies against one query in a single
round trip, so the two rankings can be judged side by side instead of by
running `/search` twice:

    curl "http://localhost:8000/search/compare?q=PUMAGRIP"

Returns `{"query", "limit", "alpha", "semantic", "hybrid", "comparison"}` —
`semantic` and `hybrid` are the same shaped result lists `/search` returns,
and `comparison` is a pure, positional comparison of the two rankings:
`top1_agreement` (did both strategies rank the same chunk first),
`overlap_count` and `jaccard` (how much the two result sets overlap),
`only_semantic`/`only_hybrid` (chunk IDs unique to one strategy), and
`rank_changes` (chunks both strategies returned, with `semantic_rank`,
`hybrid_rank`, and `delta = hybrid_rank - semantic_rank` — negative means
hybrid ranked it higher). `distance` and `score` never appear in the
comparison: only chunk ordering is compared across strategies. `PUMAGRIP`
is a good example query precisely because the two strategies disagree on it
— semantic's top result never mentions the token, hybrid's does; see spec
§2.3 for the full observed comparison and what it means for `alpha`.

## Answer API

`POST /answer` retrieves chunks the same way `/search` does, then streams a
generated answer grounded in them:

    curl -N -X POST http://localhost:8000/answer \
         -H 'Content-Type: application/json' \
         -d '{"q":"how do I stop my trainers smelling?"}'

The body accepts the same `q`, `limit`, `mode`, `alpha`, `content_type` as
`/search`, except `mode` defaults to `hybrid` here (not `semantic` — see
spec R2) and `limit` defaults to 8, capped at 20, since these chunks become
prompt context rather than a browsable list.

The response is `text/event-stream`, four event types in order:

1. `context` — the retrieved chunks, numbered, emitted before generation
   starts so the UI can render what the answer will be built from.
2. `token` — one per streamed text delta from the model; repeats until the
   answer is complete.
3. `citations` — the chunks the answer actually cited, as
   `{n, chunk_id, title, heading, url}`, derived by parsing `[n]` markers
   out of the finished answer text.
4. `done` — closes the stream. An `error` event can appear mid-stream
   instead, for a generation failure after the response has already
   started; `done` still follows it.

If retrieval finds nothing, or the question is off-topic for PUMA's
articles, the answer says so plainly and cites nothing rather than
answering from outside knowledge — this refusal behaviour is grounding, not
a bug (spec R5, §5).

Generation requires a real `OPENAI_API_KEY` in the `api` service's
environment; a request without it gets `503` before any retrieval happens
(`generation.require_key()` in `puma_rag/api.py`). `OPENAI_MODEL` selects
the model and defaults to `gpt-4o-mini`.

### Supplying `OPENAI_API_KEY` for Docker Compose

Compose interpolates `docker-compose.yml` for every subcommand, including
ones that never touch OpenAI (`up -d weaviate`, `run --rm app load`, `down
-v`), so `OPENAI_API_KEY` defaults to an empty string in the `api`
service's environment rather than failing those unrelated commands. The
`/answer` endpoint still fails loudly — `503 {"detail": "Generation is
unavailable: OPENAI_API_KEY is not set"}` — the moment generation is
actually attempted with no key.

To supply a real key for local Compose use, create a `.env` file at the
repo root (next to `docker-compose.yml`):

    OPENAI_API_KEY=sk-...
    OPENAI_MODEL=gpt-4o-mini   # optional; this is already the default

Compose reads `.env` automatically — no extra flag needed. `.env` is
already gitignored, so it never gets committed.

## Search UI

A small React page over the search and answer APIs, for manually testing
retrieval and generation quality. Requires Node.js and the `api` service
running (see above).

    cd web
    npm install
    npm run dev

Open the printed `localhost:5173` URL and type a question. A strategy
toggle switches between `Semantic` and `Hybrid` search, a `Compare` view
shows both strategies' rankings side by side using `/search/compare`, and
an answer panel streams a generated answer over `/answer` with clickable
citation links back to the source chunks. See
`docs/superpowers/specs/2026-08-04-rag-search-ui-design.md` for the
original retrieval-only UI design and
`docs/superpowers/specs/2026-08-12-rag-answer-generation-design.md` for the
strategy toggle, compare view, and answer panel added on top of it.

## Tests

    python3 -m pytest                          # offline, uses committed fixtures
    python3 -m pytest -m live                  # hits the network; catches markup drift
    python3 scripts/capture_fixtures.py        # refresh fixtures

## Taxonomy

`content_type` is derived, not published: `care_guide`, `buying_guide`,
`product_tech`, `styling`, `heritage`. Entities (`franchises`,
`technologies`, `sports`, `people`) come from `puma_rag/taxonomy/vocabulary.py`.

Add newly launched franchises and technologies to that file. Nothing else
needs to change — but note that until they are added, new products go
untagged and the validation gate cannot detect it.
