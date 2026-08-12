# puma-rag

Scrapes PUMA editorial content into a Weaviate corpus for a customer-facing
product and care assistant.

- Design: `docs/superpowers/specs/2026-07-31-puma-rag-taxonomy-design.md`
- Plan: `docs/superpowers/plans/2026-07-31-puma-rag-scraper.md`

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
