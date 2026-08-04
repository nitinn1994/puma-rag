# puma-rag

Scrapes PUMA editorial content into a Weaviate corpus for a customer-facing
product and care assistant.

- Design: `docs/superpowers/specs/2026-07-31-puma-rag-taxonomy-design.md`
- Plan: `docs/superpowers/plans/2026-07-31-puma-rag-scraper.md`

## Usage

    pip install -e '.[dev,weaviate]'

    python3 -m puma_rag.cli scrape      # -> data/articles.jsonl, data/chunks.jsonl
    python3 -m puma_rag.cli validate    # gate before loading
    python3 -m puma_rag.cli load        # ingest into a local Weaviate

Scraping and loading are separate stages: schema changes and re-embedding
never require re-fetching PUMA's servers.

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
