# PUMA RAG Corpus — Taxonomy, Collections & Scraper Design

**Date:** 2026-07-31
**Status:** Approved
**Scope:** Scrape 14 PUMA editorial URLs from two sources, derive a PUMA-specific taxonomy, and load a Weaviate corpus serving a customer-facing product & care assistant.

---

## 1. Source analysis

Findings verified against raw HTML and the WordPress REST API, not rendered-page summaries.

| | `puma-catchup.com` | `eu.puma.com/de/en/articles` |
|---|---|---|
| Platform | WordPress | Next.js + Sanity CMS |
| Structured access | `/wp-json/wp/v2/posts?slug=…&_embed` | None — `__NEXT_DATA__.pageProps` is empty |
| Content root | `content.rendered` | `<article>` element |
| Usable selectors | `.breadcrumb`, `.articleText`, `.textStyle_intro`, `.headlineBlock` | Tag structure only — CSS classes are hashed (`tw-ou8532`) |
| Category | Real taxonomy | None |
| Tags | Taxonomy exists site-wide, **unused on all 10 posts** | None |
| Author | Absent on 9 of 10 | None |
| Dates | ISO `date_gmt` / `modified_gmt` | JSON-LD `datePublished` / `dateModified` |
| Extras | `EasyPostViewCounter`, `is_featured_article` | `N MIN READ`, series label, `go.puma.com` product links |

### Live WordPress categories

Only 4 of 14 registered categories are in use:
`Sports` (874) · `Sportstyle` (419) · `Corporate` (135) · `Our Legacy` (24).

`a-shoe-that-outlasts-trends` carries **two** categories (`Our Legacy` + `Sportstyle`), so category must be modelled as an array.

### Corrections to apparent page metadata

1. **All 10 catchup posts have zero tags.** The site-wide tag vocabulary (`training`, `suede`, `marathon`, …) is unused on this set — tags cannot serve as a retrieval field.
2. **9 of 10 catchup posts have no author.** Only `race-day-ready-get-your-hyrox-style-right` credits one (Kristine Mitchell), inside an "in collaboration" block.
3. **catchup article bodies contain no product links.** Product names appear as plain text. Only `eu.puma.com` links products, via `go.puma.com/{franchise}` short links.
4. **`eu.puma.com` articles have no breadcrumb, category, author, or tags.** Their only classifiers are the `RE:HACKS` series marker and the URL path.

### Consequence

Every PUMA-specific axis must be **derived by the scraper**. No published taxonomy spans both domains, and the most useful retrieval axis — editorial intent — matches neither site's categories. The four care articles form one coherent cluster split across two domains and, on catchup, filed under `Sportstyle`.

---

## 2. Derived taxonomy

Axes, grounded in entity counts across all 14 documents.

| Axis | Cardinality | Values observed |
|---|---|---|
| `content_type` | single | `care_guide`, `buying_guide`, `product_tech`, `styling`, `heritage` |
| `franchises` | multi | FUTURE 9, ULTRA 6, KING 20, Deviate NITRO Elite, Fast-R, SUEDE, CLYDE, CRACK, H-Street, Speedcat |
| `technologies` | multi | NITRO, PUMAGRIP, NITROFOAM, ULTRAWEAVE, PWRPLATE, FUZIONFIT, GripControl Pro, TOTALTOUCH+, SPEEDSYSTEM, FastTrax, carbon plate |
| `sports` | multi | HYROX, running, trail running, marathon, football, training, basketball, motorsport, ballet |
| `series` | single | `RE:HACKS`, `Showtime Pack`, `null` |
| `site_categories` | multi | Sports, Sportstyle, Our Legacy, Corporate |
| `people` | multi | athletes and named experts |

HYROX is the densest theme (60 mentions across 4 documents). `RE:HACKS` is the only classifier spanning both domains.

---

## 3. Collections

Weaviate, two collections joined by cross-reference.

### `PumaArticle` — one object per URL

| Property | Type | Source |
|---|---|---|
| `article_id` | `text` | `{source}:{slug}` — primary key |
| `url`, `slug`, `source` | `text` | `source` ∈ `eu_puma` \| `catchup` |
| `locale` | `text` | URL path; catchup = `en` |
| `title` | `text` | WP `title.rendered` / JSON-LD `headline` |
| `title_clean` | `text` | series prefix stripped |
| `excerpt` | `text` | WP `excerpt` / `meta description` |
| `site_categories` | `text[]` | WP categories |
| `content_type` | `text` | derived (§5) |
| `series` | `text` | derived |
| `franchises`, `technologies`, `sports` | `text[]` | dictionary-matched |
| `people` | `text[]` | dictionary-matched |
| `author` | `text` | nullable |
| `published_at`, `modified_at` | `date` | source timestamps |
| `read_time_min` | `int` | `N MIN READ`, else computed at 200 wpm |
| `word_count`, `section_count` | `int` | computed |
| `hero_image` | `text` | JSON-LD `image[0]` / WP `featured_media` |
| `product_links` | `text[]` | `go.puma.com/*` |
| `related_urls` | `text[]` | in-body related links |
| `view_count` | `int` | catchup only |
| `is_featured` | `boolean` | catchup only |
| `scraped_at` | `date` | run timestamp |
| `content_hash` | `text` | SHA-256 of normalised body |

### `PumaChunk` — one object per section; the retrieval unit

| Property | Type | Note |
|---|---|---|
| `text` | `text` | **only vectorised property**; heading prepended |
| `heading` | `text` | section heading |
| `heading_path` | `text` | `H1 > H2` |
| `chunk_index` | `int` | preserves order |
| `article_id` | `text` | join key for chunk deletion |
| `fromArticle` | cross-ref | → `PumaArticle` |
| `source`, `content_type`, `series`, `franchises`, `technologies`, `sports`, `published_at`, `url`, `title` | — | denormalised for filtering |

### Design decisions

**Intent is a property, not a collection boundary.** Splitting physically into `CareGuide`/`ProductAdvice`/`BrandStory` breaks cross-intent queries ("which shoe for HYROX, and how do I stop it smelling?") by forcing app-side fan-out and score normalisation across separately-tuned indexes. As a filterable property, the same behaviour is available on demand and reclassification is a property update rather than a migration.

**Denormalisation onto `PumaChunk` is intentional.** Weaviate applies filters to the collection being searched; filtering through a cross-reference is slower and more constrained. Copying hot filter fields keeps every query a single filtered hybrid search. The cross-reference remains for citation and neighbour-section fetching.

**Only `text` is vectorised.** All other properties set `skip: true`. On 100–200 word chunks, URLs, slugs, and dates would materially dilute the embedding.

**`tokenization: field` on `franchises` and `technologies`.** Default word-tokenisation splits `NITRO™` and `Fast-R` on punctuation, breaking exact BM25 matching on the brand tokens that justify hybrid search.

**Hybrid search (BM25 + vector).** Brand tokens (`NITRO`, `PUMAGRIP`, `FUZIONFIT`) are exact strings that embeddings blur together; keyword scoring recovers them.

---

## 4. Chunking

Split at `H2`; where an `H2` contains `H3`s, split at `H3` instead. Required for the football-boots article, whose *Frequently asked questions* H2 contains 10 self-contained Q&As.

Documents are 600–1,200 words, yielding ~5–8 sections of 100–200 words. Sections under 40 words merge forward. `heading_path` is prepended to `text` before embedding.

**catchup quirk:** `.headlineBlock` renders each `<h2>` twice. Consecutive identical headings must be deduped or every section doubles.

---

## 5. Classification rules

`content_type`, deterministic precedence, first match wins:

1. `series == RE:HACKS` → `care_guide`
2. **title** matches `CARE` → `care_guide`
3. FAQ heading present, or `product_links` non-empty, or `GEAR` matches title+body → `buying_guide`
4. `site_categories` contains `Our Legacy`, or ≥3 pre-1990 years in body → `heritage`
5. `technologies` non-empty **and** `INNOV` matches body → `product_tech`
6. `STYLE` matches title+body → `styling`
7. fallback: `Sports` → `product_tech`; otherwise `styling`

Rule 5's `technologies` precondition was added post-implementation: the first shipped
version took a `technologies` parameter it never read, and `INNOV` alone (e.g. "developed",
"engineering") can fire on ordinary product-development language with no actual named
technology. Requiring a matched technology alongside the lexicon is stricter and closer
to the rule's evident intent; verified 14/14 classification still holds with the gate in
place.

Verified patterns (case-insensitive):

```python
CARE  = r'\b(wash|laundry|clean|smell|odou?r|stain|care for|caring)\b'
GEAR  = r'(gear you|gear do|do.s & don|dos & don|what (?:kit|gear|you) (?:do you )?(?:really )?need'
        r'|which .{0,30}(?:should i|to) choose|best for|vs\.|versus|how to build your kit|what to look for)'
INNOV = r'\b(how .{0,20}is made|developed|development|engineer|prototyp|testing|innovation|lab|R&D)\b'
STYLE = r'\b(style it|ways to (?:wear|style)|outfit|lookbook|how to wear|trend|aesthetic|wardrobe)\b'
HERIT = r'\b(19[0-8]\d)\b'
```

`GEAR` is load-bearing and was widened after testing: an earlier draft keying rule 3 only on FAQ blocks, product links, and *"which … should I choose"* misclassified both catchup buying guides. `trail-vs-road` and `gear-dos-donts-for-your-first-hyrox` have no FAQ block and no product links (catchup bodies never link products), so they fell through to rule 6 and matched `STYLE` on the word *wear*. Rule 3 must catch gear-recommendation phrasing directly.

### Expected classification — the test fixture

| content_type | Articles |
|---|---|
| `care_guide` | how-to-deal-with-stinky-shoes, five-little-known-laundry-donts, how-to-clean-your-gym-bag, how-to-take-proper-care-of-your-activewear |
| `buying_guide` | football-boots-2026-tournament, trail-vs-road-the-running-gear-you-really-need, gear-dos-donts-for-your-first-hyrox |
| `product_tech` | it-always-comes-back, you-just-feel-it-how-puma-uses-nitro-with-carbon, how-the-first-ever-hyrox-specific-shoe-came-to-life |
| `styling` | race-day-ready-get-your-hyrox-style-right, ways-to-wear-the-h-street-ballet, keeping-a-low-profile-slim-sneakers-are-back |
| `heritage` | a-shoe-that-outlasts-trends |

Executed against all 14 documents: **14/14 correct**, each by its intended rule.

### Entity dictionary

Canonical form plus aliases, so `NITRO` / `NITRO™` / `Nitro` collapse to one value.

Ambiguous uppercase franchise tokens (`FUTURE`, `ULTRA`, `KING`) match **case-sensitively** with letter boundaries on both sides:

```python
pattern = r'(?<![A-Za-z])' + token + r'(?![A-Za-z])'
```

The trailing guard must be `(?![A-Za-z])`, not `(?![a-z])`. The looser form passes the lowercase tests but still matches `ULTRA` inside **`ULTRAWEAVE`**, silently tagging a technology as a franchise. Technologies are matched before franchises, longest-first, for the same reason.

**Verified negative cases, all present in this corpus:**

| Text | Token | Must match |
|---|---|---|
| `goals for the future.` | FUTURE | no |
| `the future isn't replacement` | FUTURE | no |
| `getting stinky in the future` | FUTURE | no |
| `ultra-light foams` | ULTRA | no |
| `ULTRAWEAVE fabric` | ULTRA | no |
| **`Martin Luther King is assassinated`** | KING | **no** |
| `ULTRA 6 Ultimate` / `the FUTURE 9` / `PUMA KING boots` | — | yes |

The `Martin Luther King` case is the sharpest: it appears in the SUEDE heritage article, and a case-insensitive matcher would tag that article with the KING football-boot franchise — surfacing a civil-rights passage in response to a customer asking about football boots.

---

## 6. Module structure

```
sources/base.py          Source resolution: resolve_source(url) -> (source, slug); fixture_path()
sources/catchup.py       WP REST adapter
sources/eu_puma.py       HTML + JSON-LD adapter
taxonomy/vocabulary.py   curated dictionaries (data only)
taxonomy/extract.py      entity matcher
taxonomy/classify.py     content_type rules
chunking.py              heading-aware sectioner
schema.py                pydantic models — inter-stage contract
weaviate_loader.py       collection creation + batch ingest
cli.py                   scrape / load / validate
```

Both adapters converge on one `ParsedArticle` model, making all downstream stages source-agnostic. Adding a new PUMA domain means one new adapter and nothing else.

**Never select on `eu.puma.com` CSS classes** — they are build-hashed and churn on deploy. Anchor on tag structure and JSON-LD only.

---

## 7. Reliability

**Retries.** 3 attempts, exponential backoff with jitter — 3 of 4 `eu.puma.com` fetches failed with DNS timeouts during research and succeeded on retry. Browser `User-Agent` required; default Python UA is blocked. 30s timeout, ~1 req/sec politeness delay. Exhausted URLs are recorded as failures without aborting the run.

**Idempotency.** Object IDs from `generate_uuid5(article_id)` and `generate_uuid5(f"{article_id}#{chunk_index}")`, so re-runs upsert rather than duplicate. `content_hash` gates re-embedding to genuine content changes — relevant because these pages are revised (2023 publish dates carry 2026 `dateModified` timestamps).

**Chunk replacement is delete-then-insert.** Deleting `WHERE article_id == X` before insert prevents stale orphan chunks when a revised article has fewer sections.

**Two-stage output.** The scraper writes `articles.jsonl` + `chunks.jsonl` to disk before any Weaviate call; loading is a separate command. Schema changes, re-embedding, or a store swap never require re-fetching PUMA's servers, and the corpus stays diffable in git.

**Validation gate** between scrape and load, failing loudly:
- required fields non-empty (`title`, `text`, `url`, `published_at`)
- word count within 3× of the source's read-time estimate
- no chunk under 40 or over 400 words
- `content_type` within enum
- every chunk's `article_id` resolves to a real article

This catches the poisoning failure mode: a cookie wall or SPA shell returning a near-empty body.

---

## 8. Testing

Fixture-based; the 14 fetched HTML/JSON responses are committed so the suite runs offline and deterministically.

- **Adapter tests** — each source parses its fixture into a `ParsedArticle` with expected values
- **Classifier tests** — the 14-row table in §5 as a parametrised assertion set
- **Entity tests** — the negative-case table in §5, including `ULTRAWEAVE`→not-`ULTRA` and `Martin Luther King`→not-`KING`
- **Chunker tests** — FAQ H3 splitting; catchup duplicate-H2 dedup; short-section merge
- **Idempotency test** — load twice, assert counts unchanged
- **Live smoke test** — one URL per source, marked and excluded from CI, to catch upstream markup changes

---

## 9. Known limitation

Dictionary-driven extraction will not tag a franchise or technology PUMA launches after the vocabulary was written, and the validation gate cannot catch this — an untagged article remains structurally valid. Periodic runs of the live smoke test are what surface drift. This is the accepted cost of choosing determinism, auditability, and zero per-scrape inference cost.

The design accommodates a later LLM enrichment pass without re-scraping: enrichment reads `articles.jsonl` and writes back the same fields.
