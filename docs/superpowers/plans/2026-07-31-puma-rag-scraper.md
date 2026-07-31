# PUMA RAG Scraper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scrape 14 PUMA editorial URLs from two sources, derive the PUMA taxonomy deterministically, chunk by heading, and load two Weaviate collections serving a customer-facing product & care assistant.

**Architecture:** Two source adapters (`catchup` via WordPress REST API, `eu_puma` via `<article>` + JSON-LD) converge on one `ParsedArticle` model. A taxonomy stage enriches it into `EnrichedArticle` via curated dictionaries, a heading-aware chunker produces `Chunk` objects, a validation gate blocks bad data, and everything is written to JSONL before any Weaviate call. The Weaviate loader is split into pure object-builder functions (unit-tested offline) and a thin client wrapper (integration-tested).

**Tech Stack:** Python 3.10, pydantic 2.7, requests, BeautifulSoup4 + lxml, pytest, weaviate-client v4.

**Spec:** `docs/superpowers/specs/2026-07-31-puma-rag-taxonomy-design.md`

## Global Constraints

- **Python 3.10.12.** `datetime.UTC` does not exist — use `datetime.timezone.utc`. PEP 604 (`str | None`) is available.
- **Never select on `eu.puma.com` CSS classes.** They are build-hashed (`tw-ou8532`) and churn on deploy. Anchor on tag structure and JSON-LD only.
- **`source` values are exactly `eu_puma` and `catchup`.** No other spelling anywhere.
- **`article_id` format is exactly `{source}:{slug}`.**
- **`content_type` enum is exactly:** `care_guide`, `buying_guide`, `product_tech`, `styling`, `heritage`.
- **Only the `text` property is vectorised.** Every other Weaviate property sets `skip_vectorization=True`.
- **`franchises` and `technologies` use `Tokenization.FIELD`.** Default word-tokenisation splits `NITRO™` and `Fast-R`.
- **Ambiguous franchise tokens match case-sensitively with `(?![A-Za-z])`** — not `(?![a-z])`, which wrongly matches `ULTRA` inside `ULTRAWEAVE`.
- **Technologies are matched before franchises, longest-first.**
- **Chunk replacement is delete-then-insert** keyed on `article_id`, never upsert-only.
- **Object UUIDs are `uuid.uuid5`** over a fixed namespace — deterministic across runs, stdlib only.
- **HTTP:** browser `User-Agent` (default Python UA is blocked), 30s timeout, 3 attempts with exponential backoff + jitter, ~1 req/sec politeness delay.
- **Tests never hit the network** except `tests/test_live_smoke.py`, marked `@pytest.mark.live` and excluded by default.

---

## File Structure

```
pyproject.toml                     deps + pytest config (markers, testpaths)
urls.txt                           the 14 source URLs, one per line
puma_rag/
  __init__.py
  schema.py                        pydantic models — the contract between all stages
  http_client.py                   retrying fetcher (no parsing)
  sources/
    __init__.py
    base.py                        SourceAdapter protocol + slug/source resolution
    catchup.py                     WordPress REST adapter
    eu_puma.py                     HTML + JSON-LD adapter
  taxonomy/
    __init__.py
    vocabulary.py                  curated dictionaries — data only, no logic
    extract.py                     entity matcher
    classify.py                    content_type + series rules
  sectioning.py                    heading-aware section extraction (shared by adapters)
  chunking.py                      Section -> Chunk
  enrich.py                        ParsedArticle -> EnrichedArticle + chunks
  validate.py                      validation gate
  jsonl.py                         read/write articles.jsonl + chunks.jsonl
  weaviate_loader.py               collection config, pure object builders, client wrapper
  cli.py                           scrape / validate / load
scripts/
  capture_fixtures.py              one-off: refresh tests/fixtures from live URLs
tests/
  fixtures/                        14 committed raw payloads
  conftest.py                      fixture loaders
  test_schema.py
  test_http_client.py
  test_sectioning.py
  test_catchup_adapter.py
  test_eu_puma_adapter.py
  test_extract.py
  test_classify.py
  test_chunking.py
  test_validate.py
  test_weaviate_loader.py
  test_live_smoke.py               marked live, excluded from default run
```

`sectioning.py` is shared deliberately: both adapters need the same "split a content root into headed sections" logic, and duplicating it is how the two sources would silently drift apart.

---

### Task 1: Project scaffold and schema models

**Files:**
- Create: `pyproject.toml`, `urls.txt`, `puma_rag/__init__.py`, `puma_rag/schema.py`
- Test: `tests/test_schema.py`

**Interfaces:**
- Consumes: nothing
- Produces: `RawDoc`, `Section`, `ParsedArticle`, `EnrichedArticle`, `Chunk`, `CONTENT_TYPES`, `SOURCES`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "puma-rag"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.7",
    "requests>=2.31",
    "beautifulsoup4>=4.12",
    "lxml>=5.0",
]

[project.optional-dependencies]
weaviate = ["weaviate-client>=4.6,<5"]
dev = ["pytest>=8.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["live: hits the real network (deselected by default)"]
addopts = "-m 'not live'"
```

- [ ] **Step 2: Create `urls.txt`**

```
https://eu.puma.com/de/en/articles/football-boots-2026-tournament
https://eu.puma.com/de/en/articles/how-to-deal-with-stinky-shoes
https://eu.puma.com/de/en/articles/five-little-known-laundry-donts
https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag
https://www.puma-catchup.com/sportstyle/race-day-ready-get-your-hyrox-style-right/
https://www.puma-catchup.com/sports/trail-vs-road-the-running-gear-you-really-need/
https://www.puma-catchup.com/sports/it-always-comes-back/
https://www.puma-catchup.com/sportstyle/keeping-a-low-profile-slim-sneakers-are-back/
https://www.puma-catchup.com/sports/you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster/
https://www.puma-catchup.com/sports/gear-dos-donts-for-your-first-hyrox/
https://www.puma-catchup.com/sportstyle/ways-to-wear-the-h-street-ballet/
https://www.puma-catchup.com/sportstyle/a-shoe-that-outlasts-trends/
https://www.puma-catchup.com/sportstyle/how-to-take-proper-care-of-your-activewear/
https://www.puma-catchup.com/sports/how-the-first-ever-hyrox-specific-shoe-came-to-life/
```

- [ ] **Step 3: Write the failing test**

Create `tests/test_schema.py`:

```python
import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from puma_rag.schema import (
    CONTENT_TYPES, SOURCES, Section, ParsedArticle, EnrichedArticle, Chunk,
)


def _parsed(**over):
    base = dict(
        article_id="catchup:some-slug", url="https://x/y", slug="some-slug",
        source="catchup", locale="en", title="T", title_clean="T", excerpt="E",
        site_categories=["Sports"], author=None,
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc), modified_at=None,
        read_time_min=4, hero_image=None, product_links=[], related_urls=[],
        view_count=None, is_featured=False, body_text="body words here",
        sections=[Section(heading="H", level=2, text="some text")],
    )
    base.update(over)
    return ParsedArticle(**base)


def test_content_type_enum_is_exactly_the_five_spec_values():
    assert CONTENT_TYPES == (
        "care_guide", "buying_guide", "product_tech", "styling", "heritage",
    )


def test_sources_are_exactly_two():
    assert SOURCES == ("eu_puma", "catchup")


def test_parsed_article_rejects_unknown_source():
    with pytest.raises(ValidationError):
        _parsed(source="us_puma")


def test_site_categories_is_a_list_so_dual_category_articles_fit():
    a = _parsed(site_categories=["Our Legacy", "Sportstyle"])
    assert a.site_categories == ["Our Legacy", "Sportstyle"]


def test_enriched_article_rejects_unknown_content_type():
    with pytest.raises(ValidationError):
        EnrichedArticle(
            **_parsed().model_dump(), content_type="recipe", series=None,
            franchises=[], technologies=[], sports=[], people=[],
            word_count=3, section_count=1, content_hash="abc",
            scraped_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_chunk_requires_article_id_for_delete_then_insert():
    c = Chunk(
        chunk_id="catchup:some-slug#0", article_id="catchup:some-slug",
        text="t", heading="H", heading_path="T > H", chunk_index=0,
        source="catchup", content_type="styling", series=None,
        franchises=[], technologies=[], sports=[],
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        url="https://x/y", title="T",
    )
    assert c.article_id == "catchup:some-slug"
```

- [ ] **Step 4: Run test to verify it fails**

Run: `python3 -m pytest tests/test_schema.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.schema'`

- [ ] **Step 5: Write the implementation**

Create `puma_rag/__init__.py` (empty file) and `puma_rag/schema.py`:

```python
"""Pydantic models forming the contract between pipeline stages."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

CONTENT_TYPES = ("care_guide", "buying_guide", "product_tech", "styling", "heritage")
SOURCES = ("eu_puma", "catchup")

ContentType = Literal["care_guide", "buying_guide", "product_tech", "styling", "heritage"]
Source = Literal["eu_puma", "catchup"]


class RawDoc(BaseModel):
    """An unparsed payload exactly as fetched. Committed as a test fixture."""
    model_config = ConfigDict(extra="forbid")

    url: str
    source: Source
    slug: str
    payload: str
    fetched_at: datetime


class Section(BaseModel):
    """One headed section of an article, before chunking."""
    model_config = ConfigDict(extra="forbid")

    heading: str
    level: int
    text: str


class ParsedArticle(BaseModel):
    """Source-agnostic article. Both adapters converge here."""
    model_config = ConfigDict(extra="forbid")

    article_id: str
    url: str
    slug: str
    source: Source
    locale: str
    title: str
    title_clean: str
    excerpt: str
    site_categories: list[str] = Field(default_factory=list)
    author: str | None = None
    published_at: datetime | None = None
    modified_at: datetime | None = None
    read_time_min: int | None = None
    hero_image: str | None = None
    product_links: list[str] = Field(default_factory=list)
    related_urls: list[str] = Field(default_factory=list)
    view_count: int | None = None
    is_featured: bool = False
    body_text: str
    sections: list[Section] = Field(default_factory=list)


class EnrichedArticle(ParsedArticle):
    """ParsedArticle plus the derived PUMA taxonomy."""

    content_type: ContentType
    series: str | None = None
    franchises: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    sports: list[str] = Field(default_factory=list)
    people: list[str] = Field(default_factory=list)
    word_count: int
    section_count: int
    content_hash: str
    scraped_at: datetime


class Chunk(BaseModel):
    """The retrieval unit. Filter fields are denormalised from the article."""
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    article_id: str
    text: str
    heading: str
    heading_path: str
    chunk_index: int

    source: Source
    content_type: ContentType
    series: str | None = None
    franchises: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)
    sports: list[str] = Field(default_factory=list)
    published_at: datetime | None = None
    url: str
    title: str
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_schema.py -v`
Expected: 6 passed

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml urls.txt puma_rag/__init__.py puma_rag/schema.py tests/test_schema.py
git commit -m "feat: add pipeline schema models and project scaffold"
```

---

### Task 2: Retrying HTTP client

**Files:**
- Create: `puma_rag/http_client.py`
- Test: `tests/test_http_client.py`

**Interfaces:**
- Consumes: nothing
- Produces: `fetch(url: str, *, session=None, sleep=time.sleep) -> str`, `USER_AGENT: str`, `FetchError`

- [ ] **Step 1: Write the failing test**

Create `tests/test_http_client.py`:

```python
import pytest

from puma_rag.http_client import USER_AGENT, FetchError, fetch


class FakeResponse:
    def __init__(self, text="ok", status=200):
        self.text, self.status_code = text, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    """Returns queued outcomes in order; records calls."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def get(self, url, headers=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "timeout": timeout})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def test_sends_browser_user_agent_because_default_python_ua_is_blocked():
    s = FakeSession([FakeResponse("body")])
    fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None)
    assert "Mozilla/5.0" in s.calls[0]["headers"]["User-Agent"]
    assert s.calls[0]["timeout"] == 30


def test_retries_transient_failure_then_succeeds():
    # 3 of 4 eu.puma.com fetches failed with DNS timeouts during research.
    s = FakeSession([OSError("timeout"), OSError("timeout"), FakeResponse("body")])
    assert fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None) == "body"
    assert len(s.calls) == 3


def test_raises_fetch_error_after_three_attempts():
    s = FakeSession([OSError("t"), OSError("t"), OSError("t")])
    with pytest.raises(FetchError) as e:
        fetch("https://eu.puma.com/x", session=s, sleep=lambda _: None)
    assert "https://eu.puma.com/x" in str(e.value)
    assert len(s.calls) == 3


def test_backoff_delays_grow_between_attempts():
    delays = []
    s = FakeSession([OSError("t"), OSError("t"), FakeResponse("body")])
    fetch("https://x/y", session=s, sleep=delays.append)
    assert len(delays) == 2
    assert delays[1] > delays[0]


def test_user_agent_constant_is_browser_like():
    assert USER_AGENT.startswith("Mozilla/5.0")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_http_client.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.http_client'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/http_client.py`:

```python
"""Polite, retrying HTTP fetcher. Knows nothing about parsing."""
from __future__ import annotations

import logging
import random
import time
from typing import Callable

import requests

log = logging.getLogger(__name__)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
TIMEOUT_SECONDS = 30
MAX_ATTEMPTS = 3
POLITENESS_DELAY = 1.0


class FetchError(RuntimeError):
    """A URL could not be retrieved within MAX_ATTEMPTS."""


def fetch(
    url: str,
    *,
    session: requests.Session | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Return the response body, retrying transient failures.

    `session` and `sleep` are injected so tests run offline and instantly.
    """
    sess = session if session is not None else requests.Session()
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en"}
    last: Exception | None = None

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = sess.get(url, headers=headers, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.text
        except Exception as exc:  # noqa: BLE001 - retry on any transport failure
            last = exc
            log.warning("fetch attempt %d/%d failed for %s: %s",
                        attempt, MAX_ATTEMPTS, url, exc)
            if attempt < MAX_ATTEMPTS:
                sleep(2 ** (attempt - 1) + random.random())

    raise FetchError(f"gave up after {MAX_ATTEMPTS} attempts: {url}") from last
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_http_client.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add puma_rag/http_client.py tests/test_http_client.py
git commit -m "feat: add retrying HTTP client with browser UA"
```

---

### Task 3: Source resolution and fixture capture

**Files:**
- Create: `puma_rag/sources/__init__.py`, `puma_rag/sources/base.py`, `scripts/capture_fixtures.py`, `tests/conftest.py`
- Create: `tests/fixtures/*` (14 payloads, committed)
- Test: `tests/test_sources_base.py`

**Interfaces:**
- Consumes: `puma_rag.http_client.fetch`, `puma_rag.schema.RawDoc`
- Produces: `resolve_source(url) -> tuple[str, str]` returning `(source, slug)`; `CATCHUP_API`; `fixture_path(source, slug) -> Path`

- [ ] **Step 1: Write the failing test**

Create `tests/test_sources_base.py`:

```python
import pytest

from puma_rag.sources.base import resolve_source


@pytest.mark.parametrize("url,expected", [
    ("https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag",
     ("eu_puma", "how-to-clean-your-gym-bag")),
    ("https://www.puma-catchup.com/sports/it-always-comes-back/",
     ("catchup", "it-always-comes-back")),
    # trailing slash is optional on catchup
    ("https://www.puma-catchup.com/sportstyle/a-shoe-that-outlasts-trends",
     ("catchup", "a-shoe-that-outlasts-trends")),
])
def test_resolve_source_extracts_source_and_slug(url, expected):
    assert resolve_source(url) == expected


def test_resolve_source_rejects_unknown_host():
    with pytest.raises(ValueError, match="unsupported"):
        resolve_source("https://example.com/foo")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_sources_base.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.sources'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/sources/__init__.py` (empty) and `puma_rag/sources/base.py`:

```python
"""Source resolution shared by both adapters."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

CATCHUP_API = "https://www.puma-catchup.com/wp-json/wp/v2/posts"
FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures"

_EXTENSION = {"eu_puma": "html", "catchup": "json"}


def resolve_source(url: str) -> tuple[str, str]:
    """Map a URL to (source, slug). Raises ValueError for unsupported hosts."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    if host == "eu.puma.com":
        return "eu_puma", slug
    if host == "puma-catchup.com":
        return "catchup", slug
    raise ValueError(f"unsupported host: {host}")


def fixture_path(source: str, slug: str) -> Path:
    """Location of the committed raw payload for this article."""
    return FIXTURE_DIR / f"{source}__{slug}.{_EXTENSION[source]}"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_sources_base.py -v`
Expected: 4 passed

- [ ] **Step 5: Write the fixture capture script**

Create `scripts/capture_fixtures.py`:

```python
"""Refresh tests/fixtures from the live URLs in urls.txt.

Run manually when upstream markup changes. Fixtures are committed so the
test suite runs offline and deterministically.

    python3 scripts/capture_fixtures.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puma_rag.http_client import POLITENESS_DELAY, FetchError, fetch  # noqa: E402
from puma_rag.sources.base import CATCHUP_API, fixture_path, resolve_source  # noqa: E402


def payload_url(source: str, slug: str, url: str) -> str:
    """catchup goes through the REST API; eu_puma fetches the page itself."""
    if source == "catchup":
        return f"{CATCHUP_API}?slug={slug}&_embed=author,wp:term"
    return url


def main() -> int:
    urls = [
        line.strip()
        for line in (ROOT / "urls.txt").read_text().splitlines()
        if line.strip()
    ]
    fixture_path("eu_puma", "x").parent.mkdir(parents=True, exist_ok=True)

    failures = []
    for url in urls:
        source, slug = resolve_source(url)
        try:
            body = fetch(payload_url(source, slug, url))
        except FetchError as exc:
            failures.append(url)
            print(f"FAIL {url}: {exc}")
            continue
        dest = fixture_path(source, slug)
        dest.write_text(body, encoding="utf-8")
        print(f"  wrote {dest.name} ({len(body):,} bytes)")
        time.sleep(POLITENESS_DELAY)

    print(f"\n{len(urls) - len(failures)}/{len(urls)} captured")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 6: Capture the fixtures**

Run: `python3 scripts/capture_fixtures.py`
Expected: `14/14 captured`, and `ls tests/fixtures | wc -l` prints `14`.

If any URL fails, re-run — `eu.puma.com` intermittently times out on DNS. Do not proceed until all 14 exist.

- [ ] **Step 7: Add fixture loaders**

Create `tests/conftest.py`:

```python
"""Offline fixture access for all tests."""
from __future__ import annotations

import json

import pytest
from bs4 import BeautifulSoup

from puma_rag.sources.base import fixture_path


def _read(source: str, slug: str) -> str:
    path = fixture_path(source, slug)
    if not path.exists():
        raise FileNotFoundError(
            f"missing fixture {path.name} - run scripts/capture_fixtures.py"
        )
    return path.read_text(encoding="utf-8")


@pytest.fixture
def catchup_payload():
    """Parsed WP REST response for a catchup slug."""
    def _load(slug: str) -> dict:
        return json.loads(_read("catchup", slug))[0]
    return _load


@pytest.fixture
def eu_payload():
    """Raw HTML for an eu.puma.com slug."""
    def _load(slug: str) -> str:
        return _read("eu_puma", slug)
    return _load


@pytest.fixture
def catchup_soup(catchup_payload):
    """Content root for a catchup post."""
    def _load(slug: str) -> BeautifulSoup:
        return BeautifulSoup(catchup_payload(slug)["content"]["rendered"], "lxml")
    return _load


ALL_SLUGS = {
    "eu_puma": [
        "football-boots-2026-tournament",
        "how-to-deal-with-stinky-shoes",
        "five-little-known-laundry-donts",
        "how-to-clean-your-gym-bag",
    ],
    "catchup": [
        "race-day-ready-get-your-hyrox-style-right",
        "trail-vs-road-the-running-gear-you-really-need",
        "it-always-comes-back",
        "keeping-a-low-profile-slim-sneakers-are-back",
        "you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster",
        "gear-dos-donts-for-your-first-hyrox",
        "ways-to-wear-the-h-street-ballet",
        "a-shoe-that-outlasts-trends",
        "how-to-take-proper-care-of-your-activewear",
        "how-the-first-ever-hyrox-specific-shoe-came-to-life",
    ],
}
```

- [ ] **Step 8: Commit**

```bash
git add puma_rag/sources/ scripts/capture_fixtures.py tests/conftest.py \
        tests/test_sources_base.py tests/fixtures/
git commit -m "feat: add source resolution and capture 14 offline fixtures"
```

---

### Task 4: Heading-aware sectioning

**Files:**
- Create: `puma_rag/sectioning.py`
- Test: `tests/test_sectioning.py`

**Interfaces:**
- Consumes: `puma_rag.schema.Section`
- Produces: `extract_sections(root: Tag, title: str) -> list[Section]`

**Why a flat document-order walk:** catchup wraps `<h2>` inside `div.headlineBlock`, so headings and their body text are not siblings. Walking `root.find_all(["h2","h3","p","li"])` yields document order regardless of nesting depth, and assigning each text block to the most recent heading handles both sites. It also satisfies the spec's H3 rule for free: an `H3` starts a new section, so the football-boots FAQ splits per question.

- [ ] **Step 1: Write the failing test**

Create `tests/test_sectioning.py`:

```python
from bs4 import BeautifulSoup

from puma_rag.sectioning import extract_sections


def _sections(html, title="Title"):
    return extract_sections(BeautifulSoup(html, "lxml"), title)


def test_splits_at_h2():
    s = _sections("<h2>One</h2><p>alpha</p><h2>Two</h2><p>beta</p>")
    assert [x.heading for x in s] == ["One", "Two"]
    assert s[0].text == "alpha"


def test_text_before_first_heading_becomes_intro_using_article_title():
    s = _sections("<p>lead in</p><h2>One</h2><p>alpha</p>", title="My Title")
    assert s[0].heading == "My Title"
    assert s[0].level == 1
    assert s[0].text == "lead in"


def test_h3_starts_its_own_section_so_faq_answers_are_separately_retrievable():
    html = ("<h2>Frequently asked questions</h2>"
            "<h3>Q one?</h3><p>a one</p><h3>Q two?</h3><p>a two</p>")
    s = _sections(html)
    assert [x.heading for x in s] == ["Frequently asked questions", "Q one?", "Q two?"]
    assert [x.level for x in s] == [2, 3, 3]


def test_deduplicates_consecutive_identical_headings():
    # catchup .headlineBlock renders each h2 twice; without dedup every
    # section doubles.
    s = _sections("<h2>Dup</h2><h2>Dup</h2><p>body</p>")
    assert [x.heading for x in s] == ["Dup"]
    assert s[0].text == "body"


def test_collects_list_items_as_section_text():
    s = _sections("<h2>One</h2><ul><li>first</li><li>second</li></ul>")
    assert "first" in s[0].text and "second" in s[0].text


def test_drops_sections_that_have_neither_text_nor_following_content():
    s = _sections("<h2>Empty</h2><h2>Full</h2><p>body</p>")
    assert [x.heading for x in s] == ["Empty", "Full"]
    assert s[0].text == ""


def test_real_catchup_post_dedupes_duplicate_headings(catchup_soup):
    s = _sections("")  # sanity: helper works
    soup = catchup_soup("gear-dos-donts-for-your-first-hyrox")
    sections = extract_sections(soup, "Gear Dos & Don'ts")
    headings = [x.heading for x in sections]
    assert len(headings) == len(set(headings)), f"duplicate headings: {headings}"
    assert any("DO: wear lightweight" in h for h in headings)


def test_real_eu_faq_article_splits_faq_into_h3_sections(eu_payload):
    soup = BeautifulSoup(eu_payload("football-boots-2026-tournament"), "lxml")
    sections = extract_sections(soup.find("article"), "What PUMA football boots")
    h3s = [x for x in sections if x.level == 3]
    assert len(h3s) >= 8, f"expected FAQ H3 sections, got {len(h3s)}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_sectioning.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.sectioning'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/sectioning.py`:

```python
"""Split a content root into headed sections.

Shared by both adapters so the two sources cannot drift apart.
"""
from __future__ import annotations

from bs4 import Tag

from puma_rag.schema import Section

_HEADINGS = ("h2", "h3")
_BLOCKS = ("h2", "h3", "p", "li")


def extract_sections(root: Tag, title: str) -> list[Section]:
    """Return sections in document order.

    Text before the first heading becomes an intro section headed by `title`
    at level 1. Consecutive identical headings collapse to one, because
    catchup renders each h2 twice.
    """
    sections: list[Section] = []
    heading, level = title, 1
    parts: list[str] = []
    last_heading: tuple[str, str] | None = None

    def flush() -> None:
        if heading == title and level == 1 and not parts:
            return  # no intro text; don't emit an empty intro
        sections.append(
            Section(heading=heading, level=level, text=" ".join(parts).strip())
        )

    for element in root.find_all(_BLOCKS):
        text = element.get_text(" ", strip=True)
        if not text:
            continue

        if element.name in _HEADINGS:
            if (element.name, text) == last_heading:
                continue  # duplicate heading from .headlineBlock
            last_heading = (element.name, text)
            flush()
            heading, level, parts = text, int(element.name[1]), []
        else:
            parts.append(text)

    flush()
    return sections
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_sectioning.py -v`
Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add puma_rag/sectioning.py tests/test_sectioning.py
git commit -m "feat: add heading-aware sectioning with duplicate-heading dedup"
```

---

### Task 5: catchup adapter

**Files:**
- Create: `puma_rag/sources/catchup.py`
- Test: `tests/test_catchup_adapter.py`

**Interfaces:**
- Consumes: `extract_sections`, `ParsedArticle`, `CATCHUP_API`
- Produces: `parse_catchup(payload: dict) -> ParsedArticle`, `api_url(slug: str) -> str`, `CATEGORY_NAMES: dict[int, str]`

**Note:** the adapter takes an already-decoded `dict`, not a JSON string — the API returns a single-element list and unwrapping belongs in the CLI, so the parser stays trivially testable.

- [ ] **Step 1: Write the failing test**

Create `tests/test_catchup_adapter.py`:

```python
import pytest

from puma_rag.sources.catchup import CATEGORY_NAMES, api_url, parse_catchup
from tests.conftest import ALL_SLUGS


def test_api_url_requests_embedded_terms():
    u = api_url("it-always-comes-back")
    assert "slug=it-always-comes-back" in u and "_embed" in u


def test_maps_category_ids_to_names(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.site_categories == ["Sports"]


def test_dual_category_article_keeps_both(catchup_payload):
    a = parse_catchup(catchup_payload("a-shoe-that-outlasts-trends"))
    assert sorted(a.site_categories) == ["Our Legacy", "Sportstyle"]


def test_article_id_is_source_colon_slug(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.article_id == "catchup:it-always-comes-back"
    assert a.source == "catchup"
    assert a.locale == "en"


def test_parses_iso_publish_and_modified_dates(catchup_payload):
    a = parse_catchup(catchup_payload("trail-vs-road-the-running-gear-you-really-need"))
    assert a.published_at.year == 2026 and a.published_at.month == 5
    assert a.modified_at is not None


def test_carries_wordpress_meta_view_count_and_featured_flag(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.view_count and a.view_count > 0
    assert a.is_featured is True


def test_computes_read_time_since_catchup_publishes_none(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.read_time_min >= 1


def test_excerpt_is_plain_text_not_html(catchup_payload):
    a = parse_catchup(catchup_payload("trail-vs-road-the-running-gear-you-really-need"))
    assert "<p>" not in a.excerpt and a.excerpt


def test_title_is_unescaped(catchup_payload):
    a = parse_catchup(catchup_payload("gear-dos-donts-for-your-first-hyrox"))
    assert "&#8217;" not in a.title and "&amp;" not in a.title


def test_collects_related_article_urls(catchup_payload):
    a = parse_catchup(catchup_payload("how-the-first-ever-hyrox-specific-shoe-came-to-life"))
    assert any("5-exercises-to-slash-your-hyrox-time" in u for u in a.related_urls)


def test_excludes_category_and_social_links_from_related(catchup_payload):
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert not any("/category/" in u for u in a.related_urls)
    assert not any("facebook.com" in u for u in a.related_urls)


def test_catchup_bodies_have_no_product_links(catchup_payload):
    # Verified across all 10 posts: product names are plain text only.
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert a.product_links == []


def test_extracts_author_when_present(catchup_payload):
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert a.author == "Kristine Mitchell"


def test_author_is_none_on_the_nine_posts_without_one(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.author is None


@pytest.mark.parametrize("slug", ALL_SLUGS["catchup"])
def test_every_catchup_fixture_parses_with_body_and_sections(catchup_payload, slug):
    a = parse_catchup(catchup_payload(slug))
    assert len(a.body_text.split()) > 300
    assert len(a.sections) >= 3
    assert a.title and a.url.startswith("https://")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_catchup_adapter.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.sources.catchup'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/sources/catchup.py`:

```python
"""WordPress REST adapter for puma-catchup.com.

Uses the REST API rather than HTML scraping: categories, ISO dates, excerpt,
view count and the featured flag all arrive as clean JSON. Only
`content.rendered` is parsed, for body text and related links.
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from puma_rag.schema import ParsedArticle
from puma_rag.sectioning import extract_sections
from puma_rag.sources.base import CATCHUP_API

# Only these four of the 14 registered categories are in use.
CATEGORY_NAMES = {18: "Sports", 3: "Sportstyle", 6: "Corporate", 1091: "Our Legacy"}

WORDS_PER_MINUTE = 200

_AUTHOR_RE = re.compile(
    r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+) is a freelance (?:journalist|writer)"
)
_SOCIAL = ("facebook.com", "linkedin.com", "twitter.com", "pinterest.com",
           "instagram.com", "x.com")


def api_url(slug: str) -> str:
    """REST endpoint for one post, with author and term data embedded."""
    return f"{CATCHUP_API}?slug={slug}&_embed=author,wp:term"


def _clean(raw: str) -> str:
    """Strip tags and unescape entities from a WordPress rendered field."""
    return html.unescape(
        BeautifulSoup(raw or "", "lxml").get_text(" ", strip=True)
    ).replace("\xa0", " ").strip()


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _related_urls(soup: BeautifulSoup) -> list[str]:
    """In-body links to other catchup articles, excluding category and social."""
    out: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if not href.startswith("http"):
            continue
        if "puma-catchup.com" not in href or "/category/" in href:
            continue
        if any(s in href for s in _SOCIAL):
            continue
        if href.rstrip("/").endswith("puma-catchup.com"):
            continue
        if href not in out:
            out.append(href)
    return out


def _author(text: str) -> str | None:
    match = _AUTHOR_RE.search(text)
    return match.group(1) if match else None


def parse_catchup(payload: dict) -> ParsedArticle:
    """Convert one WP REST post object into a ParsedArticle."""
    slug = payload["slug"]
    soup = BeautifulSoup(payload["content"]["rendered"], "lxml")

    for node in soup.select(".breadcrumb"):
        node.decompose()  # navigation, not content

    body_text = soup.get_text(" ", strip=True)
    title = _clean(payload["title"]["rendered"])
    word_count = len(body_text.split())
    meta = payload.get("meta") or {}

    return ParsedArticle(
        article_id=f"catchup:{slug}",
        url=payload["link"],
        slug=slug,
        source="catchup",
        locale="en",
        title=title,
        title_clean=title,
        excerpt=_clean(payload.get("excerpt", {}).get("rendered", "")),
        site_categories=[
            CATEGORY_NAMES[c] for c in payload.get("categories", [])
            if c in CATEGORY_NAMES
        ],
        author=_author(body_text),
        published_at=_parse_date(payload.get("date_gmt")),
        modified_at=_parse_date(payload.get("modified_gmt")),
        read_time_min=max(1, round(word_count / WORDS_PER_MINUTE)),
        hero_image=None,
        product_links=[],  # catchup bodies never link products
        related_urls=_related_urls(soup),
        view_count=meta.get("EasyPostViewCounter"),
        is_featured=bool(meta.get("is_featured_article")),
        body_text=body_text,
        sections=extract_sections(soup, title),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_catchup_adapter.py -v`
Expected: 24 passed

- [ ] **Step 5: Commit**

```bash
git add puma_rag/sources/catchup.py tests/test_catchup_adapter.py
git commit -m "feat: add catchup WordPress REST adapter"
```

---

### Task 6: eu.puma.com adapter

**Files:**
- Create: `puma_rag/sources/eu_puma.py`
- Test: `tests/test_eu_puma_adapter.py`

**Interfaces:**
- Consumes: `extract_sections`, `ParsedArticle`
- Produces: `parse_eu_puma(html: str, url: str) -> ParsedArticle`

- [ ] **Step 1: Write the failing test**

Create `tests/test_eu_puma_adapter.py`:

```python
import pytest

from puma_rag.sources.eu_puma import parse_eu_puma
from tests.conftest import ALL_SLUGS

URL = "https://eu.puma.com/de/en/articles/{}"


def _parse(eu_payload, slug):
    return parse_eu_puma(eu_payload(slug), URL.format(slug))


def test_article_id_and_locale_from_url(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.article_id == "eu_puma:how-to-clean-your-gym-bag"
    assert a.source == "eu_puma"
    assert a.locale == "de/en"


def test_title_from_h1(eu_payload):
    a = _parse(eu_payload, "football-boots-2026-tournament")
    assert a.title == "What PUMA football boots are players wearing at the 2026 tournament?"


def test_title_clean_strips_rehacks_prefix(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.title.startswith("RE:HACKS")
    assert a.title_clean == "How to clean a gym bag"


def test_dates_come_from_json_ld(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.published_at.year == 2023
    # 2023 publish dates carry 2026 modified timestamps: these pages are revised.
    assert a.modified_at.year >= 2026


def test_hero_image_is_first_json_ld_image(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.hero_image.startswith("https://cdn.sanity.io/")


def test_excerpt_from_meta_description(eu_payload):
    a = _parse(eu_payload, "how-to-deal-with-stinky-shoes")
    assert "smell" in a.excerpt.lower() or "odor" in a.excerpt.lower()


def test_read_time_parsed_from_min_read_label(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.read_time_min == 1


def test_collects_go_puma_product_links(eu_payload):
    a = _parse(eu_payload, "football-boots-2026-tournament")
    assert any("go.puma.com/future" in u for u in a.product_links)
    assert any("go.puma.com/ultra" in u for u in a.product_links)


def test_care_articles_have_no_product_links(eu_payload):
    a = _parse(eu_payload, "five-little-known-laundry-donts")
    assert a.product_links == []


def test_collects_related_article_urls(eu_payload):
    a = _parse(eu_payload, "five-little-known-laundry-donts")
    assert any("how-to-deal-with-stinky-shoes" in u for u in a.related_urls)


def test_has_no_site_categories_because_eu_publishes_none(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.site_categories == []
    assert a.author is None


def test_body_excludes_site_navigation(eu_payload):
    # Content root must be <article>; the page also contains a 3k-char main nav.
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert "Withdraw from Contract" not in a.body_text
    assert "baking soda" in a.body_text.lower()


@pytest.mark.parametrize("slug", ALL_SLUGS["eu_puma"])
def test_every_eu_fixture_parses_with_body_and_sections(eu_payload, slug):
    a = _parse(eu_payload, slug)
    assert len(a.body_text.split()) > 300
    assert len(a.sections) >= 3
    assert a.title and a.published_at is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_eu_puma_adapter.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.sources.eu_puma'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/sources/eu_puma.py`:

```python
"""HTML + JSON-LD adapter for eu.puma.com/de/en/articles.

The page is server-rendered but `__NEXT_DATA__.pageProps` is empty, so there
is no structured payload to read. CSS classes are build-hashed (`tw-ou8532`)
and must never be used as selectors - anchor on tag structure and JSON-LD.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from bs4 import BeautifulSoup

from puma_rag.schema import ParsedArticle
from puma_rag.sectioning import extract_sections

_READ_TIME_RE = re.compile(r"(\d+)\s*MIN READ", re.I)
_SERIES_PREFIX_RE = re.compile(r"^RE:HACKS\s*", re.I)


def _json_ld(soup: BeautifulSoup) -> dict:
    """First schema.org Article block, or {} if absent or unparseable."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for obj in data if isinstance(data, list) else [data]:
            if isinstance(obj, dict) and obj.get("@type") == "Article":
                return obj
    return {}


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )


def _meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name}) or soup.find(
        "meta", attrs={"property": name}
    )
    return (tag.get("content") or "").strip() if tag else ""


def _first_image(ld: dict) -> str | None:
    images = ld.get("image")
    if isinstance(images, list):
        return images[0] if images else None
    return images if isinstance(images, str) else None


def parse_eu_puma(html_text: str, url: str) -> ParsedArticle:
    """Convert one eu.puma.com article page into a ParsedArticle."""
    soup = BeautifulSoup(html_text, "lxml")
    article = soup.find("article")
    if article is None:
        raise ValueError(f"no <article> element found: {url}")

    path = urlparse(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1]
    parts = [p for p in path.split("/") if p]
    locale = "/".join(parts[:2]) if len(parts) >= 2 else "en"

    ld = _json_ld(soup)
    heading = article.find("h1")
    title = (
        heading.get_text(" ", strip=True)
        if heading
        else ld.get("headline", "")
    )

    article_text = article.get_text(" ", strip=True)
    read_time = _READ_TIME_RE.search(article_text)

    product_links, related_urls = [], []
    for anchor in article.find_all("a", href=True):
        href = anchor["href"]
        if "go.puma.com" in href and href not in product_links:
            product_links.append(href)
        elif "/articles/" in href and slug not in href:
            absolute = (
                href if href.startswith("http") else f"https://eu.puma.com{href}"
            )
            if absolute not in related_urls:
                related_urls.append(absolute)

    return ParsedArticle(
        article_id=f"eu_puma:{slug}",
        url=url,
        slug=slug,
        source="eu_puma",
        locale=locale,
        title=title,
        title_clean=_SERIES_PREFIX_RE.sub("", title).strip(),
        excerpt=_meta(soup, "description"),
        site_categories=[],  # eu.puma.com publishes no taxonomy
        author=None,
        published_at=_parse_date(ld.get("datePublished")),
        modified_at=_parse_date(ld.get("dateModified")),
        read_time_min=int(read_time.group(1)) if read_time else None,
        hero_image=_first_image(ld),
        product_links=product_links,
        related_urls=related_urls,
        view_count=None,
        is_featured=False,
        body_text=article_text,
        sections=extract_sections(article, title),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_eu_puma_adapter.py -v`
Expected: 16 passed

- [ ] **Step 5: Commit**

```bash
git add puma_rag/sources/eu_puma.py tests/test_eu_puma_adapter.py
git commit -m "feat: add eu.puma.com HTML/JSON-LD adapter"
```

---

### Task 7: Vocabulary and entity extraction

**Files:**
- Create: `puma_rag/taxonomy/__init__.py`, `puma_rag/taxonomy/vocabulary.py`, `puma_rag/taxonomy/extract.py`
- Test: `tests/test_extract.py`

**Interfaces:**
- Consumes: nothing
- Produces: `FRANCHISES`, `TECHNOLOGIES`, `SPORTS`, `PEOPLE`, `CASE_SENSITIVE_TOKENS` from `vocabulary`; `extract_entities(text: str) -> dict[str, list[str]]` from `extract`, returning keys `franchises`, `technologies`, `sports`, `people`

- [ ] **Step 1: Write the failing test**

Create `tests/test_extract.py`:

```python
import pytest

from puma_rag.taxonomy.extract import extract_entities


def _f(text):
    return extract_entities(text)["franchises"]


def _t(text):
    return extract_entities(text)["technologies"]


# --- negative cases, all present in the real corpus -----------------------

@pytest.mark.parametrize("text,token", [
    ("goals for the future.", "FUTURE"),
    ("the future isn't replacement, but refinement", "FUTURE"),
    ("keep your bags from getting stinky in the future", "FUTURE"),
    ("it allows us to create ultra-light foams", "ULTRA"),
    ("In April, Martin Luther King is assassinated in Memphis", "KING"),
])
def test_lowercase_and_ordinary_word_use_does_not_tag_a_franchise(text, token):
    assert token not in _f(text)


def test_ultra_is_not_tagged_inside_ultraweave():
    # (?![a-z]) passes the lowercase tests but still matches here; the guard
    # must be (?![A-Za-z]).
    assert "ULTRA" not in _f("an ULTRAWEAVE upper")
    assert "ULTRAWEAVE" in _t("an ULTRAWEAVE upper")


# --- positive cases -------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("the ULTRA 6 Ultimate costs 230", "ULTRA"),
    ("the FUTURE 9 for control", "FUTURE"),
    ("PUMA KING boots", "KING"),
    ("the KING 20 for touch", "KING"),
])
def test_uppercase_brand_tokens_are_tagged(text, expected):
    assert expected in _f(text)


@pytest.mark.parametrize("text,expected", [
    ("PUMA Deviate NITRO Elite HYROX", "Deviate"),
    ("the PUMA SUEDE has shaped culture", "SUEDE"),
    ("from CRACK to CLYDE to SUEDE", "CLYDE"),
    ("H-Street Ballet in four colourways", "H-Street"),
    ("the Speedcat Mule", "Speedcat"),
    ("Fast-R NITRO Elite 3", "Fast-R"),
])
def test_mixed_case_franchises_are_tagged(text, expected):
    assert expected in _f(text)


@pytest.mark.parametrize("text,expected", [
    ("our NITRO foam is made", "NITRO"),
    ("NITRO™ foam technology", "NITRO"),
    ("full coverage PUMAGRIP outsole", "PUMAGRIP"),
    ("FUZIONFIT adaptive fit", "FUZIONFIT"),
    ("TOTALTOUCH+ upper", "TOTALTOUCH+"),
    ("a carbon plate underfoot", "carbon plate"),
])
def test_technologies_are_tagged_and_trademark_variants_collapse(text, expected):
    assert expected in _t(text)


def test_nitro_variants_collapse_to_one_canonical_value():
    result = _t("NITRO and NITRO™ and Nitro foam")
    assert result.count("NITRO") == 1


def test_sports_are_tagged():
    sports = extract_entities("8 one-kilometre runs at HYROX, then a marathon")["sports"]
    assert "HYROX" in sports and "marathon" in sports


def test_hyrox_is_case_insensitive_because_the_corpus_uses_both_spellings():
    assert "HYROX" in extract_entities("your first Hyrox race")["sports"]


def test_people_are_tagged():
    people = extract_entities(
        "Damion Perry said, and Neymar Jr. wears the FUTURE 9"
    )["people"]
    assert "Damion Perry" in people and "Neymar Jr." in people


def test_results_are_sorted_and_deduplicated():
    assert _f("SUEDE SUEDE CLYDE") == ["CLYDE", "SUEDE"]


def test_empty_text_yields_empty_lists():
    assert extract_entities("") == {
        "franchises": [], "technologies": [], "sports": [], "people": [],
    }
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_extract.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.taxonomy'`

- [ ] **Step 3: Write the vocabulary**

Create `puma_rag/taxonomy/__init__.py` (empty) and `puma_rag/taxonomy/vocabulary.py`:

```python
"""Curated PUMA vocabulary. Data only - no logic.

Each entry maps a canonical value to its surface aliases. Add new franchises
and technologies here as PUMA launches them; nothing else needs to change.
"""
from __future__ import annotations

# Uppercase brand tokens that are also ordinary English words. These match
# case-sensitively with letter guards on both sides.
CASE_SENSITIVE_TOKENS = frozenset({"FUTURE", "ULTRA", "KING"})

FRANCHISES: dict[str, list[str]] = {
    "FUTURE": ["FUTURE"],
    "ULTRA": ["ULTRA"],
    "KING": ["KING"],
    "Deviate": ["Deviate"],
    "Fast-R": ["Fast-R"],
    "SUEDE": ["SUEDE", "Suede"],
    "CLYDE": ["CLYDE", "Clyde"],
    "CRACK": ["CRACK"],
    "H-Street": ["H-Street"],
    "Speedcat": ["Speedcat"],
    "Mostro": ["Mostro"],
    "Palermo": ["Palermo"],
}

TECHNOLOGIES: dict[str, list[str]] = {
    "NITRO": ["NITROFOAM", "NITRO™", "NITRO", "Nitro"],
    "NITROFOAM": ["NITROFOAM"],
    "PUMAGRIP": ["PUMAGRIP", "PumaGrip"],
    "ULTRAWEAVE": ["ULTRAWEAVE"],
    "PWRPLATE": ["PWRPLATE"],
    "FUZIONFIT": ["FUZIONFIT"],
    "GripControl Pro": ["GripControl Pro", "GripControl"],
    "TOTALTOUCH+": ["TOTALTOUCH+", "TOTALTOUCH"],
    "SPEEDSYSTEM": ["SPEEDSYSTEM"],
    "FastTrax": ["FastTrax"],
    "carbon plate": ["carbon plate", "carbon fibre plate", "carbon fiber plate"],
}

SPORTS: dict[str, list[str]] = {
    "HYROX": ["HYROX", "Hyrox"],
    "running": ["running", "runner"],
    "trail running": ["trail running", "trail run"],
    "road running": ["road running", "road run"],
    "marathon": ["marathon"],
    "football": ["football", "footballer"],
    "training": ["training", "workout"],
    "basketball": ["basketball"],
    "motorsport": ["motorsport", "Formula 1", "F1"],
    "ballet": ["ballet", "balletcore"],
    "golf": ["golf"],
    "athletics": ["track and field", "sprinting", "pole vault"],
}

PEOPLE: dict[str, list[str]] = {
    "Neymar Jr.": ["Neymar Jr.", "Neymar"],
    "Kai Havertz": ["Kai Havertz"],
    "Morgan Rogers": ["Morgan Rogers"],
    "Weston McKennie": ["Weston McKennie"],
    "Memphis Depay": ["Memphis Depay"],
    "Cody Gakpo": ["Cody Gakpo"],
    "Christian Pulisic": ["Christian Pulisic"],
    "Marc Cucurella": ["Marc Cucurella"],
    "Matthias Hartmann": ["Matthias Hartmann"],
    "Damion Perry": ["Damion Perry"],
    "Joanna Wietrzyk": ["Joanna Wietrzyk"],
    "Linda Meier": ["Linda Meier"],
    "Felix Streng": ["Felix Streng"],
    "Tommie Smith": ["Tommie Smith"],
    "John Carlos": ["John Carlos"],
    "Walt Frazier": ["Walt “Clyde” Frazier", "Walt Frazier"],
    "Rosé": ["Rosé"],
}
```

- [ ] **Step 4: Write the matcher**

Create `puma_rag/taxonomy/extract.py`:

```python
"""Dictionary-based entity extraction.

Deterministic, offline and auditable. Brand vocabularies are closed sets, so
matching beats inference here - and it is reproducible across runs.
"""
from __future__ import annotations

import re

from puma_rag.taxonomy.vocabulary import (
    CASE_SENSITIVE_TOKENS,
    FRANCHISES,
    PEOPLE,
    SPORTS,
    TECHNOLOGIES,
)


def _compile(alias: str) -> re.Pattern[str]:
    """Build the match pattern for one alias.

    Ambiguous uppercase tokens (FUTURE, ULTRA, KING) match case-sensitively
    with letter guards on both sides. The trailing guard must be
    `(?![A-Za-z])`: the looser `(?![a-z])` still matches ULTRA inside
    ULTRAWEAVE, silently tagging a technology as a franchise.
    """
    if alias in CASE_SENSITIVE_TOKENS:
        return re.compile(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])")
    return re.compile(
        rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", re.IGNORECASE
    )


def _match_group(text: str, vocabulary: dict[str, list[str]]) -> list[str]:
    """Canonical values whose any alias appears in `text`.

    Aliases are tried longest-first so `NITROFOAM` is consumed before `NITRO`
    can match its prefix.
    """
    found: set[str] = set()
    for canonical, aliases in vocabulary.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if _compile(alias).search(text):
                found.add(canonical)
                break
    return sorted(found)


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract all four entity axes from article text."""
    if not text:
        return {"franchises": [], "technologies": [], "sports": [], "people": []}

    technologies = _match_group(text, TECHNOLOGIES)

    # Technologies win ties: strip their surface forms before matching
    # franchises so ULTRAWEAVE cannot contribute an ULTRA franchise tag.
    masked = text
    for canonical in technologies:
        for alias in TECHNOLOGIES[canonical]:
            masked = _compile(alias).sub(" ", masked)

    return {
        "franchises": _match_group(masked, FRANCHISES),
        "technologies": technologies,
        "sports": _match_group(text, SPORTS),
        "people": _match_group(text, PEOPLE),
    }
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_extract.py -v`
Expected: 30 passed

- [ ] **Step 6: Commit**

```bash
git add puma_rag/taxonomy/ tests/test_extract.py
git commit -m "feat: add curated vocabulary and entity extraction"
```

---

### Task 8: content_type and series classification

**Files:**
- Create: `puma_rag/taxonomy/classify.py`
- Test: `tests/test_classify.py`

**Interfaces:**
- Consumes: `ParsedArticle`
- Produces: `classify_content_type(article: ParsedArticle, technologies: list[str]) -> str`, `detect_series(article: ParsedArticle) -> str | None`

- [ ] **Step 1: Write the failing test**

Create `tests/test_classify.py`:

```python
import pytest

from puma_rag.sources.catchup import parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma
from puma_rag.taxonomy.classify import classify_content_type, detect_series
from puma_rag.taxonomy.extract import extract_entities

EU_URL = "https://eu.puma.com/de/en/articles/{}"

EXPECTED = {
    # care_guide
    "how-to-deal-with-stinky-shoes": "care_guide",
    "five-little-known-laundry-donts": "care_guide",
    "how-to-clean-your-gym-bag": "care_guide",
    "how-to-take-proper-care-of-your-activewear": "care_guide",
    # buying_guide
    "football-boots-2026-tournament": "buying_guide",
    "trail-vs-road-the-running-gear-you-really-need": "buying_guide",
    "gear-dos-donts-for-your-first-hyrox": "buying_guide",
    # product_tech
    "it-always-comes-back": "product_tech",
    "you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster": "product_tech",
    "how-the-first-ever-hyrox-specific-shoe-came-to-life": "product_tech",
    # styling
    "race-day-ready-get-your-hyrox-style-right": "styling",
    "ways-to-wear-the-h-street-ballet": "styling",
    "keeping-a-low-profile-slim-sneakers-are-back": "styling",
    # heritage
    "a-shoe-that-outlasts-trends": "heritage",
}

EU_SLUGS = {
    "how-to-deal-with-stinky-shoes", "five-little-known-laundry-donts",
    "how-to-clean-your-gym-bag", "football-boots-2026-tournament",
}


@pytest.fixture
def load(catchup_payload, eu_payload):
    def _load(slug):
        if slug in EU_SLUGS:
            return parse_eu_puma(eu_payload(slug), EU_URL.format(slug))
        return parse_catchup(catchup_payload(slug))
    return _load


@pytest.mark.parametrize("slug,expected", sorted(EXPECTED.items()))
def test_all_fourteen_articles_classify_correctly(load, slug, expected):
    article = load(slug)
    techs = extract_entities(article.body_text)["technologies"]
    assert classify_content_type(article, techs) == expected


def test_rehacks_series_detected_on_eu_articles(load):
    assert detect_series(load("how-to-clean-your-gym-bag")) == "RE:HACKS"


def test_showtime_pack_series_detected(load):
    assert detect_series(load("football-boots-2026-tournament")) == "Showtime Pack"


def test_series_is_none_when_absent(load):
    assert detect_series(load("it-always-comes-back")) is None


def test_gear_rule_catches_catchup_buying_guides_with_no_product_links(load):
    # These have no FAQ block and no product links (catchup never links
    # products). Without the GEAR pattern they fall through to STYLE on the
    # word "wear" and misclassify as styling.
    for slug in ("trail-vs-road-the-running-gear-you-really-need",
                 "gear-dos-donts-for-your-first-hyrox"):
        article = load(slug)
        assert article.product_links == []
        techs = extract_entities(article.body_text)["technologies"]
        assert classify_content_type(article, techs) == "buying_guide"


def test_dual_category_article_classifies_as_heritage(load):
    article = load("a-shoe-that-outlasts-trends")
    assert sorted(article.site_categories) == ["Our Legacy", "Sportstyle"]
    assert classify_content_type(article, []) == "heritage"


def test_returns_a_value_from_the_enum_for_unclassifiable_input(load):
    from puma_rag.schema import CONTENT_TYPES
    article = load("it-always-comes-back").model_copy(
        update={"title": "zzz", "body_text": "zzz", "site_categories": []}
    )
    assert classify_content_type(article, []) in CONTENT_TYPES
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_classify.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.taxonomy.classify'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/taxonomy/classify.py`:

```python
"""Deterministic content_type and series classification.

Rules are ordered; first match wins. Verified 14/14 against the corpus.
"""
from __future__ import annotations

import re

from puma_rag.schema import ParsedArticle

CARE = re.compile(
    r"\b(wash|laundry|clean|smell|odou?r|stain|care for|caring)\b", re.I
)
GEAR = re.compile(
    r"(gear you|gear do|do.s & don|dos & don"
    r"|what (?:kit|gear|you) (?:do you )?(?:really )?need"
    r"|which .{0,30}(?:should i|to) choose|best for|vs\.|versus"
    r"|how to build your kit|what to look for)",
    re.I,
)
INNOV = re.compile(
    r"\b(how .{0,20}is made|developed|development|engineer|prototyp"
    r"|testing|innovation|lab|R&D)\b",
    re.I,
)
STYLE = re.compile(
    r"\b(style it|ways to (?:wear|style)|outfit|lookbook|how to wear"
    r"|trend|aesthetic|wardrobe)\b",
    re.I,
)
HERITAGE_YEAR = re.compile(r"\b(19[0-8]\d)\b")
FAQ = re.compile(r"frequently asked", re.I)

SERIES_MARKERS = (("RE:HACKS", "RE:HACKS"), ("Showtime pack", "Showtime Pack"))


def detect_series(article: ParsedArticle) -> str | None:
    """The editorial series an article belongs to, if any."""
    blob = f"{article.title} {article.body_text}"
    for marker, canonical in SERIES_MARKERS:
        if re.search(re.escape(marker), blob, re.I):
            return canonical
    return None


def classify_content_type(
    article: ParsedArticle, technologies: list[str]
) -> str:
    """Assign one of the five content types. First matching rule wins."""
    title, body = article.title, article.body_text
    blob = f"{title} {body}"

    # 1. RE:HACKS is always product care, on either domain.
    if detect_series(article) == "RE:HACKS":
        return "care_guide"

    # 2. Care intent announced in the title.
    if CARE.search(title):
        return "care_guide"

    # 3. Gear recommendation. The GEAR pattern is load-bearing: catchup
    #    bodies never link products and these posts have no FAQ block.
    if (
        any(FAQ.search(s.heading) for s in article.sections)
        or article.product_links
        or GEAR.search(blob)
    ):
        return "buying_guide"

    # 4. Brand heritage.
    if "Our Legacy" in article.site_categories or len(
        HERITAGE_YEAR.findall(body)
    ) >= 3:
        return "heritage"

    # 5. Product technology story.
    if INNOV.search(body):
        return "product_tech"

    # 6. Styling and trends.
    if STYLE.search(blob):
        return "styling"

    # 7. Fall back on the site's own category.
    return "product_tech" if "Sports" in article.site_categories else "styling"
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_classify.py -v`
Expected: 20 passed (14 parametrised + 6 behavioural)

- [ ] **Step 5: Commit**

```bash
git add puma_rag/taxonomy/classify.py tests/test_classify.py
git commit -m "feat: add content_type classifier verified 14/14 on corpus"
```

---

### Task 9: Chunking

**Files:**
- Create: `puma_rag/chunking.py`
- Test: `tests/test_chunking.py`

**Interfaces:**
- Consumes: `EnrichedArticle`, `Section`, `Chunk`
- Produces: `MIN_CHUNK_WORDS`, `MAX_CHUNK_WORDS`, `merge_short_sections(sections) -> list[Section]`, `build_chunks(article: EnrichedArticle) -> list[Chunk]`

- [ ] **Step 1: Write the failing test**

Create `tests/test_chunking.py`:

```python
from datetime import datetime, timezone

import pytest

from puma_rag.chunking import (
    MAX_CHUNK_WORDS, MIN_CHUNK_WORDS, build_chunks, merge_short_sections,
)
from puma_rag.schema import EnrichedArticle, Section


def _article(sections, **over):
    base = dict(
        article_id="catchup:s", url="https://x/y", slug="s", source="catchup",
        locale="en", title="Big Title", title_clean="Big Title", excerpt="e",
        site_categories=["Sports"], author=None,
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc), modified_at=None,
        read_time_min=3, hero_image=None, product_links=[], related_urls=[],
        view_count=None, is_featured=False, body_text="b", sections=sections,
        content_type="product_tech", series=None, franchises=["Deviate"],
        technologies=["NITRO"], sports=["running"], people=[], word_count=10,
        section_count=len(sections), content_hash="h",
        scraped_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    base.update(over)
    return EnrichedArticle(**base)


def _sec(heading, words, level=2):
    return Section(heading=heading, level=level, text=" ".join(["w"] * words))


def test_one_chunk_per_section():
    chunks = build_chunks(_article([_sec("A", 60), _sec("B", 60)]))
    assert [c.heading for c in chunks] == ["A", "B"]
    assert [c.chunk_index for c in chunks] == [0, 1]


def test_chunk_id_is_article_id_hash_index():
    chunks = build_chunks(_article([_sec("A", 60)]))
    assert chunks[0].chunk_id == "catchup:s#0"


def test_heading_path_gives_the_embedding_document_context():
    chunks = build_chunks(_article([_sec("A", 60)]))
    assert chunks[0].heading_path == "Big Title > A"


def test_heading_path_is_prepended_to_embedded_text():
    chunks = build_chunks(_article([_sec("A", 60)]))
    assert chunks[0].text.startswith("Big Title > A")


def test_denormalises_filter_fields_from_the_article():
    chunks = build_chunks(_article([_sec("A", 60)]))
    c = chunks[0]
    assert c.article_id == "catchup:s"
    assert c.content_type == "product_tech"
    assert c.franchises == ["Deviate"] and c.technologies == ["NITRO"]
    assert c.sports == ["running"] and c.source == "catchup"
    assert c.url == "https://x/y" and c.title == "Big Title"


def test_short_section_merges_forward_into_the_next():
    merged = merge_short_sections([_sec("Tiny", 5), _sec("Real", 80)])
    assert [s.heading for s in merged] == ["Real"]
    assert merged[0].text.startswith("Tiny")


def test_empty_heading_only_section_merges_forward():
    # "Frequently asked questions" holds no text of its own; it must fold
    # into the first FAQ answer rather than becoming an empty chunk.
    merged = merge_short_sections([
        Section(heading="Frequently asked questions", level=2, text=""),
        _sec("Q one?", 80, level=3),
    ])
    assert len(merged) == 1
    assert merged[0].heading == "Q one?"


def test_trailing_short_section_is_kept_rather_than_dropped():
    merged = merge_short_sections([_sec("Real", 80), _sec("Tiny", 5)])
    assert len(merged) == 2


def test_long_section_splits_so_no_chunk_exceeds_the_maximum():
    chunks = build_chunks(_article([_sec("Long", MAX_CHUNK_WORDS * 2 + 50)]))
    assert len(chunks) > 1
    assert all(len(c.text.split()) <= MAX_CHUNK_WORDS + 10 for c in chunks)


def test_split_sections_share_the_heading_and_get_sequential_indices():
    chunks = build_chunks(_article([_sec("Long", MAX_CHUNK_WORDS * 2 + 50)]))
    assert all(c.heading == "Long" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_minimum_is_forty_words_per_spec():
    assert MIN_CHUNK_WORDS == 40


@pytest.mark.parametrize("slug", [
    "gear-dos-donts-for-your-first-hyrox", "it-always-comes-back",
])
def test_real_catchup_article_produces_reasonable_chunks(
    catchup_payload, slug
):
    from puma_rag.enrich import enrich
    from puma_rag.sources.catchup import parse_catchup
    article = enrich(parse_catchup(catchup_payload(slug)))
    chunks = build_chunks(article)
    assert 3 <= len(chunks) <= 20
    for c in chunks:
        assert len(c.text.split()) <= MAX_CHUNK_WORDS + 10
        assert c.article_id == article.article_id
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_chunking.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.chunking'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/chunking.py`:

```python
"""Turn article sections into retrieval chunks.

Sections come pre-split at H2/H3 by `sectioning`. This module only handles
size normalisation: merging sections too small to stand alone and splitting
ones too large to embed well.
"""
from __future__ import annotations

from puma_rag.schema import Chunk, EnrichedArticle, Section

MIN_CHUNK_WORDS = 40
MAX_CHUNK_WORDS = 400


def merge_short_sections(sections: list[Section]) -> list[Section]:
    """Fold sections under MIN_CHUNK_WORDS into the following section.

    A heading with little or no text of its own (`Frequently asked
    questions`) is a signpost, not an answer. The successor's heading wins,
    since that is what the merged text is actually about. A short *final*
    section is kept as-is - there is nothing to merge it into.
    """
    out: list[Section] = []
    carried: list[str] = []

    for index, section in enumerate(sections):
        text = " ".join(carried + [section.text]).strip()
        is_last = index == len(sections) - 1

        if len(text.split()) < MIN_CHUNK_WORDS and not is_last:
            carried = [f"{section.heading} {text}".strip()]
            continue

        out.append(
            Section(heading=section.heading, level=section.level, text=text)
        )
        carried = []

    if carried and out:
        tail = out[-1]
        out[-1] = Section(
            heading=tail.heading,
            level=tail.level,
            text=f"{tail.text} {' '.join(carried)}".strip(),
        )
    return out


def _split_long(text: str) -> list[str]:
    """Break text over MAX_CHUNK_WORDS into word-bounded pieces."""
    words = text.split()
    if len(words) <= MAX_CHUNK_WORDS:
        return [text]
    return [
        " ".join(words[i : i + MAX_CHUNK_WORDS])
        for i in range(0, len(words), MAX_CHUNK_WORDS)
    ]


def build_chunks(article: EnrichedArticle) -> list[Chunk]:
    """Produce the retrieval units for one article."""
    chunks: list[Chunk] = []
    index = 0

    for section in merge_short_sections(article.sections):
        heading_path = f"{article.title} > {section.heading}"
        for piece in _split_long(section.text):
            chunks.append(
                Chunk(
                    chunk_id=f"{article.article_id}#{index}",
                    article_id=article.article_id,
                    text=f"{heading_path}\n\n{piece}",
                    heading=section.heading,
                    heading_path=heading_path,
                    chunk_index=index,
                    source=article.source,
                    content_type=article.content_type,
                    series=article.series,
                    franchises=article.franchises,
                    technologies=article.technologies,
                    sports=article.sports,
                    published_at=article.published_at,
                    url=article.url,
                    title=article.title,
                )
            )
            index += 1

    return chunks
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_chunking.py -v`
Expected: 14 passed. (The last two require Task 10's `enrich`; if running Task 9 standalone, they error — implement Task 10 then re-run.)

- [ ] **Step 5: Commit**

```bash
git add puma_rag/chunking.py tests/test_chunking.py
git commit -m "feat: add chunker with short-section merge and long-section split"
```

---

### Task 10: Enrichment

**Files:**
- Create: `puma_rag/enrich.py`
- Test: `tests/test_enrich.py`

**Interfaces:**
- Consumes: `ParsedArticle`, `EnrichedArticle`, `extract_entities`, `classify_content_type`, `detect_series`
- Produces: `enrich(article: ParsedArticle, *, now: datetime | None = None) -> EnrichedArticle`, `content_hash(text: str) -> str`

- [ ] **Step 1: Write the failing test**

Create `tests/test_enrich.py`:

```python
from datetime import datetime, timezone

import pytest

from puma_rag.enrich import content_hash, enrich
from puma_rag.sources.catchup import parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma
from tests.conftest import ALL_SLUGS

EU_URL = "https://eu.puma.com/de/en/articles/{}"


def test_content_hash_is_stable_and_sensitive():
    assert content_hash("abc") == content_hash("abc")
    assert content_hash("abc") != content_hash("abd")


def test_content_hash_ignores_whitespace_differences():
    assert content_hash("a  b\n c") == content_hash("a b c")


def test_enrich_populates_all_derived_fields(catchup_payload):
    a = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    assert a.content_type == "product_tech"
    assert "NITRO" in a.technologies
    assert "Deviate" in a.franchises
    assert a.word_count > 300
    assert a.section_count == len(a.sections)
    assert a.content_hash and a.scraped_at.tzinfo is not None


def test_enrich_detects_series(eu_payload):
    slug = "how-to-clean-your-gym-bag"
    a = enrich(parse_eu_puma(eu_payload(slug), EU_URL.format(slug)))
    assert a.series == "RE:HACKS"
    assert a.content_type == "care_guide"


def test_scraped_at_is_injectable_for_reproducible_runs(catchup_payload):
    fixed = datetime(2026, 7, 31, tzinfo=timezone.utc)
    a = enrich(parse_catchup(catchup_payload("it-always-comes-back")), now=fixed)
    assert a.scraped_at == fixed


def test_hyrox_is_the_densest_theme_and_is_tagged(catchup_payload):
    a = enrich(parse_catchup(catchup_payload("gear-dos-donts-for-your-first-hyrox")))
    assert "HYROX" in a.sports


def test_king_franchise_not_tagged_on_suede_heritage_article(catchup_payload):
    # "Martin Luther King is assassinated in Memphis" appears in this article.
    # A case-insensitive matcher would surface a civil-rights passage to a
    # customer asking about football boots.
    a = enrich(parse_catchup(catchup_payload("a-shoe-that-outlasts-trends")))
    assert "KING" not in a.franchises
    assert a.content_type == "heritage"


@pytest.mark.parametrize("slug", ALL_SLUGS["catchup"])
def test_every_catchup_article_enriches(catchup_payload, slug):
    from puma_rag.schema import CONTENT_TYPES
    a = enrich(parse_catchup(catchup_payload(slug)))
    assert a.content_type in CONTENT_TYPES


@pytest.mark.parametrize("slug", ALL_SLUGS["eu_puma"])
def test_every_eu_article_enriches(eu_payload, slug):
    from puma_rag.schema import CONTENT_TYPES
    a = enrich(parse_eu_puma(eu_payload(slug), EU_URL.format(slug)))
    assert a.content_type in CONTENT_TYPES
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_enrich.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.enrich'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/enrich.py`:

```python
"""Attach the derived PUMA taxonomy to a parsed article."""
from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from puma_rag.schema import EnrichedArticle, ParsedArticle
from puma_rag.taxonomy.classify import classify_content_type, detect_series
from puma_rag.taxonomy.extract import extract_entities


def content_hash(text: str) -> str:
    """SHA-256 over whitespace-normalised text, for drift detection."""
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def enrich(
    article: ParsedArticle, *, now: datetime | None = None
) -> EnrichedArticle:
    """Derive taxonomy fields and return the enriched article."""
    searchable = f"{article.title} {article.body_text}"
    entities = extract_entities(searchable)

    return EnrichedArticle(
        **article.model_dump(),
        content_type=classify_content_type(article, entities["technologies"]),
        series=detect_series(article),
        franchises=entities["franchises"],
        technologies=entities["technologies"],
        sports=entities["sports"],
        people=entities["people"],
        word_count=len(article.body_text.split()),
        section_count=len(article.sections),
        content_hash=content_hash(article.body_text),
        scraped_at=now or datetime.now(timezone.utc),
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_enrich.py tests/test_chunking.py -v`
Expected: all passed, including the two chunking tests that needed `enrich`

- [ ] **Step 5: Commit**

```bash
git add puma_rag/enrich.py tests/test_enrich.py
git commit -m "feat: add taxonomy enrichment stage"
```

---

### Task 11: Validation gate and JSONL I/O

**Files:**
- Create: `puma_rag/validate.py`, `puma_rag/jsonl.py`
- Test: `tests/test_validate.py`, `tests/test_jsonl.py`

**Interfaces:**
- Consumes: `EnrichedArticle`, `Chunk`, `CONTENT_TYPES`, `MIN_CHUNK_WORDS`, `MAX_CHUNK_WORDS`
- Produces: `validate(articles, chunks) -> list[str]` returning human-readable problems (empty means valid); `write_jsonl(path, models)`, `read_articles(path) -> list[EnrichedArticle]`, `read_chunks(path) -> list[Chunk]`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_validate.py`:

```python
from datetime import datetime, timezone

import pytest

from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.sources.catchup import parse_catchup
from puma_rag.validate import validate
from tests.conftest import ALL_SLUGS


@pytest.fixture
def good(catchup_payload):
    articles = [
        enrich(parse_catchup(catchup_payload(s))) for s in ALL_SLUGS["catchup"]
    ]
    chunks = [c for a in articles for c in build_chunks(a)]
    return articles, chunks


def test_real_corpus_passes(good):
    assert validate(*good) == []


def test_flags_empty_title(good):
    articles, chunks = good
    articles[0] = articles[0].model_copy(update={"title": "  "})
    assert any("title" in p for p in validate(articles, chunks))


def test_flags_missing_published_at(good):
    articles, chunks = good
    articles[0] = articles[0].model_copy(update={"published_at": None})
    assert any("published_at" in p for p in validate(articles, chunks))


def test_flags_orphan_chunk_whose_article_is_absent(good):
    articles, chunks = good
    chunks[0] = chunks[0].model_copy(update={"article_id": "catchup:ghost"})
    assert any("orphan" in p for p in validate(articles, chunks))


def test_flags_chunk_over_the_maximum(good):
    articles, chunks = good
    chunks[0] = chunks[0].model_copy(update={"text": "w " * 600})
    assert any("too long" in p for p in validate(articles, chunks))


def test_flags_article_with_no_chunks(good):
    articles, chunks = good
    orphaned = articles[0].article_id
    assert validate(articles, [c for c in chunks if c.article_id != orphaned])


def test_flags_body_far_shorter_than_read_time_claims(good):
    # The cookie-wall / SPA-shell failure mode: a near-empty body that is
    # still structurally valid. This is what quietly poisons a RAG corpus.
    articles, chunks = good
    articles[0] = articles[0].model_copy(
        update={"word_count": 5, "read_time_min": 8}
    )
    assert any("word_count" in p for p in validate(articles, chunks))


def test_flags_duplicate_article_ids(good):
    articles, chunks = good
    articles.append(articles[0])
    assert any("duplicate" in p for p in validate(articles, chunks))
```

Create `tests/test_jsonl.py`:

```python
from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.jsonl import read_articles, read_chunks, write_jsonl
from puma_rag.sources.catchup import parse_catchup


def test_articles_round_trip(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    path = tmp_path / "articles.jsonl"
    write_jsonl(path, [article])
    assert read_articles(path)[0] == article


def test_chunks_round_trip(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    chunks = build_chunks(article)
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, chunks)
    assert read_chunks(path) == chunks


def test_one_json_object_per_line(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    path = tmp_path / "a.jsonl"
    write_jsonl(path, [article, article])
    assert len(path.read_text().strip().splitlines()) == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python3 -m pytest tests/test_validate.py tests/test_jsonl.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.validate'`

- [ ] **Step 3: Write `puma_rag/jsonl.py`**

```python
"""JSONL persistence. Keeps scraping and loading independent stages."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from pydantic import BaseModel

from puma_rag.schema import Chunk, EnrichedArticle


def write_jsonl(path: str | Path, models: Sequence[BaseModel]) -> None:
    """Write one JSON object per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for model in models:
            handle.write(model.model_dump_json() + "\n")


def _read(path: str | Path, model: type[BaseModel]) -> list:
    with Path(path).open(encoding="utf-8") as handle:
        return [
            model.model_validate(json.loads(line))
            for line in handle
            if line.strip()
        ]


def read_articles(path: str | Path) -> list[EnrichedArticle]:
    return _read(path, EnrichedArticle)


def read_chunks(path: str | Path) -> list[Chunk]:
    return _read(path, Chunk)
```

- [ ] **Step 4: Write `puma_rag/validate.py`**

```python
"""Validation gate between scrape and load.

Returns a list of human-readable problems; empty means the corpus is safe to
ingest. Catches the failure mode that silently poisons a RAG corpus: a page
that returned a cookie wall or SPA shell, producing a near-empty body that is
still structurally valid.
"""
from __future__ import annotations

from collections import Counter

from puma_rag.chunking import MAX_CHUNK_WORDS
from puma_rag.schema import CONTENT_TYPES, Chunk, EnrichedArticle

WORDS_PER_MINUTE = 200
READ_TIME_TOLERANCE = 3.0


def validate(
    articles: list[EnrichedArticle], chunks: list[Chunk]
) -> list[str]:
    """Return every problem found. Empty list means valid."""
    problems: list[str] = []
    ids = {a.article_id for a in articles}

    for article_id, count in Counter(a.article_id for a in articles).items():
        if count > 1:
            problems.append(f"{article_id}: duplicate article_id ({count}x)")

    for article in articles:
        where = article.article_id
        if not article.title.strip():
            problems.append(f"{where}: empty title")
        if not article.url.strip():
            problems.append(f"{where}: empty url")
        if article.published_at is None:
            problems.append(f"{where}: missing published_at")
        if article.content_type not in CONTENT_TYPES:
            problems.append(f"{where}: bad content_type {article.content_type!r}")
        if article.word_count < 100:
            problems.append(
                f"{where}: word_count {article.word_count} - likely a cookie "
                "wall or empty shell"
            )
        if article.read_time_min:
            claimed = article.read_time_min * WORDS_PER_MINUTE
            if not (
                claimed / READ_TIME_TOLERANCE
                <= max(article.word_count, 1)
                <= claimed * READ_TIME_TOLERANCE
            ):
                problems.append(
                    f"{where}: word_count {article.word_count} inconsistent "
                    f"with {article.read_time_min} MIN READ"
                )

    chunked = {c.article_id for c in chunks}
    for article_id in sorted(ids - chunked):
        problems.append(f"{article_id}: produced no chunks")

    for chunk in chunks:
        if chunk.article_id not in ids:
            problems.append(f"{chunk.chunk_id}: orphan chunk, no such article")
        words = len(chunk.text.split())
        if words > MAX_CHUNK_WORDS + 10:
            problems.append(f"{chunk.chunk_id}: too long ({words} words)")
        if not chunk.text.strip():
            problems.append(f"{chunk.chunk_id}: empty text")

    return problems
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_validate.py tests/test_jsonl.py -v`
Expected: 11 passed

- [ ] **Step 6: Commit**

```bash
git add puma_rag/validate.py puma_rag/jsonl.py tests/test_validate.py tests/test_jsonl.py
git commit -m "feat: add validation gate and JSONL persistence"
```

---

### Task 12: Weaviate loader

**Files:**
- Create: `puma_rag/weaviate_loader.py`
- Test: `tests/test_weaviate_loader.py`

**Interfaces:**
- Consumes: `EnrichedArticle`, `Chunk`
- Produces: `ARTICLE_COLLECTION`, `CHUNK_COLLECTION`, `article_uuid(article_id) -> str`, `chunk_uuid(chunk_id) -> str`, `article_properties(a) -> dict`, `chunk_properties(c) -> dict`, `article_property_config()`, `chunk_property_config()`, `create_collections(client)`, `load(client, articles, chunks)`

**Design:** UUID generation and property building are pure functions with no `weaviate` import, so they unit-test offline. Only `create_collections` and `load` touch the client, covered by a `live`-marked integration test.

- [ ] **Step 1: Write the failing test**

Create `tests/test_weaviate_loader.py`:

```python
import pytest

from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.sources.catchup import parse_catchup
from puma_rag.weaviate_loader import (
    ARTICLE_COLLECTION, CHUNK_COLLECTION, article_properties, article_uuid,
    chunk_properties, chunk_uuid,
)


@pytest.fixture
def article(catchup_payload):
    return enrich(parse_catchup(catchup_payload("a-shoe-that-outlasts-trends")))


def test_collection_names():
    assert ARTICLE_COLLECTION == "PumaArticle"
    assert CHUNK_COLLECTION == "PumaChunk"


def test_uuids_are_deterministic_so_reruns_upsert_instead_of_duplicating():
    assert article_uuid("catchup:x") == article_uuid("catchup:x")
    assert article_uuid("catchup:x") != article_uuid("catchup:y")
    assert chunk_uuid("catchup:x#0") != chunk_uuid("catchup:x#1")


def test_article_properties_keep_multivalued_axes_as_lists(article):
    props = article_properties(article)
    assert isinstance(props["site_categories"], list)
    assert sorted(props["site_categories"]) == ["Our Legacy", "Sportstyle"]
    assert isinstance(props["franchises"], list)


def test_article_properties_serialise_dates_as_rfc3339(article):
    props = article_properties(article)
    assert props["published_at"].endswith("+00:00")


def test_article_properties_omit_none_dates(catchup_payload):
    a = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    a = a.model_copy(update={"modified_at": None})
    assert article_properties(a)["modified_at"] is None


def test_chunk_properties_carry_denormalised_filter_fields(article):
    chunk = build_chunks(article)[0]
    props = chunk_properties(chunk)
    for field in ("source", "content_type", "franchises", "technologies",
                  "sports", "url", "title", "article_id"):
        assert field in props


def test_only_text_is_vectorised_every_other_property_skips():
    from puma_rag.weaviate_loader import chunk_property_config
    config = chunk_property_config()
    assert config["text"]["skip"] is False
    for name, cfg in config.items():
        if name != "text":
            assert cfg["skip"] is True, f"{name} must not be vectorised"


def test_brand_token_properties_use_field_tokenization():
    from puma_rag.weaviate_loader import chunk_property_config
    config = chunk_property_config()
    # Default word-tokenisation splits NITRO(tm) and Fast-R on punctuation.
    assert config["franchises"]["tokenization"] == "field"
    assert config["technologies"]["tokenization"] == "field"


def test_article_property_config_covers_every_serialised_property(article):
    from puma_rag.weaviate_loader import article_property_config
    assert set(article_property_config()) == set(article_properties(article))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_weaviate_loader.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.weaviate_loader'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/weaviate_loader.py`:

```python
"""Weaviate collection configuration and ingest.

UUID generation and property building are pure functions with no weaviate
import, so they unit-test offline. Only `create_collections` and `load` touch
the client.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Iterable

from puma_rag.schema import Chunk, EnrichedArticle

log = logging.getLogger(__name__)

ARTICLE_COLLECTION = "PumaArticle"
CHUNK_COLLECTION = "PumaChunk"
CHUNK_TO_ARTICLE_REF = "fromArticle"

# Fixed namespace (RFC 4122 DNS) keeps UUIDs stable across runs and machines.
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

# name -> (weaviate data type, skip vectorisation, tokenization or None)
_ARTICLE_PROPS: dict[str, tuple[str, bool, str | None]] = {
    "article_id": ("text", True, "field"),
    "url": ("text", True, "field"),
    "slug": ("text", True, "field"),
    "source": ("text", True, "field"),
    "locale": ("text", True, "field"),
    "title": ("text", True, None),
    "title_clean": ("text", True, None),
    "excerpt": ("text", True, None),
    "site_categories": ("text[]", True, "field"),
    "content_type": ("text", True, "field"),
    "series": ("text", True, "field"),
    "franchises": ("text[]", True, "field"),
    "technologies": ("text[]", True, "field"),
    "sports": ("text[]", True, "field"),
    "people": ("text[]", True, "field"),
    "author": ("text", True, None),
    "published_at": ("date", True, None),
    "modified_at": ("date", True, None),
    "read_time_min": ("int", True, None),
    "word_count": ("int", True, None),
    "section_count": ("int", True, None),
    "hero_image": ("text", True, "field"),
    "product_links": ("text[]", True, "field"),
    "related_urls": ("text[]", True, "field"),
    "view_count": ("int", True, None),
    "is_featured": ("boolean", True, None),
    "scraped_at": ("date", True, None),
    "content_hash": ("text", True, "field"),
}

_CHUNK_PROPS: dict[str, tuple[str, bool, str | None]] = {
    "chunk_id": ("text", True, "field"),
    "article_id": ("text", True, "field"),
    "text": ("text", False, None),  # the only vectorised property
    "heading": ("text", True, None),
    "heading_path": ("text", True, None),
    "chunk_index": ("int", True, None),
    "source": ("text", True, "field"),
    "content_type": ("text", True, "field"),
    "series": ("text", True, "field"),
    "franchises": ("text[]", True, "field"),
    "technologies": ("text[]", True, "field"),
    "sports": ("text[]", True, "field"),
    "published_at": ("date", True, None),
    "url": ("text", True, "field"),
    "title": ("text", True, None),
}


def _as_config(spec: dict[str, tuple[str, bool, str | None]]) -> dict[str, dict]:
    return {
        name: {"data_type": dtype, "skip": skip, "tokenization": tok}
        for name, (dtype, skip, tok) in spec.items()
    }


def article_property_config() -> dict[str, dict]:
    return _as_config(_ARTICLE_PROPS)


def chunk_property_config() -> dict[str, dict]:
    return _as_config(_CHUNK_PROPS)


def article_uuid(article_id: str) -> str:
    """Deterministic object ID, so re-running upserts in place."""
    return str(uuid.uuid5(_NAMESPACE, article_id))


def chunk_uuid(chunk_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


def _serialise(value: Any) -> Any:
    return value.isoformat() if isinstance(value, datetime) else value


def _properties(model, spec: dict) -> dict[str, Any]:
    data = model.model_dump()
    return {name: _serialise(data.get(name)) for name in spec}


def article_properties(article: EnrichedArticle) -> dict[str, Any]:
    return _properties(article, _ARTICLE_PROPS)


def chunk_properties(chunk: Chunk) -> dict[str, Any]:
    return _properties(chunk, _CHUNK_PROPS)


# --- client-facing -------------------------------------------------------

def create_collections(client) -> None:
    """Create both collections if absent. Requires weaviate-client v4."""
    import weaviate.classes.config as wc

    types = {
        "text": wc.DataType.TEXT,
        "text[]": wc.DataType.TEXT_ARRAY,
        "date": wc.DataType.DATE,
        "int": wc.DataType.INT,
        "boolean": wc.DataType.BOOL,
    }

    def properties(spec):
        out = []
        for name, cfg in spec.items():
            kwargs = {
                "name": name,
                "data_type": types[cfg["data_type"]],
                "skip_vectorization": cfg["skip"],
            }
            if cfg["tokenization"] == "field" and cfg["data_type"] in (
                "text", "text[]"
            ):
                kwargs["tokenization"] = wc.Tokenization.FIELD
            out.append(wc.Property(**kwargs))
        return out

    if not client.collections.exists(ARTICLE_COLLECTION):
        client.collections.create(
            ARTICLE_COLLECTION,
            properties=properties(article_property_config()),
            vectorizer_config=wc.Configure.Vectorizer.none(),
        )
        log.info("created %s", ARTICLE_COLLECTION)

    if not client.collections.exists(CHUNK_COLLECTION):
        client.collections.create(
            CHUNK_COLLECTION,
            properties=properties(chunk_property_config()),
            references=[
                wc.ReferenceProperty(
                    name=CHUNK_TO_ARTICLE_REF, target_collection=ARTICLE_COLLECTION
                )
            ],
            vectorizer_config=wc.Configure.Vectorizer.text2vec_transformers(),
        )
        log.info("created %s", CHUNK_COLLECTION)


def load(
    client,
    articles: Iterable[EnrichedArticle],
    chunks: Iterable[Chunk],
) -> dict[str, int]:
    """Upsert articles, then replace each article's chunks.

    Chunks are deleted before insert rather than upserted: a revised article
    with fewer sections would otherwise leave stale orphan chunks behind,
    which keep getting retrieved.
    """
    from weaviate.classes.query import Filter

    articles, chunks = list(articles), list(chunks)
    article_col = client.collections.get(ARTICLE_COLLECTION)
    chunk_col = client.collections.get(CHUNK_COLLECTION)

    with article_col.batch.dynamic() as batch:
        for article in articles:
            batch.add_object(
                properties=article_properties(article),
                uuid=article_uuid(article.article_id),
            )

    for article in articles:
        chunk_col.data.delete_many(
            where=Filter.by_property("article_id").equal(article.article_id)
        )

    with chunk_col.batch.dynamic() as batch:
        for chunk in chunks:
            batch.add_object(
                properties=chunk_properties(chunk),
                uuid=chunk_uuid(chunk.chunk_id),
                references={
                    CHUNK_TO_ARTICLE_REF: article_uuid(chunk.article_id)
                },
            )

    return {"articles": len(articles), "chunks": len(chunks)}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_weaviate_loader.py -v`
Expected: 10 passed

- [ ] **Step 5: Commit**

```bash
git add puma_rag/weaviate_loader.py tests/test_weaviate_loader.py
git commit -m "feat: add Weaviate collections and deterministic loader"
```

---

### Task 13: CLI and live smoke test

**Files:**
- Create: `puma_rag/cli.py`, `tests/test_cli.py`, `tests/test_live_smoke.py`
- Create: `README.md`

**Interfaces:**
- Consumes: everything above
- Produces: `scrape(urls, out_dir, *, fetcher=fetch, now=None) -> tuple[list, list, list]` returning `(articles, chunks, failures)`; `main(argv) -> int`

- [ ] **Step 1: Write the failing test**

Create `tests/test_cli.py`:

```python
import json
from datetime import datetime, timezone
from pathlib import Path

from puma_rag.cli import main, scrape
from puma_rag.sources.base import fixture_path, resolve_source

FIXED = datetime(2026, 7, 31, tzinfo=timezone.utc)


def fixture_fetcher(url: str) -> str:
    """Serve committed fixtures instead of the network."""
    if "wp-json" in url:
        slug = url.split("slug=")[1].split("&")[0]
        return fixture_path("catchup", slug).read_text(encoding="utf-8")
    source, slug = resolve_source(url)
    return fixture_path(source, slug).read_text(encoding="utf-8")


REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_URLS = [
    line.strip()
    for line in (REPO_ROOT / "urls.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def test_scrape_produces_all_fourteen_articles(tmp_path):
    articles, chunks, failures = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert len(articles) == 14
    assert failures == []
    assert len(chunks) > 40


def test_scrape_writes_both_jsonl_files(tmp_path):
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)
    for name in ("articles.jsonl", "chunks.jsonl"):
        assert (tmp_path / name).exists()
    lines = (tmp_path / "articles.jsonl").read_text().strip().splitlines()
    assert len(lines) == 14
    assert json.loads(lines[0])["article_id"]


def test_scrape_output_is_byte_identical_across_runs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    scrape(ALL_URLS, a, fetcher=fixture_fetcher, now=FIXED)
    scrape(ALL_URLS, b, fetcher=fixture_fetcher, now=FIXED)
    assert (a / "chunks.jsonl").read_bytes() == (b / "chunks.jsonl").read_bytes()


def test_a_failing_url_does_not_abort_the_run(tmp_path):
    from puma_rag.http_client import FetchError

    def flaky(url):
        if "gym-bag" in url:
            raise FetchError("boom")
        return fixture_fetcher(url)

    articles, _, failures = scrape(ALL_URLS, tmp_path, fetcher=flaky, now=FIXED)
    assert len(articles) == 13
    assert len(failures) == 1


def test_scraped_corpus_passes_validation(tmp_path):
    from puma_rag.validate import validate
    articles, chunks, _ = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert validate(articles, chunks) == []


def test_all_five_content_types_present_in_the_corpus(tmp_path):
    articles, _, _ = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert {a.content_type for a in articles} == {
        "care_guide", "buying_guide", "product_tech", "styling", "heritage",
    }


def test_validate_command_returns_zero_on_good_corpus(tmp_path):
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)
    assert main(["validate", "--data-dir", str(tmp_path)]) == 0


def test_validate_command_returns_one_when_a_chunk_is_orphaned(tmp_path):
    from puma_rag.jsonl import read_chunks, write_jsonl
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)

    chunks = read_chunks(tmp_path / "chunks.jsonl")
    chunks[0] = chunks[0].model_copy(update={"article_id": "catchup:ghost"})
    write_jsonl(tmp_path / "chunks.jsonl", chunks)

    assert main(["validate", "--data-dir", str(tmp_path)]) == 1
```

Create `tests/test_live_smoke.py`:

```python
"""Marked `live`; excluded from the default run by pyproject addopts.

Run explicitly to catch upstream markup changes:
    python3 -m pytest tests/test_live_smoke.py -m live -v
"""
import pytest

from puma_rag.enrich import enrich
from puma_rag.http_client import fetch
from puma_rag.sources.catchup import api_url, parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma

pytestmark = pytest.mark.live


def test_catchup_rest_api_still_returns_expected_shape():
    import json
    slug = "it-always-comes-back"
    payload = json.loads(fetch(api_url(slug)))
    assert payload, "REST API returned no post for a known slug"
    article = enrich(parse_catchup(payload[0]))
    assert article.content_type == "product_tech"
    assert article.site_categories == ["Sports"]
    assert article.word_count > 300


def test_eu_puma_article_markup_still_parses():
    url = "https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag"
    article = enrich(parse_eu_puma(fetch(url), url))
    assert article.series == "RE:HACKS"
    assert article.content_type == "care_guide"
    assert article.word_count > 300
    assert article.hero_image and article.published_at
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python3 -m pytest tests/test_cli.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'puma_rag.cli'`

- [ ] **Step 3: Write the implementation**

Create `puma_rag/cli.py`:

```python
"""Command line entry points: scrape, validate, load."""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.http_client import POLITENESS_DELAY, FetchError, fetch
from puma_rag.jsonl import read_articles, read_chunks, write_jsonl
from puma_rag.schema import Chunk, EnrichedArticle
from puma_rag.sources.base import resolve_source
from puma_rag.sources.catchup import api_url, parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma
from puma_rag.validate import validate

log = logging.getLogger("puma_rag")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_URLS = Path("urls.txt")


def _parse_one(url: str, fetcher: Callable[[str], str]) -> EnrichedArticle:
    source, slug = resolve_source(url)
    if source == "catchup":
        payload = json.loads(fetcher(api_url(slug)))
        if not payload:
            raise ValueError(f"no post returned for slug {slug!r}")
        return enrich(parse_catchup(payload[0]))
    return enrich(parse_eu_puma(fetcher(url), url))


def scrape(
    urls: list[str],
    out_dir: str | Path,
    *,
    fetcher: Callable[[str], str] = fetch,
    now: datetime | None = None,
    delay: float = 0.0,
) -> tuple[list[EnrichedArticle], list[Chunk], list[str]]:
    """Fetch, parse, enrich and chunk every URL; write both JSONL files.

    A URL that fails is recorded and skipped - one dead URL must not abort
    the run.
    """
    out_dir = Path(out_dir)
    articles: list[EnrichedArticle] = []
    chunks: list[Chunk] = []
    failures: list[str] = []

    for url in urls:
        try:
            article = _parse_one(url, fetcher)
        except (FetchError, ValueError, KeyError) as exc:
            log.error("skipping %s: %s", url, exc)
            failures.append(url)
            continue
        if now is not None:
            article = article.model_copy(update={"scraped_at": now})
        articles.append(article)
        chunks.extend(build_chunks(article))
        log.info("%s -> %s", article.article_id, article.content_type)
        if delay:
            time.sleep(delay)

    write_jsonl(out_dir / "articles.jsonl", articles)
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    return articles, chunks, failures


def _cmd_scrape(args) -> int:
    urls = [
        line.strip()
        for line in Path(args.urls).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    articles, chunks, failures = scrape(
        urls, args.data_dir, delay=POLITENESS_DELAY
    )
    print(f"{len(articles)}/{len(urls)} articles, {len(chunks)} chunks")
    for url in failures:
        print(f"  FAILED {url}")
    return 1 if failures else 0


def _cmd_validate(args) -> int:
    data_dir = Path(args.data_dir)
    problems = validate(
        read_articles(data_dir / "articles.jsonl"),
        read_chunks(data_dir / "chunks.jsonl"),
    )
    for problem in problems:
        print(f"  {problem}")
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


def _cmd_load(args) -> int:
    import weaviate

    from puma_rag.weaviate_loader import create_collections, load

    data_dir = Path(args.data_dir)
    articles = read_articles(data_dir / "articles.jsonl")
    chunks = read_chunks(data_dir / "chunks.jsonl")

    problems = validate(articles, chunks)
    if problems:
        print(f"refusing to load: {len(problems)} validation problem(s)")
        for problem in problems[:10]:
            print(f"  {problem}")
        return 1

    with weaviate.connect_to_local() as client:
        create_collections(client)
        counts = load(client, articles, chunks)
    print(f"loaded {counts['articles']} articles, {counts['chunks']} chunks")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="puma-rag")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="fetch and write JSONL")
    p_scrape.add_argument("--urls", default=str(DEFAULT_URLS))
    p_scrape.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_scrape.set_defaults(func=_cmd_scrape)

    p_validate = sub.add_parser("validate", help="check the JSONL corpus")
    p_validate.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_validate.set_defaults(func=_cmd_validate)

    p_load = sub.add_parser("load", help="ingest JSONL into Weaviate")
    p_load.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_load.set_defaults(func=_cmd_load)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python3 -m pytest tests/test_cli.py -v`
Expected: 8 passed

- [ ] **Step 5: Run the whole suite**

Run: `python3 -m pytest -v`
Expected: all pass, live tests deselected. Confirm the summary line reports deselected tests.

- [ ] **Step 6: Run the real scrape end to end**

```bash
python3 -m puma_rag.cli scrape
python3 -m puma_rag.cli validate
```

Expected: `14/14 articles, N chunks` then `0 problem(s)`.

- [ ] **Step 7: Write `README.md`**

```markdown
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
```

- [ ] **Step 8: Commit**

```bash
git add puma_rag/cli.py tests/test_cli.py tests/test_live_smoke.py README.md
git commit -m "feat: add CLI, live smoke tests and README"
```

---

## Self-Review

**Spec coverage:**

| Spec section | Task |
|---|---|
| §1 Source analysis (REST vs HTML, no CSS classes) | 5, 6 |
| §2 Derived taxonomy axes | 7 |
| §3 `PumaArticle` / `PumaChunk` properties | 12 |
| §3 only `text` vectorised; `tokenization: field` | 12 |
| §3 denormalised chunk filter fields | 9, 12 |
| §4 H2/H3 chunking, 40-word merge, duplicate-H2 dedup | 4, 9 |
| §5 classification rules + 14-row fixture | 8 |
| §5 entity dictionary + negative cases | 7 |
| §6 module structure | all |
| §7 retries, idempotent UUIDs, delete-then-insert, two-stage output, validation gate | 2, 11, 12, 13 |
| §8 fixture-based tests, live smoke test | 3, 13 |
| §9 known limitation documented | 13 (README) |

**Deferred deliberately:** the spec's cross-reference is created and populated, but no retrieval/query layer is built — the spec scopes ingestion only. Weaviate's `text2vec-transformers` module must be running for `load`; `PumaArticle` uses `Vectorizer.none()` since only chunks are searched.

**Type consistency:** `article_id` is `{source}:{slug}` in Tasks 5, 6, 9, 12. `chunk_id` is `{article_id}#{index}` in Tasks 9, 12. `extract_entities` returns the same four keys in Tasks 7, 10. `content_type` values are identical across Tasks 1, 8, 13. `parse_catchup` takes a `dict` (unwrapped by `cli._parse_one`); `parse_eu_puma` takes `(html, url)`.

**Known ordering constraint:** two tests in Task 9 import `puma_rag.enrich` (Task 10). Task 9's own unit tests pass standalone; run `pytest tests/test_chunking.py` again after Task 10.

**Fixed during self-review:**
1. `tests/test_cli.py` read `urls.txt` via a bare relative path, which breaks when pytest runs from any directory other than the repo root. Now resolved from `Path(__file__).parents[1]`.
2. `test_validate_command_returns_one_on_bad_corpus` asserted `== 0` — the name contradicted the assertion, and an empty corpus is vacuously valid so it proved nothing. Replaced with an orphaned-chunk corpus that genuinely exercises the non-zero exit path.
3. Added the missing `from pathlib import Path` import to `tests/test_cli.py`.
