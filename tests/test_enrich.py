from datetime import datetime, timezone

import pytest

from puma_rag.chunking import MAX_CHUNK_WORDS, build_chunks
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


@pytest.mark.parametrize("slug", [
    "gear-dos-donts-for-your-first-hyrox", "it-always-comes-back",
])
def test_real_catchup_article_produces_reasonable_chunks(
    catchup_payload, slug
):
    article = enrich(parse_catchup(catchup_payload(slug)))
    chunks = build_chunks(article)
    assert 3 <= len(chunks) <= 20
    for c in chunks:
        assert len(c.text.split()) <= MAX_CHUNK_WORDS + 10
        assert c.article_id == article.article_id
