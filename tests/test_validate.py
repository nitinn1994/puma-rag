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


def test_flags_an_empty_corpus(good):
    # An accidentally-empty run (every URL failed, or an upstream bug) must
    # not sail through the gate reporting "0 problem(s)".
    problems = validate([], [])
    assert problems != []
    assert any("empty" in p for p in problems)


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


# --- Deviation 1 regression: chunk max-length tolerance widened to +25 ---


def test_chunk_at_415_words_passes_the_widened_tolerance(good):
    # Simulates the real long-title intro chunk (415 words after the
    # heading_path duplication fix in chunking.py) - purely overhead from
    # prepending a legitimately long 15-word title once, not a defect.
    articles, chunks = good
    chunks[0] = chunks[0].model_copy(update={"text": "w " * 418})
    assert not any("too long" in p for p in validate(articles, chunks))


def test_chunk_at_500_words_still_fails(good):
    # Comfortably over the new +25 bound (425): a genuinely broken chunk
    # should still be caught.
    articles, chunks = good
    chunks[0] = chunks[0].model_copy(update={"text": "w " * 500})
    assert any("too long" in p for p in validate(articles, chunks))


# --- Deviation 2 regression: read-time check skipped for eu_puma's fixed
# "1 MIN READ" badge, but still active for catchup's computed estimate ---


def test_read_time_one_with_high_word_count_passes_cleanly(good):
    # eu_puma's badge is a fixed platform convention (always "1 MIN READ"),
    # not a computed estimate - it must not be compared against word_count.
    articles, chunks = good
    articles[0] = articles[0].model_copy(
        update={"read_time_min": 1, "word_count": 900}
    )
    assert not any(
        "inconsistent" in p and articles[0].article_id in p
        for p in validate(articles, chunks)
    )


def test_read_time_five_with_wildly_inconsistent_word_count_still_fails(good):
    # catchup's read_time_min IS computed from real word count, so the check
    # remains meaningful and must still catch a genuinely broken word count.
    articles, chunks = good
    articles[0] = articles[0].model_copy(
        update={"read_time_min": 5, "word_count": 50}
    )
    assert any(
        "inconsistent" in p and articles[0].article_id in p
        for p in validate(articles, chunks)
    )
