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

# Real 14-fixture corpus: even after fixing the intro heading_path duplication
# bug in chunking.py, the article with the longest title (15 words) still
# produces a 415-word intro chunk purely from prepending that legitimately
# long title once. +10 (the value used elsewhere in the plan) is too tight for
# this unavoidable overhead; +25 gives comfortable margin while still
# tightly bounding a genuinely broken chunk (which would be far larger).
MAX_CHUNK_WORDS_TOLERANCE = 25


def validate(
    articles: list[EnrichedArticle], chunks: list[Chunk]
) -> list[str]:
    """Return every problem found. Empty list means valid."""
    problems: list[str] = []

    # An empty corpus is not a clean bill of health. Without this, a run
    # where every URL failed (or an upstream bug dropped everything) passes
    # the gate silently and the CLI reports "0 problem(s)".
    if not articles:
        problems.append("corpus is empty - no articles to validate")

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
        # eu_puma's "1 MIN READ" badge is a fixed platform convention, not a
        # per-article estimate: all 4 real eu_puma fixtures report
        # read_time_min == 1 regardless of actual length (747-1090 words),
        # so comparing word_count against it would reject every correct
        # eu_puma article. catchup's read_time_min IS computed from real
        # word count (Task 5), so it stays internally consistent and the
        # check remains meaningful there.
        if article.read_time_min and article.read_time_min > 1:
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
        if words > MAX_CHUNK_WORDS + MAX_CHUNK_WORDS_TOLERANCE:
            problems.append(f"{chunk.chunk_id}: too long ({words} words)")
        if not chunk.text.strip():
            problems.append(f"{chunk.chunk_id}: empty text")

    return problems
