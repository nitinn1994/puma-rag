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
