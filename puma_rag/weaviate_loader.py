"""Weaviate collection configuration and ingest.

UUID generation and property building are pure functions with no weaviate
import, so they unit-test offline. Only `create_collections` and `load` touch
the client.
"""
from __future__ import annotations

import logging
import os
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
            vectorizer_config=wc.Configure.Vectorizer.text2vec_ollama(
                api_endpoint=os.environ.get("OLLAMA_API_ENDPOINT", "http://ollama:11434"),
                model="nomic-embed-text",
            ),
        )
        log.info("created %s", CHUNK_COLLECTION)


def _raise_on_batch_errors(batch, collection, what: str) -> None:
    """Fail loudly if Weaviate rejected any object in a batch block.

    `batch.dynamic()` does not raise on per-object failures - it collects
    them and the context manager exits cleanly, so a run in which every
    single insert failed would still report full success and exit 0. That is
    the silent corpus-poisoning failure mode validate.py exists to prevent,
    recurring one stage later.

    Verified against weaviate-client v4: the object yielded by the context
    manager (a `_BatchBase`) exposes `number_errors`, an int covering failed
    objects *and* failed references, but not the failure details. Those live
    on the collection's batch wrapper as `collection.batch.failed_objects` -
    the client's own error text says "inspect client.batch.failed_objects or
    collection.batch.failed_objects". Both are read via getattr so a shape
    change degrades into a less detailed message rather than an AttributeError
    that masks the real failure.
    """
    count = getattr(batch, "number_errors", 0) or 0
    failed = list(
        getattr(getattr(collection, "batch", None), "failed_objects", None)
        or getattr(batch, "failed_objects", None)
        or []
    )
    if not count and not failed:
        return

    raise RuntimeError(
        f"Weaviate batch insert failed for {count or len(failed)} of "
        f"{what}: {failed[:3]}"
        + ("..." if len(failed) > 3 else "")
    )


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
    _raise_on_batch_errors(batch, article_col, "articles")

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
    _raise_on_batch_errors(batch, chunk_col, "chunks")

    # Only reachable when both batches reported zero errors, so these input
    # counts are now also the confirmed-written counts.
    return {"articles": len(articles), "chunks": len(chunks)}
