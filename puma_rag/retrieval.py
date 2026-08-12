"""Query paths over the PumaChunk collection.

Two strategies, two Weaviate APIs: `semantic_search` calls near_text,
`hybrid_search` calls hybrid. `semantic` is deliberately NOT hybrid(alpha=1.0)
- the point is to exercise both retrieval mechanics independently so each can
be validated on its own terms.

Shaping and comparison are pure functions with no weaviate import, so they
unit-test offline; only the two search functions touch a client.
"""
from __future__ import annotations

from typing import Any

from puma_rag.weaviate_loader import CHUNK_COLLECTION

SEMANTIC = "semantic"
HYBRID = "hybrid"
STRATEGIES = (SEMANTIC, HYBRID)

DEFAULT_ALPHA = 0.5

# BM25 half of the hybrid query scores only these. Left unscoped it would also
# score chunk_id, article_id and url, which are `text` properties on
# PumaChunk - a chunk_id like `eu_puma:how-to-clean-your-gym-bag#2` contains
# most of the words in "how to clean your gym bag".
BM25_PROPERTIES = ["text", "title", "heading_path"]

_FIELDS = (
    "chunk_id", "text", "heading", "title", "url",
    "content_type", "franchises", "technologies", "sports",
)


def shape_chunk(obj: Any, strategy: str) -> dict:
    """Convert one Weaviate result object into the API's JSON shape.

    Carries `distance` for semantic and `score` for hybrid - never both. The
    two are different quantities on different scales running in opposite
    directions; unifying them would invite exactly the cross-strategy score
    normalisation the taxonomy design set out to avoid.
    """
    props = obj.properties
    shaped = {name: props[name] for name in _FIELDS}
    shaped["strategy"] = strategy
    if strategy == SEMANTIC:
        shaped["distance"] = obj.metadata.distance
    else:
        shaped["score"] = obj.metadata.score
    return shaped


def _filters(content_type: str | None):
    if content_type is None:
        return None
    from weaviate.classes.query import Filter

    return Filter.by_property("content_type").equal(content_type)


def semantic_search(client, q: str, limit: int, content_type: str | None = None) -> list[dict]:
    from weaviate.classes.query import MetadataQuery

    response = client.collections.get(CHUNK_COLLECTION).query.near_text(
        query=q,
        limit=limit,
        filters=_filters(content_type),
        return_metadata=MetadataQuery(distance=True),
    )
    return [shape_chunk(obj, SEMANTIC) for obj in response.objects]


def hybrid_search(
    client,
    q: str,
    limit: int,
    alpha: float = DEFAULT_ALPHA,
    content_type: str | None = None,
) -> list[dict]:
    """BM25 + vector. Not near_text with a weight - a different Weaviate API.

    alpha 0.0 is pure BM25, 1.0 pure vector. The default of 0.5 weights them
    equally because they do different jobs: the vector half handles paraphrase,
    the keyword half recovers exact brand tokens (NITRO, PUMAGRIP, FUZIONFIT)
    that embeddings blur together.
    """
    from weaviate.classes.query import MetadataQuery

    response = client.collections.get(CHUNK_COLLECTION).query.hybrid(
        query=q,
        alpha=alpha,
        limit=limit,
        query_properties=BM25_PROPERTIES,
        filters=_filters(content_type),
        return_metadata=MetadataQuery(score=True),
    )
    return [shape_chunk(obj, HYBRID) for obj in response.objects]


def compare_results(semantic: list[dict], hybrid: list[dict]) -> dict:
    """Compare two strategies' rankings of the same query.

    Positional only: `distance` and `score` are never read, because they are
    not comparable across strategies. `delta` is hybrid_rank - semantic_rank,
    so negative means hybrid ranked the chunk higher.
    """
    s_ids = [r["chunk_id"] for r in semantic]
    h_ids = [r["chunk_id"] for r in hybrid]
    s_set, h_set = set(s_ids), set(h_ids)
    shared, union = s_set & h_set, s_set | h_set
    s_rank = {cid: i + 1 for i, cid in enumerate(s_ids)}
    h_rank = {cid: i + 1 for i, cid in enumerate(h_ids)}

    return {
        "top1_agreement": bool(s_ids and h_ids and s_ids[0] == h_ids[0]),
        "overlap_count": len(shared),
        "jaccard": round(len(shared) / len(union), 4) if union else 0.0,
        "only_semantic": [cid for cid in s_ids if cid not in h_set],
        "only_hybrid": [cid for cid in h_ids if cid not in s_set],
        "rank_changes": sorted(
            (
                {
                    "chunk_id": cid,
                    "semantic_rank": s_rank[cid],
                    "hybrid_rank": h_rank[cid],
                    "delta": h_rank[cid] - s_rank[cid],
                }
                for cid in shared
            ),
            key=lambda row: (row["delta"], row["chunk_id"]),
        ),
    }
