"""Live retrieval comparison: semantic vs. hybrid over a real Weaviate corpus.

Marked `live`; excluded from the default run by pyproject's `addopts`.

Requires a Weaviate instance reachable at `WEAVIATE_HOST` (default
`localhost`) with the `PumaChunk` collection loaded
(`docker compose run --rm app load`) - see `puma_rag/api.py`'s `_connect`
for the same connection pattern used here.

Run explicitly:
    python3 -m pytest tests/test_live_retrieval.py -m live -v
"""
from __future__ import annotations

import json
import os

import pytest

from puma_rag import retrieval

pytestmark = pytest.mark.live

LIMIT = 10


@pytest.fixture
def client():
    import weaviate

    with weaviate.connect_to_local(host=os.environ.get("WEAVIATE_HOST", "localhost")) as c:
        yield c


def _run(client, q: str) -> tuple[list[dict], list[dict], dict]:
    """Run both strategies for `q` and print `compare_results`'s table.

    The print is for a human running `-m live` to read, not for CI - this
    file is deselected by default, so nothing here is captured by a normal
    test run.
    """
    semantic = retrieval.semantic_search(client, q, LIMIT)
    hybrid = retrieval.hybrid_search(client, q, LIMIT)
    comparison = retrieval.compare_results(semantic, hybrid)
    print(f"\n--- compare_results for {q!r} ---")
    print(json.dumps(comparison, indent=2))
    return semantic, hybrid, comparison


def _contains_token(chunk: dict, token: str) -> bool:
    haystack = f"{chunk.get('title', '')} {chunk.get('heading', '')} {chunk.get('text', '')}"
    return token.lower() in haystack.lower()


# --- brand-token queries: R2's claim -----------------------------------
#
# R2 (spec Sec 2/3): BM25 recovers exact brand tokens (NITRO, PUMAGRIP,
# FUZIONFIT) that embeddings blur together, so hybrid should rank the
# token-bearing chunk at position 1 where pure-vector semantic search does
# not. This was an untested assumption when the corpus was designed (see
# task-10-brief.md Step 1) and these two tests are where it becomes
# evidence.
#
# UNVERIFIED PENDING A REAL `-m live` RUN: nobody has executed these
# assertions against a loaded corpus and a real OpenAI-backed embedding
# pipeline yet. Per the brief: if either assertion fails on the real
# corpus, do NOT weaken it silently - record the observed comparison in
# spec Sec 2 or Sec 3 and revise the R2 claim to match reality, since the
# spec's whole justification for shipping hybrid alongside semantic rests
# on this holding.


def test_nitro_carbon_plate_brand_token(client):
    q = "NITRO carbon plate"
    semantic, hybrid, comparison = _run(client, q)

    assert semantic, f"semantic_search returned no results for {q!r}"
    assert hybrid, f"hybrid_search returned no results for {q!r}"

    hybrid_top1, semantic_top1 = hybrid[0], semantic[0]
    assert _contains_token(hybrid_top1, "NITRO"), (
        f"expected hybrid's rank-1 result for {q!r} to mention NITRO; "
        f"got chunk_id={hybrid_top1['chunk_id']!r}"
    )
    assert not _contains_token(semantic_top1, "NITRO"), (
        f"expected semantic's rank-1 result for {q!r} to NOT be the NITRO "
        f"chunk (that is precisely R2's claim); got "
        f"chunk_id={semantic_top1['chunk_id']!r}, which does mention NITRO - "
        "R2 does not hold on the real corpus as tested"
    )


def test_pumagrip_brand_token(client):
    q = "PUMAGRIP"
    semantic, hybrid, comparison = _run(client, q)

    assert semantic, f"semantic_search returned no results for {q!r}"
    assert hybrid, f"hybrid_search returned no results for {q!r}"

    hybrid_top1, semantic_top1 = hybrid[0], semantic[0]
    assert _contains_token(hybrid_top1, "PUMAGRIP"), (
        f"expected hybrid's rank-1 result for {q!r} to mention PUMAGRIP; "
        f"got chunk_id={hybrid_top1['chunk_id']!r}"
    )
    assert not _contains_token(semantic_top1, "PUMAGRIP"), (
        f"expected semantic's rank-1 result for {q!r} to NOT be the PUMAGRIP "
        f"chunk (that is precisely R2's claim); got "
        f"chunk_id={semantic_top1['chunk_id']!r}, which does mention PUMAGRIP - "
        "R2 does not hold on the real corpus as tested"
    )


# --- non-brand-token queries: lighter assertions ------------------------
#
# The brief's load-bearing claim is specifically about the two brand-token
# queries above. For these two, only assert both strategies return usable
# results - not a ranking claim.


def test_natural_language_care_question_returns_results_both_strategies(client):
    q = "how do I stop my trainers smelling"
    semantic, hybrid, comparison = _run(client, q)

    assert semantic, f"semantic_search returned no results for {q!r}"
    assert hybrid, f"hybrid_search returned no results for {q!r}"


def test_cross_intent_query_returns_results_both_strategies(client):
    q = "which shoe for HYROX and how do I stop it smelling"
    semantic, hybrid, comparison = _run(client, q)

    assert semantic, f"semantic_search returned no results for {q!r}"
    assert hybrid, f"hybrid_search returned no results for {q!r}"
