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
# task-10-brief.md Step 1) and these two tests are where it became
# evidence.
#
# VERIFIED against a real Weaviate corpus and real embeddings (2026-08-12):
# R2 does NOT hold for "NITRO carbon plate" - semantic search already ranks
# a NITRO chunk at position 1 (top1_agreement=True, jaccard=0.82 between
# the two strategies' top-10). "carbon plate" is enough surrounding
# natural-language context for the embedding to disambiguate on its own;
# hybrid isn't rescuing anything here because nothing needed rescuing.
#
# R2 DOES hold, cleanly, for "PUMAGRIP" - a bare, isolated brand token with
# no surrounding context. Observed: semantic's rank-1 result
# (eu_puma:football-boots-2026-tournament#4) never mentions PUMAGRIP at all
# - its technologies are FUZIONFIT/FastTrax/GripControl Pro/SPEEDSYSTEM/
# TOTALTOUCH+, and "GripControl Pro" is close enough in the embedding space
# to blur onto "PUMAGRIP" - while hybrid's rank-1 result
# (catchup:how-the-first-ever-hyrox-specific-shoe-came-to-life#5) contains
# the literal string "PUMAGRIP" ("Development ensured PUMAGRIP performed at
# the highest level"). This is R2's mechanism working exactly as designed.
# Full observed comparison recorded in
# docs/superpowers/specs/2026-08-12-rag-answer-generation-design.md Sec 2.1.
#
# Conclusion: R2 is real, but only bites when the query is (or reduces to)
# an isolated brand token with little disambiguating context around it -
# not every query containing a brand token. The multi-word case is left as
# a documented, weaker assertion below rather than a claim about ranking.


def test_nitro_carbon_plate_query_returns_a_relevant_result_both_strategies(client):
    """"NITRO carbon plate" has enough context for semantic search alone.

    See the VERIFIED note above: unlike the bare "PUMAGRIP" token below,
    this multi-word query does not demonstrate R2 - both strategies
    correctly surface a NITRO chunk, so there is nothing left for hybrid to
    recover. This test documents that finding rather than asserting a
    ranking claim that does not hold on the real corpus.
    """
    q = "NITRO carbon plate"
    semantic, hybrid, comparison = _run(client, q)

    assert semantic, f"semantic_search returned no results for {q!r}"
    assert hybrid, f"hybrid_search returned no results for {q!r}"

    hybrid_top1, semantic_top1 = hybrid[0], semantic[0]
    assert _contains_token(hybrid_top1, "NITRO"), (
        f"expected hybrid's rank-1 result for {q!r} to mention NITRO; "
        f"got chunk_id={hybrid_top1['chunk_id']!r}"
    )
    assert _contains_token(semantic_top1, "NITRO"), (
        f"expected semantic's rank-1 result for {q!r} to also mention NITRO "
        f"(observed behaviour: this query has enough context for semantic "
        f"search alone); got chunk_id={semantic_top1['chunk_id']!r}, which "
        "does not mention NITRO - re-investigate, this contradicts the "
        "2026-08-12 live-verified finding"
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
