import pytest
from puma_rag import prompting


def _shaped(**overrides):
    base = {
        "chunk_id": "eu_puma:how-to-clean-your-gym-bag#2",
        "text": "Empty every pocket and turn the bag inside out.",
        "heading": "Step 1: Empty everything out",
        "title": "How to Clean Your Gym Bag",
        "url": "https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag",
        "content_type": "care_guide",
        "franchises": [], "technologies": [], "sports": [],
        "strategy": "hybrid", "score": 0.87,
    }
    return {**base, **overrides}


def test_format_context_numbers_from_one_and_omits_scores():
    chunks = [_shaped(chunk_id="a", score=0.9), _shaped(chunk_id="b", score=0.4)]

    context = prompting.format_context(chunks)

    assert context.startswith("[1] ")
    assert "[2] " in context
    assert "0.9" not in context and "score" not in context


def test_build_messages_is_identical_across_strategies():
    semantic = [_shaped(chunk_id="a", strategy="semantic", distance=0.2)]
    hybrid = [_shaped(chunk_id="a", strategy="hybrid", score=0.8)]

    assert prompting.build_messages("q", semantic) == prompting.build_messages("q", hybrid)


@pytest.mark.parametrize("text,count,expected", [
    ("Air them out [1] then brush [2].", 2, [1, 2]),
    ("[2] first, then [1], then [2] again.", 2, [2, 1]),   # order of appearance, deduped
    ("Cited [9] beyond the context.", 8, []),              # out of range dropped
    ("Marker [12] is not [1] and [2].", 2, [1, 2]),        # two-digit handled, not split
    ("No markers at all.", 3, []),
    ("Zero is invalid [0].", 3, []),
])
def test_cited_indices(text, count, expected):
    assert prompting.cited_indices(text, count) == expected


def test_select_citations_maps_markers_to_chunk_identity():
    chunks = [
        _shaped(chunk_id="a", title="A", heading="Ah", url="https://example.com/a"),
        _shaped(chunk_id="b", title="B", heading="Bee", url="https://example.com/b"),
    ]

    citations = prompting.select_citations("Only [2] here.", chunks)

    assert citations == [
        {"n": 2, "chunk_id": "b", "title": "B", "heading": "Bee",
         "url": "https://example.com/b"},
    ]


def test_system_prompt_states_the_grounding_and_refusal_rules():
    lowered = prompting.SYSTEM_PROMPT.lower()
    assert "only" in lowered and "square brackets" in lowered
    assert "do not" in lowered
