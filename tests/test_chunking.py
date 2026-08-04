from datetime import datetime, timezone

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


def test_intro_heading_path_does_not_duplicate_the_title():
    # sectioning always heads the intro (first) section with the article's
    # own title. heading_path must not become "Title > Title" - that adds
    # zero context to the embedding and only inflates the chunk's word count.
    title = "Big Title"
    chunks = build_chunks(_article([_sec(title, 60)]))
    assert chunks[0].heading_path == title
    assert chunks[0].heading_path.count(title) == 1


# test_real_catchup_article_produces_reasonable_chunks moved to
# tests/test_enrich.py (Task 10), since it exercises `enrich` directly.
