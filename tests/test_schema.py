import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from puma_rag.schema import (
    CONTENT_TYPES, SOURCES, RawDoc, Section, ParsedArticle, EnrichedArticle, Chunk,
)


def _raw_doc(**over):
    base = dict(
        url="https://x/y", source="catchup", slug="some-slug",
        payload="<html>payload</html>",
        fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    base.update(over)
    return RawDoc(**base)


def _parsed(**over):
    base = dict(
        article_id="catchup:some-slug", url="https://x/y", slug="some-slug",
        source="catchup", locale="en", title="T", title_clean="T", excerpt="E",
        site_categories=["Sports"], author=None,
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc), modified_at=None,
        read_time_min=4, hero_image=None, product_links=[], related_urls=[],
        view_count=None, is_featured=False, body_text="body words here",
        sections=[Section(heading="H", level=2, text="some text")],
    )
    base.update(over)
    return ParsedArticle(**base)


def test_content_type_enum_is_exactly_the_five_spec_values():
    assert CONTENT_TYPES == (
        "care_guide", "buying_guide", "product_tech", "styling", "heritage",
    )


def test_sources_are_exactly_two():
    assert SOURCES == ("eu_puma", "catchup")


def test_parsed_article_rejects_unknown_source():
    with pytest.raises(ValidationError):
        _parsed(source="us_puma")


def test_site_categories_is_a_list_so_dual_category_articles_fit():
    a = _parsed(site_categories=["Our Legacy", "Sportstyle"])
    assert a.site_categories == ["Our Legacy", "Sportstyle"]


def test_enriched_article_rejects_unknown_content_type():
    with pytest.raises(ValidationError):
        EnrichedArticle(
            **_parsed().model_dump(), content_type="recipe", series=None,
            franchises=[], technologies=[], sports=[], people=[],
            word_count=3, section_count=1, content_hash="abc",
            scraped_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )


def test_raw_doc_valid_fields_round_trip():
    doc = _raw_doc()
    assert doc.url == "https://x/y"
    assert doc.source == "catchup"
    assert doc.slug == "some-slug"
    assert doc.payload == "<html>payload</html>"
    assert doc.fetched_at == datetime(2026, 1, 1, tzinfo=timezone.utc)


def test_raw_doc_rejects_unknown_source():
    with pytest.raises(ValidationError):
        _raw_doc(source="us_puma")


def test_raw_doc_rejects_extra_fields():
    with pytest.raises(ValidationError):
        RawDoc(
            url="https://x/y", source="catchup", slug="some-slug",
            payload="<html>payload</html>",
            fetched_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
            unexpected_field="should fail",
        )


def test_chunk_requires_article_id_for_delete_then_insert():
    # Valid kwargs dict for Chunk construction
    valid_kwargs = dict(
        chunk_id="catchup:some-slug#0", article_id="catchup:some-slug",
        text="t", heading="H", heading_path="T > H", chunk_index=0,
        source="catchup", content_type="styling", series=None,
        franchises=[], technologies=[], sports=[],
        published_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        url="https://x/y", title="T",
    )

    # Verify valid construction round-trips article_id
    c = Chunk(**valid_kwargs)
    assert c.article_id == "catchup:some-slug"

    # Verify article_id is required: omitting it raises ValidationError
    invalid_kwargs = {k: v for k, v in valid_kwargs.items() if k != "article_id"}
    with pytest.raises(ValidationError):
        Chunk(**invalid_kwargs)
