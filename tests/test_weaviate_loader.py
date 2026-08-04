import pytest

from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.sources.catchup import parse_catchup
from puma_rag.weaviate_loader import (
    ARTICLE_COLLECTION, CHUNK_COLLECTION, article_properties, article_uuid,
    chunk_properties, chunk_uuid,
)


@pytest.fixture
def article(catchup_payload):
    return enrich(parse_catchup(catchup_payload("a-shoe-that-outlasts-trends")))


def test_collection_names():
    assert ARTICLE_COLLECTION == "PumaArticle"
    assert CHUNK_COLLECTION == "PumaChunk"


def test_uuids_are_deterministic_so_reruns_upsert_instead_of_duplicating():
    assert article_uuid("catchup:x") == article_uuid("catchup:x")
    assert article_uuid("catchup:x") != article_uuid("catchup:y")
    assert chunk_uuid("catchup:x#0") != chunk_uuid("catchup:x#1")


def test_article_properties_keep_multivalued_axes_as_lists(article):
    props = article_properties(article)
    assert isinstance(props["site_categories"], list)
    assert sorted(props["site_categories"]) == ["Our Legacy", "Sportstyle"]
    assert isinstance(props["franchises"], list)


def test_article_properties_serialise_dates_as_rfc3339(article):
    props = article_properties(article)
    assert props["published_at"].endswith("+00:00")


def test_article_properties_omit_none_dates(catchup_payload):
    a = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    a = a.model_copy(update={"modified_at": None})
    assert article_properties(a)["modified_at"] is None


def test_chunk_properties_carry_denormalised_filter_fields(article):
    chunk = build_chunks(article)[0]
    props = chunk_properties(chunk)
    for field in ("source", "content_type", "franchises", "technologies",
                  "sports", "url", "title", "article_id"):
        assert field in props


def test_only_text_is_vectorised_every_other_property_skips():
    from puma_rag.weaviate_loader import chunk_property_config
    config = chunk_property_config()
    assert config["text"]["skip"] is False
    for name, cfg in config.items():
        if name != "text":
            assert cfg["skip"] is True, f"{name} must not be vectorised"


def test_brand_token_properties_use_field_tokenization():
    from puma_rag.weaviate_loader import chunk_property_config
    config = chunk_property_config()
    # Default word-tokenisation splits NITRO(tm) and Fast-R on punctuation.
    assert config["franchises"]["tokenization"] == "field"
    assert config["technologies"]["tokenization"] == "field"


def test_article_property_config_covers_every_enriched_article_field(article):
    # NOTE: the brief's own version of this test asserted
    #   set(article_property_config()) == set(article_properties(article))
    # which is tautological -- both sides are built by iterating the same
    # _ARTICLE_PROPS dict internally, so it can never fail regardless of what
    # bugs exist. Replaced with a real check against the EnrichedArticle
    # model itself, so a schema field added but never wired into
    # _ARTICLE_PROPS (and thus never sent to Weaviate) gets caught.
    from puma_rag.schema import EnrichedArticle
    from puma_rag.weaviate_loader import article_property_config

    # `body_text` and `sections` are pre-chunking pipeline artifacts, not
    # retrieval-facing properties: every section's heading/heading_path/text
    # is already carried by that article's Chunk records (see
    # `build_chunks`), and `body_text` is only ever consumed upstream to
    # derive word_count/content_hash/taxonomy (see `enrich.py`,
    # `taxonomy/classify.py`). Storing them again on PumaArticle would
    # duplicate PumaChunk's content for no retrieval benefit, and `sections`
    # (a list of nested Section objects) does not fit the flat
    # text/text[]/date/int/boolean property schema used here anyway. They
    # are deliberately excluded.
    known_pipeline_only_fields = {"body_text", "sections"}

    model_fields = set(EnrichedArticle.model_fields) - known_pipeline_only_fields
    config_fields = set(article_property_config())
    missing = model_fields - config_fields
    assert not missing, f"EnrichedArticle fields not wired into Weaviate config: {missing}"
