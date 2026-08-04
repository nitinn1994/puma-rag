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


# --- load() must not report success when the ingest actually failed ---------
#
# weaviate-client is an optional dependency and is NOT installed here, so
# these tests stub just enough of the v4 API in sys.modules to exercise the
# failure check. Both weaviate imports inside load() are function-local
# precisely so this is possible.
#
# The fake mirrors the real v4.22 shape, read from the wheel's source:
#   collection.batch.dynamic() returns a context manager whose __enter__
#   yields a _BatchBase, which exposes `number_errors` (int, objects +
#   references) but NOT `failed_objects`; the failure details hang off the
#   collection's batch wrapper as collection.batch.failed_objects. The
#   client's own error text confirms this pairing: "inspect
#   client.batch.failed_objects or collection.batch.failed_objects".

class _FakeBatch:
    """The object yielded by `with collection.batch.dynamic() as batch`."""

    def __init__(self, number_errors):
        self.number_errors = number_errors
        self.added = []

    def add_object(self, **kwargs):
        self.added.append(kwargs)


class _FakeBatchNamespace:
    """Stands in for `collection.batch` (v4's _BatchCollectionWrapper)."""

    def __init__(self, number_errors, failed_objects):
        self._number_errors = number_errors
        self.failed_objects = failed_objects
        self.last = None

    def dynamic(self):
        self.last = _FakeBatch(self._number_errors)
        namespace = self

        class _Ctx:
            def __enter__(self):
                return namespace.last

            def __exit__(self, *exc):
                return False

        return _Ctx()


class _FakeData:
    def __init__(self):
        self.deleted = []

    def delete_many(self, where=None):
        self.deleted.append(where)


class _FakeCollection:
    def __init__(self, number_errors=0, failed_objects=()):
        self.batch = _FakeBatchNamespace(number_errors, list(failed_objects))
        self.data = _FakeData()


class _FakeCollections:
    def __init__(self, mapping):
        self._mapping = mapping

    def get(self, name):
        return self._mapping[name]


class _FakeClient:
    def __init__(self, article_col, chunk_col):
        self.collections = _FakeCollections(
            {ARTICLE_COLLECTION: article_col, CHUNK_COLLECTION: chunk_col}
        )


@pytest.fixture
def stub_weaviate(monkeypatch):
    """Install a minimal fake `weaviate` package for the duration of a test.

    monkeypatch.setitem restores sys.modules on teardown, so nothing leaks
    into other tests and the real package is never required.
    """
    import sys
    import types

    class _Prop:
        def __init__(self, name):
            self.name = name

        def equal(self, value):
            return ("equal", self.name, value)

    class Filter:
        @staticmethod
        def by_property(name):
            return _Prop(name)

    weaviate = types.ModuleType("weaviate")
    classes = types.ModuleType("weaviate.classes")
    query = types.ModuleType("weaviate.classes.query")
    query.Filter = Filter
    classes.query = query
    weaviate.classes = classes

    for name, module in (
        ("weaviate", weaviate),
        ("weaviate.classes", classes),
        ("weaviate.classes.query", query),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return weaviate


@pytest.fixture
def one_article_and_chunks(article):
    return [article], build_chunks(article)


def test_load_returns_counts_when_every_object_succeeds(
    stub_weaviate, one_article_and_chunks
):
    from puma_rag.weaviate_loader import load

    articles, chunks = one_article_and_chunks
    article_col, chunk_col = _FakeCollection(), _FakeCollection()
    result = load(_FakeClient(article_col, chunk_col), articles, chunks)

    assert result == {"articles": len(articles), "chunks": len(chunks)}
    assert len(article_col.batch.last.added) == len(articles)
    assert len(chunk_col.batch.last.added) == len(chunks)
    # Chunks are deleted before insert so a shorter revision leaves no orphans.
    assert len(chunk_col.data.deleted) == len(articles)


def test_load_raises_when_the_article_batch_reports_errors(
    stub_weaviate, one_article_and_chunks
):
    from puma_rag.weaviate_loader import load

    articles, chunks = one_article_and_chunks
    article_col = _FakeCollection(
        number_errors=1, failed_objects=["boom: article rejected"]
    )
    client = _FakeClient(article_col, _FakeCollection())

    with pytest.raises(RuntimeError, match="articles"):
        load(client, articles, chunks)


def test_load_raises_when_the_chunk_batch_reports_errors(
    stub_weaviate, one_article_and_chunks
):
    from puma_rag.weaviate_loader import load

    articles, chunks = one_article_and_chunks
    chunk_col = _FakeCollection(
        number_errors=3, failed_objects=["a", "b", "c"]
    )
    client = _FakeClient(_FakeCollection(), chunk_col)

    with pytest.raises(RuntimeError, match="chunks"):
        load(client, articles, chunks)


def test_load_raises_even_when_only_number_errors_is_available(
    stub_weaviate, one_article_and_chunks
):
    # The real v4 batch object exposes number_errors but no failure list;
    # if the wrapper's failed_objects is empty the count alone must still
    # be enough to fail the run.
    from puma_rag.weaviate_loader import load

    articles, chunks = one_article_and_chunks
    article_col = _FakeCollection(number_errors=7, failed_objects=[])
    client = _FakeClient(article_col, _FakeCollection())

    with pytest.raises(RuntimeError, match="7"):
        load(client, articles, chunks)


def test_load_does_not_require_the_real_weaviate_package():
    # Guards the premise of the tests above: if this ever fails, the stub
    # is no longer exercising the offline path.
    import sys

    assert "weaviate" not in sys.modules
