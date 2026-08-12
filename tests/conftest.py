"""Offline fixture access for all tests."""
from __future__ import annotations

import json
import types

import pytest
from bs4 import BeautifulSoup

from puma_rag.sources.base import fixture_path
from puma_rag.weaviate_loader import CHUNK_COLLECTION


def _read(source: str, slug: str) -> str:
    path = fixture_path(source, slug)
    if not path.exists():
        raise FileNotFoundError(
            f"missing fixture {path.name} - run scripts/capture_fixtures.py"
        )
    return path.read_text(encoding="utf-8")


@pytest.fixture
def catchup_payload():
    """Parsed WP REST response for a catchup slug."""
    def _load(slug: str) -> dict:
        return json.loads(_read("catchup", slug))[0]
    return _load


@pytest.fixture
def eu_payload():
    """Raw HTML for an eu.puma.com slug."""
    def _load(slug: str) -> str:
        return _read("eu_puma", slug)
    return _load


@pytest.fixture
def catchup_soup(catchup_payload):
    """Content root for a catchup post."""
    def _load(slug: str) -> BeautifulSoup:
        return BeautifulSoup(catchup_payload(slug)["content"]["rendered"], "lxml")
    return _load


ALL_SLUGS = {
    "eu_puma": [
        "football-boots-2026-tournament",
        "how-to-deal-with-stinky-shoes",
        "five-little-known-laundry-donts",
        "how-to-clean-your-gym-bag",
    ],
    "catchup": [
        "race-day-ready-get-your-hyrox-style-right",
        "trail-vs-road-the-running-gear-you-really-need",
        "it-always-comes-back",
        "keeping-a-low-profile-slim-sneakers-are-back",
        "you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster",
        "gear-dos-donts-for-your-first-hyrox",
        "ways-to-wear-the-h-street-ballet",
        "a-shoe-that-outlasts-trends",
        "how-to-take-proper-care-of-your-activewear",
        "how-the-first-ever-hyrox-specific-shoe-came-to-life",
    ],
}


# --- fakes for the live-client path -----------------------------------------
#
# weaviate-client is a real dependency (unlike test_weaviate_loader.py, which
# treats it as optional), but api.py and retrieval.py both import it lazily
# inside functions, so injecting a fake module into sys.modules is enough to
# avoid a real network call. Shared here so both test_api.py and
# test_retrieval.py can use the same fakes.

class _FakeResponse:
    def __init__(self, objects):
        self.objects = objects


class _FakeQuery:
    def __init__(self, objects):
        self._objects = objects
        self.last_call = None

    def near_text(self, query, limit, filters=None, return_metadata=None):
        self.last_call = {
            "api": "near_text", "query": query, "limit": limit, "filters": filters,
        }
        return _FakeResponse(self._objects)

    def hybrid(
        self, query, limit, alpha=None, query_properties=None,
        filters=None, return_metadata=None,
    ):
        self.last_call = {
            "api": "hybrid", "query": query, "limit": limit, "alpha": alpha,
            "query_properties": query_properties, "filters": filters,
        }
        return _FakeResponse(self._objects)


class _FakeCollection:
    def __init__(self, objects):
        self.query = _FakeQuery(objects)


class _FakeCollections:
    def __init__(self, mapping):
        self._mapping = mapping

    def get(self, name):
        return self._mapping[name]


class _FakeClient:
    def __init__(self, chunk_collection):
        self.collections = _FakeCollections({CHUNK_COLLECTION: chunk_collection})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeObj:
    def __init__(self, properties, distance=None, score=None):
        self.properties = properties
        self.metadata = types.SimpleNamespace(distance=distance, score=score)


def _chunk_props(**overrides):
    props = {
        "chunk_id": "eu_puma:x#0",
        "text": "chunk text",
        "heading": "Heading",
        "title": "Title",
        "url": "https://example.com",
        "content_type": "care_guide",
        "franchises": [],
        "technologies": [],
        "sports": [],
    }
    props.update(overrides)
    return props


class _FakeFilter:
    """Stand-in for `weaviate.classes.query.Filter`.

    Records the (property, op, value) it was built from instead of producing
    a real GRPC filter object, so tests can assert a filter was constructed
    without depending on weaviate-client internals.
    """

    def __init__(self, prop):
        self._prop = prop

    @classmethod
    def by_property(cls, prop):
        return cls(prop)

    def equal(self, value):
        return (self._prop, "equal", value)


@pytest.fixture
def stub_weaviate(monkeypatch):
    """Install a minimal fake `weaviate` package for the duration of a test.

    `state["client"]` is what `connect_to_local` returns; set `state["error"]`
    instead to make it raise, simulating an unreachable Weaviate.
    """
    import sys

    class MetadataQuery:
        def __init__(self, distance=False, score=False):
            self.distance = distance
            self.score = score

    weaviate = types.ModuleType("weaviate")
    classes = types.ModuleType("weaviate.classes")
    query_module = types.ModuleType("weaviate.classes.query")
    query_module.MetadataQuery = MetadataQuery
    query_module.Filter = _FakeFilter
    classes.query = query_module
    weaviate.classes = classes

    state = {"client": None, "error": None}

    def connect_to_local(host="localhost"):
        if state["error"] is not None:
            raise state["error"]
        return state["client"]

    weaviate.connect_to_local = connect_to_local

    for name, module in (
        ("weaviate", weaviate),
        ("weaviate.classes", classes),
        ("weaviate.classes.query", query_module),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    return state


@pytest.fixture
def stub_openai(monkeypatch):
    """Install a minimal fake `openai` package for the duration of a test.

    `state["create_kwargs"]` captures the kwargs passed to
    `client.chat.completions.create`. Set `state["error"]` to make that call
    raise instead, simulating an SDK/API failure; otherwise it returns
    `state["stream"]` (a list of fake delta events, defaulting to `[]`).
    """
    import sys

    state: dict = {"stream": None, "error": None, "create_kwargs": None}

    class _FakeCompletions:
        def create(self, **kwargs):
            state["create_kwargs"] = kwargs
            if state["error"] is not None:
                raise state["error"]
            return state["stream"] if state["stream"] is not None else []

    class _FakeChat:
        def __init__(self):
            self.completions = _FakeCompletions()

    class OpenAI:
        def __init__(self, *args, **kwargs):
            self.chat = _FakeChat()

    openai = types.ModuleType("openai")
    openai.OpenAI = OpenAI

    monkeypatch.setitem(sys.modules, "openai", openai)

    return state


@pytest.fixture
def fake_obj():
    """`(properties, distance=None, score=None) -> _FakeObj`."""
    return _FakeObj


@pytest.fixture
def chunk_props():
    """`(**overrides) -> dict` - default PumaChunk property dict."""
    return _chunk_props


@pytest.fixture
def fake_client():
    """`(objects) -> (collection, client)` for calling retrieval functions directly."""
    def _make(objects):
        collection = _FakeCollection(objects)
        client = _FakeClient(collection)
        return collection, client
    return _make
