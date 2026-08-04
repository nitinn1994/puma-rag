import types

import pytest
from fastapi.testclient import TestClient

from puma_rag.api import app, shape_result


class _FakeObj:
    def __init__(self, properties, distance):
        self.properties = properties
        self.metadata = types.SimpleNamespace(distance=distance)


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


def test_shape_result_extracts_expected_fields():
    obj = _FakeObj(_chunk_props(franchises=["Suede"]), distance=0.12)

    assert shape_result(obj) == {
        **_chunk_props(franchises=["Suede"]),
        "distance": 0.12,
    }


@pytest.fixture
def client():
    return TestClient(app)


def test_search_rejects_missing_query(client):
    response = client.get("/search")
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


def test_search_rejects_blank_query(client):
    response = client.get("/search", params={"q": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


# --- fakes for the live-client path -----------------------------------------
#
# weaviate-client is a real dependency here (unlike test_weaviate_loader.py,
# which treats it as optional), but api.py still imports it lazily inside the
# request handler, so injecting a fake module into sys.modules is enough to
# avoid a real network call.

class _FakeResponse:
    def __init__(self, objects):
        self.objects = objects


class _FakeQuery:
    def __init__(self, objects):
        self._objects = objects
        self.last_call = None

    def near_text(self, query, limit, return_metadata):
        self.last_call = {"query": query, "limit": limit}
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
        self.collections = _FakeCollections({"PumaChunk": chunk_collection})

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def stub_weaviate(monkeypatch):
    """Install a minimal fake `weaviate` package for the duration of a test.

    `state["client"]` is what `connect_to_local` returns; set `state["error"]`
    instead to make it raise, simulating an unreachable Weaviate.
    """
    import sys

    class MetadataQuery:
        def __init__(self, distance=False):
            self.distance = distance

    weaviate = types.ModuleType("weaviate")
    classes = types.ModuleType("weaviate.classes")
    query_module = types.ModuleType("weaviate.classes.query")
    query_module.MetadataQuery = MetadataQuery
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


def test_search_returns_shaped_results_in_weaviate_order(client, stub_weaviate):
    objects = [
        _FakeObj(_chunk_props(chunk_id="a"), distance=0.1),
        _FakeObj(_chunk_props(chunk_id="b"), distance=0.4),
    ]
    stub_weaviate["client"] = _FakeClient(_FakeCollection(objects))

    response = client.get("/search", params={"q": "clean shoes"})

    assert response.status_code == 200
    body = response.json()
    assert [r["chunk_id"] for r in body] == ["a", "b"]
    assert body[0]["distance"] == 0.1


def test_search_defaults_limit_to_ten(client, stub_weaviate):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "shoes"})

    assert fake_collection.query.last_call == {"query": "shoes", "limit": 10}


def test_search_caps_limit_at_fifty(client, stub_weaviate):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "shoes", "limit": 999})

    assert fake_collection.query.last_call["limit"] == 50


@pytest.mark.parametrize("limit", [0, -5])
def test_search_clamps_non_positive_limit_to_one(client, stub_weaviate, limit):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "shoes", "limit": limit})

    assert fake_collection.query.last_call["limit"] == 1


def test_search_strips_whitespace_from_query(client, stub_weaviate):
    fake_collection = _FakeCollection([])
    stub_weaviate["client"] = _FakeClient(fake_collection)

    client.get("/search", params={"q": "  shoes  "})

    assert fake_collection.query.last_call["query"] == "shoes"


def test_search_returns_503_when_weaviate_unreachable(client, stub_weaviate):
    stub_weaviate["error"] = RuntimeError("connection refused")

    response = client.get("/search", params={"q": "shoes"})

    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]
