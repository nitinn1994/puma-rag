import pytest
from fastapi.testclient import TestClient

from puma_rag.api import app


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


def test_search_rejects_unknown_mode(client):
    response = client.get("/search", params={"q": "shoes", "mode": "bogus"})
    assert response.status_code == 400
    assert "mode must be one of" in response.json()["detail"]


def test_search_rejects_alpha_with_semantic_mode(client):
    response = client.get("/search", params={"q": "shoes", "alpha": 0.5})
    assert response.status_code == 400
    assert response.json()["detail"] == "alpha applies to mode=hybrid only"


def test_search_rejects_alpha_out_of_range(client):
    response = client.get(
        "/search", params={"q": "shoes", "mode": "hybrid", "alpha": 1.5}
    )
    assert response.status_code == 400
    assert "alpha must be between 0.0 and 1.0" in response.json()["detail"]


def test_search_rejects_unknown_content_type(client):
    response = client.get("/search", params={"q": "shoes", "content_type": "bogus"})
    assert response.status_code == 400
    assert "content_type must be one of" in response.json()["detail"]


def test_search_returns_shaped_results_in_weaviate_order(
    client, stub_weaviate, fake_client, fake_obj, chunk_props
):
    objects = [
        fake_obj(chunk_props(chunk_id="a"), distance=0.1),
        fake_obj(chunk_props(chunk_id="b"), distance=0.4),
    ]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    response = client.get("/search", params={"q": "clean shoes"})

    assert response.status_code == 200
    body = response.json()
    assert [r["chunk_id"] for r in body] == ["a", "b"]
    assert body[0]["distance"] == 0.1
    assert body[0]["strategy"] == "semantic"


def test_search_defaults_mode_to_semantic(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes"})

    assert collection.query.last_call["api"] == "near_text"


def test_search_defaults_limit_to_ten(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes"})

    assert collection.query.last_call["query"] == "shoes"
    assert collection.query.last_call["limit"] == 10


def test_search_caps_limit_at_fifty(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes", "limit": 999})

    assert collection.query.last_call["limit"] == 50


@pytest.mark.parametrize("limit", [0, -5])
def test_search_clamps_non_positive_limit_to_one(client, stub_weaviate, fake_client, limit):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes", "limit": limit})

    assert collection.query.last_call["limit"] == 1


def test_search_strips_whitespace_from_query(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "  shoes  "})

    assert collection.query.last_call["query"] == "shoes"


def test_search_passes_content_type_filter(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get(
        "/search", params={"q": "shoes", "content_type": "care_guide"}
    )

    assert collection.query.last_call["filters"] is not None


def test_search_returns_503_when_weaviate_unreachable(client, stub_weaviate):
    stub_weaviate["error"] = RuntimeError("connection refused")

    response = client.get("/search", params={"q": "shoes"})

    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]


def test_search_with_hybrid_mode_reaches_hybrid_api(client, stub_weaviate, fake_client):
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes", "mode": "hybrid"})

    assert collection.query.last_call["api"] == "hybrid"


def test_search_hybrid_mode_uses_default_alpha_when_omitted(
    client, stub_weaviate, fake_client
):
    from puma_rag import retrieval

    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.get("/search", params={"q": "shoes", "mode": "hybrid"})

    assert collection.query.last_call["alpha"] == retrieval.DEFAULT_ALPHA


# --- GET /search/compare -------------------------------------------------

def test_search_compare_rejects_blank_query(client):
    response = client.get("/search/compare", params={"q": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


def test_search_compare_returns_all_top_level_keys(
    client, stub_weaviate, fake_client, fake_obj, chunk_props
):
    objects = [fake_obj(chunk_props(chunk_id="a"), distance=0.1, score=0.9)]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    response = client.get("/search/compare", params={"q": "clean shoes"})

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {
        "query", "limit", "alpha", "semantic", "hybrid", "comparison",
    }
    assert body["query"] == "clean shoes"


def test_search_compare_runs_both_strategies_independently(
    client, stub_weaviate, fake_client, fake_obj, chunk_props
):
    objects = [fake_obj(chunk_props(chunk_id="a"), distance=0.1, score=0.9)]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    response = client.get("/search/compare", params={"q": "clean shoes"})

    body = response.json()
    assert len(body["semantic"]) == 1
    assert len(body["hybrid"]) == 1
    assert body["semantic"][0]["strategy"] == "semantic"
    assert body["hybrid"][0]["strategy"] == "hybrid"


def test_search_compare_returns_503_when_weaviate_unreachable(client, stub_weaviate):
    stub_weaviate["error"] = RuntimeError("connection refused")

    response = client.get("/search/compare", params={"q": "shoes"})

    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]
