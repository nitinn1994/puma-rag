import json

import pytest
from fastapi.testclient import TestClient

from puma_rag import generation, prompting
from puma_rag.api import app


@pytest.fixture
def client():
    return TestClient(app)


def _events(text):
    out = []
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((lines["event"], json.loads(lines["data"])))
    return out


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


# --- POST /answer ----------------------------------------------------------

def test_answer_rejects_missing_query(client):
    response = client.post("/answer", json={})
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


def test_answer_rejects_blank_query(client):
    response = client.post("/answer", json={"q": "   "})
    assert response.status_code == 400
    assert response.json()["detail"] == "q is required"


def test_answer_rejects_unknown_mode(client):
    response = client.post("/answer", json={"q": "shoes", "mode": "bogus"})
    assert response.status_code == 400
    assert "mode must be one of" in response.json()["detail"]


def test_answer_rejects_alpha_with_semantic_mode(client):
    response = client.post(
        "/answer", json={"q": "shoes", "mode": "semantic", "alpha": 0.5}
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "alpha applies to mode=hybrid only"


def test_answer_rejects_alpha_out_of_range(client):
    response = client.post(
        "/answer", json={"q": "shoes", "mode": "hybrid", "alpha": 1.5}
    )
    assert response.status_code == 400
    assert "alpha must be between 0.0 and 1.0" in response.json()["detail"]


def test_answer_rejects_unknown_content_type(client):
    response = client.post("/answer", json={"q": "shoes", "content_type": "bogus"})
    assert response.status_code == 400
    assert "content_type must be one of" in response.json()["detail"]


def test_answer_clamps_limit_to_twenty(client, stub_weaviate, fake_client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.post("/answer", json={"q": "shoes", "limit": 999})

    assert collection.query.last_call["limit"] == 20


def test_answer_clamps_non_positive_limit_to_one(client, stub_weaviate, fake_client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.post("/answer", json={"q": "shoes", "limit": 0})

    assert collection.query.last_call["limit"] == 1


def test_answer_defaults_mode_to_hybrid(client, stub_weaviate, fake_client, monkeypatch):
    """The asymmetric default vs. /search: R2 mandates hybrid for the answer path."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    client.post("/answer", json={"q": "shoes"})

    assert collection.query.last_call["api"] == "hybrid"


def test_answer_returns_503_when_openai_key_unset(client, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    response = client.post("/answer", json={"q": "shoes"})

    assert response.status_code == 503
    assert (
        response.json()["detail"]
        == "Generation is unavailable: OPENAI_API_KEY is not set"
    )


def test_answer_returns_503_when_weaviate_unreachable(client, stub_weaviate, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    stub_weaviate["error"] = RuntimeError("connection refused")

    response = client.post("/answer", json={"q": "shoes"})

    assert response.status_code == 503
    assert "connection refused" in response.json()["detail"]


def test_answer_open_stream_generation_error_returns_502(
    client, stub_weaviate, fake_client, fake_obj, chunk_props, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    objects = [fake_obj(chunk_props(chunk_id="a"))]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    def _raise(messages):
        raise generation.GenerationError("boom")

    monkeypatch.setattr(generation, "open_stream", _raise)

    response = client.post("/answer", json={"q": "shoes"})

    assert response.status_code == 502
    assert response.json()["detail"] == "Generation failed: boom"


def test_answer_happy_path_streams_tokens_citations_done(
    client, stub_weaviate, fake_client, fake_obj, chunk_props, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    objects = [fake_obj(chunk_props(chunk_id="a"), score=0.9)]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    monkeypatch.setattr(generation, "open_stream", lambda messages: object())

    def _iter_deltas(stream):
        yield "Air "
        yield "them out [1]"

    monkeypatch.setattr(generation, "iter_deltas", _iter_deltas)

    response = client.post("/answer", json={"q": "how do I clean my shoes"})

    assert response.status_code == 200
    events = _events(response.text)
    assert [event for event, _ in events] == [
        "context", "token", "token", "citations", "done",
    ]
    assert events[0][1]["mode"] == "hybrid"
    assert events[0][1]["chunks"][0]["n"] == 1
    assert events[0][1]["chunks"][0]["chunk_id"] == "a"
    assert "".join(payload["text"] for _, payload in events[1:3]) == "Air them out [1]"
    assert events[3][1]["citations"] == [
        {
            "n": 1,
            "chunk_id": "a",
            "title": "Title",
            "heading": "Heading",
            "url": "https://example.com",
        }
    ]
    assert events[4] == ("done", {})


def test_answer_no_chunks_refuses_without_calling_open_stream(
    client, stub_weaviate, fake_client, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    collection, fake = fake_client([])
    stub_weaviate["client"] = fake

    def _fail(*args, **kwargs):
        pytest.fail("open_stream should not be called when retrieval returns no chunks")

    monkeypatch.setattr(generation, "open_stream", _fail)

    response = client.post("/answer", json={"q": "shoes"})

    assert response.status_code == 200
    events = _events(response.text)
    assert [event for event, _ in events] == ["context", "token", "citations", "done"]
    assert events[0][1]["chunks"] == []
    assert events[1][1]["text"] == prompting.REFUSAL
    assert events[2][1]["citations"] == []
    assert events[3] == ("done", {})


def test_answer_mid_stream_error_emits_error_before_done(
    client, stub_weaviate, fake_client, fake_obj, chunk_props, monkeypatch
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    objects = [fake_obj(chunk_props(chunk_id="a"))]
    collection, fake = fake_client(objects)
    stub_weaviate["client"] = fake

    monkeypatch.setattr(generation, "open_stream", lambda messages: object())

    def _iter_deltas(stream):
        yield "Air "
        raise RuntimeError("stream broke")

    monkeypatch.setattr(generation, "iter_deltas", _iter_deltas)

    response = client.post("/answer", json={"q": "shoes"})

    assert response.status_code == 200
    events = _events(response.text)
    assert [event for event, _ in events] == ["context", "token", "error", "done"]
    assert events[1][1]["text"] == "Air "
    assert "stream broke" in events[2][1]["detail"]


def test_answer_cors_preflight_allowed(client):
    response = client.options(
        "/answer",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
