from puma_rag import retrieval


def test_shape_chunk_semantic_carries_distance_and_no_score(fake_obj, chunk_props):
    shaped = retrieval.shape_chunk(fake_obj(chunk_props(), distance=0.18), retrieval.SEMANTIC)

    assert shaped["strategy"] == "semantic"
    assert shaped["distance"] == 0.18
    assert "score" not in shaped
    assert shaped["chunk_id"] == chunk_props()["chunk_id"]


def test_semantic_search_calls_near_text_with_no_filter(stub_weaviate, fake_client):
    collection, client = fake_client([])

    results = retrieval.semantic_search(client, "clean suede", limit=5)

    assert results == []
    assert collection.query.last_call == {
        "api": "near_text", "query": "clean suede", "limit": 5, "filters": None,
    }


def test_semantic_search_passes_a_content_type_filter(stub_weaviate, fake_client):
    collection, client = fake_client([])

    retrieval.semantic_search(client, "clean suede", limit=5, content_type="care_guide")

    assert collection.query.last_call["filters"] is not None
    assert collection.query.last_call["filters"] == ("content_type", "equal", "care_guide")


def test_semantic_search_shapes_returned_objects(stub_weaviate, fake_client, fake_obj, chunk_props):
    objects = [fake_obj(chunk_props(chunk_id="a"), distance=0.1)]
    collection, client = fake_client(objects)

    results = retrieval.semantic_search(client, "clean suede", limit=5)

    assert results == [
        {**chunk_props(chunk_id="a"), "strategy": "semantic", "distance": 0.1}
    ]


def test_hybrid_search_scopes_bm25_to_language_properties(stub_weaviate, fake_client):
    collection, client = fake_client([])

    retrieval.hybrid_search(client, "NITRO carbon plate", limit=5, alpha=0.5)

    call = collection.query.last_call
    assert call["api"] == "hybrid"
    assert call["alpha"] == 0.5
    assert call["query_properties"] == ["text", "title", "heading_path"]


def test_hybrid_search_never_scores_ids_or_urls(stub_weaviate, fake_client):
    """Regression guard: unscoped BM25 also matches chunk_id/article_id/url."""
    collection, client = fake_client([])

    retrieval.hybrid_search(client, "gym bag", limit=5, alpha=0.5)

    scored = collection.query.last_call["query_properties"]
    assert not {"chunk_id", "article_id", "url"} & set(scored)


def test_shape_chunk_hybrid_carries_score_and_no_distance(fake_obj, chunk_props):
    shaped = retrieval.shape_chunk(fake_obj(chunk_props(), score=0.87), retrieval.HYBRID)

    assert shaped["strategy"] == "hybrid"
    assert shaped["score"] == 0.87
    assert "distance" not in shaped
