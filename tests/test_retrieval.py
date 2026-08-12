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
