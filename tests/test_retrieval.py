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


# --- compare_results ---------------------------------------------------
#
# compare_results is positional only: it must not read `distance` or `score`,
# since those are not comparable across strategies. Every test below passes
# dicts carrying only `chunk_id` to prove that.

def _rows(*chunk_ids):
    return [{"chunk_id": cid} for cid in chunk_ids]


def test_compare_results_identical_lists_agree_fully():
    semantic = _rows("a", "b", "c")
    hybrid = _rows("a", "b", "c")

    result = retrieval.compare_results(semantic, hybrid)

    assert result["jaccard"] == 1.0
    assert result["top1_agreement"] is True
    assert result["overlap_count"] == 3
    assert result["only_semantic"] == []
    assert result["only_hybrid"] == []
    for row in result["rank_changes"]:
        assert row["delta"] == 0


def test_compare_results_disjoint_lists_have_no_overlap():
    semantic = _rows("a", "b")
    hybrid = _rows("c", "d")

    result = retrieval.compare_results(semantic, hybrid)

    assert result["jaccard"] == 0.0
    assert result["overlap_count"] == 0
    assert result["top1_agreement"] is False
    assert sorted(result["only_semantic"]) == ["a", "b"]
    assert sorted(result["only_hybrid"]) == ["c", "d"]
    assert result["rank_changes"] == []


def test_compare_results_reports_rank_delta_for_partial_overlap():
    semantic = _rows("x0", "x1", "x2", "x3", "x4", "x5", "shared")
    hybrid = _rows("shared", "y1", "y2")

    result = retrieval.compare_results(semantic, hybrid)

    changes = {row["chunk_id"]: row for row in result["rank_changes"]}
    assert changes["shared"]["semantic_rank"] == 7
    assert changes["shared"]["hybrid_rank"] == 1
    assert changes["shared"]["delta"] == -6
    assert result["top1_agreement"] is False


def test_compare_results_both_lists_empty_has_no_division_error():
    result = retrieval.compare_results([], [])

    assert result["jaccard"] == 0.0
    assert result["top1_agreement"] is False
    assert result["overlap_count"] == 0
    assert result["only_semantic"] == []
    assert result["only_hybrid"] == []
    assert result["rank_changes"] == []


def test_compare_results_one_list_empty():
    semantic = _rows("a", "b")
    hybrid: list[dict] = []

    result = retrieval.compare_results(semantic, hybrid)

    assert result["jaccard"] == 0.0
    assert result["overlap_count"] == 0
    assert result["top1_agreement"] is False
    assert sorted(result["only_semantic"]) == ["a", "b"]
    assert result["only_hybrid"] == []
    assert result["rank_changes"] == []


def test_compare_results_does_not_read_distance_or_score():
    """Only chunk_id is present - reading distance/score would KeyError."""
    semantic = [{"chunk_id": "a"}]
    hybrid = [{"chunk_id": "a"}]

    result = retrieval.compare_results(semantic, hybrid)

    assert result["top1_agreement"] is True
