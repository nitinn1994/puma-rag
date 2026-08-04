from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.jsonl import read_articles, read_chunks, write_jsonl
from puma_rag.sources.catchup import parse_catchup


def test_articles_round_trip(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    path = tmp_path / "articles.jsonl"
    write_jsonl(path, [article])
    assert read_articles(path)[0] == article


def test_chunks_round_trip(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    chunks = build_chunks(article)
    path = tmp_path / "chunks.jsonl"
    write_jsonl(path, chunks)
    assert read_chunks(path) == chunks


def test_one_json_object_per_line(tmp_path, catchup_payload):
    article = enrich(parse_catchup(catchup_payload("it-always-comes-back")))
    path = tmp_path / "a.jsonl"
    write_jsonl(path, [article, article])
    assert len(path.read_text().strip().splitlines()) == 2
