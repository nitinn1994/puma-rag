import json
from datetime import datetime, timezone
from pathlib import Path

from puma_rag.cli import main, scrape
from puma_rag.sources.base import fixture_path, resolve_source

FIXED = datetime(2026, 7, 31, tzinfo=timezone.utc)


def fixture_fetcher(url: str) -> str:
    """Serve committed fixtures instead of the network."""
    if "wp-json" in url:
        slug = url.split("slug=")[1].split("&")[0]
        return fixture_path("catchup", slug).read_text(encoding="utf-8")
    source, slug = resolve_source(url)
    return fixture_path(source, slug).read_text(encoding="utf-8")


REPO_ROOT = Path(__file__).resolve().parents[1]
ALL_URLS = [
    line.strip()
    for line in (REPO_ROOT / "urls.txt").read_text(encoding="utf-8").splitlines()
    if line.strip()
]


def test_scrape_produces_all_fourteen_articles(tmp_path):
    articles, chunks, failures = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert len(articles) == 14
    assert failures == []
    assert len(chunks) > 40


def test_scrape_writes_both_jsonl_files(tmp_path):
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)
    for name in ("articles.jsonl", "chunks.jsonl"):
        assert (tmp_path / name).exists()
    lines = (tmp_path / "articles.jsonl").read_text().strip().splitlines()
    assert len(lines) == 14
    assert json.loads(lines[0])["article_id"]


def test_scrape_output_is_byte_identical_across_runs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    scrape(ALL_URLS, a, fetcher=fixture_fetcher, now=FIXED)
    scrape(ALL_URLS, b, fetcher=fixture_fetcher, now=FIXED)
    assert (a / "chunks.jsonl").read_bytes() == (b / "chunks.jsonl").read_bytes()


def test_a_failing_url_does_not_abort_the_run(tmp_path):
    from puma_rag.http_client import FetchError

    def flaky(url):
        if "gym-bag" in url:
            raise FetchError("boom")
        return fixture_fetcher(url)

    articles, _, failures = scrape(ALL_URLS, tmp_path, fetcher=flaky, now=FIXED)
    assert len(articles) == 13
    assert len(failures) == 1


def test_scraped_corpus_passes_validation(tmp_path):
    from puma_rag.validate import validate
    articles, chunks, _ = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert validate(articles, chunks) == []


def test_all_five_content_types_present_in_the_corpus(tmp_path):
    articles, _, _ = scrape(
        ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED
    )
    assert {a.content_type for a in articles} == {
        "care_guide", "buying_guide", "product_tech", "styling", "heritage",
    }


def test_validate_command_returns_zero_on_good_corpus(tmp_path):
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)
    assert main(["validate", "--data-dir", str(tmp_path)]) == 0


def test_validate_command_returns_one_when_a_chunk_is_orphaned(tmp_path):
    from puma_rag.jsonl import read_chunks, write_jsonl
    scrape(ALL_URLS, tmp_path, fetcher=fixture_fetcher, now=FIXED)

    chunks = read_chunks(tmp_path / "chunks.jsonl")
    chunks[0] = chunks[0].model_copy(update={"article_id": "catchup:ghost"})
    write_jsonl(tmp_path / "chunks.jsonl", chunks)

    assert main(["validate", "--data-dir", str(tmp_path)]) == 1
