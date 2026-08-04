"""Command line entry points: scrape, validate, load."""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from puma_rag.chunking import build_chunks
from puma_rag.enrich import enrich
from puma_rag.http_client import POLITENESS_DELAY, FetchError, fetch
from puma_rag.jsonl import read_articles, read_chunks, write_jsonl
from puma_rag.schema import Chunk, EnrichedArticle
from puma_rag.sources.base import resolve_source
from puma_rag.sources.catchup import api_url, parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma
from puma_rag.validate import validate

log = logging.getLogger("puma_rag")

DEFAULT_DATA_DIR = Path("data")
DEFAULT_URLS = Path("urls.txt")


def _parse_one(url: str, fetcher: Callable[[str], str]) -> EnrichedArticle:
    source, slug = resolve_source(url)
    if source == "catchup":
        payload = json.loads(fetcher(api_url(slug)))
        if not payload:
            raise ValueError(f"no post returned for slug {slug!r}")
        return enrich(parse_catchup(payload[0]))
    return enrich(parse_eu_puma(fetcher(url), url))


def scrape(
    urls: list[str],
    out_dir: str | Path,
    *,
    fetcher: Callable[[str], str] = fetch,
    now: datetime | None = None,
    delay: float = 0.0,
) -> tuple[list[EnrichedArticle], list[Chunk], list[str]]:
    """Fetch, parse, enrich and chunk every URL; write both JSONL files.

    A URL that fails is recorded and skipped - one dead URL must not abort
    the run.
    """
    out_dir = Path(out_dir)
    articles: list[EnrichedArticle] = []
    chunks: list[Chunk] = []
    failures: list[str] = []

    for url in urls:
        try:
            article = _parse_one(url, fetcher)
        except (FetchError, ValueError, KeyError) as exc:
            log.error("skipping %s: %s", url, exc)
            failures.append(url)
            continue
        if now is not None:
            article = article.model_copy(update={"scraped_at": now})
        articles.append(article)
        chunks.extend(build_chunks(article))
        log.info("%s -> %s", article.article_id, article.content_type)
        if delay:
            time.sleep(delay)

    write_jsonl(out_dir / "articles.jsonl", articles)
    write_jsonl(out_dir / "chunks.jsonl", chunks)
    return articles, chunks, failures


def _cmd_scrape(args) -> int:
    urls = [
        line.strip()
        for line in Path(args.urls).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    articles, chunks, failures = scrape(
        urls, args.data_dir, delay=POLITENESS_DELAY
    )
    print(f"{len(articles)}/{len(urls)} articles, {len(chunks)} chunks")
    for url in failures:
        print(f"  FAILED {url}")
    return 1 if failures else 0


def _cmd_validate(args) -> int:
    data_dir = Path(args.data_dir)
    problems = validate(
        read_articles(data_dir / "articles.jsonl"),
        read_chunks(data_dir / "chunks.jsonl"),
    )
    for problem in problems:
        print(f"  {problem}")
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


def _cmd_load(args) -> int:
    import weaviate

    from puma_rag.weaviate_loader import create_collections, load

    data_dir = Path(args.data_dir)
    articles = read_articles(data_dir / "articles.jsonl")
    chunks = read_chunks(data_dir / "chunks.jsonl")

    problems = validate(articles, chunks)
    if problems:
        print(f"refusing to load: {len(problems)} validation problem(s)")
        for problem in problems[:10]:
            print(f"  {problem}")
        return 1

    with weaviate.connect_to_local(host=os.environ.get("WEAVIATE_HOST", "localhost")) as client:
        create_collections(client)
        counts = load(client, articles, chunks)
    print(f"loaded {counts['articles']} articles, {counts['chunks']} chunks")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="puma-rag")
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scrape = sub.add_parser("scrape", help="fetch and write JSONL")
    p_scrape.add_argument("--urls", default=str(DEFAULT_URLS))
    p_scrape.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_scrape.set_defaults(func=_cmd_scrape)

    p_validate = sub.add_parser("validate", help="check the JSONL corpus")
    p_validate.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_validate.set_defaults(func=_cmd_validate)

    p_load = sub.add_parser("load", help="ingest JSONL into Weaviate")
    p_load.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    p_load.set_defaults(func=_cmd_load)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(message)s",
    )
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
