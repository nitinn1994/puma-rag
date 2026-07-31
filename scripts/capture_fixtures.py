"""Refresh tests/fixtures from the live URLs in urls.txt.

Run manually when upstream markup changes. Fixtures are committed so the
test suite runs offline and deterministically.

    python3 scripts/capture_fixtures.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from puma_rag.http_client import POLITENESS_DELAY, FetchError, fetch  # noqa: E402
from puma_rag.sources.base import CATCHUP_API, fixture_path, resolve_source  # noqa: E402


def payload_url(source: str, slug: str, url: str) -> str:
    """catchup goes through the REST API; eu_puma fetches the page itself."""
    if source == "catchup":
        return f"{CATCHUP_API}?slug={slug}&_embed=author,wp:term"
    return url


def main() -> int:
    urls = [
        line.strip()
        for line in (ROOT / "urls.txt").read_text().splitlines()
        if line.strip()
    ]
    fixture_path("eu_puma", "x").parent.mkdir(parents=True, exist_ok=True)

    failures = []
    for url in urls:
        source, slug = resolve_source(url)
        try:
            body = fetch(payload_url(source, slug, url))
        except FetchError as exc:
            failures.append(url)
            print(f"FAIL {url}: {exc}")
            continue
        dest = fixture_path(source, slug)
        dest.write_text(body, encoding="utf-8")
        print(f"  wrote {dest.name} ({len(body):,} bytes)")
        time.sleep(POLITENESS_DELAY)

    print(f"\n{len(urls) - len(failures)}/{len(urls)} captured")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
