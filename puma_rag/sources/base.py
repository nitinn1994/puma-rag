"""Source resolution shared by both adapters."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

CATCHUP_API = "https://www.puma-catchup.com/wp-json/wp/v2/posts"
FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures"

_EXTENSION = {"eu_puma": "html", "catchup": "json"}


def resolve_source(url: str) -> tuple[str, str]:
    """Map a URL to (source, slug). Raises ValueError for unsupported hosts."""
    host = urlparse(url).netloc.lower().removeprefix("www.")
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    if host == "eu.puma.com":
        return "eu_puma", slug
    if host == "puma-catchup.com":
        return "catchup", slug
    raise ValueError(f"unsupported host: {host}")


def fixture_path(source: str, slug: str) -> Path:
    """Location of the committed raw payload for this article."""
    return FIXTURE_DIR / f"{source}__{slug}.{_EXTENSION[source]}"
