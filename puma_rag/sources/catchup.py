"""WordPress REST adapter for puma-catchup.com.

Uses the REST API rather than HTML scraping: categories, ISO dates, excerpt,
view count and the featured flag all arrive as clean JSON. Only
`content.rendered` is parsed, for body text and related links.
"""
from __future__ import annotations

import html
import re
from datetime import datetime, timezone

from bs4 import BeautifulSoup

from puma_rag.schema import ParsedArticle
from puma_rag.sectioning import extract_sections
from puma_rag.sources.base import CATCHUP_API

# Only these four of the 14 registered categories are in use.
CATEGORY_NAMES = {18: "Sports", 3: "Sportstyle", 6: "Corporate", 1091: "Our Legacy"}

WORDS_PER_MINUTE = 200

_AUTHOR_RE = re.compile(
    r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+) is a freelance (?:journalist|writer)"
)
_SOCIAL = ("facebook.com", "linkedin.com", "twitter.com", "pinterest.com",
           "instagram.com", "x.com")

# content.rendered is a full page fragment, not just article prose (see
# Task 4 findings). These three blocks are page chrome that contaminate
# both word counts and taxonomy extraction if left in:
#   .breadcrumb            - "Home / Sports / ..." nav trail
#   .rowPostHeader          - duplicate H1, standfirst, publish date, share icons
#   .rowArticleTeaserSingle - a promo card for a DIFFERENT article
# sectioning.py stays source-agnostic; stripping chrome is this adapter's job.
CHROME_SELECTORS = (".breadcrumb", ".rowPostHeader", ".rowArticleTeaserSingle")


def api_url(slug: str) -> str:
    """REST endpoint for one post, with author and term data embedded."""
    return f"{CATCHUP_API}?slug={slug}&_embed=author,wp:term"


def _clean(raw: str) -> str:
    """Strip tags and unescape entities from a WordPress rendered field."""
    return html.unescape(
        BeautifulSoup(raw or "", "lxml").get_text(" ", strip=True)
    ).replace("\xa0", " ").strip()


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


def _related_urls(soup: BeautifulSoup) -> list[str]:
    """In-body links to other catchup articles, excluding category and social.

    Must be called BEFORE the chrome blocks are decomposed: the
    `.rowArticleTeaserSingle` promo card (destined for removal, since it
    promotes an unrelated article) is also where some genuine related-article
    links live -- e.g. gear-dos-donts-for-your-first-hyrox links to
    race-day-ready-get-your-hyrox-style-right only from inside that card.
    Decomposing first would silently drop those links.
    """
    out: list[str] = []
    for anchor in soup.find_all("a", href=True):
        href = anchor["href"]
        if not href.startswith("http"):
            continue
        if "puma-catchup.com" not in href or "/category/" in href:
            continue
        if any(s in href for s in _SOCIAL):
            continue
        if href.rstrip("/").endswith("puma-catchup.com"):
            continue
        if href not in out:
            out.append(href)
    return out


def _author(text: str) -> str | None:
    match = _AUTHOR_RE.search(text)
    return match.group(1) if match else None


def parse_catchup(payload: dict) -> ParsedArticle:
    """Convert one WP REST post object into a ParsedArticle."""
    slug = payload["slug"]
    soup = BeautifulSoup(payload["content"]["rendered"], "lxml")

    # Collect related_urls before stripping chrome -- see _related_urls
    # docstring for why the ordering matters.
    related_urls = _related_urls(soup)

    for selector in CHROME_SELECTORS:
        for node in soup.select(selector):
            node.decompose()  # page chrome, not article content

    body_text = soup.get_text(" ", strip=True)
    title = _clean(payload["title"]["rendered"])
    word_count = len(body_text.split())
    meta = payload.get("meta") or {}

    return ParsedArticle(
        article_id=f"catchup:{slug}",
        url=payload["link"],
        slug=slug,
        source="catchup",
        locale="en",
        title=title,
        title_clean=title,
        excerpt=_clean(payload.get("excerpt", {}).get("rendered", "")),
        site_categories=[
            CATEGORY_NAMES[c] for c in payload.get("categories", [])
            if c in CATEGORY_NAMES
        ],
        author=_author(body_text),
        published_at=_parse_date(payload.get("date_gmt")),
        modified_at=_parse_date(payload.get("modified_gmt")),
        read_time_min=max(1, round(word_count / WORDS_PER_MINUTE)),
        hero_image=None,
        product_links=[],  # catchup bodies never link products
        related_urls=related_urls,
        view_count=meta.get("EasyPostViewCounter"),
        is_featured=bool(meta.get("is_featured_article")),
        body_text=body_text,
        sections=extract_sections(soup, title),
    )
