"""HTML + JSON-LD adapter for eu.puma.com/de/en/articles.

The page is server-rendered but `__NEXT_DATA__.pageProps` is empty, so there
is no structured payload to read. CSS classes are build-hashed (`tw-ou8532`)
and must never be used as selectors - anchor on tag structure and JSON-LD.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from bs4 import BeautifulSoup, NavigableString, Tag

from puma_rag.schema import ParsedArticle
from puma_rag.sectioning import extract_sections

_READ_TIME_RE = re.compile(r"(\d+)\s*MIN READ", re.I)
_SERIES_PREFIX_RE = re.compile(r"^RE:HACKS\s*", re.I)

# Three of the four eu.puma.com RE:HACKS/care articles mark their per-item
# pseudo-headings ("TIP N:", "Laundry Mistake #N:") without any real
# <h2>/<h3> tag. Without promoting these to synthetic headings before
# calling extract_sections, each such article collapses into one giant
# section (up to ~980 words), defeating the "one chunk per TIP/mistake"
# chunking design that the care_guide content type centers on.
_TIP_RE = re.compile(r"^(TIP|Tip)\s*\d+\s*:", re.I)
_MISTAKE_RE = re.compile(r"^Laundry Mistake #\d+:", re.I)

# eu.puma.com renders page chrome *inside* <article>, which catchup's
# adapter strips from its own content root (see CHROME_SELECTORS there) but
# this one did not. Two blocks contaminate every eu_puma article:
#   the <h1>            - the title, folded verbatim into the intro section
#   the "N MIN READ" badge - a clock icon plus a read-time label
# Left in, they inflate body_text/word_count/content_hash and dilute the
# intro chunk's embedding, and they make those three fields mean
# "chrome-stripped prose" for catchup but "everything inside <article>" here.
_READ_TIME_BADGE_RE = re.compile(r"\d+\s*MIN READ", re.I)


def _promote_strong_tips(soup: BeautifulSoup, article: Tag) -> None:
    """Promote a <p> whose text begins with <strong>TIP N: ...</strong> to a
    synthetic <h2>. stinky-shoes and gym-bag mark their tips this way instead
    of using real heading tags."""
    for p in list(article.find_all("p")):
        strong = p.find("strong")
        if strong is None:
            continue
        first_text = p.get_text(" ", strip=True)
        strong_text = strong.get_text(" ", strip=True)
        if not first_text.startswith(strong_text) or not _TIP_RE.match(strong_text):
            continue
        heading = soup.new_tag("h2")
        heading.string = strong_text
        p.insert_before(heading)
        strong.decompose()


def _promote_br_separated_headings(
    soup: BeautifulSoup, article: Tag, pattern: re.Pattern[str]
) -> None:
    """Split a <p> whose <br>-separated segments include one matching `pattern`
    into synthetic <h2>/<p> siblings. laundry-donts has no heading markup at
    all - "Laundry Mistake #N:" is plain text between <br><br> pairs."""
    for p in list(article.find_all("p")):
        segments, current = [], []
        for child in list(p.children):
            if getattr(child, "name", None) == "br":
                segments.append(current)
                current = []
            else:
                current.append(child)
        segments.append(current)

        text_segments = []
        for seg in segments:
            text = "".join(
                str(c) if isinstance(c, NavigableString) else c.get_text()
                for c in seg
            ).strip()
            if text:
                text_segments.append(text)

        if not any(pattern.match(t) for t in text_segments):
            continue  # this <p> doesn't contain the pattern; leave it alone

        anchor = p
        for text in text_segments:
            if pattern.match(text):
                new_tag = soup.new_tag("h2")
                new_tag.string = text
            else:
                new_tag = soup.new_tag("p")
                new_tag.append(text)
            anchor.insert_after(new_tag)
            anchor = new_tag
        p.decompose()


def _strip_chrome(article: Tag, heading: Tag | None) -> None:
    """Remove the <h1> and the "N MIN READ" badge from the content root.

    Mirrors catchup.py's `.decompose()` pass rather than post-processing the
    extracted string, so `body_text` and `extract_sections` see the same
    tree. Callers MUST have read the title off `heading` and the read time
    off the full article text before calling this.

    Only elements whose *entire* text is the badge are removed, so the
    surrounding wrapper (which also carries the series eyebrow label) is
    left alone. The loop repeats because the badge is nested - a <span>
    inside one or more <div>s that each match - and decomposing the
    outermost takes the rest with it.
    """
    if heading is not None:
        heading.decompose()

    while True:
        for node in article.find_all(True):
            if _READ_TIME_BADGE_RE.fullmatch(node.get_text(" ", strip=True)):
                node.decompose()
                break
        else:
            return


def _json_ld(soup: BeautifulSoup) -> dict:
    """First schema.org Article block, or {} if absent or unparseable."""
    for script in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(script.string or "")
        except (json.JSONDecodeError, TypeError):
            continue
        for obj in data if isinstance(data, list) else [data]:
            if isinstance(obj, dict) and obj.get("@type") == "Article":
                return obj
    return {}


def _parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(
        timezone.utc
    )


def _meta(soup: BeautifulSoup, name: str) -> str:
    tag = soup.find("meta", attrs={"name": name}) or soup.find(
        "meta", attrs={"property": name}
    )
    return (tag.get("content") or "").strip() if tag else ""


def _first_image(ld: dict) -> str | None:
    images = ld.get("image")
    if isinstance(images, list):
        return images[0] if images else None
    return images if isinstance(images, str) else None


def parse_eu_puma(html_text: str, url: str) -> ParsedArticle:
    """Convert one eu.puma.com article page into a ParsedArticle."""
    soup = BeautifulSoup(html_text, "lxml")
    article = soup.find("article")
    if article is None:
        raise ValueError(f"no <article> element found: {url}")

    # Normalize eu.puma.com-specific pseudo-heading markup into real <h2>
    # tags before sectioning. extract_sections is source-agnostic and must
    # not know about this; see the docstrings above for what each fixes.
    _promote_strong_tips(soup, article)
    _promote_br_separated_headings(soup, article, _MISTAKE_RE)

    path = urlparse(url).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1]
    parts = [p for p in path.split("/") if p]
    locale = "/".join(parts[:2]) if len(parts) >= 2 else "en"

    ld = _json_ld(soup)
    heading = article.find("h1")
    title = (
        heading.get_text(" ", strip=True)
        if heading
        else ld.get("headline", "")
    )

    # read_time lives in the badge and the title in the <h1>, both of which
    # _strip_chrome is about to remove; read them first. product_links are
    # collected first too, for the same ordering discipline catchup applies
    # to its related_urls.
    read_time = _READ_TIME_RE.search(article.get_text(" ", strip=True))

    product_links = []
    for anchor in article.find_all("a", href=True):
        href = anchor["href"]
        if "go.puma.com" in href and href not in product_links:
            product_links.append(href)

    _strip_chrome(article, heading)
    article_text = article.get_text(" ", strip=True)

    # The "Related Articles" widget is NOT inside <article> - it is a
    # <section> that is <article>'s next sibling (its own heading reads
    # "Related Articles" in every fixture that has one). Scanning inside
    # <article> alone (as a naive port of the plan's sketch would) finds
    # zero related links; buying-guide pages like football-boots-2026 have
    # no such sibling section at all, which correctly yields no related_urls.
    related_urls: list[str] = []
    related_section = article.find_next_sibling("section")
    if related_section is not None:
        for anchor in related_section.find_all("a", href=True):
            href = anchor["href"]
            if "/articles/" not in href or slug in href:
                continue
            absolute = (
                href if href.startswith("http") else f"https://eu.puma.com{href}"
            )
            if absolute not in related_urls:
                related_urls.append(absolute)

    return ParsedArticle(
        article_id=f"eu_puma:{slug}",
        url=url,
        slug=slug,
        source="eu_puma",
        locale=locale,
        title=title,
        title_clean=_SERIES_PREFIX_RE.sub("", title).strip(),
        excerpt=_meta(soup, "description"),
        site_categories=[],  # eu.puma.com publishes no taxonomy
        author=None,
        published_at=_parse_date(ld.get("datePublished")),
        modified_at=_parse_date(ld.get("dateModified")),
        read_time_min=int(read_time.group(1)) if read_time else None,
        hero_image=_first_image(ld),
        product_links=product_links,
        related_urls=related_urls,
        view_count=None,
        is_featured=False,
        body_text=article_text,
        sections=extract_sections(article, title),
    )
