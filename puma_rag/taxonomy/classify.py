"""Deterministic content_type and series classification.

Rules are ordered; first match wins. Verified 14/14 against the corpus.
Note: this verification must be run against chrome-stripped article text -
an earlier check against contaminated text (before adapter chrome-stripping
was fixed) produced a false pass that later broke on clean data.
"""
from __future__ import annotations

import re

from puma_rag.schema import ParsedArticle

CARE = re.compile(
    r"\b(wash|laundry|clean|smell|odou?r|stain|care for|caring"
    r"|proper care|care of)\b",
    re.I,
)
GEAR = re.compile(
    r"(gear you|gear do|do.s & don|dos & don"
    r"|what (?:kit|gear|you) (?:do you )?(?:really )?need"
    r"|which .{0,30}(?:should i|to) choose|best for|vs\.|versus"
    r"|how to build your kit|what to look for)",
    re.I,
)
INNOV = re.compile(
    r"\b(how .{0,20}is made|developed|development|engineer|prototyp"
    r"|testing|innovation|lab|R&D)\b",
    re.I,
)
STYLE = re.compile(
    r"\b(style it|ways to (?:wear|style)|outfit|lookbook|how to wear"
    r"|trend|aesthetic|wardrobe)\b",
    re.I,
)
HERITAGE_YEAR = re.compile(r"\b(19[0-8]\d)\b")
FAQ = re.compile(r"frequently asked", re.I)

SERIES_MARKERS = (("RE:HACKS", "RE:HACKS"), ("Showtime pack", "Showtime Pack"))


def detect_series(article: ParsedArticle) -> str | None:
    """The editorial series an article belongs to, if any."""
    blob = f"{article.title} {article.body_text}"
    for marker, canonical in SERIES_MARKERS:
        if re.search(re.escape(marker), blob, re.I):
            return canonical
    return None


def classify_content_type(
    article: ParsedArticle, technologies: list[str]
) -> str:
    """Assign one of the five content types. First matching rule wins."""
    title, body = article.title, article.body_text
    blob = f"{title} {body}"

    # 1. RE:HACKS is always product care, on either domain.
    if detect_series(article) == "RE:HACKS":
        return "care_guide"

    # 2. Care intent announced in the title.
    if CARE.search(title):
        return "care_guide"

    # 3. Gear recommendation. The GEAR pattern is load-bearing: catchup
    #    bodies never link products and these posts have no FAQ block.
    if (
        any(FAQ.search(s.heading) for s in article.sections)
        or article.product_links
        or GEAR.search(blob)
    ):
        return "buying_guide"

    # 4. Brand heritage.
    if "Our Legacy" in article.site_categories or len(
        HERITAGE_YEAR.findall(body)
    ) >= 3:
        return "heritage"

    # 5. Product technology story. Both halves are required by the design
    #    spec: the innovation lexicon alone ("testing", "developed", "lab")
    #    fires on plenty of non-technology prose, so an actual technology
    #    tag must corroborate it.
    if technologies and INNOV.search(body):
        return "product_tech"

    # 6. Styling and trends.
    if STYLE.search(blob):
        return "styling"

    # 7. Fall back on the site's own category.
    return "product_tech" if "Sports" in article.site_categories else "styling"
