"""Dictionary-based entity extraction.

Deterministic, offline and auditable. Brand vocabularies are closed sets, so
matching beats inference here - and it is reproducible across runs.
"""
from __future__ import annotations

import re

from puma_rag.taxonomy.vocabulary import (
    CASE_SENSITIVE_TOKENS,
    FRANCHISES,
    PEOPLE,
    SPORTS,
    TECHNOLOGIES,
)


def _compile(alias: str) -> re.Pattern[str]:
    """Build the match pattern for one alias.

    Ambiguous uppercase tokens (FUTURE, ULTRA, KING) match case-sensitively
    with letter guards on both sides. The trailing guard must be
    `(?![A-Za-z])`: the looser `(?![a-z])` still matches ULTRA inside
    ULTRAWEAVE, silently tagging a technology as a franchise.
    """
    if alias in CASE_SENSITIVE_TOKENS:
        return re.compile(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])")
    return re.compile(
        rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", re.IGNORECASE
    )


def _match_group(text: str, vocabulary: dict[str, list[str]]) -> list[str]:
    """Canonical values whose any alias appears in `text`.

    Aliases are tried longest-first so `NITROFOAM` is consumed before `NITRO`
    can match its prefix.
    """
    found: set[str] = set()
    for canonical, aliases in vocabulary.items():
        for alias in sorted(aliases, key=len, reverse=True):
            if _compile(alias).search(text):
                found.add(canonical)
                break
    return sorted(found)


def extract_entities(text: str) -> dict[str, list[str]]:
    """Extract all four entity axes from article text."""
    if not text:
        return {"franchises": [], "technologies": [], "sports": [], "people": []}

    technologies = _match_group(text, TECHNOLOGIES)

    # Technologies win ties: strip their surface forms before matching
    # franchises so ULTRAWEAVE cannot contribute an ULTRA franchise tag.
    masked = text
    for canonical in technologies:
        for alias in TECHNOLOGIES[canonical]:
            masked = _compile(alias).sub(" ", masked)

    return {
        "franchises": _match_group(masked, FRANCHISES),
        "technologies": technologies,
        "sports": _match_group(text, SPORTS),
        "people": _match_group(text, PEOPLE),
    }
