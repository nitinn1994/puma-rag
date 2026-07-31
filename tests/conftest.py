"""Offline fixture access for all tests."""
from __future__ import annotations

import json

import pytest
from bs4 import BeautifulSoup

from puma_rag.sources.base import fixture_path


def _read(source: str, slug: str) -> str:
    path = fixture_path(source, slug)
    if not path.exists():
        raise FileNotFoundError(
            f"missing fixture {path.name} - run scripts/capture_fixtures.py"
        )
    return path.read_text(encoding="utf-8")


@pytest.fixture
def catchup_payload():
    """Parsed WP REST response for a catchup slug."""
    def _load(slug: str) -> dict:
        return json.loads(_read("catchup", slug))[0]
    return _load


@pytest.fixture
def eu_payload():
    """Raw HTML for an eu.puma.com slug."""
    def _load(slug: str) -> str:
        return _read("eu_puma", slug)
    return _load


@pytest.fixture
def catchup_soup(catchup_payload):
    """Content root for a catchup post."""
    def _load(slug: str) -> BeautifulSoup:
        return BeautifulSoup(catchup_payload(slug)["content"]["rendered"], "lxml")
    return _load


ALL_SLUGS = {
    "eu_puma": [
        "football-boots-2026-tournament",
        "how-to-deal-with-stinky-shoes",
        "five-little-known-laundry-donts",
        "how-to-clean-your-gym-bag",
    ],
    "catchup": [
        "race-day-ready-get-your-hyrox-style-right",
        "trail-vs-road-the-running-gear-you-really-need",
        "it-always-comes-back",
        "keeping-a-low-profile-slim-sneakers-are-back",
        "you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster",
        "gear-dos-donts-for-your-first-hyrox",
        "ways-to-wear-the-h-street-ballet",
        "a-shoe-that-outlasts-trends",
        "how-to-take-proper-care-of-your-activewear",
        "how-the-first-ever-hyrox-specific-shoe-came-to-life",
    ],
}
