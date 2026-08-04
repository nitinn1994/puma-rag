"""Marked `live`; excluded from the default run by pyproject addopts.

Run explicitly to catch upstream markup changes:
    python3 -m pytest tests/test_live_smoke.py -m live -v
"""
import pytest

from puma_rag.enrich import enrich
from puma_rag.http_client import fetch
from puma_rag.sources.catchup import api_url, parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma

pytestmark = pytest.mark.live


def test_catchup_rest_api_still_returns_expected_shape():
    import json
    slug = "it-always-comes-back"
    payload = json.loads(fetch(api_url(slug)))
    assert payload, "REST API returned no post for a known slug"
    article = enrich(parse_catchup(payload[0]))
    assert article.content_type == "product_tech"
    assert article.site_categories == ["Sports"]
    assert article.word_count > 300


def test_eu_puma_article_markup_still_parses():
    url = "https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag"
    article = enrich(parse_eu_puma(fetch(url), url))
    assert article.series == "RE:HACKS"
    assert article.content_type == "care_guide"
    assert article.word_count > 300
    assert article.hero_image and article.published_at
