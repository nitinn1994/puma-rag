import pytest

from puma_rag.sources.base import resolve_source


@pytest.mark.parametrize("url,expected", [
    ("https://eu.puma.com/de/en/articles/how-to-clean-your-gym-bag",
     ("eu_puma", "how-to-clean-your-gym-bag")),
    ("https://www.puma-catchup.com/sports/it-always-comes-back/",
     ("catchup", "it-always-comes-back")),
    # trailing slash is optional on catchup
    ("https://www.puma-catchup.com/sportstyle/a-shoe-that-outlasts-trends",
     ("catchup", "a-shoe-that-outlasts-trends")),
])
def test_resolve_source_extracts_source_and_slug(url, expected):
    assert resolve_source(url) == expected


def test_resolve_source_rejects_unknown_host():
    with pytest.raises(ValueError, match="unsupported"):
        resolve_source("https://example.com/foo")
