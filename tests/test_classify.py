import pytest

from puma_rag.sources.catchup import parse_catchup
from puma_rag.sources.eu_puma import parse_eu_puma
from puma_rag.taxonomy.classify import classify_content_type, detect_series
from puma_rag.taxonomy.extract import extract_entities

EU_URL = "https://eu.puma.com/de/en/articles/{}"

EXPECTED = {
    # care_guide
    "how-to-deal-with-stinky-shoes": "care_guide",
    "five-little-known-laundry-donts": "care_guide",
    "how-to-clean-your-gym-bag": "care_guide",
    "how-to-take-proper-care-of-your-activewear": "care_guide",
    # buying_guide
    "football-boots-2026-tournament": "buying_guide",
    "trail-vs-road-the-running-gear-you-really-need": "buying_guide",
    "gear-dos-donts-for-your-first-hyrox": "buying_guide",
    # product_tech
    "it-always-comes-back": "product_tech",
    "you-just-feel-it-how-puma-uses-nitro-with-carbon-to-make-athletes-faster": "product_tech",
    "how-the-first-ever-hyrox-specific-shoe-came-to-life": "product_tech",
    # styling
    "race-day-ready-get-your-hyrox-style-right": "styling",
    "ways-to-wear-the-h-street-ballet": "styling",
    "keeping-a-low-profile-slim-sneakers-are-back": "styling",
    # heritage
    "a-shoe-that-outlasts-trends": "heritage",
}

EU_SLUGS = {
    "how-to-deal-with-stinky-shoes", "five-little-known-laundry-donts",
    "how-to-clean-your-gym-bag", "football-boots-2026-tournament",
}


@pytest.fixture
def load(catchup_payload, eu_payload):
    def _load(slug):
        if slug in EU_SLUGS:
            return parse_eu_puma(eu_payload(slug), EU_URL.format(slug))
        return parse_catchup(catchup_payload(slug))
    return _load


@pytest.mark.parametrize("slug,expected", sorted(EXPECTED.items()))
def test_all_fourteen_articles_classify_correctly(load, slug, expected):
    article = load(slug)
    techs = extract_entities(article.body_text)["technologies"]
    assert classify_content_type(article, techs) == expected


def test_rehacks_series_detected_on_eu_articles(load):
    assert detect_series(load("how-to-clean-your-gym-bag")) == "RE:HACKS"


def test_showtime_pack_series_detected(load):
    assert detect_series(load("football-boots-2026-tournament")) == "Showtime Pack"


def test_series_is_none_when_absent(load):
    assert detect_series(load("it-always-comes-back")) is None


def test_gear_rule_catches_catchup_buying_guides_with_no_product_links(load):
    # These have no FAQ block and no product links (catchup never links
    # products). Without the GEAR pattern they fall through to STYLE on the
    # word "wear" and misclassify as styling.
    for slug in ("trail-vs-road-the-running-gear-you-really-need",
                 "gear-dos-donts-for-your-first-hyrox"):
        article = load(slug)
        assert article.product_links == []
        techs = extract_entities(article.body_text)["technologies"]
        assert classify_content_type(article, techs) == "buying_guide"


def test_dual_category_article_classifies_as_heritage(load):
    article = load("a-shoe-that-outlasts-trends")
    assert sorted(article.site_categories) == ["Our Legacy", "Sportstyle"]
    assert classify_content_type(article, []) == "heritage"


def test_product_tech_needs_a_technology_tag_as_well_as_the_lexicon(load):
    # The design spec requires "technologies non-empty AND innovation
    # lexicon". The shipped code dropped the first half, which made the
    # `technologies` parameter dead: every caller passed real tags but
    # nothing read them, so the lexicon alone ("developed", "testing",
    # "lab") could claim any article as a technology story.
    article = load("it-always-comes-back").model_copy(
        update={
            "title": "zzz",
            "body_text": "this was developed over many months",
            "site_categories": [],
            "sections": [],
            "product_links": [],
        }
    )
    assert classify_content_type(article, []) != "product_tech"
    assert classify_content_type(article, ["NITRO"]) == "product_tech"


def test_returns_a_value_from_the_enum_for_unclassifiable_input(load):
    from puma_rag.schema import CONTENT_TYPES
    article = load("it-always-comes-back").model_copy(
        update={"title": "zzz", "body_text": "zzz", "site_categories": []}
    )
    assert classify_content_type(article, []) in CONTENT_TYPES
