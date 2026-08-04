import pytest

from puma_rag.sources.eu_puma import parse_eu_puma
from tests.conftest import ALL_SLUGS

URL = "https://eu.puma.com/de/en/articles/{}"


def _parse(eu_payload, slug):
    return parse_eu_puma(eu_payload(slug), URL.format(slug))


def test_article_id_and_locale_from_url(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.article_id == "eu_puma:how-to-clean-your-gym-bag"
    assert a.source == "eu_puma"
    assert a.locale == "de/en"


def test_title_from_h1(eu_payload):
    a = _parse(eu_payload, "football-boots-2026-tournament")
    assert a.title == "What PUMA football boots are players wearing at the 2026 tournament?"


def test_title_clean_strips_rehacks_prefix(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.title.startswith("RE:HACKS")
    assert a.title_clean == "How to clean a gym bag"


def test_dates_come_from_json_ld(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.published_at.year == 2023
    # 2023 publish dates carry 2026 modified timestamps: these pages are revised.
    assert a.modified_at.year >= 2026


def test_hero_image_is_first_json_ld_image(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.hero_image.startswith("https://cdn.sanity.io/")


def test_excerpt_from_meta_description(eu_payload):
    a = _parse(eu_payload, "how-to-deal-with-stinky-shoes")
    assert "smell" in a.excerpt.lower() or "odor" in a.excerpt.lower()


def test_read_time_parsed_from_min_read_label(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.read_time_min == 1


def test_collects_go_puma_product_links(eu_payload):
    a = _parse(eu_payload, "football-boots-2026-tournament")
    assert any("go.puma.com/future" in u for u in a.product_links)
    assert any("go.puma.com/ultra" in u for u in a.product_links)


def test_care_articles_have_no_product_links(eu_payload):
    a = _parse(eu_payload, "five-little-known-laundry-donts")
    assert a.product_links == []


def test_collects_related_article_urls(eu_payload):
    a = _parse(eu_payload, "five-little-known-laundry-donts")
    assert any("how-to-deal-with-stinky-shoes" in u for u in a.related_urls)


def test_has_no_site_categories_because_eu_publishes_none(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert a.site_categories == []
    assert a.author is None


def test_body_excludes_site_navigation(eu_payload):
    # Content root must be <article>; the page also contains a 3k-char main nav.
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    assert "Withdraw from Contract" not in a.body_text
    assert "baking soda" in a.body_text.lower()


@pytest.mark.parametrize("slug", ALL_SLUGS["eu_puma"])
def test_every_eu_fixture_parses_with_body_and_sections(eu_payload, slug):
    a = _parse(eu_payload, slug)
    assert len(a.body_text.split()) > 300
    assert len(a.sections) >= 3
    assert a.title and a.published_at is not None


# --- Page chrome stripping --------------------------------------------------

# catchup strips page chrome from its content root before computing
# body_text/sections (CHROME_SELECTORS); eu_puma did not, so every article's
# intro section opened with its own <h1> title plus the "N MIN READ" badge --
# e.g. gym-bag's intro began "RE:HACKS How to clean a gym bag RE:HACKS 1 MIN
# READ This story is part of...". That diluted the intro chunk (the most
# important one) and made body_text/word_count/content_hash mean different
# things on the two sources.
#
# Expected word counts below are the pre-fix counts minus exactly
# (title words + 3 for "N MIN READ") -- verified by hand per article.

CHROME_FREE_WORD_COUNTS = {
    "how-to-deal-with-stinky-shoes": 735,     # was 747, title 9 words + 3
    "how-to-clean-your-gym-bag": 976,         # was 986, title 7 words + 3
    "five-little-known-laundry-donts": 867,   # was 880, title 10 words + 3
    "football-boots-2026-tournament": 1076,   # was 1090, title 11 words + 3
}


@pytest.mark.parametrize("slug", ALL_SLUGS["eu_puma"])
def test_body_text_excludes_the_h1_title_and_read_time_badge(eu_payload, slug):
    a = _parse(eu_payload, slug)

    assert "MIN READ" not in a.body_text.upper()
    # The title is no longer folded into the start of the prose.
    assert not a.body_text.startswith(a.title)
    assert a.title not in a.body_text
    # ...but it is still available as a field, and still drives series
    # detection and the intro section's heading.
    assert a.title
    assert a.read_time_min == 1
    assert a.sections[0].heading == a.title

    assert len(a.body_text.split()) == CHROME_FREE_WORD_COUNTS[slug]


# --- Pseudo-heading promotion (plan defect fix) -----------------------------
#
# The 3 RE:HACKS articles mark their "TIP N:"/"Laundry Mistake #N:" pseudo-
# headings without any real <h2>/<h3> tags: stinky-shoes and gym-bag use
# <strong> text inside a <p>, and laundry-donts uses plain text separated by
# <br/><br/> inside one giant <p>. Without promoting these to synthetic <h2>
# tags before calling extract_sections, each RE:HACKS article collapses into
# one giant section, defeating the "one chunk per TIP/mistake" chunking
# design that the care_guide content type centers on. These tests pin the
# fixed section counts and specific headings recovered by that promotion.


def test_stinky_shoes_tips_promoted_to_sections(eu_payload):
    a = _parse(eu_payload, "how-to-deal-with-stinky-shoes")
    headings = [s.heading for s in a.sections]
    assert len(a.sections) >= 6
    assert "Tip 1: Air them out" in headings
    assert "Tip 5: Dealing with heavy-duty smells" in headings
    assert len(a.body_text.split()) >= 718


def test_gym_bag_tips_promoted_to_sections(eu_payload):
    a = _parse(eu_payload, "how-to-clean-your-gym-bag")
    headings = [s.heading for s in a.sections]
    assert len(a.sections) >= 5
    assert any(h.startswith("TIP 1") for h in headings)
    assert any(h.startswith("TIP 4") for h in headings)
    assert len(a.body_text.split()) >= 939


def test_laundry_donts_mistakes_promoted_to_sections(eu_payload):
    a = _parse(eu_payload, "five-little-known-laundry-donts")
    headings = [s.heading for s in a.sections]
    assert len(a.sections) >= 6
    assert "Laundry Mistake #1: Overfilling the washer" in headings
    assert "Laundry Mistake #5: Washing workout clothes with warm or hot water" in headings
    assert len(a.body_text.split()) >= 836


def test_football_boots_unaffected_by_promotion(eu_payload):
    # Pins that the pre-processing doesn't interfere with articles that
    # already have real headings: still 10 level-3 FAQ/spec sections.
    a = _parse(eu_payload, "football-boots-2026-tournament")
    level_3 = [s for s in a.sections if s.level == 3]
    level_2 = [s for s in a.sections if s.level == 2]
    assert len(level_3) == 10
    assert len(level_2) == 7
    assert len(a.sections) >= 18
    assert len(a.body_text.split()) >= 953
