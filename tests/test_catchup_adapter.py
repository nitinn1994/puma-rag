import pytest

from puma_rag.sources.catchup import CATEGORY_NAMES, api_url, parse_catchup
from tests.conftest import ALL_SLUGS


def test_api_url_requests_embedded_terms():
    u = api_url("it-always-comes-back")
    assert "slug=it-always-comes-back" in u and "_embed" in u


def test_maps_category_ids_to_names(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.site_categories == ["Sports"]


def test_dual_category_article_keeps_both(catchup_payload):
    a = parse_catchup(catchup_payload("a-shoe-that-outlasts-trends"))
    assert sorted(a.site_categories) == ["Our Legacy", "Sportstyle"]


def test_article_id_is_source_colon_slug(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.article_id == "catchup:it-always-comes-back"
    assert a.source == "catchup"
    assert a.locale == "en"


def test_parses_iso_publish_and_modified_dates(catchup_payload):
    a = parse_catchup(catchup_payload("trail-vs-road-the-running-gear-you-really-need"))
    assert a.published_at.year == 2026 and a.published_at.month == 5
    assert a.modified_at is not None


def test_carries_wordpress_meta_view_count_and_featured_flag(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.view_count and a.view_count > 0
    assert a.is_featured is True


def test_computes_read_time_since_catchup_publishes_none(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.read_time_min >= 1


def test_excerpt_is_plain_text_not_html(catchup_payload):
    a = parse_catchup(catchup_payload("trail-vs-road-the-running-gear-you-really-need"))
    assert "<p>" not in a.excerpt and a.excerpt


def test_title_is_unescaped(catchup_payload):
    a = parse_catchup(catchup_payload("gear-dos-donts-for-your-first-hyrox"))
    assert "&#8217;" not in a.title and "&amp;" not in a.title


def test_collects_related_article_urls(catchup_payload):
    a = parse_catchup(catchup_payload("how-the-first-ever-hyrox-specific-shoe-came-to-life"))
    assert any("5-exercises-to-slash-your-hyrox-time" in u for u in a.related_urls)


def test_excludes_category_and_social_links_from_related(catchup_payload):
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert not any("/category/" in u for u in a.related_urls)
    assert not any("facebook.com" in u for u in a.related_urls)


def test_catchup_bodies_have_no_product_links(catchup_payload):
    # Verified across all 10 posts: product names are plain text only.
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert a.product_links == []


def test_extracts_author_when_present(catchup_payload):
    a = parse_catchup(catchup_payload("race-day-ready-get-your-hyrox-style-right"))
    assert a.author == "Kristine Mitchell"


def test_author_is_none_on_the_nine_posts_without_one(catchup_payload):
    a = parse_catchup(catchup_payload("it-always-comes-back"))
    assert a.author is None


@pytest.mark.parametrize("slug", ALL_SLUGS["catchup"])
def test_every_catchup_fixture_parses_with_body_and_sections(catchup_payload, slug):
    a = parse_catchup(catchup_payload(slug))
    assert len(a.body_text.split()) > 300
    assert len(a.sections) >= 3
    assert a.title and a.url.startswith("https://")


def test_strips_page_chrome_from_body_text_but_keeps_related_urls(catchup_payload):
    """Pins the chrome-stripping fix for gear-dos-donts-for-your-first-hyrox.

    Task 4 found content.rendered is a full page fragment: the intro section
    absorbed the breadcrumb, a duplicate H1, the standfirst and the publish
    date, while the final section absorbed an unrelated article's promo
    teaser ("Race Day Ready..."). All three must be gone from body_text, but
    the teaser card is also where an in-body related link lives, so
    related_urls must still be collected (from before the chrome is
    decomposed) rather than lost along with it.
    """
    a = parse_catchup(catchup_payload("gear-dos-donts-for-your-first-hyrox"))
    assert "Race Day Ready" not in a.body_text
    assert "December 2, 2025" not in a.body_text
    assert "Home /" not in a.body_text
    word_count = len(a.body_text.split())
    assert 630 <= word_count <= 700
    assert a.related_urls
