from bs4 import BeautifulSoup

from puma_rag.sectioning import extract_sections


def _sections(html, title="Title"):
    return extract_sections(BeautifulSoup(html, "lxml"), title)


def test_splits_at_h2():
    s = _sections("<h2>One</h2><p>alpha</p><h2>Two</h2><p>beta</p>")
    assert [x.heading for x in s] == ["One", "Two"]
    assert s[0].text == "alpha"


def test_text_before_first_heading_becomes_intro_using_article_title():
    s = _sections("<p>lead in</p><h2>One</h2><p>alpha</p>", title="My Title")
    assert s[0].heading == "My Title"
    assert s[0].level == 1
    assert s[0].text == "lead in"


def test_h3_starts_its_own_section_so_faq_answers_are_separately_retrievable():
    html = ("<h2>Frequently asked questions</h2>"
            "<h3>Q one?</h3><p>a one</p><h3>Q two?</h3><p>a two</p>")
    s = _sections(html)
    assert [x.heading for x in s] == ["Frequently asked questions", "Q one?", "Q two?"]
    assert [x.level for x in s] == [2, 3, 3]


def test_deduplicates_consecutive_identical_headings():
    # catchup .headlineBlock renders each h2 twice; without dedup every
    # section doubles.
    s = _sections("<h2>Dup</h2><h2>Dup</h2><p>body</p>")
    assert [x.heading for x in s] == ["Dup"]
    assert s[0].text == "body"


def test_collects_list_items_as_section_text():
    s = _sections("<h2>One</h2><ul><li>first</li><li>second</li></ul>")
    assert "first" in s[0].text and "second" in s[0].text


def test_drops_sections_that_have_neither_text_nor_following_content():
    s = _sections("<h2>Empty</h2><h2>Full</h2><p>body</p>")
    assert [x.heading for x in s] == ["Empty", "Full"]
    assert s[0].text == ""


def test_real_catchup_post_dedupes_duplicate_headings(catchup_soup):
    soup = catchup_soup("gear-dos-donts-for-your-first-hyrox")

    # extract_sections is source-agnostic and walks whatever root it is
    # given, chrome included -- it is not this module's job to know that
    # catchup wraps its post in a breadcrumb, a post-header block (h1 +
    # standfirst + date), and a promo teaser for a *different* article. In
    # production the Task 5 catchup adapter strips this chrome before
    # calling extract_sections; a raw, unscoped root would otherwise leak
    # non-article content straight into the corpus. Reproduce that
    # real-world scoping step here so this test exercises what the pipeline
    # actually does, not a permissive stand-in for it.
    for selector in (".breadcrumb", ".rowPostHeader", ".rowArticleTeaserSingle"):
        for tag in soup.select(selector):
            tag.decompose()

    sections = extract_sections(soup, "Gear Dos & Don'ts")
    headings = [x.heading for x in sections]
    assert len(headings) == len(set(headings)), f"duplicate headings: {headings}"
    assert any("DO: wear lightweight" in h for h in headings)
    # catchup's article body lives in nested <div> wrappers (div.gradientnone,
    # div.row.articleText, div.col), not <p> tags. A tag-based walk that only
    # looks at h2/h3/p/li finds the headings but almost none of the body,
    # silently producing empty sections that would poison the RAG corpus.
    empty = [h for h, x in zip(headings, sections) if not x.text.strip()]
    assert not empty, f"sections with no body text: {empty}"

    all_text = " ".join(x.text for x in sections)
    # Content-purity: each of these strings comes from a distinct piece of
    # chrome (breadcrumb nav, publish date, another article's teaser). If
    # any of them shows up, chrome leaked into the extracted sections.
    assert "Home /" not in all_text, "breadcrumb nav leaked into section text"
    assert "December 2, 2025" not in all_text, "publish date leaked into section text"
    assert "Race Day Ready" not in all_text, (
        "a different article's teaser leaked into section text"
    )

    total_words = sum(len(x.text.split()) for x in sections)
    assert 600 <= total_words <= 720, (
        f"expected ~660 words of article prose (chrome stripped), got {total_words}"
    )


def test_real_eu_faq_article_splits_faq_into_h3_sections(eu_payload):
    soup = BeautifulSoup(eu_payload("football-boots-2026-tournament"), "lxml")
    sections = extract_sections(soup.find("article"), "What PUMA football boots")
    h3s = [x for x in sections if x.level == 3]
    assert len(h3s) >= 8, f"expected FAQ H3 sections, got {len(h3s)}"
    # At most one section may be empty: the "Frequently asked questions"
    # signpost heading itself, which genuinely has no prose of its own
    # (Task 9's merge_short_sections folds it forward by design).
    empty = [x.heading for x in sections if not x.text.strip()]
    assert len(empty) <= 1, f"too many empty sections: {empty}"


def test_collects_text_from_nested_div_wrappers_without_p_tags():
    # catchup wraps body paragraphs in bare <div>s, not <p> tags. A walk
    # restricted to h2/h3/p/li tags never visits this text at all.
    html = "<h2>A</h2><div class='wrap'><div>body text</div></div>"
    s = _sections(html)
    assert s[0].heading == "A"
    assert "body text" in s[0].text


def test_nested_div_wrappers_do_not_duplicate_text():
    # Mirrors catchup's real structure: div.gradientnone > div.row.articleText
    # > div.col. Naively adding "div" to a tag-based find_all walk would
    # return this same text once per ancestor div (3x here), since each
    # ancestor's get_text() includes the descendant's text.
    html = (
        "<h2>A</h2>"
        "<div class='gradientnone'>"
        "<div class='row articleText'>"
        "<div class='col'>body text</div>"
        "</div>"
        "</div>"
    )
    s = _sections(html)
    assert s[0].text == "body text"
    assert s[0].text.count("body text") == 1


def test_html_comment_does_not_leak_into_section_text():
    # Comment subclasses NavigableString, and catchup's payload begins with
    # "<!-- post header -->". Without an explicit exclusion, HTML comments
    # would be walked as if they were article text.
    html = "<h2>A</h2><!-- post header --><p>alpha</p>"
    s = _sections(html)
    assert "post header" not in s[0].text
    assert s[0].text == "alpha"


def test_heading_own_text_does_not_appear_in_section_body():
    # A heading's text nodes are descendants of the section they open, so a
    # naive text-node walk would duplicate the heading into its own body.
    html = "<h2>My Heading</h2><p>body text</p>"
    s = _sections(html)
    assert "My Heading" not in s[0].text
    assert s[0].text == "body text"
