import pytest

from puma_rag.taxonomy.extract import extract_entities


def _f(text):
    return extract_entities(text)["franchises"]


def _t(text):
    return extract_entities(text)["technologies"]


# --- negative cases, all present in the real corpus -----------------------

@pytest.mark.parametrize("text,token", [
    ("goals for the future.", "FUTURE"),
    ("the future isn't replacement, but refinement", "FUTURE"),
    ("keep your bags from getting stinky in the future", "FUTURE"),
    ("it allows us to create ultra-light foams", "ULTRA"),
    ("In April, Martin Luther King is assassinated in Memphis", "KING"),
    ("leather, and suede will all have their own way", "SUEDE"),
    ("a crack in the midsole", "CRACK"),
    ("do not deviate from the wash instructions", "Deviate"),
])
def test_lowercase_and_ordinary_word_use_does_not_tag_a_franchise(text, token):
    assert token not in _f(text)


def test_suede_the_material_is_not_the_suede_the_shoe():
    # Real corpus regression: eu_puma:how-to-deal-with-stinky-shoes is a
    # generic shoe-care article that was tagged franchises=["SUEDE"] purely
    # from the sentence below, making it answer "tell me about the PUMA
    # Suede". The heritage article uses PUMA's own ALL-CAPS styling and must
    # still tag.
    assert "SUEDE" not in _f("leather, and suede will all have their own way")
    assert "SUEDE" in _f("SUEDE: a shoe that outlasts trends")


def test_ultra_is_not_tagged_inside_ultraweave():
    # (?![a-z]) passes the lowercase tests but still matches here; the guard
    # must be (?![A-Za-z]).
    assert "ULTRA" not in _f("an ULTRAWEAVE upper")
    assert "ULTRAWEAVE" in _t("an ULTRAWEAVE upper")


# --- positive cases -------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("the ULTRA 6 Ultimate costs 230", "ULTRA"),
    ("the FUTURE 9 for control", "FUTURE"),
    ("PUMA KING boots", "KING"),
    ("the KING 20 for touch", "KING"),
])
def test_uppercase_brand_tokens_are_tagged(text, expected):
    assert expected in _f(text)


@pytest.mark.parametrize("text,expected", [
    ("PUMA Deviate NITRO Elite HYROX", "Deviate"),
    ("the PUMA SUEDE has shaped culture", "SUEDE"),
    ("from CRACK to CLYDE to SUEDE", "CLYDE"),
    ("H-Street Ballet in four colourways", "H-Street"),
    ("the Speedcat Mule", "Speedcat"),
    ("Fast-R NITRO Elite 3", "Fast-R"),
])
def test_mixed_case_franchises_are_tagged(text, expected):
    assert expected in _f(text)


@pytest.mark.parametrize("text,expected", [
    ("our NITRO foam is made", "NITRO"),
    ("NITRO™ foam technology", "NITRO"),
    ("full coverage PUMAGRIP outsole", "PUMAGRIP"),
    ("FUZIONFIT adaptive fit", "FUZIONFIT"),
    ("TOTALTOUCH+ upper", "TOTALTOUCH+"),
    ("a carbon plate underfoot", "carbon plate"),
])
def test_technologies_are_tagged_and_trademark_variants_collapse(text, expected):
    assert expected in _t(text)


def test_nitro_variants_collapse_to_one_canonical_value():
    result = _t("NITRO and NITRO™ and Nitro foam")
    assert result.count("NITRO") == 1


def test_sports_are_tagged():
    sports = extract_entities("8 one-kilometre runs at HYROX, then a marathon")["sports"]
    assert "HYROX" in sports and "marathon" in sports


def test_hyrox_is_case_insensitive_because_the_corpus_uses_both_spellings():
    assert "HYROX" in extract_entities("your first Hyrox race")["sports"]


def test_people_are_tagged():
    people = extract_entities(
        "Damion Perry said, and Neymar Jr. wears the FUTURE 9"
    )["people"]
    assert "Damion Perry" in people and "Neymar Jr." in people


def test_results_are_sorted_and_deduplicated():
    assert _f("SUEDE SUEDE CLYDE") == ["CLYDE", "SUEDE"]


def test_empty_text_yields_empty_lists():
    assert extract_entities("") == {
        "franchises": [], "technologies": [], "sports": [], "people": [],
    }
