"""Name normalisation, comparison and variants: the cases the feature tests don't reach."""

import math

from crosswalk_engine.names import (
    compute_name_similarity,
    extract_name_variants,
    normalize_street_name,
    resolve_best_name_variant,
)

SIMILARITIES = ("levenshtein_ratio", "jaro_winkler", "token_sort_ratio")
PHONETIC = ("soundex_match", "metaphone_similarity")


def test_only_text_is_normalised():
    assert normalize_street_name(None) == normalize_street_name(12) == ""


def test_a_leading_st_is_saint():
    assert normalize_street_name("St Louis Ave") == "saint louis avenue"


def test_a_name_of_punctuation_only_compares_as_nothing():
    result = compute_name_similarity(".", "Main St")
    assert result["has_name_ref"] == result["has_name_target"] == 1.0
    assert all(math.isnan(result[name]) for name in SIMILARITIES + PHONETIC)


def test_one_script_that_isnt_latin_has_no_phonetic_codes():
    result = compute_name_similarity("Невский проспект", "Невский пр")
    assert 0.5 < result["jaro_winkler"] <= 1.0
    assert all(math.isnan(result[name]) for name in PHONETIC)


def test_rules_that_arent_a_list_are_ignored():
    assert extract_name_variants({"primary": "Main St", "rules": "bad"}) == ["Main St"]
    assert extract_name_variants({"primary": "Main St", "rules": 5}) == ["Main St"]


def test_the_best_variant_skips_names_that_normalise_to_nothing():
    ref = {"primary": ".", "common": {"en": "Main St", "fr": "Rue Principale"}}
    assert resolve_best_name_variant(ref, {"primary": "Main Street"}) == (
        "Main St",
        "Main Street",
    )
