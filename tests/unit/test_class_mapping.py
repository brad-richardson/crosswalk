"""Helpers kept for `crosswalk class update-mappings` / `suggest-mapping`."""

import pandas as pd

from crosswalk.cli.class_mapping import (
    OVERTURE_TIERS,
    SOURCE_CLASS_KEYWORDS,
    analyze_source_class_mapping,
)


def test_analyze_source_class_mapping_picks_dominant_class():
    src = pd.Series(["Local", "local", "local", "arterial", None])
    true = pd.Series(["residential", "residential", "service", "primary", "track"])

    result = analyze_source_class_mapping(src, true)

    assert result["n_samples"] == 5
    assert result["suggested_mapping"] == {
        "local": "residential",
        "arterial": "primary",
        "unknown": "track",
    }
    assert result["mapping_confidence"]["local"] == 2 / 3
    assert result["mapping_distribution"]["local"] == {"residential": 2, "service": 1}


def test_keyword_targets_have_tiers():
    assert set(SOURCE_CLASS_KEYWORDS) <= set(OVERTURE_TIERS)
