"""Class-mapping helpers for ``crosswalk class update-mappings`` and ``suggest-mapping``.

These were part of the retired road-class predictor (``crosswalk.classification``);
only the pieces the two mapping commands use are kept here.
"""

import pandas as pd

# Source classification keywords that hint at Overture classes.
# Used for soft matching when source classes don't map 1:1.
SOURCE_CLASS_KEYWORDS = {
    # Vehicular - major
    "motorway": ["motorway", "freeway", "interstate", "autobahn", "expressway"],
    "trunk": ["trunk", "highway", "national", "federal", "arterial_major"],
    "primary": ["primary", "arterial", "major", "principal"],
    "secondary": ["secondary", "collector", "distributor"],
    "tertiary": ["tertiary", "minor_arterial", "local_collector"],
    # Vehicular - local
    "residential": ["residential", "local", "neighborhood", "street", "urban"],
    "service": ["service", "access", "driveway", "parking", "alley"],
    "unclassified": ["unclassified", "unknown", "other", "rural"],
    "track": ["track", "unpaved", "dirt", "gravel", "farm", "forest"],
    # Non-vehicular
    "footway": ["footway", "sidewalk", "pedestrian", "foot", "walking"],
    "path": ["path", "trail", "hiking", "footpath", "walkway"],
    "cycleway": ["cycleway", "bicycle", "bike", "cycling"],
    "steps": ["steps", "stairs", "stairway"],
}

# Traffic tier of each Overture class (vehicle / pedestrian / bicycle / other).
OVERTURE_TIERS = {
    "motorway": "vehicle",
    "motorway_link": "vehicle",
    "trunk": "vehicle",
    "trunk_link": "vehicle",
    "primary": "vehicle",
    "primary_link": "vehicle",
    "secondary": "vehicle",
    "secondary_link": "vehicle",
    "tertiary": "vehicle",
    "tertiary_link": "vehicle",
    "residential": "vehicle",
    "living_street": "vehicle",
    "service": "vehicle",
    "unclassified": "vehicle",
    "track": "vehicle",
    "cycleway": "bicycle",
    "footway": "pedestrian",
    "sidewalk": "pedestrian",
    "path": "pedestrian",
    "pedestrian": "pedestrian",
    "steps": "pedestrian",
    "bridleway": "other",
}


def analyze_source_class_mapping(
    source_classes: pd.Series,
    true_overture_classes: pd.Series,
) -> dict:
    """Find the most common Overture class for each source class in known matches.

    Args:
        source_classes: Series of source classification values
        true_overture_classes: Series of true Overture classes (from matches)

    Returns:
        Dict with:
        - suggested_mapping: most common Overture class per source class
        - mapping_confidence: share of that source class's matches in the top class
        - mapping_distribution: Overture class counts per source class
        - n_samples: number of aligned samples
    """
    common_idx = source_classes.index.intersection(true_overture_classes.index)
    src = source_classes.loc[common_idx].fillna("unknown").astype(str).str.lower()
    true = true_overture_classes.loc[common_idx].fillna("unknown").astype(str).str.lower()

    result = {
        "suggested_mapping": {},
        "mapping_confidence": {},
        "mapping_distribution": {},
        "n_samples": len(common_idx),
    }

    for src_class in src.unique():
        counts = true[src == src_class].value_counts()
        if len(counts) == 0:
            continue
        top_class = counts.index[0]
        result["suggested_mapping"][src_class] = top_class
        result["mapping_confidence"][src_class] = counts.iloc[0] / counts.sum()
        result["mapping_distribution"][src_class] = counts.to_dict()

    return result
