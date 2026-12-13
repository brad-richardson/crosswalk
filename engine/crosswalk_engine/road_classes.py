# SPDX-License-Identifier: MIT
"""Road-class similarity and expected road widths, for Overture road classes."""

# Lower ranks are more important roads.
ROAD_CLASS_HIERARCHY = {
    "motorway": 1,
    "motorway_link": 1,
    "trunk": 2,
    "trunk_link": 2,
    "primary": 3,
    "primary_link": 3,
    "secondary": 4,
    "secondary_link": 4,
    "tertiary": 5,
    "tertiary_link": 5,
    "residential": 6,
    "living_street": 6,
    "service": 7,
    "unclassified": 8,
    "track": 9,
    "footway": 10,
    "sidewalk": 10,
    "cycleway": 10,
    "path": 10,
    "pedestrian": 10,
    "bridleway": 10,
    "steps": 10,
}

_NON_VEHICLE_TIERS = {
    "cycleway": "bicycle",
    "footway": "pedestrian",
    "sidewalk": "pedestrian",
    "path": "pedestrian",
    "pedestrian": "pedestrian",
    "steps": "pedestrian",
    "bridleway": "neutral",
}

# Who uses the road. Classes in different tiers rarely describe the same road.
TRAFFIC_TIERS = {
    name: _NON_VEHICLE_TIERS.get(name, "vehicle") for name in ROAD_CLASS_HIERARCHY
}

# Class similarity across tiers, in either order.
TIER_PENALTIES = {
    ("vehicle", "pedestrian"): 0.1,
    ("pedestrian", "vehicle"): 0.1,
    ("vehicle", "bicycle"): 0.7,
    ("bicycle", "vehicle"): 0.7,
    ("bicycle", "pedestrian"): 0.5,
    ("pedestrian", "bicycle"): 0.5,
}

# Half the typical paved width in metres, from OSM wiki and taginfo widths.
EXPECTED_HALF_WIDTH_BY_CLASS_M = {
    "motorway": 14.0,
    "trunk": 10.0,
    "primary": 7.5,
    "secondary": 5.75,
    "tertiary": 4.75,
    "residential": 3.5,
    "service": 2.25,
    "unclassified": 4.0,
    "living_street": 3.0,
    "pedestrian": 2.0,
    "track": 3.0,
    "path": 1.5,
    "cycleway": 2.0,
}
DEFAULT_EXPECTED_HALF_WIDTH_M = 4.0


def get_traffic_tier(road_class: str | None) -> str | None:
    """Return vehicle, bicycle, pedestrian or neutral, or None for an unknown class."""
    if not isinstance(road_class, str):
        return None
    return TRAFFIC_TIERS.get(road_class.lower().strip())


def get_expected_half_width(road_class: str | None) -> float:
    """Return half the typical road width in metres."""
    if not isinstance(road_class, str):
        return DEFAULT_EXPECTED_HALF_WIDTH_M
    return EXPECTED_HALF_WIDTH_BY_CLASS_M.get(
        road_class.lower(), DEFAULT_EXPECTED_HALF_WIDTH_M
    )


def compute_class_similarity(
    class_a: str | None,
    class_b: str | None,
    subclass_a: str | None = None,
    subclass_b: str | None = None,
) -> float:
    """Return how alike two road classes are (0-1), or NaN when either is missing or unknown."""
    tier_a, tier_b = get_traffic_tier(class_a), get_traffic_tier(class_b)
    if tier_a in (None, "neutral") or tier_b in (None, "neutral"):
        return float("nan")
    if tier_a != tier_b:
        return TIER_PENALTIES[tier_a, tier_b]

    class_a, class_b = class_a.lower().strip(), class_b.lower().strip()
    if class_a != class_b:
        ranks_apart = abs(ROAD_CLASS_HIERARCHY[class_a] - ROAD_CLASS_HIERARCHY[class_b])
        return max(0.0, 1.0 - ranks_apart * 0.2)

    sub_a = subclass_a.lower().strip() if isinstance(subclass_a, str) else ""
    sub_b = subclass_b.lower().strip() if isinstance(subclass_b, str) else ""
    if sub_a == sub_b:
        return 1.0
    return 0.85 if sub_a and sub_b else 0.9
