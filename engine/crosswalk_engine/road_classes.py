# SPDX-License-Identifier: MIT
"""Road-class similarity and expected road widths."""

# Road class mapping to hierarchy levels
# Expanded to include link roads, bike/pedestrian infrastructure
# Lower numbers = higher hierarchy (motorways at top)
ROAD_CLASS_HIERARCHY = {
    # Major roads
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
    # Local roads
    "residential": 6,
    "living_street": 6,
    "service": 7,
    "unclassified": 8,
    # Rural/unpaved
    "track": 9,
    # Pedestrian/bike (separate category - use subclass for finer matching)
    "footway": 10,
    "sidewalk": 10,
    "cycleway": 10,
    "path": 10,
    "pedestrian": 10,
    "bridleway": 10,
    "steps": 10,
}


# Traffic tier mapping - groups road classes by traffic type
# This allows for stronger penalties between incompatible traffic types
# (e.g., sidewalks should not match vehicular roads)
TRAFFIC_TIERS = {
    # Vehicular - motorized traffic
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
    # Bicycle
    "cycleway": "bicycle",
    # Pedestrian
    "footway": "pedestrian",
    "sidewalk": "pedestrian",
    "path": "pedestrian",
    "pedestrian": "pedestrian",
    "steps": "pedestrian",
    # Neutral - uncommon, treat specially
    "bridleway": "neutral",
}


# Cross-tier penalty matrix
# These penalties apply when comparing road classes from different traffic tiers
TIER_PENALTIES = {
    ("vehicle", "pedestrian"): 0.1,  # Strong penalty - incompatible traffic types
    ("pedestrian", "vehicle"): 0.1,
    ("vehicle", "bicycle"): 0.7,  # Mild - bikes often share roads
    ("bicycle", "vehicle"): 0.7,
    ("bicycle", "pedestrian"): 0.5,  # Moderate - shared paths exist
    ("pedestrian", "bicycle"): 0.5,
}


def get_traffic_tier(road_class: str | None) -> str | None:
    """Get traffic tier for a road class.

    Traffic tiers group road classes by traffic type:
    - vehicle: motorized traffic (motorway, residential, etc.)
    - bicycle: dedicated bike infrastructure (cycleway)
    - pedestrian: foot traffic (footway, sidewalk, path, etc.)
    - neutral: uncommon classes treated neutrally (bridleway)

    Args:
        road_class: Road class string (e.g., "residential", "footway")

    Returns:
        Traffic tier string or None if unknown
    """
    if not road_class or not isinstance(road_class, str):
        return None
    return TRAFFIC_TIERS.get(road_class.lower().strip())


def compute_class_similarity(
    class_a: str | None,
    class_b: str | None,
    subclass_a: str | None = None,
    subclass_b: str | None = None,
) -> float:
    """Compute road class similarity (0-1).

    Uses a two-level scoring system:
    1. Tier check: Are both segments for the same traffic type?
    2. Rank check: Within the same tier, how close are the ranks?

    Traffic tiers:
    - vehicle: motorway, trunk, primary, secondary, tertiary, residential, etc.
    - bicycle: cycleway
    - pedestrian: footway, sidewalk, path, pedestrian, steps
    - neutral: bridleway (uncommon, treated neutrally)

    Cross-tier penalties:
    - vehicle↔pedestrian: 0.1 (strong - cars don't belong on sidewalks)
    - vehicle↔bicycle: 0.7 (mild - bike lanes often on roads)
    - bicycle↔pedestrian: 0.5 (moderate - shared paths exist)

    Args:
        class_a: First road class
        class_b: Second road class
        subclass_a: First subclass (e.g., sidewalk, crosswalk)
        subclass_b: Second subclass

    Returns:
        Similarity score (0-1)
    """
    if not class_a or not isinstance(class_a, str) or not class_b or not isinstance(class_b, str):
        return float("nan")  # Missing data — unknown similarity

    class_a = class_a.lower().strip()
    class_b = class_b.lower().strip()

    # Treat "unknown" class string as missing data
    if class_a == "unknown" or class_b == "unknown":
        return float("nan")

    # Get traffic tiers for both classes
    tier_a = get_traffic_tier(class_a)
    tier_b = get_traffic_tier(class_b)

    # Neutral tier (bridleway) or unknown tier -> no signal
    if tier_a == "neutral" or tier_b == "neutral" or tier_a is None or tier_b is None:
        return float("nan")

    # Cross-tier: lookup penalty from matrix
    if tier_a != tier_b:
        return TIER_PENALTIES.get((tier_a, tier_b), float("nan"))

    # Same tier: use rank-based similarity

    # Exact class match - check subclass for finer distinction
    if class_a == class_b:
        # Normalize subclass values (handle None, NaN, non-str)
        sub_a = subclass_a.lower().strip() if isinstance(subclass_a, str) else None
        sub_b = subclass_b.lower().strip() if isinstance(subclass_b, str) else None

        # If neither has subclass, or subclasses match, full score
        if not sub_a and not sub_b:
            return 1.0
        if sub_a and sub_b:
            if sub_a == sub_b:
                return 1.0
            # Same class, different subclass (e.g., sidewalk vs crosswalk)
            return 0.85
        # One has subclass, other doesn't - slight penalty
        return 0.9

    # Get hierarchy ranks (default to residential level for unknown classes)
    rank_a = ROAD_CLASS_HIERARCHY.get(class_a, 6)
    rank_b = ROAD_CLASS_HIERARCHY.get(class_b, 6)

    # Compute difference
    diff = abs(rank_a - rank_b)

    # Exponential decay: same = 1.0, 1 level = 0.8, 2 levels = 0.6, etc.
    return max(0.0, 1.0 - diff * 0.2)


# Expected half-width by road class (meters)
# Derived from OSM wiki/taginfo typical paved widths
# Used to normalize lateral offset by road type
#
# Source data (typical paved width):
#   motorway:    22-35m (4-8 lanes, almost always dual carriageway)
#   trunk:       14-25m (2-6 lanes, often divided)
#   primary:     10-20m (2-4 lanes, mix of divided/undivided)
#   secondary:   8-15m  (2-3 lanes, mostly undivided)
#   tertiary:    7-12m  (2 lanes, rarely divided)
#   residential: 5-9m   (1-2 lanes, centerline dominant)
#   service:     3-6m   (1 lane, alleys/driveways)
#
EXPECTED_HALF_WIDTH_BY_CLASS_M: dict[str, float] = {
    "motorway": 14.0,  # (22+35)/2 / 2 ≈ 14m
    "trunk": 10.0,  # (14+25)/2 / 2 ≈ 10m
    "primary": 7.5,  # (10+20)/2 / 2 = 7.5m
    "secondary": 5.75,  # (8+15)/2 / 2 ≈ 5.75m
    "tertiary": 4.75,  # (7+12)/2 / 2 ≈ 4.75m
    "residential": 3.5,  # (5+9)/2 / 2 = 3.5m
    "service": 2.25,  # (3+6)/2 / 2 = 2.25m
    "unclassified": 4.0,  # Default, similar to tertiary
    "living_street": 3.0,  # Narrow, pedestrian priority
    "pedestrian": 2.0,  # Pedestrian-only
    "track": 3.0,  # Unpaved/agricultural
    "path": 1.5,  # Footpaths
    "cycleway": 2.0,  # Bike paths
}


DEFAULT_EXPECTED_HALF_WIDTH_M = 4.0  # Fallback for unknown classes


def get_expected_half_width(road_class: str | None) -> float:
    """Get expected half-width for a road class.

    Args:
        road_class: Road class (e.g., "motorway", "residential")

    Returns:
        Expected half-width in meters
    """
    if not road_class or not isinstance(road_class, str):
        return DEFAULT_EXPECTED_HALF_WIDTH_M

    return EXPECTED_HALF_WIDTH_BY_CLASS_M.get(road_class.lower(), DEFAULT_EXPECTED_HALF_WIDTH_M)
