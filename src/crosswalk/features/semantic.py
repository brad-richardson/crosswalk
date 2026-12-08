"""Semantic feature extraction (names, classifications)."""

import re

from crosswalk_engine.names import extract_numeric_suffix, normalize_street_name
from crosswalk_engine.road_classes import ROAD_CLASS_HIERARCHY
from rapidfuzz import fuzz


def display_name(names_struct) -> str | None:
    """Extract best display name from a names struct.

    Prefers English from common names when available, falls back to primary.
    """
    if names_struct is None:
        return None
    if not isinstance(names_struct, dict):
        return str(names_struct) if names_struct else None
    common = names_struct.get("common")
    if isinstance(common, dict) and "en" in common:
        return common["en"]
    return names_struct.get("primary")


def compute_class_match(
    class_a: str | None,
    class_b: str | None,
) -> bool:
    """Check if road classes are compatible for matching.

    More lenient than similarity - allows matching across
    adjacent hierarchy levels.

    Args:
        class_a: First road class
        class_b: Second road class

    Returns:
        True if classes are compatible
    """
    if not class_a or not isinstance(class_a, str) or not class_b or not isinstance(class_b, str):
        return True  # Unknown is compatible with anything

    class_a = class_a.lower().strip()
    class_b = class_b.lower().strip()

    if class_a == class_b:
        return True

    # Get hierarchy ranks (default to residential level for unknown classes)
    rank_a = ROAD_CLASS_HIERARCHY.get(class_a, 6)
    rank_b = ROAD_CLASS_HIERARCHY.get(class_b, 6)

    # Allow up to 2 levels difference
    return abs(rank_a - rank_b) <= 2


def get_class_info(class_value: str | None) -> dict:
    """Get diagnostic info about a road class value.

    Returns dict with:
    - normalized: Lowercase, stripped class value
    - known: Whether it's in the hierarchy
    - rank: Hierarchy rank (or default if unknown)

    Useful for debugging class similarity issues.
    """
    if not class_value or not isinstance(class_value, str):
        return {"normalized": None, "known": False, "rank": None}

    normalized = class_value.lower().strip()
    known = normalized in ROAD_CLASS_HIERARCHY
    rank = ROAD_CLASS_HIERARCHY.get(normalized, 6)

    return {"normalized": normalized, "known": known, "rank": rank}


# Route prefix patterns for canonicalizing route names
# Each pattern maps to a route type. Patterns are checked in order.
ROUTE_PREFIX_PATTERNS = [
    (r"^i[\-\s]?(\d)", "interstate"),
    (r"^interstate\s*", "interstate"),
    (r"^us[\-\s]?(\d)", "us_route"),
    (r"^u\.?s\.?\s*(route|highway|hwy)?\s*", "us_route"),
    (r"^sr[\-\s]?(\d)", "state_route"),
    (r"^state\s*(route|highway|road|rd)\s*", "state_route"),
    (r"^cr[\-\s]?(\d)", "county_road"),
    (r"^county\s*(road|route|rd)\s*", "county_road"),
    (r"^hwy[\-\s]?(\d)", "highway"),
    (r"^highway\s*", "highway"),
]

# Pre-compile patterns for efficiency
_ROUTE_PREFIX_PATTERNS_COMPILED = [
    (re.compile(p, re.IGNORECASE), t) for p, t in ROUTE_PREFIX_PATTERNS
]


def canonicalize_route_name(name: str | None) -> tuple[str | None, int | None]:
    """Canonicalize a route name to (prefix_type, route_number).

    Recognizes common route naming conventions:
    - Interstate: I-5, I 5, Interstate 5
    - US Route: US-101, US 101, U.S. Route 101, US Highway 101
    - State Route: SR-99, SR 99, State Route 99, State Highway 99
    - County Road: CR-15, CR 15, County Road 15
    - Highway: Hwy 1, Highway 1

    Args:
        name: Route name to canonicalize

    Returns:
        Tuple of (prefix_type, route_number) where:
        - prefix_type: "interstate", "us_route", "state_route", "county_road", "highway", or None
        - route_number: The numeric route number, or None if not found
    """
    if not name or not isinstance(name, str):
        return None, None

    name_lower = name.lower().strip()

    # Try each pattern
    for pattern, route_type in _ROUTE_PREFIX_PATTERNS_COMPILED:
        if pattern.search(name_lower):
            # Extract the route number
            route_num = extract_numeric_suffix(name)
            return route_type, route_num

    return None, None


def compute_route_prefix_match(name_a: str | None, name_b: str | None) -> float:
    """Compute route prefix type matching score.

    Compares the route prefix types (Interstate, US Route, State Route, etc.)
    between two road names. Inputs must be pre-resolved strings.

    Args:
        name_a: Reference name (string or None)
        name_b: Target name (string or None)

    Returns:
        1.0 if both have the same route prefix type
        0.0 if both have different route prefix types
        NaN if either/both is not a recognized route (missing signal)
    """

    # Get route prefix types
    prefix_a, _ = canonicalize_route_name(name_a)
    prefix_b, _ = canonicalize_route_name(name_b)

    # Neither is a route - no signal
    if prefix_a is None and prefix_b is None:
        return float("nan")

    # Only one is a route - no signal
    if prefix_a is None or prefix_b is None:
        return float("nan")

    # Both are routes - compare types
    if prefix_a == prefix_b:
        return 1.0
    else:
        return 0.0


def names_likely_same_road(name_a: str | None, name_b: str | None) -> bool:
    """Quick check if two names likely refer to the same road.

    Uses multiple heuristics for a quick yes/no decision.
    """
    if not name_a or not isinstance(name_a, str) or not name_b or not isinstance(name_b, str):
        return False

    # Quick exact match
    if name_a.lower().strip() == name_b.lower().strip():
        return True

    # Normalize and compare
    norm_a = normalize_street_name(name_a)
    norm_b = normalize_street_name(name_b)

    if norm_a == norm_b:
        return True

    # High token set ratio (handles "Main St" vs "N Main Street")
    if fuzz.token_set_ratio(norm_a, norm_b) >= 90:
        return True

    # Check numeric suffix for numbered routes
    num_a = extract_numeric_suffix(name_a)
    num_b = extract_numeric_suffix(name_b)

    if num_a is not None and num_b is not None and num_a == num_b:
        # Both have same number, check if route-like
        route_words = ["interstate", "highway", "route", "us", "sr", "i-", "hwy"]
        a_is_route = any(w in name_a.lower() for w in route_words)
        b_is_route = any(w in name_b.lower() for w in route_words)

        if a_is_route and b_is_route:
            return True

    return False
