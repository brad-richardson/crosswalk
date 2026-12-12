"""Pytest configuration and fixtures."""

import os
from pathlib import Path

# The engine compiles in memory by default; the suite opts in to numba's disk cache so each
# xdist worker doesn't recompile everything (crosswalk_engine._jit). Set before any import.
os.environ.setdefault("CROSSWALK_ENGINE_NUMBA_CACHE", "1")

import geopandas as gpd
import pytest
from shapely import LineString

# =============================================================================
# Holdout Fixtures
# =============================================================================


@pytest.fixture
def v1_holdout_current():
    """Make the v1.0 read's state current again for one test: its datasets held out,
    Sapporo reserved, no test tiles.

    No whole dataset is held out since 2026-12-11, and none is reserved since 2026-12-12
    (``crosswalk.evaluation.holdout``). Tests of the dataset-level mechanism (left out by
    default, ``--include-holdout``, refusals, city overlap) use the v1.0 set as a stand-in,
    on synthetic label trees. The test tiles are tested in ``unit/test_tile_split.py``.
    """
    from crosswalk.evaluation.holdout import v1_read_holdout

    with v1_read_holdout():
        yield


# =============================================================================
# Label Data Fixtures
# =============================================================================


@pytest.fixture
def labels_dir() -> Path:
    """Return the path to the labels directory."""
    return Path(__file__).parent.parent / "labels"


@pytest.fixture
def simple_cross() -> gpd.GeoDataFrame:
    """Two crossing lines forming an X."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["Line A", "Line B"],
            "geometry": [
                LineString([(0, 0), (10, 10)]),
                LineString([(0, 10), (10, 0)]),
            ],
        },
        crs="EPSG:32610",  # UTM zone 10N (meters)
    )


@pytest.fixture
def simple_grid() -> gpd.GeoDataFrame:
    """4x4 grid of roads (5x5 = 25 intersections)."""
    lines = []
    ids = []
    names = []

    # Horizontal lines
    for i, y in enumerate(range(0, 50, 10)):
        lines.append(LineString([(0, y), (40, y)]))
        ids.append(f"h_{i}")
        names.append(f"Street {i + 1}")

    # Vertical lines
    for i, x in enumerate(range(0, 50, 10)):
        lines.append(LineString([(x, 0), (x, 40)]))
        ids.append(f"v_{i}")
        names.append(f"Avenue {i + 1}")

    return gpd.GeoDataFrame(
        {"id": ids, "name": names, "geometry": lines},
        crs="EPSG:32610",
    )


@pytest.fixture
def bridge_over_road() -> gpd.GeoDataFrame:
    """Two crossing lines where one is a bridge (should not intersect)."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["Main Street", "Highway Bridge"],
            "bridge": [False, True],
            "tunnel": [False, False],
            "layer": [0, 1],
            "geometry": [
                LineString([(0, 5), (10, 5)]),  # Ground level road
                LineString([(5, 0), (5, 10)]),  # Bridge crossing over
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def parallel_lines() -> gpd.GeoDataFrame:
    """Two parallel lines for feature testing."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["Road A", "Road B"],
            "geometry": [
                LineString([(0, 0), (100, 0)]),
                LineString([(0, 10), (100, 10)]),
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def perpendicular_lines() -> gpd.GeoDataFrame:
    """Two perpendicular lines for feature testing."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["East-West Road", "North-South Road"],
            "geometry": [
                LineString([(0, 0), (100, 0)]),
                LineString([(50, -50), (50, 50)]),
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def t_junction() -> gpd.GeoDataFrame:
    """T-junction where one line ends on another (touches but doesn't cross)."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["Main Road", "Side Street"],
            "geometry": [
                LineString([(0, 0), (100, 0)]),  # Main road
                LineString([(50, 50), (50, 0)]),  # Side street ends at main road
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def bridge_with_string_values() -> gpd.GeoDataFrame:
    """Bridge with OSM-style string values like 'yes', 'no'."""
    return gpd.GeoDataFrame(
        {
            "id": [1, 2, 3],
            "name": ["Ground Road", "Bridge", "Tunnel Exit"],
            "bridge": ["no", "yes", "no"],  # OSM style strings
            "tunnel": ["no", "no", "no"],
            "layer": [0, 1, 0],
            "geometry": [
                LineString([(0, 5), (10, 5)]),  # Ground level
                LineString([(5, 0), (5, 10)]),  # Bridge over
                LineString([(7, 0), (7, 10)]),  # Ground level, near bridge
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def lines_epsg4326() -> gpd.GeoDataFrame:
    """Lines in EPSG:4326 (geographic CRS) for auto-projection testing.

    These are roughly in Portland, OR area.
    """
    return gpd.GeoDataFrame(
        {
            "id": [1, 2],
            "name": ["Line A", "Line B"],
            "geometry": [
                LineString([(-122.6, 45.5), (-122.5, 45.5)]),  # ~8km line
                LineString([(-122.55, 45.45), (-122.55, 45.55)]),  # ~11km line
            ],
        },
        crs="EPSG:4326",
    )


# =============================================================================
# Integration Test Fixtures
# =============================================================================


@pytest.fixture
def reference_gdf() -> gpd.GeoDataFrame:
    """Reference network with two connected segments."""
    return gpd.GeoDataFrame(
        {
            "id": ["ref_1", "ref_2"],
            "name": ["Main St", "Oak Ave"],
            "geometry": [
                LineString([(0, 0), (100, 0)]),  # Horizontal
                LineString([(100, 0), (100, 100)]),  # Vertical, connects at (100, 0)
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def target_matched_gdf() -> gpd.GeoDataFrame:
    """Target segments that match reference."""
    return gpd.GeoDataFrame(
        {
            "local_id": ["t_1"],
            "name": ["Main Street"],
            "geometry": [
                LineString([(0, 5), (100, 5)]),  # Parallel to Main St
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def target_unmatched_gdf() -> gpd.GeoDataFrame:
    """Target segments without matches."""
    return gpd.GeoDataFrame(
        {
            "local_id": ["t_new_1", "t_orphan"],
            "name": ["New Rd", "Orphan Rd"],
            "geometry": [
                LineString([(50, 0), (50, 50)]),  # Connects to Main St
                LineString([(200, 200), (250, 250)]),  # Disconnected orphan
            ],
        },
        crs="EPSG:32610",
    )


@pytest.fixture
def match_results():
    """Match results for target_matched."""

    class MockMatchResult:
        def __init__(self, ref_id, target_id, confidence):
            self.ref_id = ref_id
            self.target_id = target_id
            self.confidence = confidence

    return [
        MockMatchResult("ref_1", "t_1", 0.9),
    ]


@pytest.fixture
def mock_endpoint_features():
    """Mock endpoint features for tests that don't focus on endpoint proximity.

    Since compute_pair_features() now requires endpoint_features to be provided
    (computed on aligned portion endpoints), tests that aren't specifically testing
    endpoint features can use this fixture.
    """
    return {
        "min_endpoint_proximity_m": 0.0,
        "max_endpoint_proximity_m": 0.0,
        "shared_endpoint_count": 0,
    }


# Make the mock available as a constant for tests that don't use fixtures
MOCK_ENDPOINT_FEATURES = {
    "min_endpoint_proximity_m": 0.0,
    "max_endpoint_proximity_m": 0.0,
    "shared_endpoint_count": 0,
}

# Mock topology features using degree 2 (typical mid-block) rather than
# degree 1 (dead end default) to verify values are actually passed through.
MOCK_TOPOLOGY_FEATURES = {
    "from_degree": 2,
    "to_degree": 2,
    "is_dead_end": False,
    "is_intersection": False,
    "degree_signature": (2, 2),
}
