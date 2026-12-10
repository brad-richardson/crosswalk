"""An offset where the lines never agree is not an overlap.

The offset search scores a perpendicular crossing by its first sample alone, since every
later sample fails the direction check. The offset it picks puts one end of the overlap
near the crossing and the rest up to the segment's length away. ``linestring_alignment``
used to report that whole window as the overlap: all of the segment, and a stretch of the
road that leaves it. It also happened where the search missed a short segment on a long,
winding road.
"""

import numpy as np
import pytest
from crosswalk_engine.alignment import (
    _closest_approach,
    _detect_divergence_endpoints,
    _find_agreeing_stretch,
    create_subline,
    linestring_alignment,
    prepare_line_data,
)
from crosswalk_engine.contract import FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from shapely.geometry import LineString
from shapely.ops import substring

SEGMENT = LineString([(0, 0), (100, 0)])


def _fractions(alignment) -> tuple[float, float, float, float]:
    return (
        alignment.overture_start_frac,
        alignment.overture_end_frac,
        alignment.dataset_start_frac,
        alignment.dataset_end_frac,
    )


def _crossing_at(angle_degrees: float) -> LineString:
    """A 1 km road through the middle of ``SEGMENT`` at an angle to it."""
    across = 500 * np.cos(np.radians(angle_degrees))
    up = 500 * np.sin(np.radians(angle_degrees))
    return LineString([(50 - across, -up), (50 + across, up)])


CROSSINGS = {
    # name: (segment, road, segment fraction and road fraction at the crossing)
    "long road across a short segment": (
        SEGMENT,
        LineString([(37, -3000), (37, 1000)]),
        (0.37, 0.75),
    ),
    "lines of equal length": (SEGMENT, LineString([(50, -50), (50, 50)]), (0.5, 0.5)),
    "short road across a long segment": (
        LineString([(0, 0), (1000, 0)]),
        LineString([(500, -30), (500, 30)]),
        (0.5, 0.5),
    ),
    "at 80 degrees": (SEGMENT, _crossing_at(80), (0.5, 0.5)),
    "passing the segment's end without touching": (
        SEGMENT,
        LineString([(110, -300), (110, 300)]),
        (1.0, 0.5),
    ),
}


@pytest.mark.parametrize("name", CROSSINGS)
def test_crossing_lines_share_no_stretch(name):
    segment, road, (segment_at, road_at) = CROSSINGS[name]

    alignment = linestring_alignment(segment, road)

    assert alignment.overture_coverage == 0
    assert alignment.dataset_coverage == 0
    assert alignment.overture_start_frac == pytest.approx(segment_at, abs=1e-6)
    assert alignment.dataset_start_frac == pytest.approx(road_at, abs=1e-6)
    assert create_subline(road, alignment.dataset_start_frac, alignment.dataset_end_frac) is None


@pytest.mark.parametrize("name", CROSSINGS)
def test_crossing_is_the_same_in_either_direction(name):
    segment, road, _ = CROSSINGS[name]

    forward = linestring_alignment(segment, road)
    backward = linestring_alignment(segment, LineString(road.coords[::-1]))

    assert backward.overture_start_frac == pytest.approx(forward.overture_start_frac, abs=1e-6)
    assert backward.dataset_start_frac == pytest.approx(1 - forward.dataset_start_frac, abs=1e-6)
    assert backward.dataset_coverage == 0


def test_crossing_features_describe_no_overlap():
    segment, road, _ = CROSSINGS["long road across a short segment"]

    row = dict(zip(FEATURE_NAMES, compute_features(Roads([segment]), Roads([road])).matrix[0]))

    assert row["ref_coverage"] == 0
    assert row["target_coverage"] == 0
    assert row["aligned_length_m"] == 0
    # With no stretch to compare, the whole lines are compared.
    assert row["hausdorff_distance_m"] == pytest.approx(3000, abs=1)
    assert row["heading_delta"] == pytest.approx(90, abs=1)


# Overlaps with a stretch that agrees are exactly what they were before the fix. The fork's
# moved by under 1e-6 m when 2026-12-10.2 also searched from the segment's midpoint.
UNCHANGED = {
    "segment inside a long road": (
        SEGMENT,
        LineString([(-3000, 3), (-100, 3), (200, 3), (1000, 3)]),
        (0.0, 1.0, 0.7499999994665807, 0.7749999994665807),
        False,
    ),
    "road turns away at the segment's end": (
        SEGMENT,
        LineString([(0, 2), (100, 2), (100, 4000)]),
        (0.0, 1.0, 0.0, 0.02440214738897023),
        False,
    ),
    # Under 60 degrees the lines count as parallel while they are within 20 m.
    "crossing at 45 degrees": (
        SEGMENT,
        LineString([(-950, -1000), (1050, 1000)]),
        (0.25806451612903225, 0.7419354838709676, 0.4914475291132458, 0.5085549512387268),
        False,
    ),
    "reversed, partly overlapping": (
        LineString([(0, 0), (300, 0)]),
        LineString([(500, 4), (150, 4)]),
        (0.49999999955811414, 1.0, 0.5714285710498122, 1.0),
        True,
    ),
    "fork": (
        LineString([(0, 0), (200, 0), (400, 0)]),
        LineString([(0, 3), (200, 3), (400, 150)]),
        (7.570815950082437e-05, 0.5806769098733391, 0.0, 0.518149193347423),
        False,
    ),
    "road starts at the segment's end": (
        SEGMENT,
        LineString([(100, 0), (100, 500)]),
        (1.0, 1.0, 0.0, 0.0),
        False,
    ),
}


@pytest.mark.parametrize("name", UNCHANGED)
def test_agreeing_overlaps_are_unchanged(name):
    segment, road, fractions, is_reversed = UNCHANGED[name]

    alignment = linestring_alignment(segment, road)

    assert _fractions(alignment) == pytest.approx(fractions, abs=1e-9)
    assert alignment.is_reversed is is_reversed


def test_segment_missed_by_the_search_is_found_on_a_winding_road():
    """The search used to stop 350 m down the road, where nothing agrees."""
    x = np.arange(0, 9001, 20.0)
    road = LineString(np.column_stack([x, 60 * np.sin(x / 40)]))
    segment = substring(road, 882.0, 952.0)

    alignment = linestring_alignment(segment, road)

    assert _fractions(alignment) == pytest.approx(
        (0.0, 1.0, 882.0 / road.length, 952.0 / road.length), abs=1e-6
    )
    assert not alignment.is_reversed


def test_closest_approach_is_exact_at_a_crossing():
    segment, road, _ = CROSSINGS["long road across a short segment"]
    segment_coords, segment_distances, segment_length = prepare_line_data(segment)
    road_coords, road_distances, _ = prepare_line_data(road)

    segment_at, road_at = _closest_approach(
        segment_coords, segment_distances, segment_length, road_coords, road_distances
    )

    assert segment_at == pytest.approx(37.0)
    assert road_at == pytest.approx(3000.0)


def test_detector_reports_whether_anything_agrees():
    segment, road, _ = CROSSINGS["lines of equal length"]
    segment_data = prepare_line_data(segment)
    parallel_data = prepare_line_data(LineString([(0, 3), (100, 3)]))
    crossing_data = prepare_line_data(road)

    assert _find_agreeing_stretch(*segment_data, *parallel_data, 0.0, 2.0) == (0.0, 1.0, True)
    assert _find_agreeing_stretch(*segment_data, *crossing_data, 0.0, 2.0) == (0.0, 1.0, False)
    # The older name keeps its two results.
    assert _detect_divergence_endpoints(*segment_data, *crossing_data, 0.0, 2.0) == (0.0, 1.0)


def test_an_exact_piece_of_a_line_is_covered_to_its_end():
    """The last sample of a line ending where the other's piece ends isn't lost to rounding."""
    import numpy as np
    import shapely
    from crosswalk_engine.alignment import linestring_alignment
    from shapely.ops import substring

    rng = np.random.default_rng(0)
    short = []
    for _ in range(300):
        length = rng.uniform(80, 800)
        x0, y0 = rng.uniform(2e5, 8e5), rng.uniform(1e6, 8e6)
        theta = rng.uniform(0, 2 * np.pi)
        end = (x0 + length * np.cos(theta), y0 + length * np.sin(theta))
        ref = shapely.LineString([(x0, y0), end])
        a, b = sorted(rng.uniform(0, 1, 2))
        if (b - a) * length < 40:
            continue
        alignment = linestring_alignment(ref, substring(ref, a * length, b * length))
        if alignment.dataset_coverage < 0.99:
            short.append(alignment.dataset_coverage)
    assert not short
