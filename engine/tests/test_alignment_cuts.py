"""Alignment edge cases: lines that touch in a point, cuts that leave slivers, and a short
segment on a long road.

Each test failed before FEATURE_VERSION 2026-12-10.2.
"""

import numpy as np
import pytest
import shapely
from shapely import LineString

from crosswalk_engine.alignment import AlignmentResult, create_subline
from crosswalk_engine.contract import FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features, extract_aligned_part
from crosswalk_engine.geometry import compute_intersection_overlap_features
from crosswalk_engine.kernels import compute_continuation_along_heading_numba


def _reverse(line: LineString) -> LineString:
    return LineString(list(line.coords)[::-1])


def _features(segment: LineString, road: LineString) -> dict[str, float]:
    result = compute_features(Roads([segment]), Roads([road]))
    return dict(zip(FEATURE_NAMES, result.matrix[0], strict=True))


# Two lines that touch in one point: rounding left the road's overlap one ulp long, end
# before start, and its part a line of 2e-15 m instead of the whole road.
TOUCH_SEGMENT = LineString([(0, 0), (31.915, 25.049)])
TOUCH_ROAD = LineString([(-2.489, -1.473), (50.336, -67.299)])


def test_a_point_overlap_compares_the_whole_lines():
    result = compute_features(Roads([TOUCH_SEGMENT]), Roads([TOUCH_ROAD]))
    alignment = result.alignments[0]
    assert alignment.dataset_end_frac >= alignment.dataset_start_frac
    assert alignment.overture_end_frac >= alignment.overture_start_frac
    assert alignment.dataset_coverage < 1e-9
    road_part = extract_aligned_part(
        TOUCH_ROAD, alignment.dataset_start_frac, alignment.dataset_end_frac
    )
    assert road_part is TOUCH_ROAD
    row = dict(zip(FEATURE_NAMES, result.matrix[0], strict=True))
    assert row["min_length_m"] > 1


def _short_segment_on_a_long_road() -> tuple[LineString, LineString]:
    """A 16 m, two-point segment 1 m beside a 7.5 km winding road, drawn against it.

    The search's grid steps a 24th of the road (313 m) and the road's own seeds all land on
    one end of the segment, so before the segment's midpoint seeded the search it found no
    overlap here and compared the whole 7.5 km road with the segment.
    """
    x = np.arange(0.0, 7530.0, 30.0)
    road = LineString(np.c_[x, 150.0 * np.sin(2 * np.pi * x / 400.0)])
    start = road.interpolate(0.71 * road.length)
    end = road.interpolate(0.71 * road.length + 16.3)
    return LineString([(end.x, end.y + 1.0), (start.x, start.y + 1.0)]), road


@pytest.mark.parametrize("reverse_segment", [False, True])
@pytest.mark.parametrize("reverse_road", [False, True])
def test_a_short_segment_finds_its_place_on_a_long_road(reverse_segment, reverse_road):
    segment, road = _short_segment_on_a_long_road()
    segment = _reverse(segment) if reverse_segment else segment
    road = _reverse(road) if reverse_road else road
    row = _features(segment, road)
    assert row["aligned_length_m"] > 15
    assert row["hausdorff_distance_m"] < 5


@pytest.mark.parametrize("gap", [0.0, 1e-12, -1e-12, 1e-11])
def test_create_subline_has_no_part_for_a_point(gap):
    line = LineString([(0, 0), (85, 0)])
    assert create_subline(line, 0.4, 0.4 + gap) is None


def test_create_subline_merges_a_vertex_left_by_a_cut():
    # The cut lands 6.5e-7 m past the corner: the part's last step is that sliver.
    line = LineString([(20, 0), (0, 0), (0, 30)])
    part = create_subline(line, 0.0, (20 + 6.5e-7) / 50)
    steps = np.hypot(*np.diff(shapely.get_coordinates(part), axis=0).T)
    assert steps.min() >= 1e-6
    assert part.length == pytest.approx(20, abs=1e-5)


def test_continuation_skips_the_sliver_a_cut_leaves():
    """A cut 6.5e-7 m past a corner left a sideways sliver that ended the walk at once."""
    segment = LineString([(0, 0), (-30, 0)])  # runs west from the corner
    road = LineString([(20, 0), (0, 0), (0, 30)])  # comes from the east, turns north
    alignment = AlignmentResult(0.0, 1.0, (20 + 6.5e-7) / 50, 1.0)
    features = compute_intersection_overlap_features(segment, road, alignment)
    assert features["post_node_continuation_m"] == pytest.approx(20, abs=1e-3)


def test_continuation_kernel_skips_sub_micrometre_steps():
    coords = np.array([[0.0, 6.5e-7], [0.0, 0.0], [20.0, 0.0]])
    assert compute_continuation_along_heading_numba(
        coords, 1.0, 0.0, 0.5
    ) == pytest.approx(20)
