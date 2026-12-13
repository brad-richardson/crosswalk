"""The geometry helpers' answers for degenerate input: no length, no lines, no alignment."""

import math

import numpy as np
from shapely import LineString

from crosswalk_engine.geometry import (
    MAX_DISTANCE_METERS,
    compute_collinear_gap_ratio,
    compute_edge_distance_rmse,
    compute_intersection_overlap_features,
    compute_offset_stats,
    compute_perpendicular_offset_batch,
    compute_sinuosity,
    percentile_sorted,
)

LINE = LineString([(0, 0), (100, 0)])
POINT_LIKE = LineString([(5, 5), (5, 5)])  # no length


def test_percentiles_of_one_value_and_at_the_top():
    assert percentile_sorted(np.array([4.0]), 25.0) == 4.0
    values = np.array([1.0, 2.0, 3.0])
    assert percentile_sorted(values, 100.0) == np.percentile(values, 100.0) == 3.0


def test_a_line_without_length_is_straight():
    assert compute_sinuosity(POINT_LIKE) == 1.0


def test_lines_without_length_neither_overlap_nor_are_near():
    for a, b in ((POINT_LIKE, LINE), (LINE, POINT_LIKE)):
        assert compute_collinear_gap_ratio(a, b) == 1.0
        assert compute_edge_distance_rmse(a, b) == MAX_DISTANCE_METERS


def test_offsets_that_include_nan_give_nan_statistics():
    stats = compute_offset_stats(np.array([1.0, 2.0, np.nan]))
    assert all(math.isnan(value) for value in stats)


def test_no_usable_lines_give_infinite_offsets():
    lines = np.array([None, LineString()], dtype=object)
    anchors = np.array([LINE, LINE], dtype=object)
    stats = compute_perpendicular_offset_batch(lines, anchors)
    assert all(np.isinf(value).all() for value in stats)
    empty = compute_perpendicular_offset_batch(np.array([], dtype=object), np.array([]))
    assert all(len(value) == 0 for value in empty)


def test_no_alignment_means_nothing_is_known_where_the_overlap_ends():
    features = compute_intersection_overlap_features(LINE, LINE, None)
    assert features.keys() == {
        "post_node_continuation_m",
        "endpoint_heading_divergence",
    }
    assert all(math.isnan(value) for value in features.values())
