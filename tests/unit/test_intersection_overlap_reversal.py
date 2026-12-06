"""Intersection-overlap features must not depend on the target's digitisation direction.

Regression guard: post_node_continuation_m and endpoint_heading_divergence paired the
target's start boundary with the reference's start boundary even when the alignment was
reversed, so a curved road digitised backwards looked like a 90 deg divergence with no
continuation.
"""

import math

import pytest
from shapely.geometry import LineString

from crosswalk.features.alignment import linestring_alignment
from crosswalk.features.compute import _compute_intersection_overlap_features

L_REF = LineString([(0, 0), (100, 0), (100, 100)])  # 100 m east, then 100 m north


def _features(ref, target):
    alignment = linestring_alignment(ref, target)
    return alignment, _compute_intersection_overlap_features(ref, target, alignment)


def _reverse(line):
    return LineString(list(line.coords)[::-1])


def test_identical_l_digitised_backwards_has_no_divergence():
    alignment, f = _features(L_REF, _reverse(L_REF))
    assert alignment.is_reversed
    assert f["endpoint_heading_divergence"] == pytest.approx(0.0, abs=1.0)
    assert math.isnan(f["post_node_continuation_m"])  # fully aligned, no remainder


def test_reversed_continuation_past_ref_start_is_measured():
    # Same L backwards, continuing 50 m west past the ref's coord[0] end.
    target = LineString([(100, 100), (100, 0), (0, 0), (-50, 0)])
    alignment, f = _features(L_REF, target)
    assert alignment.is_reversed
    assert f["post_node_continuation_m"] == pytest.approx(50.0, abs=1.0)
    assert f["endpoint_heading_divergence"] == pytest.approx(0.0, abs=1.0)


@pytest.mark.parametrize(
    "target",
    [
        LineString([(-50, 0), (0, 0), (100, 0), (100, 100)]),  # continues past ref start
        LineString([(0, 0), (100, 0), (100, 100), (100, 160)]),  # continues past ref end
        LineString([(0, 0), (100, 0), (100, 100), (160, 100)]),  # turns off past ref end
        LineString([(-40, 30), (0, 0), (100, 0), (100, 100)]),  # turns in before ref start
        LineString([(10, 2), (100, 2), (102, 60)]),  # partial overlap, offset
    ],
    ids=["past-start", "past-end", "turn-off-end", "turn-in-start", "partial"],
)
def test_features_invariant_to_target_direction(target):
    forward_alignment, forward = _features(L_REF, target)
    reversed_alignment, backward = _features(L_REF, _reverse(target))
    assert forward_alignment.is_reversed != reversed_alignment.is_reversed
    for name, value in forward.items():
        if math.isnan(value):
            assert math.isnan(backward[name]), name
        else:
            assert backward[name] == pytest.approx(value, abs=0.5), name
