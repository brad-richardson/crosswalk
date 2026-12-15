"""Rings and loops in metres around the origin, and one ``ring_tags`` test in degrees."""

import numpy as np
import pandas as pd
import shapely
from helpers import metric_line, wkb_series
from shapely import LineString

from crosswalk_engine.rings import (
    find_faces,
    line_tags,
    loop_entries,
    ring_crossings,
    ring_tags,
    stretches,
)


def arc(cx, cy, r, a0_deg, a1_deg, step_deg=10):
    """A LineString along a circle from ``a0_deg`` to ``a1_deg``."""
    angles = list(np.arange(a0_deg, a1_deg + 1e-9, step_deg))
    if not angles or angles[-1] < a1_deg - 1e-9:
        angles.append(a1_deg)
    theta = np.radians(np.mod(angles, 360.0))  # pieces cut at one angle share their end
    return LineString(np.column_stack([cx + r * np.cos(theta), cy + r * np.sin(theta)]))


def circle_pieces(cx, cy, r, cuts_deg):
    """The arcs between consecutive cut angles, wrapping round the circle."""
    cuts = sorted(cuts_deg)
    pieces = []
    for at, start in enumerate(cuts):
        end = cuts[(at + 1) % len(cuts)]
        if end <= start:
            end += 360
        pieces.append(arc(cx, cy, r, start, end))
    return pieces


def arm(cx, cy, r0, r1, deg):
    """A straight line from radius ``r0`` to radius ``r1`` at ``deg``."""
    theta = np.radians(deg)
    return LineString(
        [
            (cx + r0 * np.cos(theta), cy + r0 * np.sin(theta)),
            (cx + r1 * np.cos(theta), cy + r1 * np.sin(theta)),
        ]
    )


def roundabout_lines():
    """A circle of radius 15 in 4 arcs, and 4 arms out to radius 60."""
    lines = circle_pieces(0, 0, 15, [45, 135, 225, 315])
    lines += [arm(0, 0, 15, 60, deg) for deg in (0, 90, 180, 270)]
    return np.array(lines, dtype=object)


def loop_lines():
    """An approach from the west, and a circle of radius 12 centred at (12, 0) in 2 arcs."""
    lines = [LineString([(-80, 0), (0, 0)])]
    lines += circle_pieces(12, 0, 12, [180, 0])
    return np.array(lines, dtype=object)


def ellipse_pieces(cx, cy, a, b, cuts_deg):
    """The arcs of an ellipse between consecutive cut angles."""
    cuts = sorted(cuts_deg)
    pieces = []
    for at, start in enumerate(cuts):
        end = cuts[(at + 1) % len(cuts)]
        if end <= start:
            end += 360
        angles = list(np.arange(start, end + 1e-9, 10))
        if angles[-1] < end - 1e-9:
            angles.append(end)
        theta = np.radians(np.mod(angles, 360.0))
        pieces.append(
            LineString(
                np.column_stack([cx + a * np.cos(theta), cy + b * np.sin(theta)])
            )
        )
    return pieces


def ellipse_lines(a, b):
    """An ellipse in 4 arcs, and 4 arms from it to 40 m beyond it."""
    lines = ellipse_pieces(0, 0, a, b, [45, 135, 225, 315])
    for deg in (0, 90, 180, 270):
        theta = np.radians(deg)
        on = (a * np.cos(theta), b * np.sin(theta))
        out = (on[0] + 40 * np.cos(theta), on[1] + 40 * np.sin(theta))
        lines.append(LineString([on, out]))
    return np.array(lines, dtype=object)


def test_roundabout():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert faces.kind.tolist() == ["roundabout"]
    assert faces.arms.tolist() == [4]
    assert faces.line_face.tolist() == [0, 0, 0, 0, -1, -1, -1, -1]
    assert faces.line_full.tolist() == [
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_two_arm_ring():
    lines = circle_pieces(0, 0, 10, [0, 180])
    lines += [arm(0, 0, 10, 60, 0), arm(0, 0, 10, 60, 180)]
    lines = np.array(lines, dtype=object)
    faces = find_faces(lines)
    assert faces.kind.tolist() == ["ring2"]
    assert faces.arms.tolist() == [2]
    assert faces.line_face.tolist() == [0, 0, -1, -1]
    assert faces.line_full.tolist() == [True, True, False, False]


def test_loop():
    lines = loop_lines()
    faces = find_faces(lines)
    assert faces.kind.tolist() == ["loop"]
    assert faces.arms.tolist() == [1]
    assert faces.line_face.tolist() == [-1, 0, 0]
    assert faces.line_full.tolist() == [False, True, True]
    assert np.hypot(*(faces.neck[0] - np.array([0.0, 0.0]))) < 1.0


def test_long_loop_excluded():
    lines = [
        LineString([(-80, 0), (0, 0)]),
        LineString([(0, -20), (80, -20)]),
        LineString([(80, -20), (80, 20)]),
        LineString([(80, 20), (0, 20)]),
        LineString([(0, 20), (0, -20)]),
    ]
    faces = find_faces(np.array(lines, dtype=object))
    assert len(faces.polygon) == 0
    assert faces.line_face.tolist() == [-1] * 5


def test_service_ring_excluded():
    lines = roundabout_lines()
    faces = find_faces(lines, ["service"] * 4 + ["residential"] * 4)
    assert len(faces.polygon) == 0
    faces = find_faces(lines, ["residential"] * 4 + ["service"] * 4)
    assert faces.kind.tolist() == ["roundabout"]
    assert faces.arms.tolist() == [4]


def test_foot_ring_excluded():
    lines = roundabout_lines()
    faces = find_faces(lines, ["footway"] * 4 + ["residential"] * 4)
    assert len(faces.polygon) == 0


def test_city_block_excluded():
    lines = [
        LineString([(0, 0), (80, 0)]),
        LineString([(80, 0), (80, 80)]),
        LineString([(80, 80), (0, 80)]),
        LineString([(0, 80), (0, 0)]),
        LineString([(-40, -40), (0, 0)]),
        LineString([(80, 0), (120, -40)]),
        LineString([(80, 80), (120, 120)]),
        LineString([(0, 80), (-40, 120)]),
    ]
    faces = find_faces(np.array(lines, dtype=object))
    assert len(faces.polygon) == 0


def test_too_wide_excluded():
    faces = find_faces(ellipse_lines(46, 32))
    assert len(faces.polygon) == 0
    faces = find_faces(ellipse_lines(36, 32))
    assert faces.kind.tolist() == ["roundabout"]
    assert faces.arms.tolist() == [4]


def test_oval_is_not_a_ring():
    assert len(find_faces(ellipse_lines(30, 20)).polygon) == 0
    faces = find_faces(ellipse_lines(30, 25))
    assert faces.kind.tolist() == ["roundabout"]


def test_square_is_not_a_ring():
    lines = [
        LineString([(0, 0), (30, 0)]),
        LineString([(30, 0), (30, 30)]),
        LineString([(30, 30), (0, 30)]),
        LineString([(0, 30), (0, 0)]),
        LineString([(-40, 0), (0, 0)]),
        LineString([(30, 30), (70, 30)]),
        LineString([(30, 0), (30, -40)]),
    ]
    assert len(find_faces(np.array(lines, dtype=object)).polygon) == 0


def test_turning_circle_with_driveways_is_a_loop():
    lines = list(loop_lines())
    lines += [arm(12, 0, 12, 40, 60), arm(12, 0, 12, 40, -60)]
    faces = find_faces(
        np.array(lines, dtype=object), ["residential"] * 3 + ["service"] * 2
    )
    assert faces.kind.tolist() == ["loop"]
    assert faces.arms.tolist() == [1]
    assert np.hypot(*(faces.neck[0] - np.array([0.0, 0.0]))) < 1.0
    faces = find_faces(np.array(lines, dtype=object))
    assert faces.kind.tolist() == ["roundabout"]


def test_closed_circle_with_no_road_is_not_a_loop():
    lines = circle_pieces(0, 0, 12, [0, 180]) + [arm(0, 0, 12, 40, 90)]
    faces = find_faces(np.array(lines, dtype=object), ["residential"] * 2 + ["service"])
    assert len(faces.polygon) == 0


def test_small_face_in_a_junction_is_not_a_loop():
    # Two roads cross with a small diamond where they meet: four roads leave it.
    lines = [
        LineString([(-3, 0), (0, 3)]),
        LineString([(0, 3), (3, 0)]),
        LineString([(3, 0), (0, -3)]),
        LineString([(0, -3), (-3, 0)]),
        LineString([(-60, 0), (-3, 0)]),
        LineString([(3, 0), (60, 0)]),
        LineString([(0, 3), (0, 60)]),
        LineString([(0, -60), (0, -3)]),
    ]
    faces = find_faces(np.array(lines, dtype=object))
    assert "loop" not in faces.kind.tolist()


def test_order_does_not_matter():
    lines = roundabout_lines()
    faces = find_faces(lines)
    reversed_lines = [
        LineString(shapely.get_coordinates(line)[::-1]) for line in lines[::-1]
    ]
    reversed_lines.append(LineString([(1000, 1000), (1100, 1000)]))
    shuffled = find_faces(np.array(reversed_lines, dtype=object))
    assert shapely.equals_exact(
        faces.polygon, shuffled.polygon, tolerance=1e-9
    ).tolist() == [True]
    assert np.allclose(faces.perimeter, shuffled.perimeter)
    shared = [faces.line_face[len(lines) - 1 - at] for at in range(len(lines))]
    assert shuffled.line_face[: len(lines)].tolist() == shared
    assert shuffled.line_face[-1] == -1


def _crossing(faces, lines, row, other):
    other = np.array([other], dtype=object)
    return bool(ring_crossings(faces, lines, np.array([row]), other, other.copy())[0])


def test_ring_arc_against_spoke_is_dropped():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert _crossing(faces, lines, 0, LineString([(15, 0), (0, 0)]))


def test_ring_arc_against_through_line_is_dropped():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert _crossing(faces, lines, 0, LineString([(-60, 0), (60, 0)]))


def test_ring_arc_against_concentric_arc_is_kept():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert not _crossing(faces, lines, 0, arc(0, 0, 13, 45, 135))


def test_ring_arc_against_approach_is_kept():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert not _crossing(faces, lines, 0, LineString([(15, 0), (60, 0)]))


def test_arm_against_spoke_is_dropped():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert _crossing(faces, lines, 4, LineString([(15, 0), (0, 0)]))


def test_arm_against_carried_on_approach_is_kept():
    lines = roundabout_lines()
    faces = find_faces(lines)
    assert not _crossing(faces, lines, 4, LineString([(60, 0), (0, 0)]))


def test_loop_arc_against_stub_is_kept():
    lines = loop_lines()
    faces = find_faces(lines)
    assert not _crossing(faces, lines, 1, LineString([(-80, 0), (12, 0)]))


def _loop_result(lines, classes=None):
    faces = find_faces(loop_lines())
    return loop_entries(faces, np.array(lines, dtype=object), classes).tolist()


def test_loop_entry_to_centre():
    assert _loop_result([LineString([(-80, 0), (12, 0)])]) == [0]


def test_loop_entry_to_far_rim():
    assert _loop_result([LineString([(-80, 0), (23, 0)])]) == [0]


def test_loop_entry_stopping_at_neck():
    assert _loop_result([LineString([(-80, 0), (0.5, 0)])]) == [-1]


def test_loop_entry_passing_the_neck():
    assert _loop_result([LineString([(0, -80), (0, 80)])]) == [-1]


def test_loop_entry_that_is_not_a_dead_end():
    lines = [LineString([(-80, 0), (12, 0)]), LineString([(12, 0), (12, 30)])]
    assert _loop_result(lines) == [-1, -1]


def test_loop_entry_when_the_other_network_draws_the_loop():
    lines = [LineString([(-80, 0), (12, 0)])] + circle_pieces(12, 0, 12, [180, 0])
    assert _loop_result(lines)[0] == -1


def test_loop_entry_from_the_side():
    assert _loop_result([LineString([(12, 60), (12, 0)])]) == [-1]


def test_loop_entry_on_a_footway():
    assert _loop_result([LineString([(-80, 0), (12, 0)])], ["footway"]) == [-1]


def _tags(lines_a, lines_b):
    return line_tags(
        find_faces(lines_a), lines_a, None, find_faces(lines_b), lines_b, None
    )


def test_ring_with_a_node_in_the_other_network():
    lines_a = roundabout_lines()
    lines_b = np.array(
        [
            LineString(
                [(60 * np.cos(np.radians(d)), 60 * np.sin(np.radians(d))), (0, 0)]
            )
            for d in (0, 90, 180, 270)
        ],
        dtype=object,
    )
    tags_a, tags_b = _tags(lines_a, lines_b)
    assert tags_a.tolist() == ["ring_no_counterpart"] * 4 + [None] * 4
    assert tags_b.tolist() == [None] * 4


def test_spokes_inside_a_ring_are_tagged():
    lines_a = roundabout_lines()
    arcs = circle_pieces(0, 0, 16, [45, 135, 225, 315])
    spokes = [
        LineString([(16 * np.cos(np.radians(d)), 16 * np.sin(np.radians(d))), (0, 0)])
        for d in (0, 90, 180, 270)
    ]
    lines_b = np.array(arcs + spokes, dtype=object)
    tags_a, tags_b = _tags(lines_a, lines_b)
    assert tags_a.tolist() == [None] * 8
    assert tags_b.tolist() == [None] * 4 + ["inside_ring"] * 4


def test_ring_with_nothing_nearby_has_no_tags():
    lines_a = roundabout_lines()
    lines_b = np.array([LineString([(1000, 1000), (1060, 1000)])], dtype=object)
    tags_a, tags_b = _tags(lines_a, lines_b)
    assert tags_a.tolist() == [None] * 8
    assert tags_b.tolist() == [None]


def _in_degrees(line):
    return metric_line(*[tuple(point) for point in shapely.get_coordinates(line)])


def test_ring_tags_in_degrees():
    lines_a = roundabout_lines()
    lines_b = np.array(
        [
            LineString(
                [(60 * np.cos(np.radians(d)), 60 * np.sin(np.radians(d))), (0, 0)]
            )
            for d in (0, 90, 180, 270)
        ],
        dtype=object,
    )
    road_ids = [f"a{at}" for at in range(4)] + [f"w{at}" for at in range(4)]
    segment_ids = [f"b{at}" for at in range(4)]
    roads = pd.DataFrame(
        {
            "id": road_ids,
            "geometry": wkb_series([_in_degrees(l) for l in lines_a]).tolist(),
        }
    )
    segments = pd.DataFrame(
        {
            "id": segment_ids,
            "geometry": wkb_series([_in_degrees(l) for l in lines_b]).tolist(),
        }
    )
    links = pd.DataFrame({"id": ["a0"], "base_id": ["b0"]})
    found = ring_tags(links, roads, segments)
    assert found.columns.tolist() == ["network", "id", "tag"]
    assert found["network"].tolist() == ["roads"] * 3
    assert found["id"].tolist() == ["a1", "a2", "a3"]
    assert found["tag"].tolist() == ["ring_no_counterpart"] * 3


def test_stretches():
    line = LineString([(0, 0), (100, 0)])
    found = stretches(
        np.array([line], dtype=object), np.array([10.0]), np.array([30.0])
    )
    assert shapely.length(found[0]) == 20.0
    assert shapely.get_coordinates(found[0])[0].tolist() == [10.0, 0.0]


def test_loop_with_a_road_by_its_far_side_is_not_a_loop():
    lines = list(loop_lines()) + [LineString([(26, -40), (26, 40)])]
    faces = find_faces(np.array(lines, dtype=object))
    assert "loop" not in faces.kind.tolist()


def test_lasso_drawn_as_one_line_is_a_loop():
    circle = shapely.get_coordinates(arc(12, 0, 12, 180, 540))
    line = LineString(np.vstack([[(-80, 0)], circle]))
    faces = find_faces(np.array([line], dtype=object))
    assert faces.kind.tolist() == ["loop"]
    assert np.hypot(*(faces.neck[0] - np.array([0.0, 0.0]))) < 1.0


def divided_road_circle():
    """A circle of radius 12 at (0, 0) with two one-way carriageways leaving it southward."""
    lines = circle_pieces(0, 0, 12, [240, 300])
    for deg in (240, 300):
        theta = np.radians(deg)
        x = 12 * np.cos(theta)
        lines.append(LineString([(x, 12 * np.sin(theta)), (x, -80)]))
    return lines


def test_turning_circle_at_a_divided_road_end_is_a_loop():
    lines = np.array(divided_road_circle(), dtype=object)
    faces = find_faces(lines)
    assert faces.kind.tolist() == ["loop"]
    assert faces.arms.tolist() == [1]
    assert np.hypot(*(faces.neck[0] - np.array([0.0, -10.4]))) < 1.0
    stub = np.array([LineString([(0, -80), (0, 0)])], dtype=object)
    assert loop_entries(faces, stub, None).tolist() == [0]


def test_two_arms_heading_apart_are_not_a_divided_road():
    lines = circle_pieces(0, 0, 12, [180, 270])
    lines += [arm(0, 0, 12, 60, 180), arm(0, 0, 12, 60, 270)]
    faces = find_faces(np.array(lines, dtype=object))
    assert faces.kind.tolist() == ["ring2"]


def test_service_line_running_on_past_the_rim_is_an_arm():
    # A U hanging off a service road that runs on both ways: a through route, not a loop.
    lines = [
        LineString([(-60, 0), (60, 0)]),
        LineString([(-10, 0), (-10, -15), (-5, -22), (5, -22), (10, -15), (10, 0)]),
        LineString([(0, 0), (0, 60)]),
    ]
    faces = find_faces(
        np.array(lines, dtype=object), ["service", "residential", "residential"]
    )
    assert "loop" not in faces.kind.tolist()


def test_service_line_leading_on_to_a_road_is_an_arm():
    lines = list(loop_lines())
    lines.append(arm(12, 0, 12, 40, 60))
    end = shapely.get_coordinates(lines[-1])[-1]
    lines.append(LineString([end, end + np.array([60.0, 0.0])]))
    classes = ["residential"] * 3 + ["service", "residential"]
    faces = find_faces(np.array(lines, dtype=object), classes)
    assert "loop" not in faces.kind.tolist()
