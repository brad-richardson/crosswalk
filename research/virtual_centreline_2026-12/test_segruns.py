"""Unit tests for the segment-pairing detector, on made-up geometry in metres.

Run from the repository root:
    uv run pytest research/virtual_centreline_2026-12/test_segruns.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import shapely

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "split_carriageways_2026-12"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import segruns as S  # noqa: E402


def network(ways):
    """ways: (coords, travel, name, class) tuples."""
    return S.Network(
        np.array([shapely.LineString(c) for c, *_ in ways], dtype=object),
        np.array([w[1] for w in ways], dtype=int),
        np.array([w[2] for w in ways], dtype=object),
        np.array([w[3] if len(w) > 3 else "residential" for w in ways], dtype=object),
        np.array(["" for _ in ways], dtype=object),
    )


def runs(ways, **kw):
    o = S.Options(**kw)
    net = network(ways)
    D = S.detect(net, o)
    R, M, TP, T, SD = S.build_runs(net, D)
    R["accepted"] = S.accept(R, o)
    return R, M, TP, SD


def arc(cx, cy, r, a0, a1, n=24):
    a = np.radians(np.linspace(a0, a1, n))
    # rounded so arcs share their end nodes exactly, as Overture connectors do
    return list(zip(np.round(cx + r * np.cos(a), 6), np.round(cy + r * np.sin(a), 6)))


def divided(
    gap=10.0,
    length=200.0,
    p_name="main street",
    q_name="main street",
    cuts_p=(70, 140),
    cuts_q=(50, 120),
):
    """Two antiparallel carriageways, each cut into segments at different points."""
    ways = []
    xs = [0.0, *cuts_p, length]
    ways += [([(a, 0.0), (b, 0.0)], 1, p_name) for a, b in zip(xs[:-1], xs[1:])]
    xs = [0.0, *cuts_q, length]
    ways += [([(b, gap), (a, gap)], 1, q_name) for a, b in zip(xs[:-1], xs[1:])]
    return ways


def test_divided_road_is_one_run_across_staggered_cuts():
    R, M, _, SD = runs(divided())
    acc = R[R["accepted"]]
    assert len(acc) == 1
    assert 180 <= acc["metres"].iloc[0] <= 200
    # every segment of both carriageways is in it, three on each side
    sides = SD[SD["comp"] == acc.index[0]].groupby("side")["seg"].nunique()
    assert sorted(sides) == [3, 3]


def test_unsteady_gap_is_not_refused():
    # gap widens from 5 m to 25 m and back over 600 m: no whole-run steadiness test
    x = np.linspace(0, 600, 61)
    y = 5 + 20 * np.sin(np.pi * x / 600)
    ways = [
        (list(zip(x, np.zeros_like(x))), 1, "main street"),
        (list(zip(x[::-1], y[::-1])), 1, "main street"),
    ]
    R, *_ = runs(ways)
    assert R["accepted"].sum() == 1
    assert R.loc[R["accepted"], "spread"].iloc[0] > 0.35  # the old rule would refuse it


def lens(name="main street", half_gap=4.0, legs=25.0, approach=True):
    """A splitter island: a two-way road splits into two one-way legs that meet again."""
    top = [(0, 0), (6, half_gap), (legs - 6, half_gap), (legs, 0)]
    bottom = [(legs, 0), (legs - 6, -half_gap), (6, -half_gap), (0, 0)]
    ways = [(top, 1, name), (bottom, 1, name)]
    if approach:
        ways += [([(-50, 0), (0, 0)], 0, name), ([(legs, 0), (legs + 50, 0)], 0, name)]
    return ways


def test_short_stretch_closed_by_a_shared_node_is_accepted():
    R, *_ = runs(lens())
    acc = R[R["accepted"]]
    assert len(acc) == 1
    assert acc["metres"].iloc[0] < 30 and acc["closed"].iloc[0] >= 1


def test_short_unnamed_stretch_closed_by_a_node_is_accepted():
    R, *_ = runs(lens(name=""))
    assert R["accepted"].sum() == 1


def test_short_named_stretch_without_a_shared_node_is_refused():
    ways = [([(0, 0), (20, 0)], 1, "main street"), ([(20, 8), (0, 8)], 1, "main street")]
    R, *_ = runs(ways)
    assert len(R) == 1 and R["closed"].iloc[0] == 0
    assert not R["accepted"].any()
    # names alone would accept it
    assert S.accept(R, short_names=True).all()


def wedge(opening_deg, legs=30.0):
    """Two legs at a split node N = (0, 0): one arrives, one leaves, ``opening_deg`` apart."""
    h = np.radians(opening_deg / 2)
    far_in = (legs * np.cos(h), -legs * np.sin(h))
    far_out = (legs * np.cos(h), legs * np.sin(h))
    return [
        ([far_in, (0, 0)], 1, "main street"),
        ([(0, 0), far_out], 1, "main street"),
        ([(-50, 0), (0, 0)], 0, "main street"),
    ]


def test_wedge_legs_pair_up_to_45_degrees():
    R, *_ = runs(wedge(40))
    acc = R[R["accepted"]]
    assert len(acc) == 1 and acc["closed"].iloc[0] >= 1
    assert acc["angle"].iloc[0] == pytest.approx(40, abs=2)


def test_wedge_legs_wider_than_45_degrees_never_pair():
    R, *_ = runs(wedge(60))
    assert len(R) == 0


def test_wedge_needs_the_option():
    R, *_ = runs(wedge(40), wedge=False)
    assert len(R) == 0


def test_roundabout_halves_are_not_paired():
    # an oval roundabout, anticlockwise: two straight 40 m sides 16 m apart, round ends
    ways = [
        ([(0, -8), (40, -8)], 1, ""),
        (arc(40, 0, 8, -90, 90), 1, ""),
        ([(40, 8), (0, 8)], 1, ""),
        (arc(0, 0, 8, 90, 270), 1, ""),
    ]
    ways += [([(48, 0), (90, 0)], 0, "east road"), ([(-50, 0), (-8, 0)], 0, "west road")]
    R, *_ = runs(ways, rings=False)
    assert len(R) >= 1  # without the guard, opposite arcs pair across the island
    R, *_ = runs(ways)
    assert len(R) == 0


def test_square_junction_box_is_not_a_roundabout():
    box = [(0, 0), (20, 0), (20, 20), (0, 20)]
    ways = [([box[k], box[(k + 1) % 4]], 1, "") for k in range(4)]
    net = network(ways)
    assert not S.find_rings(net.lines, np.ones(4, bool)).any()


def test_name_conflict_refuses_the_run():
    R, *_ = runs(divided(p_name="main street", q_name="oak avenue"))
    assert len(R) >= 1 and not R["accepted"].any()


def test_third_line_between_blocks_pairing():
    ways = divided(gap=20.0) + [([(0, 10), (200, 10)], 0, "tram street")]
    R, *_ = runs(ways)
    assert not R["accepted"].any()


def test_same_direction_lines_never_pair():
    ways = [([(0, 0), (200, 0)], 1, "main street"), ([(0, 10), (200, 10)], 1, "main street")]
    R, *_ = runs(ways)
    assert len(R) == 0


def test_link_and_service_segments_are_not_eligible():
    ways = [(c, t, n, "primary") for c, t, n in divided()]
    net = network(ways)
    net.sub[:] = "link"
    D = S.detect(net)
    assert len(D["seg"]) == 0
    R, *_ = runs([(c, t, n, "service") for c, t, n in divided()])
    assert len(R) == 0


def test_owned_pairs_includes_both_orders_and_closure_pairs():
    R, M, TP, _ = runs(lens(legs=25.0))
    length = shapely.length(network(lens()).lines)
    owned = S.owned_pairs(R, M, TP, length, R["accepted"])
    pairs = set(zip(owned["a"], owned["b"]))
    assert (0, 1) in pairs and (1, 0) in pairs


def test_virtual_pieces_merge_close_cuts_and_short_pieces():
    import virtual

    # cuts at 50 and 58 merge (under 15 m apart); 190 leaves a 10 m piece, merged away
    pieces = virtual._pieces(200.0, np.array([50.0, 58.0, 120.0, 190.0]))
    assert pieces[0] == (0.0, 54.0)
    assert pieces[-1][1] == 200.0
    assert all(b - a >= virtual.PIECE_MIN_M for a, b in pieces)
    assert virtual._pieces(12.0, np.array([5.0])) == [(0.0, 12.0)]


def test_turning_loop_at_a_dead_end_is_refused_by_the_loop_guard():
    # a two-way road ends in a one-way teardrop loop: out along y = 5, round, back along y = -5
    ways = [
        ([(-60, 0), (0, 0)], 0, "close street"),
        ([(0, 0), (10, 5), (80, 5)], 1, "close street"),
        (arc(80, 0, 5, 90, -90), 1, "close street"),
        ([(80, -5), (10, -5), (0, 0)], 1, "close street"),
    ]
    R, *_ = runs(ways, wedge=False)
    assert R["accepted"].any()  # without the guard the loop's two sides pair
    R, *_ = runs(ways, wedge=False, loops=True)
    assert not R["accepted"].any()


def test_loop_guard_keeps_a_lens_joined_at_both_ends():
    R, *_ = runs(lens(legs=60.0), loops=True)
    assert R["accepted"].sum() == 1


def drop_off_loop(minor=True):
    """A lane's one-way end R <- P beside a loop R -> round -> P; a driveway meets P."""
    loop = [(40, 0), (-10, 0)] + arc(-10, 10, 10, -90, -270)[1:] + [(5, 20), (15, 8)]
    ways = [
        ([(80, 0), (40, 0)], 0, "soon lee street"),
        (loop, 1, "soon lee street"),
        ([(15, 8), (40, 0)], 1, "soon lee street"),
    ]
    if minor:
        ways.append(([(15, 8), (15, 40)], 0, "", "service"))
    return ways


def test_drop_off_loop_joined_at_two_nodes_needs_the_second_revision():
    R, *_ = runs(drop_off_loop(), wedge=False, loops=True)
    assert R["accepted"].any()  # the first loop guard sees two joined nodes and keeps it
    R, *_ = runs(drop_off_loop(), wedge=False, loops=True, loops2=True)
    assert not R["accepted"].any()


def test_second_revision_keeps_lenses_and_lopsided_lenses():
    R, *_ = runs(lens(legs=60.0), loops=True, loops2=True)
    assert R["accepted"].sum() == 1
    # one side straight, the other bowed 8 m out: sides 60 m and about 63 m
    ways = [
        ([(0, 0), (15, 8), (45, 8), (60, 0)], 1, "main street"),
        ([(60, 0), (0, 0)], 1, "main street"),
        ([(-50, 0), (0, 0)], 0, "main street"),
        ([(60, 0), (110, 0)], 0, "main street"),
    ]
    R, *_ = runs(ways, loops=True, loops2=True)
    assert R["accepted"].sum() == 1


def test_second_revision_keeps_a_divided_u_bend():
    # both carriageways turn 180 degrees together; each side is long against the chord, but
    # the two sides are alike, so it isn't a detour
    outer = [(0, 0), (40, 0)] + arc(40, 15, 15, -90, 90)[1:] + [(0, 30)]
    inner = [(0, 22), (40, 22)] + arc(40, 15, 7, 90, -90)[1:] + [(0, 8)]
    ways = [
        (outer, 1, "bend road"),
        (inner, 1, "bend road"),
        ([(-40, 0), (0, 0)], 0, "bend road"),
        ([(0, 8), (-40, 8)], 0, "bend road"),
    ]
    net = network(ways)
    assert not S.find_loops(
        net.lines, net.travel, np.ones(len(ways), bool), S.Options(loops=True, loops2=True)
    ).any()


def test_second_revision_keeps_a_lens_beside_a_one_way_service_road():
    # a lens whose top carriageway has a one-way service road beside it, from the same node to
    # the same node: that face is a detour but doesn't circulate, so the lens stays
    ways = lens(legs=55.0, half_gap=5.0)
    top = ways[0][0]
    ways.append(([top[0], (10, 25), (45, 25), top[-1]], 1, "", "service"))
    R, *_ = runs(ways, loops=True, loops2=True)
    assert R["accepted"].sum() == 1


def test_second_revision_keeps_a_divided_road_beside_a_one_way_block():
    # the westbound carriageway closes a block of one-way streets with their own names (the
    # London Wall shape): a detour that circulates, but round other streets, so not a loop
    def block(name):
        ways = lens(legs=55.0, half_gap=5.0)
        top = ways[0][0]
        return ways + [([top[-1], (60, 60), (0, 60), top[0]], 1, name)]

    R, *_ = runs(block("old broad street"), loops=True, loops2=True)
    assert R["accepted"].sum() == 1
    # the same shape carrying the lane's own name is a loop at the lane's end
    R, *_ = runs(block("main street"), loops=True, loops2=True)
    assert not R["accepted"].any()
