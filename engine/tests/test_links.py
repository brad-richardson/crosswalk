"""Picking links from scored pairs, in longitude and latitude."""

import hashlib
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import (
    AREAS,
    example_pairs,
    five_metre_overlap_pairs,
    footway_class_in_one_row_pairs,
    make_pairs,
    metric_line,
    missing_road_in_another_tile,
    network_tables,
    street_junction,
)
from pyproj import Transformer
from shapely import LineString

from crosswalk_engine import links
from crosswalk_engine.contract import RULE_5_TIE_TOLERANCE
from crosswalk_engine.links import (
    MEASURED_COLUMNS,
    Network,
    decide_links,
    group_key,
    pick_links,
    pick_links_in_metres,
)
from crosswalk_engine.model import MatchModel, bundled_model_files
from crosswalk_engine.projection import line_utm_zones, project_area_to_metres
from crosswalk_engine.scoring import score_pairs
from crosswalk_engine.tiles import pick_links_by_tile


def test_a_road_links_to_every_segment_along_it():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"a": metric_line((0, 1), (60, 1)), "b": metric_line((60, 1), (100, 1))}
    pairs = make_pairs(
        [("t", "a", 0.9, 0, 0.6, 0, 1), ("t", "b", 0.6, 0.6, 1, 0, 1)], roads, segments
    )
    pairs.index = [10, 20]
    links = pick_links(pairs)
    assert links.index.tolist() == [10, 20]
    assert list(links.columns) == [*pairs.columns, "group", "component"]
    assert links["component"].tolist() == [0, 0]
    assert links["group"].nunique() == 1
    assert len(links["group"].iloc[0]) == 16


def test_the_group_id_is_a_hash_of_its_members():
    """16 hex digits of SHA-256 over the sorted segment ids, then the sorted road ids, each
    prefixed by its length."""
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"a": metric_line((0, 1), (60, 1)), "b": metric_line((60, 1), (100, 1))}
    pairs = make_pairs(
        [("t", "b", 0.6, 0.6, 1, 0, 1), ("t", "a", 0.9, 0, 0.6, 0, 1)], roads, segments
    )
    expected = hashlib.sha256(b"1:a1:b/1:t").hexdigest()[:16]
    assert pick_links(pairs)["group"].tolist() == [expected, expected]
    alone = pick_links(pairs.iloc[[1]])["group"].tolist()
    assert alone == [
        hashlib.sha256(b"1:a/1:t").hexdigest()[:16]
    ]  # other members, other id


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ((["x"], ["a|b"]), (["x"], ["a", "b"])),  # the separator of the old key
        ((["x||a"], ["b"]), (["x"], ["a||b"])),  # its segment/road separator
        ((["x/1:a"], ["b"]), (["x"], ["a/1:b"])),  # this key's own characters
        ((["1"], ["2"]), (["12"], [])),
    ],
)
def test_group_keys_never_mix_up_members(one, other):
    """From the external review: {"a|b"} and {"a", "b"} gave the same group id."""
    assert group_key(*one) != group_key(*other)
    assert group_key(["é", "b"], ["10", "9"]) == "1:b1:é/2:101:9"
    assert group_key([1, "1"], []) == "1:1/"  # ids as text, each once


def test_only_the_best_segment_gets_a_stretch():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {
        "near": metric_line((0, 1), (100, 1)),
        "far": metric_line((0, 12), (100, 12)),
    }
    pairs = make_pairs(
        [("t", "near", 0.9, 0, 1, 0, 1), ("t", "far", 0.8, 0, 1, 0, 1)], roads, segments
    )
    assert pick_links(pairs)["base_id"].tolist() == ["near"]


def _stacked_pairs(first, second, ratio=1.0, floor=0.5):
    """One road and two segments drawn on one line along all of it: ``first`` at 0.9 and
    ``second`` at the probability that makes its weight ``ratio`` times ``first``'s."""
    roads = {"t": metric_line((0, 0), (100, 0))}
    line = metric_line((0, 1), (100, 1))
    p = floor - 1e-6 + (0.9 - floor + 1e-6) * ratio
    rows = [("t", first, 0.9, 0, 1, 0, 1), ("t", second, p, 0, 1, 0, 1)]
    return make_pairs(rows, roads, {first: line, second: line})


@pytest.mark.parametrize(
    ("ratio", "linked"),
    [
        (1.0, "a"),  # an exact tie
        (1 + 1e-7, "a"),  # rounding in the lengths
        (1 + 0.5 * RULE_5_TIE_TOLERANCE, "a"),
        (1 + 0.99 * RULE_5_TIE_TOLERANCE, "a"),
        (1 + 1.01 * RULE_5_TIE_TOLERANCE, "b"),
        (1 + 1e-3, "b"),
        (1 - 0.99 * RULE_5_TIE_TOLERANCE, "a"),
        (1 - 1e-3, "a"),
    ],
)
def test_rule_5_ties_go_to_the_first_segment_id(ratio, linked):
    """Two segments on one line, one stretch of a road: within RULE_5_TIE_TOLERANCE of
    each other they are tied, and the first in key order (segment id, then road id) is the
    link, whatever the rows' order; past it, the heavier is."""
    pairs = _stacked_pairs("a", "b", ratio)
    for order in ([0, 1], [1, 0]):
        assert pick_links(pairs.iloc[order])["base_id"].tolist() == [linked]


def test_rule_5_ties_follow_ids_as_text():
    """Key order compares ids as text: segment 10 comes before segment 9."""
    pairs = _stacked_pairs(9, 10)
    for order in ([0, 1], [1, 0]):
        assert pick_links(pairs.iloc[order])["base_id"].tolist() == [10]


def test_rule_5_counts_ties_from_the_best():
    """Within the tolerance of the best total, not of each other: of weights 1, 1 + 0.6 t
    and 1 + 1.2 t, all in one conflict, the first is 1.2 t below the best, so the second
    is kept, though the first is within t of it."""
    t = RULE_5_TIE_TOLERANCE
    road_ids = np.array(["r", "r", "r"], dtype=object)
    clique = np.array([[0, 1], [0, 2], [1, 2]])
    weight = np.array([1, 1 + 0.6 * t, 1 + 1.2 * t]) * 37.5
    assert links._choose(weight, clique, road_ids).tolist() == [False, True, False]
    # Each order of the three weights: the first of those within t of the best.
    for order in ([2, 1, 0], [1, 0, 2], [0, 2, 1], [2, 0, 1], [1, 2, 0]):
        chosen = links._choose(weight[order], clique, road_ids)
        expected = next(i for i, w in enumerate(weight[order]) if w >= weight[1])
        assert np.flatnonzero(chosen).tolist() == [expected]


@pytest.mark.parametrize(
    ("middle", "expected"),
    [
        (2.0, [True, False, True]),  # the two ends, tied with the middle
        (2.0 * (1 + 0.5 * RULE_5_TIE_TOLERANCE), [True, False, True]),
        (2.0 * (1 + 2 * RULE_5_TIE_TOLERANCE), [False, True, False]),
    ],
)
def test_rule_5_ties_are_between_sets(middle, expected):
    """A road's middle candidate conflicts with the two at its ends: the two ends together
    tie with the middle alone, and the set holding the first candidate is kept."""
    weight = np.array([1.0, middle, 1.0])
    conflicts = np.array([[0, 1], [1, 2]])
    road_ids = np.array(["r"] * 3, dtype=object)
    assert links._choose(weight, conflicts, road_ids).tolist() == expected


def test_rule_5_needs_few_integer_programs(monkeypatch):
    """Ties are settled from the best set, swapping in a candidate where that stays among
    the best: one integer program for 300 candidates on one stretch, tied or not."""
    calls = []
    milp = links.milp

    def counted(*args, **kwargs):
        calls.append(1)
        return milp(*args, **kwargs)

    monkeypatch.setattr(links, "milp", counted)
    a, b = np.triu_indices(300, 1)
    clique = np.stack([a, b], axis=1)
    road_ids = np.array(["r"] * 300, dtype=object)
    for weight in (np.ones(300), np.random.default_rng(0).uniform(1, 2, 300)):
        calls.clear()
        chosen = links._choose(weight, clique, road_ids)
        assert np.flatnonzero(chosen).tolist() == [int(np.argmax(weight))]
        assert len(calls) == 1


def test_the_floor_is_the_callers():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"s": metric_line((0, 1), (100, 1))}
    pairs = make_pairs([("t", "s", 0.4, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs).empty
    assert len(pick_links(pairs, min_probability=0.3)) == 1


def test_unusable_rows_are_never_chosen():
    roads = {"t": metric_line((0, 0), (100, 0)), "u": metric_line((0, 30), (100, 30))}
    segments = {
        "s": metric_line((0, 1), (100, 1)),
        "v": metric_line((0, 31), (100, 31)),
    }
    pairs = make_pairs(
        [
            ("t", "s", np.nan, np.nan, np.nan, np.nan, np.nan),
            ("u", "v", 0.9, 0, 1, 0, 1),
        ],
        roads,
        segments,
    )
    pairs.loc[1, "base_geometry"] = b"broken"
    assert pick_links(pairs).empty


def test_a_junction_sliver_is_never_a_link():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"side": metric_line((98, 0), (98, 80))}
    pairs = make_pairs([("t", "side", 0.9, 0.97, 0.99, 0, 0.02)], roads, segments)
    assert pick_links(pairs).empty


@pytest.mark.parametrize(
    ("north", "south", "links"), [("forward", "forward", 2), (None, None, 1)]
)
def test_a_centreline_links_to_both_one_way_carriageways(north, south, links):
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {
        "n": metric_line((0, 6), (100, 6)),
        "s": metric_line((100, -6), (0, -6)),
    }
    pairs = make_pairs(
        [("t", "n", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments
    )
    pairs["base_oneway"] = [north, south]
    pairs["oneway"] = None  # the road runs both ways
    assert len(pick_links(pairs)) == links


def _carriageways(way_offset: float, gap: float):
    """A road drawn ``way_offset`` metres off carriageway A, with carriageway B ``gap`` away.

    The two carriageways run in opposite directions. Probabilities are what the shipped model
    gave the engine review's repro (0.3 m off, 7 m apart, the same name on all three).
    """
    roads = {"way": metric_line((0, way_offset), (150, way_offset), (300, way_offset))}
    segments = {
        "a": metric_line((0, 0), (150, 0), (300, 0)),
        "b": metric_line((300, gap), (150, gap), (0, gap)),
    }
    pairs = make_pairs(
        [("way", "a", 1.0, 0, 1, 0, 1), ("way", "b", 0.97, 0, 1, 0, 1)], roads, segments
    )
    pairs["base_oneway"] = "forward"
    return pairs


@pytest.mark.parametrize("way_offset", [0.0, 0.3, -0.3, 1.0, -1.0, 1.9])
def test_a_road_on_one_carriageway_does_not_also_get_the_other(way_offset):
    pairs = _carriageways(way_offset, gap=7)
    pairs["oneway"] = None
    assert pick_links(pairs)["base_id"].tolist() == ["a"]


def test_a_centreline_needs_its_own_direction_for_two_carriageways():
    pairs = _carriageways(3.5, gap=7)  # halfway between: a centreline
    assert pick_links(pairs)["base_id"].tolist() == [
        "a"
    ]  # without oneway, maybe one-way
    pairs["oneway"] = None
    assert pick_links(pairs)["base_id"].tolist() == ["a", "b"]
    pairs["oneway"] = "forward"
    assert pick_links(pairs)["base_id"].tolist() == ["a"]


def test_same_links_in_degrees_as_in_metres():
    rng = np.random.default_rng(0)
    roads, segments, rows = {}, {}, []
    for k in range(30):
        x, y = k % 6 * 100.0, k // 6 * 100.0
        roads[f"t{k}"] = [(x, y), (x + 100, y)]
        cut = rng.uniform(20, 80)
        segments[f"a{k}"] = [(x + 3, y + 2), (x + cut, y + 2)]
        segments[f"b{k}"] = [(x + cut, y + 2), (x + 103, y + 2)]
        segments[f"w{k}"] = [(x, y - 8), (x + 100, y - 8)]
        rows += [
            (f"t{k}", f"a{k}", rng.uniform(0.5, 1), 0.03, cut / 100, 0, 1),
            (f"t{k}", f"b{k}", rng.uniform(0.5, 1), cut / 100, 1, 0, 0.97),
            (f"t{k}", f"w{k}", rng.uniform(0.5, 1), 0, 1, 0, 1),
        ]
        if k:
            rows.append((f"t{k}", f"b{k - 1}", rng.uniform(0.5, 1), 0, 0.03, 0.96, 1))
    in_degrees = make_pairs(
        rows,
        {k: metric_line(*v) for k, v in roads.items()},
        {k: metric_line(*v) for k, v in segments.items()},
    )
    in_degrees["base_class"] = [
        "footway" if b.startswith("w") else "primary" for b in in_degrees.base_id
    ]
    expected = pick_links_in_metres(
        in_degrees,
        Network(list(roads), [LineString(v) for v in roads.values()]),
        Network(
            list(segments),
            [LineString(v) for v in segments.values()],
            ["footway" if k.startswith("w") else "primary" for k in segments],
        ),
    )
    found = pick_links(in_degrees)
    assert found.index.tolist() == expected.index.tolist()
    assert found["group"].tolist() == expected["group"].tolist()
    assert len(found) >= 30


def test_unknown_ids_are_an_error():
    pairs = pd.DataFrame(
        {"id": ["t"], "base_id": ["s"], "probability": [0.9]}
        | {column: [0.0] for column in ("start", "base_start")}
        | {column: [1.0] for column in ("end", "base_end")}
    )
    nobody = Network([], [])
    with pytest.raises(ValueError, match="aren't in the network"):
        pick_links_in_metres(pairs, nobody, nobody)


def test_scored_pairs_go_straight_in():
    model = MatchModel.load(*bundled_model_files())
    roads = {"t": metric_line((0, 0), (200, 0))}
    segments = {
        "a": metric_line((0, 2), (120, 2)),
        "b": metric_line((120, 2), (200, 2)),
    }
    pairs = make_pairs(
        [("t", "a", 0, 0, 0, 0, 0), ("t", "b", 0, 0, 0, 0, 0)], roads, segments
    )
    pairs = pairs[["id", "base_id", "geometry", "base_geometry"]].copy()
    pairs["class"] = pairs["base_class"] = "residential"
    scored = pairs.join(score_pairs(pairs, model).drop(columns=["id", "base_id"]))
    assert set(pick_links(scored, min_probability=0.1)["base_id"]) == {"a", "b"}


def test_an_area_across_the_antimeridian_keeps_one_zone():
    east = LineString([(179.999, 10), (180, 10)])
    west = LineString([(-180, 10), (-179.999, 10)])
    projected_east, projected_west = project_area_to_metres(
        np.array([east]), np.array([west])
    )
    end, start = (
        shapely.get_point(projected_east[0], -1),
        shapely.get_point(projected_west[0], 0),
    )
    assert shapely.distance(end, start) < 1e-6
    assert 100 < shapely.length(projected_east[0]) < 120


def test_a_broken_copy_of_a_line_is_skipped():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"s": metric_line((0, 1), (100, 1))}
    pairs = make_pairs(
        [("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments
    )
    pairs.loc[0, "base_geometry"] = None
    assert pick_links(pairs).index.tolist() == [1]


@pytest.mark.parametrize("whole_networks", [False, True])
def test_whole_networks_show_the_junctions(whole_networks):
    roads, segments = street_junction(0), street_junction(8)
    pairs = make_pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)

    def table(lines):
        return pd.DataFrame(
            {"id": list(lines), "geometry": [line.wkb for line in lines.values()]}
        )

    networks = (
        {"roads": table(roads), "segments": table(segments)} if whole_networks else {}
    )
    links = pick_links(pairs, **networks)
    assert (
        links.empty == whole_networks
    )  # the shifted junction is only seen with every line


def test_rail_and_water_segments_are_never_chosen():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {
        "tram": metric_line((0, 0.5), (100, 0.5)),
        "s": metric_line((0, 3), (100, 3)),
    }
    pairs = make_pairs(
        [("t", "tram", 0.99, 0, 1, 0, 1), ("t", "s", 0.6, 0, 1, 0, 1)], roads, segments
    )
    assert pick_links(pairs)["base_id"].tolist() == ["tram"]
    assert pick_links(pairs.assign(base_subtype=["rail", "road"]))[
        "base_id"
    ].tolist() == ["s"]
    table = pd.DataFrame(
        {
            "id": list(segments),
            "geometry": [line.wkb for line in segments.values()],
            "subtype": ["water", None],
        }
    )
    assert pick_links(pairs, segments=table)["base_id"].tolist() == ["s"]


def test_rail_segments_make_no_junctions():
    roads, segments = street_junction(0), street_junction(8)
    pairs = make_pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)

    def table(lines, subtypes):
        geometry = [line.wkb for line in lines.values()]
        return pd.DataFrame(
            {"id": list(lines), "geometry": geometry, "subtype": subtypes}
        )

    networks = {"roads": table(roads, None), "segments": table(segments, ["road"] * 3)}
    assert pick_links(pairs, **networks).empty
    networks["segments"] = table(segments, ["road", "road", "rail"])
    assert len(pick_links(pairs, **networks)) == 1  # the side street is a tram line


def test_pairs_missing_from_given_networks_are_never_chosen():
    roads = {"t": metric_line((0, 0), (100, 0)), "u": metric_line((0, 30), (100, 30))}
    segments = {
        "s": metric_line((0, 1), (100, 1)),
        "v": metric_line((0, 31), (100, 31)),
    }
    pairs = make_pairs(
        [("t", "s", 0.9, 0, 1, 0, 1), ("u", "v", 0.9, 0, 1, 0, 1)], roads, segments
    )
    other = pd.DataFrame(
        {"id": ["x", "u"], "geometry": [roads["t"].wkb, roads["u"].wkb]}
    )
    assert pick_links(pairs, roads=other)["id"].tolist() == ["u"]


def test_a_collision_of_group_ids_keeps_groups_apart(monkeypatch):
    from crosswalk_engine import links as module

    monkeypatch.setattr(module, "_group_hash", lambda *_: "deadbeef")
    roads = {f"t{k}": metric_line((0, 30 * k), (100, 30 * k)) for k in range(3)}
    segments = {
        f"s{k}": metric_line((0, 30 * k + 1), (100, 30 * k + 1)) for k in range(3)
    }
    segments["s0b"] = metric_line((100, 1), (150, 1))
    roads["t0"] = metric_line((0, 0), (150, 0))
    rows = [("t2", "s2", 0.9, 0, 1, 0, 1), ("t0", "s0", 0.9, 0, 0.66, 0, 1)]
    rows += [("t1", "s1", 0.9, 0, 1, 0, 1), ("t0", "s0b", 0.8, 0.66, 1, 0, 1)]
    links = pick_links(make_pairs(rows, roads, segments))
    assert set(links["group"]) == {"deadbeef"}
    assert links["component"].tolist() == [0, 0, 1, 2]
    assert links["base_id"].tolist() == ["s0", "s0b", "s1", "s2"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda p: p.drop(columns=["base_end", "probability"]),
            "probability, base_end",
        ),
        (lambda p: p.assign(group="mine"), "output columns group"),
        (lambda p: p.assign(geometry=[shapely.from_wkb(g) for g in p.geometry]), "WKB"),
        (
            lambda p: p.assign(geometry=[shapely.from_wkb(g).wkt for g in p.geometry]),
            "WKB",
        ),
    ],
)
def test_clear_errors_for_bad_input(change, message):
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"s": metric_line((0, 1), (100, 1))}
    pairs = make_pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    with pytest.raises(ValueError, match=message):
        pick_links(change(pairs))


def test_networks_need_ids_and_lines():
    roads = {"t": metric_line((0, 0), (100, 0))}
    pairs = make_pairs([("t", "t", 0.9, 0, 1, 0, 1)], roads, roads)
    with pytest.raises(ValueError, match="roads is missing the columns geometry"):
        pick_links(pairs, roads=pd.DataFrame({"id": ["t"]}))


def _two_lines(east_km, latitude=45.0, central_meridian=15.0):
    """A line on the central meridian, and one ``east_km`` east of it (lengths ~100 m)."""
    to_degrees = Transformer.from_crs(32633, 4326, always_xy=True)
    north = Transformer.from_crs(4326, 32633, always_xy=True).transform(
        central_meridian, latitude
    )[1]
    return [
        metric_line((0, 0), (100, 0), origin=(x, north), to_degrees=to_degrees)
        for x in (500_000.0, 500_000.0 + east_km * 1000)
    ]


@pytest.mark.parametrize(("east_km", "fits"), [(950, True), (1050, False)])
def test_an_area_may_reach_1000_km_from_the_central_meridian(east_km, fits):
    near, far = _two_lines(east_km)
    # Enough lines on the central meridian keep the area's middle in zone 33.
    lines = np.array([near] * 9 + [far])
    if fits:
        assert len(project_area_to_metres(lines)[0]) == 10
    else:
        with pytest.raises(ValueError, match="split it into smaller areas"):
            project_area_to_metres(lines)


def test_zones_hold_their_western_edge():
    """Each pair is measured in its road's zone, the zone of the road's first point: a point
    on a zone's edge is in the zone east of it, both 180 and -180 are in zone 1, and the
    equator is in the north."""
    starts = [
        (6.0, 1.0),
        (5.999999, 1.0),
        (180.0, 1.0),
        (-180.0, 1.0),
        (179.9, 1.0),
        (3.0, 0.0),
    ]
    starts += [(3.0, -0.0), (3.0, -1.0)]
    lines = np.array(
        [LineString([p, (p[0] + 0.001 * (p[0] < 180), p[1])]) for p in starts]
    )
    assert line_utm_zones(np.r_[lines, [None]]).tolist() == [
        32,
        31,
        1,
        1,
        60,
        31,
        31,
        -31,
        0,
    ]


def test_one_call_may_span_many_zones():
    """Each pair is measured in its own road's zone, so one call may span the globe; the
    links are those of calls over each place apart."""
    apart = []
    for n, area in enumerate(AREAS):
        pairs = example_pairs(area)
        for column in ("id", "base_id"):
            pairs[column] = f"{n}:" + pairs[column].astype(str)
        apart.append(pairs)
    together = pd.concat(apart, ignore_index=True)
    picked = pick_links(together, 0.5, keep_dropped=True)
    expected = pd.concat(
        [pick_links(p, 0.5, keep_dropped=True) for p in apart], ignore_index=True
    )
    pd.testing.assert_frame_equal(
        picked.drop(columns="component"), expected.drop(columns="component")
    )


def test_a_line_too_far_from_its_zone_is_named():
    """A pair is measured in its road's zone, where a line reaching more than 1,000 km east
    or west of the central meridian would be stretched by more than 1.2%: refused, named."""
    near, _ = _two_lines(0)
    _, far = _two_lines(1_050)
    reaching = LineString([*near.coords[:1], *far.coords[-1:]])
    pairs = make_pairs([("t", "s", 0.9, 0, 1, 0, 1)], {"t": near}, {"s": reaching})
    with pytest.raises(
        ValueError,
        match=r"segment 's' reaches 1,05\d km east or west of the "
        r"central meridian of UTM zone 33N",
    ):
        pick_links(pairs)


def test_a_tile_across_the_antimeridian_fits():
    lines = np.array(
        [
            LineString([(179.9, -16.8), (180, -16.8)]),
            LineString([(-180, -16.8), (-179.9, -16.8)]),
        ]
    )
    projected = project_area_to_metres(lines)[0]
    assert 10_000 < shapely.length(projected[0]) < 11_000


def test_networks_without_classes_use_the_pairs_classes():
    """From the engine review: without ``class`` in the networks, the pairs' were dropped."""
    for area in AREAS:
        pairs = pd.DataFrame(area["pairs"], dtype=object)
        for column in ("geometry", "base_geometry"):
            pairs[column] = pd.Series(
                list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
            )
        floor = area["min_probability"]
        expected = pick_links(pairs, floor)
        found = pick_links(pairs, floor, *network_tables(pairs))
        assert found.index.tolist() == expected.index.tolist(), area["place"]


def test_network_ids_of_another_type_are_an_error():
    roads = {"101": metric_line((0, 0), (100, 0))}
    segments = {"s": metric_line((0, 1), (100, 1))}
    pairs = make_pairs([("101", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    road_table, segment_table = network_tables(pairs)
    assert len(pick_links(pairs, roads=road_table, segments=segment_table)) == 1
    road_table["id"] = [101]  # Spark's find_nearby_pairs casts ids to strings
    with pytest.raises(
        ValueError, match="none of the pairs' ids is in roads.*int, str"
    ):
        pick_links(pairs, roads=road_table, segments=segment_table)


def test_one_id_with_two_lines_is_an_error():
    roads = {
        "w": metric_line((0, 0.5), (60, 0.5)),
        "w2": metric_line((60, 0.5), (600, 0.5)),
    }
    segments = {"a": metric_line((0, 0), (60, 0)), "b": metric_line((60, 0), (600, 0))}
    pairs = make_pairs(
        [("w", "a", 1.0, 0, 1, 0, 1), ("w2", "b", 1.0, 0, 1, 0, 1)], roads, segments
    )
    assert len(pick_links(pairs)) == 2
    road_table, segment_table = network_tables(pairs)
    assert len(pick_links(pairs, roads=road_table, segments=segment_table)) == 2

    one_id = pairs.assign(id="w")  # a way split into two pieces that keep its id
    with pytest.raises(ValueError, match="pairs give the id 'w' two different lines"):
        pick_links(one_id)
    with pytest.raises(ValueError, match="roads give the id 'w' two different lines"):
        pick_links(pairs, roads=road_table.assign(id="w"), segments=segment_table)
    with_a_missing_id = pd.concat(
        [pairs, pairs.iloc[[0]].assign(id=None)], ignore_index=True
    )
    assert len(pick_links(with_a_missing_id)) == 2  # a missing id isn't an id
    moved = road_table.assign(geometry=road_table["geometry"].iloc[::-1].to_numpy())
    with pytest.raises(
        ValueError, match="pairs and roads give the id 'w' two different"
    ):
        pick_links(pairs, roads=moved, segments=segment_table)


@pytest.mark.parametrize("column", ["id", "base_id"])
@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_pair_with_a_missing_id_is_never_a_link(column, missing):
    """From the engineer review: under pandas 2, ``isin`` matched a None id to itself."""
    roads = {
        "w": metric_line((0, 0.5), (60, 0.5)),
        "w2": metric_line((60, 0.5), (600, 0.5)),
    }
    segments = {"a": metric_line((0, 0), (60, 0)), "b": metric_line((60, 0), (600, 0))}
    pairs = make_pairs(
        [("w", "a", 1.0, 0, 1, 0, 1), ("w2", "b", 1.0, 0, 1, 0, 1)], roads, segments
    )
    pairs = pd.concat(
        [pairs, pairs.iloc[[0]].assign(**{column: missing})], ignore_index=True
    )
    road_table, segment_table = network_tables(
        pairs
    )  # one of them holds the missing id
    for networks in ({}, {"roads": road_table, "segments": segment_table}):
        every = pick_links(pairs, keep_dropped=True, **networks)
        assert every["drop_reason"].tolist() == [None, None, "unusable"]
        assert pick_links(pairs, **networks).index.tolist() == [0, 1]
        by_tile = pick_links_by_tile(pairs, keep_dropped=True, **networks)
        assert by_tile["drop_reason"].tolist() == [None, None, "unusable"]


@pytest.mark.parametrize("column", ["id", "base_id"])
@pytest.mark.parametrize("missing", [None, np.nan])
def test_in_metres_a_pair_with_a_missing_id_is_never_a_link(column, missing):
    """Even when a network the caller built holds the missing id."""
    line = LineString([(0, 0), (60, 0)])
    ids = {"id": ["w", missing], "base_id": ["a", missing]}
    networks = {
        name: Network(ids[name], [line] * 2)
        if name == column
        else Network([ids[name][0]], [line])
        for name in ("id", "base_id")
    }
    pairs = pd.DataFrame(
        {"id": ["w", "w"], "base_id": ["a", "a"], "probability": [0.9, 1.0]}
        | dict.fromkeys(["start", "base_start"], 0.0)
        | dict.fromkeys(["end", "base_end"], 1.0)
    )
    pairs.loc[1, column] = missing
    every = pick_links_in_metres(
        pairs, networks["id"], networks["base_id"], keep_dropped=True
    )
    assert every["drop_reason"].tolist() == [None, "unusable"]


@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_tile_whose_only_table_id_is_missing(missing):
    """From the PR review: the far tile's pairs name no road in the table but the missing id."""
    pairs, roads, segments = missing_road_in_another_tile(missing)
    every = pick_links(pairs, keep_dropped=True, roads=roads, segments=segments)
    assert every["drop_reason"].tolist() == [None, "unusable", "unusable"]
    by_tile = pick_links_by_tile(
        pairs, keep_dropped=True, roads=roads, segments=segments
    )
    pd.testing.assert_frame_equal(by_tile, every)
    assert pick_links_by_tile(pairs, 0.5, tile_m=500.0, roads=roads, segments=segments)[
        "id"
    ].tolist() == ["w"]


def test_geometry_may_be_hex_wkb():
    roads = {"t": metric_line((0, 0), (100, 0))}
    segments = {"s": metric_line((0, 1), (100, 1))}
    pairs = make_pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    as_hex = pairs.assign(
        **{c: [g.hex() for g in pairs[c]] for c in ("geometry", "base_geometry")}
    )
    assert pick_links(as_hex).index.tolist() == pick_links(pairs).index.tolist() == [0]


class TestStackedWays:
    """Rule 0: a pair flagged ``physical_conflict`` (a viaduct over a street) is never a link."""

    ROADS: ClassVar = {"viaduct": metric_line((0, 0), (100, 0))}
    SEGMENTS: ClassVar = {
        "street": metric_line((0, 1), (100, 1)),
        "deck": metric_line((0, 2), (100, 2)),
    }

    def _pairs(self, conflicts):
        pairs = make_pairs(
            [
                ("viaduct", "street", 0.9, 0, 1, 0, 1),
                ("viaduct", "deck", 0.7, 0, 1, 0, 1),
            ],
            self.ROADS,
            self.SEGMENTS,
        )
        pairs["physical_conflict"] = conflicts
        return pairs

    def test_the_stacked_pair_gives_way_to_the_other(self):
        pairs = self._pairs([True, False])
        assert pick_links(pairs)["base_id"].tolist() == ["deck"]
        every = pick_links(pairs, keep_dropped=True)
        assert every["drop_reason"].tolist() == ["physical_conflict", None]

    def test_it_wins_over_the_floor_as_a_reason(self):
        pairs = self._pairs([True, False])
        every = pick_links(pairs, min_probability=0.95, keep_dropped=True)
        assert every["drop_reason"].tolist() == ["physical_conflict", "below_floor"]

    def test_the_caller_may_allow_it(self):
        pairs = self._pairs([True, False])
        links = pick_links(pairs, allow_physical_conflict=True)
        assert links["base_id"].tolist() == ["street"]
        assert links["physical_conflict"].tolist() == [True]

    @pytest.mark.parametrize(
        "conflicts",
        [
            [False, False],
            [None, None],
            pd.array([pd.NA, False], dtype="boolean"),
            np.array([None, False], dtype=object),
        ],
    )
    def test_missing_or_false_changes_nothing(self, conflicts):
        bare = pick_links(self._pairs([False, False]).drop(columns="physical_conflict"))
        assert (
            pick_links(self._pairs(conflicts))["base_id"].tolist()
            == bare["base_id"].tolist()
        )

    def test_a_repeated_pair_keeps_its_row_that_isnt_stacked(self):
        pairs = make_pairs(
            [
                ("viaduct", "street", 0.9, 0, 1, 0, 1),
                ("viaduct", "street", 0.6, 0, 1, 0, 1),
            ],
            self.ROADS,
            self.SEGMENTS,
        )
        pairs["physical_conflict"] = [True, False]
        every = pick_links(pairs, keep_dropped=True)
        assert every["drop_reason"].tolist() == ["physical_conflict", None]
        assert pick_links(pairs)["probability"].tolist() == [0.6]

    def test_no_probability_wins_over_it_as_a_reason(self):
        pairs = self._pairs([True, False])
        pairs.loc[0, "probability"] = np.nan
        every = pick_links(pairs, keep_dropped=True)
        assert every["drop_reason"].tolist() == ["no_probability", None]

    @pytest.mark.parametrize("conflicts", [[1, 0], np.array([1, 0], dtype=np.int8)])
    def test_zero_and_one_read_as_false_and_true(self, conflicts):
        assert pick_links(self._pairs(conflicts))["base_id"].tolist() == ["deck"]

    @pytest.mark.parametrize(
        "conflicts", [["False", "False"], ["true", None], [0.0, 1.0], [2, 0]]
    )
    def test_anything_else_is_refused(self, conflicts):
        with pytest.raises(ValueError, match="physical_conflict must be boolean"):
            pick_links(self._pairs(conflicts))

    def test_the_tiled_picker_applies_it_too(self):
        from crosswalk_engine.tiles import pick_links_by_tile

        pairs = self._pairs([True, False])
        assert pick_links_by_tile(pairs)["base_id"].tolist() == ["deck"]
        allowed = pick_links_by_tile(pairs, allow_physical_conflict=True)
        assert allowed["base_id"].tolist() == ["street"]


class TestRepeatedPairs:
    """From the external review: rows of one pair with the same probability were chosen by
    their order, so reversing two rows turned one link into none."""

    roads: ClassVar = {"t": metric_line((0, 0), (100, 0))}
    segments: ClassVar = {"s": metric_line((0, 1), (100, 1))}

    def _pairs(self, rows):
        return make_pairs(rows, self.roads, self.segments)

    def test_ties_dont_depend_on_the_rows_order(self):
        rows = [("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.9, 0, 0.03, 0, 0.03)]
        for order in (rows, rows[::-1]):
            found = pick_links(self._pairs(order), keep_dropped=True)
            # The smaller spans come first: here the sliver, so no link either way.
            by_end = dict(zip(found["end"], found["drop_reason"], strict=True))
            assert by_end == {1: "repeated_pair", 0.03: "sliver"}

    def test_ties_are_broken_by_each_span_then_direction(self):
        rows = [("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.9, 0, 1, 0, 0.95)]
        rows += [("t", "s", 0.9, np.nan, 1, 0, 0.9)]  # a missing value comes last
        for order in (rows, rows[::-1]):
            links = pick_links(self._pairs(order))
            assert links["base_end"].tolist() == [0.95]
        pairs = self._pairs([("t", "s", 0.9, 0, 1, 0, 1)] * 2).assign(
            oneway=["forward", "backward"]
        )
        for order in (pairs, pairs.iloc[::-1]):
            assert pick_links(order)["oneway"].tolist() == ["backward"]  # -1 before 1

    def test_the_more_likely_row_still_wins(self):
        rows = [("t", "s", 0.8, 0, 0.5, 0, 0.5), ("t", "s", 0.9, 0.5, 1, 0.5, 1)]
        assert pick_links(self._pairs(rows))["start"].tolist() == [0.5]

    def test_the_tiled_picker_breaks_ties_the_same_way(self):
        rows = [("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.9, 0, 0.03, 0, 0.03)]
        for order in (rows, rows[::-1]):
            pairs = self._pairs(order)
            expected = pick_links(pairs, keep_dropped=True)
            found = pick_links_by_tile(pairs, keep_dropped=True)
            assert found["drop_reason"].tolist() == expected["drop_reason"].tolist()


@pytest.mark.parametrize("tiled", [False, True])
def test_pandas_nullable_columns(tiled):
    """From the external review: a nullable one-way column holding pd.NA raised "boolean value
    of NA is ambiguous". Missing values in every optional column read as missing."""
    roads = {"t": metric_line((0, 0), (100, 0)), "u": metric_line((0, 30), (100, 30))}
    segments = {
        "s": metric_line((0, 1), (100, 1)),
        "v": metric_line((0, 31), (100, 31)),
    }
    plain = make_pairs(
        [("t", "s", 0.9, 0, 1, 0, 1), ("u", "v", 0.9, 0, 1, 0, 1)], roads, segments
    )
    plain = plain.assign(
        oneway=[None, "forward"],
        base_oneway=[None, "forward"],
        **{"class": [None, "residential"], "base_class": [None, "residential"]},
        base_subtype=[None, "road"],
        physical_conflict=[None, False],
    )
    nullable = plain.astype(
        {
            "id": "string",
            "base_id": "string",
            "oneway": "string",
            "base_oneway": "string",
            "class": "string",
            "base_class": "string",
            "base_subtype": "string",
            "physical_conflict": "boolean",
            **{
                c: "Float64"
                for c in ("probability", "start", "end", "base_start", "base_end")
            },
        }
    )
    assert nullable["oneway"].isna().iloc[0] and nullable["oneway"].iloc[0] is pd.NA
    pick = pick_links_by_tile if tiled else pick_links
    expected = pick(plain, keep_dropped=True)
    found = pick(nullable, keep_dropped=True)
    assert (
        found["drop_reason"].tolist()
        == expected["drop_reason"].tolist()
        == [None, None]
    )
    assert found["group"].tolist() == expected["group"].tolist()


class TestMeasuredTheSameEverywhere:
    """From the review of #573: what the rules read mustn't hang on the rows' order or on
    the call's projection."""

    def test_a_class_given_in_one_row_is_the_ids_class(self):
        pairs = footway_class_in_one_row_pairs()
        forward = pick_links(pairs, 0.5, keep_dropped=True)
        backward = pick_links(pairs.iloc[::-1], 0.5, keep_dropped=True)
        pd.testing.assert_frame_equal(backward.sort_index(), forward)
        assert forward["drop_reason"].tolist() == [
            None,
            "below_floor",
        ]  # both foot ways

    def test_an_id_with_two_classes_is_refused(self):
        pairs = footway_class_in_one_row_pairs().assign(
            **{"class": ["footway", "primary"]}
        )
        with pytest.raises(ValueError, match="'R' has the classes footway, primary"):
            pick_links(pairs, 0.5)
        roads = pd.DataFrame(
            {
                "id": ["R", "R"],
                "geometry": [pairs["geometry"][0]] * 2,
                "class": ["A", "a"],
            }
        )
        # "A" and "a" are one class, after _normal_classes; a road class, so a sliver.
        assert len(pick_links(pairs.drop(columns="class"), 0.5, roads=roads)) == 0

    def test_lengths_are_the_ellipsoids(self):
        """A 5 m overlap is 5.00002 m on the ellipsoid, wherever the call's zone is: UTM zone
        31 makes it 4.998 m (a sliver), zone 32 5.026 m."""
        pairs = five_metre_overlap_pairs()
        alone = pick_links(pairs.iloc[:1], 0.5, keep_dropped=True)
        together = pick_links(pairs, 0.5, keep_dropped=True)
        assert alone["drop_reason"].tolist() == [None]
        assert together["drop_reason"].tolist() == [None, None]

    def test_metres_without_lengths_are_the_projections(self):
        """pick_links_in_metres without ``Network.lengths`` measures as before."""
        roads = {"t": LineString([(0, 0), (20, 0)])}
        segments = {"a": LineString([(15, 1), (35, 1)])}
        pairs = make_pairs([("t", "a", 0.9, 0.76, 1.0, 0.0, 0.24)], roads, segments)
        road_net = Network(["t"], [roads["t"]])
        segment_net = Network(["a"], [segments["a"]])
        picked = pick_links_in_metres(pairs, road_net, segment_net, keep_dropped=True)
        assert picked["drop_reason"].tolist() == ["sliver"]  # 4.8 m
        longer = Network(["t"], [roads["t"]], lengths=[22.0])
        picked = pick_links_in_metres(pairs, longer, segment_net, keep_dropped=True)
        assert picked["drop_reason"].tolist() == [None]  # 5.28 m of the road


def test_pairs_on_one_line_are_those_that_meet():
    """The same pairs, in the same order, as every pair on a line kept where they share 0 m
    or more: the rules only count those."""
    rng = np.random.default_rng(5)
    for trial in range(500):
        n = int(rng.integers(0, 30))
        row = rng.integers(0, 4, n)
        if trial % 2:
            start = rng.choice([0.0, 1.0, 2.0, 5.0], n)
            end = start + rng.choice([0.0, 1.0, 3.0], n)
        else:
            start = rng.random(n) * 10
            end = start + rng.random(n) * 4
        side = links._Side.of(row, start, end, np.zeros(n, dtype=int))
        expected = []
        for line in np.unique(row):
            at = np.flatnonzero(row == line)
            for i, a in enumerate(at):
                for b in at[i + 1 :]:
                    shared = min(end[a], end[b]) - max(start[a], start[b])
                    if shared >= 0:
                        expected.append((a, b, shared))
        a, b, shared = links._pairs_on_one_line(side)
        assert (
            list(zip(a.tolist(), b.tolist(), shared.tolist(), strict=True)) == expected
        )


def _chain(n: int, on_one_segment: bool = False) -> pd.DataFrame:
    """Screened candidates of one connected component: road i on segments i and i + 1
    (each 100 m, the road's halves), or every road on one long segment, side by side."""
    rows = []
    for i in range(n):
        if on_one_segment:
            rows.append((f"r{i}", "s", i * 100.0, i * 100.0 + 100.0))
        else:
            rows.append((f"r{i}", f"s{i}", 50.0, 100.0))
            rows.append((f"r{i}", f"s{i + 1}", 0.0, 50.0))
    frame = pd.DataFrame(
        rows, columns=["id", "base_id", "segment_start", "segment_end"]
    )
    half = frame["segment_end"] - frame["segment_start"]
    road_start = (
        np.where(frame["segment_start"] == 0.0, 50.0, 0.0) if not on_one_segment else 0
    )
    measured = {
        "road_start": road_start,
        "road_end": road_start + half,
        "segment_start": frame["segment_start"],
        "segment_end": frame["segment_end"],
        "same_way": 1.0,
        "left": 0.5,
        "road_travel": 0.0,
        "segment_travel": 0.0,
        "confidence": 0.9,
    }
    screened = frame[["id", "base_id"]].assign(drop_reason=None)
    for name, column in zip(MEASURED_COLUMNS, measured.values(), strict=True):
        screened[name] = column
    return screened


@pytest.mark.parametrize("on_one_segment", [False, True])
def test_a_large_component_is_decided(on_one_segment):
    """A component of 20,000 candidates, a corridor of short links or 20,000 roads on one
    segment, is decided at once (the second used to make 200 million pairs)."""
    picked = decide_links(
        _chain(10_000) if not on_one_segment else _chain(20_000, True)
    )
    assert len(picked) == 20_000
    assert picked["component"].nunique() == 1  # every link, in one group


def test_stacked_lines_find_junctions_in_bounded_batches(monkeypatch):
    """From the review of f28bc926: the junction search asked for every line within reach
    of every line end at once, which for N stacked lines is 2N^2 answers: 200 million for
    10,000, gigabytes before anything else. It asks in batches of ends now, each giving at
    most ``JUNCTION_HITS_PER_BATCH`` answers (or one line's worth), and finds the same."""
    stack = [LineString([(0, 0), (100, 0)])] * 200
    crossing = [LineString([(50, -50), (50, 0)]), LineString([(0, 0), (0, 70)])]
    lines = np.array(stack + crossing, dtype=object)
    found = links.find_junctions(lines)
    assert found.tolist() == [[0.0, 0.0], [50.0, 0.0], [100.0, 0.0]]
    answers = []
    query = shapely.STRtree.query

    def counted(self, *args, **kwargs):
        result = query(self, *args, **kwargs)
        answers.append(np.shape(result)[-1])
        return result

    monkeypatch.setattr(shapely.STRtree, "query", counted)
    monkeypatch.setattr(links, "JUNCTION_HITS_PER_BATCH", 1_000)
    assert links.find_junctions(lines).tolist() == found.tolist()
    assert len(answers) > 1 and max(answers) <= 1_000
    answers.clear()
    monkeypatch.setattr(
        links, "JUNCTION_HITS_PER_BATCH", 10
    )  # less than one line's worth
    assert links.find_junctions(lines).tolist() == found.tolist()
    assert max(answers) <= len(lines)
