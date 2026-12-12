"""Picking links from scored pairs, in longitude and latitude."""

import hashlib

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import Network, pick_links, pick_links_in_metres
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import project_area_to_metres
from crosswalk_engine.scoring import score_pairs
from crosswalk_engine.tiles import pick_links_by_tile
from pyproj import Transformer
from shapely import LineString

from crosswalk.spark import spark_manifest, spark_model_json

# Metres east and north of a point in Missoula, to longitude and latitude.
TO_DEGREES = Transformer.from_crs(32612, 4326, always_xy=True)
ORIGIN = (272_000.0, 5_193_000.0)


def _line(*xy, origin=ORIGIN, to_degrees=TO_DEGREES):
    coords = np.array(xy, dtype=float) + origin
    return LineString(np.column_stack(to_degrees.transform(*coords.T)))


def _pairs(rows, roads, segments):
    """``rows`` is (road, segment, probability, start, end, base_start, base_end)."""
    table = pd.DataFrame(
        rows, columns=["id", "base_id", "probability", "start", "end", "base_start", "base_end"]
    )
    table["geometry"] = [shapely.to_wkb(roads[i]) for i in table["id"]]
    table["base_geometry"] = [shapely.to_wkb(segments[i]) for i in table["base_id"]]
    return table


def test_a_road_links_to_every_segment_along_it():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"a": _line((0, 1), (60, 1)), "b": _line((60, 1), (100, 1))}
    pairs = _pairs([("t", "a", 0.9, 0, 0.6, 0, 1), ("t", "b", 0.6, 0.6, 1, 0, 1)], roads, segments)
    pairs.index = [10, 20]
    links = pick_links(pairs)
    assert links.index.tolist() == [10, 20]
    assert list(links.columns) == [*pairs.columns, "group", "component"]
    assert links["component"].tolist() == [0, 0]
    assert links["group"].nunique() == 1
    assert len(links["group"].iloc[0]) == 16


def test_the_group_id_is_a_hash_of_its_members():
    """16 hex digits of SHA-256 over the sorted segment ids, then the sorted road ids."""
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"a": _line((0, 1), (60, 1)), "b": _line((60, 1), (100, 1))}
    pairs = _pairs([("t", "b", 0.6, 0.6, 1, 0, 1), ("t", "a", 0.9, 0, 0.6, 0, 1)], roads, segments)
    expected = hashlib.sha256(b"a|b||t").hexdigest()[:16]
    assert pick_links(pairs)["group"].tolist() == [expected, expected]
    alone = pick_links(pairs.iloc[[1]])["group"].tolist()
    assert alone == [hashlib.sha256(b"a||t").hexdigest()[:16]]  # other members, other id


def test_only_the_best_segment_gets_a_stretch():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"near": _line((0, 1), (100, 1)), "far": _line((0, 12), (100, 12))}
    pairs = _pairs([("t", "near", 0.9, 0, 1, 0, 1), ("t", "far", 0.8, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs)["base_id"].tolist() == ["near"]


def test_the_floor_is_the_callers():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.4, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs).empty
    assert len(pick_links(pairs, min_probability=0.3)) == 1


def test_unusable_rows_are_never_chosen():
    roads = {"t": _line((0, 0), (100, 0)), "u": _line((0, 30), (100, 30))}
    segments = {"s": _line((0, 1), (100, 1)), "v": _line((0, 31), (100, 31))}
    pairs = _pairs(
        [("t", "s", np.nan, np.nan, np.nan, np.nan, np.nan), ("u", "v", 0.9, 0, 1, 0, 1)],
        roads,
        segments,
    )
    pairs.loc[1, "base_geometry"] = b"broken"
    assert pick_links(pairs).empty


def test_a_junction_sliver_is_never_a_link():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"side": _line((98, 0), (98, 80))}
    pairs = _pairs([("t", "side", 0.9, 0.97, 0.99, 0, 0.02)], roads, segments)
    assert pick_links(pairs).empty


@pytest.mark.parametrize(("north", "south", "links"), [("forward", "forward", 2), (None, None, 1)])
def test_a_centreline_links_to_both_one_way_carriageways(north, south, links):
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"n": _line((0, 6), (100, 6)), "s": _line((100, -6), (0, -6))}
    pairs = _pairs([("t", "n", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments)
    pairs["base_oneway"] = [north, south]
    pairs["oneway"] = None  # the road runs both ways
    assert len(pick_links(pairs)) == links


def _carriageways(way_offset: float, gap: float):
    """A road drawn ``way_offset`` metres off carriageway A, with carriageway B ``gap`` away.

    The two carriageways run in opposite directions. Probabilities are what the shipped model
    gave the engine review's repro (0.3 m off, 7 m apart, the same name on all three).
    """
    roads = {"way": _line((0, way_offset), (150, way_offset), (300, way_offset))}
    segments = {
        "a": _line((0, 0), (150, 0), (300, 0)),
        "b": _line((300, gap), (150, gap), (0, gap)),
    }
    pairs = _pairs([("way", "a", 1.0, 0, 1, 0, 1), ("way", "b", 0.97, 0, 1, 0, 1)], roads, segments)
    pairs["base_oneway"] = "forward"
    return pairs


@pytest.mark.parametrize("way_offset", [0.0, 0.3, -0.3, 1.0, -1.0, 1.9])
def test_a_road_on_one_carriageway_does_not_also_get_the_other(way_offset):
    pairs = _carriageways(way_offset, gap=7)
    pairs["oneway"] = None
    assert pick_links(pairs)["base_id"].tolist() == ["a"]


def test_a_centreline_needs_its_own_direction_for_two_carriageways():
    pairs = _carriageways(3.5, gap=7)  # halfway between: a centreline
    assert pick_links(pairs)["base_id"].tolist() == ["a"]  # without oneway, maybe one-way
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
    in_degrees = _pairs(
        rows,
        {k: _line(*v) for k, v in roads.items()},
        {k: _line(*v) for k, v in segments.items()},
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
        | dict.fromkeys(["start", "base_start"], [0.0])
        | dict.fromkeys(["end", "base_end"], [1.0])
    )
    nobody = Network([], [])
    with pytest.raises(ValueError, match="aren't in the network"):
        pick_links_in_metres(pairs, nobody, nobody)


def test_scored_pairs_go_straight_in():
    model = MatchModel.load(spark_model_json().encode(), spark_manifest())
    roads = {"t": _line((0, 0), (200, 0))}
    segments = {"a": _line((0, 2), (120, 2)), "b": _line((120, 2), (200, 2))}
    pairs = _pairs([("t", "a", 0, 0, 0, 0, 0), ("t", "b", 0, 0, 0, 0, 0)], roads, segments)
    pairs = pairs[["id", "base_id", "geometry", "base_geometry"]].copy()
    pairs["class"] = pairs["base_class"] = "residential"
    scored = pairs.join(score_pairs(pairs, model).drop(columns=["id", "base_id"]))
    assert set(pick_links(scored, min_probability=0.1)["base_id"]) == {"a", "b"}


def test_an_area_across_the_antimeridian_keeps_one_zone():
    east = LineString([(179.999, 10), (180, 10)])
    west = LineString([(-180, 10), (-179.999, 10)])
    projected_east, projected_west = project_area_to_metres(np.array([east]), np.array([west]))
    end, start = shapely.get_point(projected_east[0], -1), shapely.get_point(projected_west[0], 0)
    assert shapely.distance(end, start) < 1e-6
    assert 100 < shapely.length(projected_east[0]) < 120


def test_a_broken_copy_of_a_line_is_skipped():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments)
    pairs.loc[0, "base_geometry"] = None
    assert pick_links(pairs).index.tolist() == [1]


def _junctions(x):
    """Two blocks of a street and a side street, meeting at ``x``."""
    return {
        "west": _line((x - 100, 0), (x, 0)),
        "east": _line((x, 0), (x + 100, 0)),
        "side": _line((x, 0), (x, 80)),
    }


@pytest.mark.parametrize("whole_networks", [False, True])
def test_whole_networks_show_the_junctions(whole_networks):
    roads, segments = _junctions(0), _junctions(8)
    pairs = _pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)

    def table(lines):
        return pd.DataFrame({"id": list(lines), "geometry": [line.wkb for line in lines.values()]})

    networks = {"roads": table(roads), "segments": table(segments)} if whole_networks else {}
    links = pick_links(pairs, **networks)
    assert links.empty == whole_networks  # the shifted junction is only seen with every line


def test_rail_and_water_segments_are_never_chosen():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"tram": _line((0, 0.5), (100, 0.5)), "s": _line((0, 3), (100, 3))}
    pairs = _pairs([("t", "tram", 0.99, 0, 1, 0, 1), ("t", "s", 0.6, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs)["base_id"].tolist() == ["tram"]
    assert pick_links(pairs.assign(base_subtype=["rail", "road"]))["base_id"].tolist() == ["s"]
    table = pd.DataFrame(
        {
            "id": list(segments),
            "geometry": [line.wkb for line in segments.values()],
            "subtype": ["water", None],
        }
    )
    assert pick_links(pairs, segments=table)["base_id"].tolist() == ["s"]


def test_rail_segments_make_no_junctions():
    roads, segments = _junctions(0), _junctions(8)
    pairs = _pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)

    def table(lines, subtypes):
        geometry = [line.wkb for line in lines.values()]
        return pd.DataFrame({"id": list(lines), "geometry": geometry, "subtype": subtypes})

    networks = {"roads": table(roads, None), "segments": table(segments, ["road"] * 3)}
    assert pick_links(pairs, **networks).empty
    networks["segments"] = table(segments, ["road", "road", "rail"])
    assert len(pick_links(pairs, **networks)) == 1  # the side street is a tram line


def test_pairs_missing_from_given_networks_are_never_chosen():
    roads = {"t": _line((0, 0), (100, 0)), "u": _line((0, 30), (100, 30))}
    segments = {"s": _line((0, 1), (100, 1)), "v": _line((0, 31), (100, 31))}
    pairs = _pairs([("t", "s", 0.9, 0, 1, 0, 1), ("u", "v", 0.9, 0, 1, 0, 1)], roads, segments)
    other = pd.DataFrame({"id": ["x", "u"], "geometry": [roads["t"].wkb, roads["u"].wkb]})
    assert pick_links(pairs, roads=other)["id"].tolist() == ["u"]


def test_a_collision_of_group_ids_keeps_groups_apart(monkeypatch):
    from crosswalk_engine import links as module

    monkeypatch.setattr(module, "_group_hash", lambda *_: "deadbeef")
    roads = {f"t{k}": _line((0, 30 * k), (100, 30 * k)) for k in range(3)}
    segments = {f"s{k}": _line((0, 30 * k + 1), (100, 30 * k + 1)) for k in range(3)}
    segments["s0b"] = _line((100, 1), (150, 1))
    roads["t0"] = _line((0, 0), (150, 0))
    rows = [("t2", "s2", 0.9, 0, 1, 0, 1), ("t0", "s0", 0.9, 0, 0.66, 0, 1)]
    rows += [("t1", "s1", 0.9, 0, 1, 0, 1), ("t0", "s0b", 0.8, 0.66, 1, 0, 1)]
    links = pick_links(_pairs(rows, roads, segments))
    assert set(links["group"]) == {"deadbeef"}
    assert links["component"].tolist() == [0, 0, 1, 2]
    assert links["base_id"].tolist() == ["s0", "s0b", "s1", "s2"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda p: p.drop(columns=["base_end", "probability"]), "probability, base_end"),
        (lambda p: p.assign(group="mine"), "output columns group"),
        (lambda p: p.assign(geometry=[shapely.from_wkb(g) for g in p.geometry]), "WKB"),
        (lambda p: p.assign(geometry=[shapely.from_wkb(g).wkt for g in p.geometry]), "WKB"),
    ],
)
def test_clear_errors_for_bad_input(change, message):
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    with pytest.raises(ValueError, match=message):
        pick_links(change(pairs))


def test_networks_need_ids_and_lines():
    roads = {"t": _line((0, 0), (100, 0))}
    pairs = _pairs([("t", "t", 0.9, 0, 1, 0, 1)], roads, roads)
    with pytest.raises(ValueError, match="roads is missing the columns geometry"):
        pick_links(pairs, roads=pd.DataFrame({"id": ["t"]}))


def _two_lines(east_km, latitude=45.0, central_meridian=15.0):
    """A line on the central meridian, and one ``east_km`` east of it (lengths ~100 m)."""
    to_degrees = Transformer.from_crs(32633, 4326, always_xy=True)
    north = Transformer.from_crs(4326, 32633, always_xy=True).transform(central_meridian, latitude)[
        1
    ]
    return [
        _line((0, 0), (100, 0), origin=(x, north), to_degrees=to_degrees)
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


def test_a_tile_across_the_antimeridian_fits():
    lines = np.array(
        [LineString([(179.9, -16.8), (180, -16.8)]), LineString([(-180, -16.8), (-179.9, -16.8)])]
    )
    projected = project_area_to_metres(lines)[0]
    assert 10_000 < shapely.length(projected[0]) < 11_000


def _network_tables(pairs):
    roads = pairs[["id", "geometry"]].drop_duplicates("id")
    segments = pairs[["base_id", "base_geometry"]].drop_duplicates("base_id")
    return roads, segments.set_axis(["id", "geometry"], axis=1)


def test_networks_without_classes_use_the_pairs_classes():
    """From the engine review: without ``class`` in the networks, the pairs' were dropped."""
    from tests.engine.test_link_examples import AREAS

    for area in AREAS:
        pairs = pd.DataFrame(area["pairs"], dtype=object)
        for column in ("geometry", "base_geometry"):
            pairs[column] = pd.Series(
                list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
            )
        floor = area["min_probability"]
        expected = pick_links(pairs, floor)
        found = pick_links(pairs, floor, *_network_tables(pairs))
        assert found.index.tolist() == expected.index.tolist(), area["place"]


def test_network_ids_of_another_type_are_an_error():
    roads = {"101": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("101", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    road_table, segment_table = _network_tables(pairs)
    assert len(pick_links(pairs, roads=road_table, segments=segment_table)) == 1
    road_table["id"] = [101]  # Spark's find_nearby_pairs casts ids to strings
    with pytest.raises(ValueError, match="none of the pairs' ids is in roads.*int, str"):
        pick_links(pairs, roads=road_table, segments=segment_table)


def test_one_id_with_two_lines_is_an_error():
    roads = {"w": _line((0, 0.5), (60, 0.5)), "w2": _line((60, 0.5), (600, 0.5))}
    segments = {"a": _line((0, 0), (60, 0)), "b": _line((60, 0), (600, 0))}
    pairs = _pairs([("w", "a", 1.0, 0, 1, 0, 1), ("w2", "b", 1.0, 0, 1, 0, 1)], roads, segments)
    assert len(pick_links(pairs)) == 2
    road_table, segment_table = _network_tables(pairs)
    assert len(pick_links(pairs, roads=road_table, segments=segment_table)) == 2

    one_id = pairs.assign(id="w")  # a way split into two pieces that keep its id
    with pytest.raises(ValueError, match="pairs give the id 'w' two different lines"):
        pick_links(one_id)
    with pytest.raises(ValueError, match="roads give the id 'w' two different lines"):
        pick_links(pairs, roads=road_table.assign(id="w"), segments=segment_table)
    with_a_missing_id = pd.concat([pairs, pairs.iloc[[0]].assign(id=None)], ignore_index=True)
    assert len(pick_links(with_a_missing_id)) == 2  # a missing id isn't an id
    moved = road_table.assign(geometry=road_table["geometry"].iloc[::-1].to_numpy())
    with pytest.raises(ValueError, match="pairs and roads give the id 'w' two different"):
        pick_links(pairs, roads=moved, segments=segment_table)


@pytest.mark.parametrize("column", ["id", "base_id"])
@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_pair_with_a_missing_id_is_never_a_link(column, missing):
    """From the engineer review: under pandas 2, ``isin`` matched a None id to itself."""
    roads = {"w": _line((0, 0.5), (60, 0.5)), "w2": _line((60, 0.5), (600, 0.5))}
    segments = {"a": _line((0, 0), (60, 0)), "b": _line((60, 0), (600, 0))}
    pairs = _pairs([("w", "a", 1.0, 0, 1, 0, 1), ("w2", "b", 1.0, 0, 1, 0, 1)], roads, segments)
    pairs = pd.concat([pairs, pairs.iloc[[0]].assign(**{column: missing})], ignore_index=True)
    road_table, segment_table = _network_tables(pairs)  # one of them holds the missing id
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
        name: Network(ids[name], [line] * 2) if name == column else Network([ids[name][0]], [line])
        for name in ("id", "base_id")
    }
    pairs = pd.DataFrame(
        {"id": ["w", "w"], "base_id": ["a", "a"], "probability": [0.9, 1.0]}
        | dict.fromkeys(["start", "base_start"], 0.0)
        | dict.fromkeys(["end", "base_end"], 1.0)
    )
    pairs.loc[1, column] = missing
    every = pick_links_in_metres(pairs, networks["id"], networks["base_id"], keep_dropped=True)
    assert every["drop_reason"].tolist() == [None, "unusable"]


def missing_road_in_another_tile(missing=None):
    """A link near the origin; 20 km east, a pair whose road id is missing and one whose road
    isn't in the roads table, which does hold a row with the missing id."""
    east = 20_000
    roads = {
        "w": _line((0, 0.5), (60, 0.5)),
        "far": _line((east, 0.5), (east + 60, 0.5)),
        "v": _line((east + 200, 0.5), (east + 260, 0.5)),
    }
    segments = {
        "a": _line((0, 0), (60, 0)),
        "b": _line((east, 0), (east + 60, 0)),
        "c": _line((east + 200, 0), (east + 260, 0)),
    }
    rows = [(road, segment, 0.9, 0.0, 1.0, 0.0, 1.0) for road, segment in zip(roads, segments)]
    pairs = _pairs(rows, roads, segments)
    pairs.loc[1, "id"] = missing
    road_table = pd.DataFrame(
        {"id": ["w", missing], "geometry": [shapely.to_wkb(roads[r]) for r in ("w", "far")]}
    )
    segment_table = _network_tables(pairs)[1]
    return pairs, road_table, segment_table


@pytest.mark.parametrize("missing", [None, np.nan])
def test_a_tile_whose_only_table_id_is_missing(missing):
    """From the PR review: the far tile's pairs name no road in the table but the missing id."""
    pairs, roads, segments = missing_road_in_another_tile(missing)
    every = pick_links(pairs, keep_dropped=True, roads=roads, segments=segments)
    assert every["drop_reason"].tolist() == [None, "unusable", "unusable"]
    by_tile = pick_links_by_tile(pairs, keep_dropped=True, roads=roads, segments=segments)
    pd.testing.assert_frame_equal(by_tile, every)
    assert pick_links_by_tile(pairs, 0.5, tile_m=500.0, roads=roads, segments=segments)[
        "id"
    ].tolist() == ["w"]


def test_geometry_may_be_hex_wkb():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    as_hex = pairs.assign(**{c: [g.hex() for g in pairs[c]] for c in ("geometry", "base_geometry")})
    assert pick_links(as_hex).index.tolist() == pick_links(pairs).index.tolist() == [0]


class TestStackedWays:
    """Rule 0: a pair flagged ``physical_conflict`` (a viaduct over a street) is never a link."""

    ROADS = {"viaduct": _line((0, 0), (100, 0))}
    SEGMENTS = {"street": _line((0, 1), (100, 1)), "deck": _line((0, 2), (100, 2))}

    def _pairs(self, conflicts):
        pairs = _pairs(
            [("viaduct", "street", 0.9, 0, 1, 0, 1), ("viaduct", "deck", 0.7, 0, 1, 0, 1)],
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
        assert pick_links(self._pairs(conflicts))["base_id"].tolist() == bare["base_id"].tolist()

    def test_a_repeated_pair_keeps_its_row_that_isnt_stacked(self):
        pairs = _pairs(
            [("viaduct", "street", 0.9, 0, 1, 0, 1), ("viaduct", "street", 0.6, 0, 1, 0, 1)],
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

    @pytest.mark.parametrize("conflicts", [["False", "False"], ["true", None], [0.0, 1.0], [2, 0]])
    def test_anything_else_is_refused(self, conflicts):
        with pytest.raises(ValueError, match="physical_conflict must be boolean"):
            pick_links(self._pairs(conflicts))

    def test_the_tiled_picker_applies_it_too(self):
        from crosswalk_engine.tiles import pick_links_by_tile

        pairs = self._pairs([True, False])
        assert pick_links_by_tile(pairs)["base_id"].tolist() == ["deck"]
        allowed = pick_links_by_tile(pairs, allow_physical_conflict=True)
        assert allowed["base_id"].tolist() == ["street"]
