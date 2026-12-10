"""Link picking one tile at a time gives what one call over the whole area gives."""

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import pick_links
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs
from crosswalk_engine.tiles import (
    DEFAULT_HALO_M,
    DEFAULT_TILE_M,
    NO_TILE,
    assign_pair_tiles,
    assign_tiles,
    pick_links_by_tile,
    regroup,
    tile_bounds,
)
from shapely import LineString

from tests.engine.test_link_examples import AREAS


def _example_pairs(area):
    pairs = pd.DataFrame(area["pairs"], dtype=object)
    for column in ("geometry", "base_geometry"):
        pairs[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
        )
    return pairs


def _wkb(lines):
    return pd.Series(
        [None if line is None else shapely.to_wkb(line) for line in lines], dtype=object
    )


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
@pytest.mark.parametrize("tile_m", [DEFAULT_TILE_M, 200.0])
def test_the_examples_come_out_the_same_by_tile(area, tile_m):
    pairs = _example_pairs(area)
    floor = area["min_probability"]
    if tile_m < DEFAULT_TILE_M:  # the areas are small: cut them up
        assert assign_tiles(pairs["geometry"], tile_m)["tile"].nunique() > 3
    expected = pick_links(pairs, floor)
    actual = pick_links_by_tile(pairs, floor, tile_m=tile_m)
    pd.testing.assert_frame_equal(actual, expected)
    every = pick_links_by_tile(pairs, floor, tile_m=tile_m, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(pairs, floor, keep_dropped=True))


def test_the_drop_reason_column_must_be_free():
    pairs = _example_pairs(AREAS[0]).assign(drop_reason="x")
    with pytest.raises(ValueError, match="drop_reason"):
        pick_links_by_tile(pairs, 0.5)


def test_no_pairs_give_no_links():
    pairs = _example_pairs(AREAS[0]).iloc[:0]
    floor = AREAS[0]["min_probability"]
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, floor), pick_links(pairs, floor))
    every = pick_links_by_tile(pairs, floor, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(pairs, floor, keep_dropped=True))


# A grid of streets around a corner of a default tile. The roads run two blocks between
# junctions, the segments one (some cut mid-block), a metre or two off and with their own
# vertices.
BLOCK_M = 100.0
STREETS = 13


def _grid(rng):
    corner = tile_bounds(_corner_tile(), DEFAULT_TILE_M)
    lon0, lat0 = corner[0], corner[1]  # the tile's south-west corner
    span = BLOCK_M * (STREETS - 1)

    def degrees(xy):
        xy = np.asarray(xy, dtype=float) - span / 2
        lat = lat0 + xy[:, 1] / 110_574.0
        lon = lon0 + xy[:, 0] / (111_320.0 * np.cos(np.radians(lat0)))
        return LineString(np.column_stack([lon, lat]))

    roads, segments = {}, {}
    for k in range(STREETS):
        at = k * BLOCK_M
        for direction in ("ew", "ns"):

            def place(a, b, offset=0.0, d=direction, at=at):
                if d == "ew":
                    return [(a, at + offset), (b, at + offset)]
                return [(at + offset, a), (at + offset, b)]

            for start in np.arange(0, span, 2 * BLOCK_M):
                end = min(start + 2 * BLOCK_M, span)
                roads[f"r-{direction}{k}-{int(start)}"] = degrees(place(start, end))
            # On odd streets the segments are cut mid-block, so they chain the roads into
            # groups that run the length of the street.
            cuts = np.arange(0, span + 1, BLOCK_M)
            if k % 2:
                cuts = np.r_[0, cuts[1:-1] - BLOCK_M / 2, span]
            for start, end in zip(cuts[:-1], cuts[1:], strict=True):
                offset = rng.uniform(-2.0, 2.0)
                xy = place(start, end, offset)
                middle = np.mean(xy, axis=0) + rng.uniform(-1.0, 1.0, 2)
                segments[f"s-{direction}{k}-{int(start)}"] = degrees([xy[0], middle, xy[1]])
        # A sidewalk beside every third east-west street.
        if k % 3 == 0:
            segments[f"w-{k}"] = degrees([(0, at + 6), (span, at + 6)])
    return roads, segments


def _corner_tile():
    return int(assign_tiles(_wkb([LineString([(-71.06, 42.36), (-71.059, 42.36)])]))["tile"][0])


@pytest.fixture(scope="module")
def grid_pairs():
    rng = np.random.default_rng(7)
    roads, segments = _grid(rng)
    road_ids, segment_ids = list(roads), list(segments)
    road_lines, segment_lines = np.array(list(roads.values())), np.array(list(segments.values()))
    near_road, near_segment = shapely.STRtree(segment_lines).query(
        road_lines, predicate="dwithin", distance=0.0003
    )
    pairs = pd.DataFrame(
        {
            "id": np.array(road_ids, dtype=object)[near_road],
            "base_id": np.array(segment_ids, dtype=object)[near_segment],
            "geometry": _wkb(road_lines[near_road]).to_numpy(),
            "base_geometry": _wkb(segment_lines[near_segment]).to_numpy(),
            "class": "residential",
            "base_class": [
                "footway" if i.startswith("w-") else "residential"
                for i in np.array(segment_ids)[near_segment]
            ],
        }
    )
    model = MatchModel.load_bundled()
    scored = score_pairs(pairs, model, pass_through=["geometry", "base_geometry", "class"])
    return scored.assign(base_class=pairs["base_class"]).sample(frac=1.0, random_state=3)


def test_the_grid_crosses_tiles(grid_pairs):
    tiles = assign_tiles(grid_pairs["geometry"])
    rows = {tile >> 32 for tile in tiles["tile"]}
    assert len(rows) == 2 and tiles["tile"].nunique() >= 3, "across a row and a column"
    assert (tiles["tiles"].map(len) > 1).mean() > 0.2, "many roads reach a neighbour"


@pytest.mark.parametrize("tile_m", [DEFAULT_TILE_M, 500.0])
def test_the_grid_comes_out_the_same_by_tile(grid_pairs, tile_m):
    expected = pick_links(grid_pairs, 0.5)
    assert len(expected) > 100
    assert expected["group"].nunique() < len(expected), "groups span several links"
    actual = pick_links_by_tile(grid_pairs, 0.5, tile_m=tile_m)
    pd.testing.assert_frame_equal(actual, expected)
    every = pick_links_by_tile(grid_pairs, 0.5, tile_m=tile_m, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(grid_pairs, 0.5, keep_dropped=True))


def test_groups_across_tiles_are_whole(grid_pairs):
    """A group with roads owned by different tiles gets one id, as in one call."""
    links = pick_links_by_tile(grid_pairs, 0.5, tile_m=500.0)
    owner = dict(zip(grid_pairs["id"], assign_tiles(grid_pairs["geometry"], 500.0)["tile"]))
    tiles_per_group = links.groupby("group")["id"].agg(lambda ids: len({owner[i] for i in ids}))
    assert (tiles_per_group > 1).any()


def long_road_pairs():
    """A 2.5 km road R owned by one tile, ending 1 km into the next at a crossroads.

    Rule 2 drops (R, S): S runs past the junction where R ends. The cross streets N and X
    are owned by the next tile and come nowhere near R's: only R's reach brings them.
    """
    west, south, east, north = tile_bounds(_corner_tile())
    latitude = (south + north) / 2
    metre = 1 / (111_320 * np.cos(np.radians(latitude))), 1 / 110_574.0

    def line(*xy):
        xy = np.asarray(xy, dtype=float)
        return LineString(
            np.column_stack([east + xy[:, 0] * metre[0], latitude + xy[:, 1] * metre[1]])
        )

    end = 1000.0
    roads = {
        "R": line((end - 2500, 0), (end, 0)),
        "N": line((end, 0), (end, 300)),
        "X": line((end, 0), (end, -300)),
        "R2": line((end, 0), (end + 300, 0)),
    }
    segments = {
        "SW": line((end - 2500, 1), (end - 8, 1)),
        "S": line((end - 8, 1), (end + 300, 1)),
        "SN": line((end - 8, 1), (end - 8, 300)),
        "SX": line((end - 8, 1), (end - 8, -300)),
    }
    rows = [
        ("R", "SW", 0.95, 0, 2492 / 2500, 0, 1),
        ("R", "S", 0.9, 2492 / 2500, 1, 0, 8 / 308),
        ("R2", "S", 0.95, 0, 1, 8 / 308, 1),
        ("N", "SN", 0.95, 0, 1, 0, 1),
        ("X", "SX", 0.95, 0, 1, 0, 1),
    ]
    pairs = pd.DataFrame(
        rows, columns=["id", "base_id", "probability", "start", "end", "base_start", "base_end"]
    )
    pairs["geometry"] = _wkb([roads[i] for i in pairs["id"]]).to_numpy()
    pairs["base_geometry"] = _wkb([segments[i] for i in pairs["base_id"]]).to_numpy()
    return pairs


def test_a_long_road_brings_its_far_end():
    pairs = long_road_pairs()
    near = assign_tiles(pairs["geometry"])
    r_tile = near["tile"][0]
    assert all(r_tile not in tiles for tiles in near["tiles"][3:]), "N and X aren't near R's tile"
    every = pick_links(pairs, 0.5, keep_dropped=True)
    assert every["drop_reason"][1] == "shifted_junction"
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5, keep_dropped=True), every)
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5), pick_links(pairs, 0.5))
    from tests.engine.test_link_inputs import _derived_junctions

    road_junctions, segment_junctions = _derived_junctions(pairs)
    assert len(road_junctions) and len(segment_junctions)
    given = {"road_junctions": road_junctions, "segment_junctions": segment_junctions}
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True, **given),
        pick_links(pairs, 0.5, keep_dropped=True, **given),
    )


def antimeridian_pairs():
    """Road X crosses 180 degrees; W, owned by the same tile, lies 4 km east; Y is in the
    next tile, 55 m from X's end. X's call must get Y however W widens the tile's reach.
    """
    latitude = -16.8
    roads = {
        "X": LineString([(179.9995, latitude), (-179.9990, latitude)]),
        "Y": LineString([(179.9990, latitude), (179.9993, latitude + 0.003)]),
        "W": LineString([(-179.960, latitude), (-179.959, latitude)]),
    }
    segments = {f"s{k}": shapely.affinity.translate(v, 0, 0.00001) for k, v in roads.items()}
    pairs = pd.DataFrame(
        {
            "id": list(roads),
            "base_id": list(segments),
            "probability": 0.9,
            "start": 0.0,
            "end": 1.0,
            "base_start": 0.0,
            "base_end": 1.0,
            "geometry": _wkb(roads.values()).to_numpy(),
            "base_geometry": _wkb(segments.values()).to_numpy(),
        }
    )
    return pairs


def test_a_tile_by_the_antimeridian_reaches_across_it():
    pairs = antimeridian_pairs()
    tiles = assign_pair_tiles(pairs)
    assert tiles["tile"][0] == tiles["tile"][2] != tiles["tile"][1]
    assert tiles["tile"][0] in tiles["tiles"][1], "Y goes to X's call"
    every = pick_links_by_tile(pairs, 0.5, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(pairs, 0.5, keep_dropped=True))


def test_every_row_of_a_named_network_id_goes_to_its_tiles(grid_pairs):
    roads = grid_pairs[["id", "geometry"]].drop_duplicates("id")
    # A broken first row for one id: its readable row still reaches every tile naming it.
    broken = roads.iloc[[0]].assign(geometry=b"broken")
    duplicated = pd.concat([broken, roads], ignore_index=True)
    expected = pick_links(grid_pairs, 0.5, roads=roads)
    actual = pick_links_by_tile(grid_pairs, 0.5, roads=duplicated, tile_m=500.0)
    pd.testing.assert_frame_equal(actual, expected)


def test_networks_and_junctions_go_to_their_tiles(grid_pairs):
    roads = grid_pairs[["id", "geometry"]].drop_duplicates("id")
    segments = grid_pairs[["base_id", "base_geometry"]].drop_duplicates("base_id")
    segments = segments.set_axis(["id", "geometry"], axis=1)
    expected = pick_links(grid_pairs, 0.5, roads=roads, segments=segments)
    actual = pick_links_by_tile(grid_pairs, 0.5, roads=roads, segments=segments, tile_m=500.0)
    pd.testing.assert_frame_equal(actual, expected)
    from tests.engine.test_link_inputs import _derived_junctions

    road_junctions, segment_junctions = _derived_junctions(grid_pairs)
    assert len(road_junctions) > 20 and len(segment_junctions) > 20
    given = {"road_junctions": road_junctions, "segment_junctions": segment_junctions}
    expected = pick_links(grid_pairs, 0.5, keep_dropped=True, **given)
    for tile_m in (DEFAULT_TILE_M, 500.0):
        actual = pick_links_by_tile(grid_pairs, 0.5, keep_dropped=True, tile_m=tile_m, **given)
        pd.testing.assert_frame_equal(actual, expected)


def test_every_row_comes_out_once(grid_pairs):
    pairs = grid_pairs.copy()
    pairs.iloc[0, pairs.columns.get_loc("geometry")] = None  # this row has no tile
    every = pick_links_by_tile(pairs, 0.5, tile_m=500.0, keep_dropped=True)
    assert every.index.equals(pairs.index)
    assert every["drop_reason"].iloc[0] == "unusable"


class TestAssignTiles:
    def test_a_short_line_is_in_its_own_tile_only(self):
        tiles = assign_tiles(_wkb([LineString([(10.0, 50.0), (10.0001, 50.0)])]), halo_m=0.0)
        assert tiles["tiles"][0] == [tiles["tile"][0]]

    def test_the_owner_is_the_midpoints_tile(self):
        line = LineString([(10.0, 50.0), (10.2, 50.0)])
        tiles = assign_tiles(_wkb([line]))
        middle = assign_tiles(_wkb([LineString([(10.1, 50.0), (10.1000001, 50.0)])]))
        assert tiles["tile"][0] == middle["tile"][0]
        assert tiles["tile"][0] in tiles["tiles"][0]
        assert len(tiles["tiles"][0]) >= 3  # 14 km: three tiles at least

    @pytest.mark.parametrize("latitude", [0.0, 45.0, 70.0, 89.9])
    def test_tiles_are_at_least_their_size(self, latitude):
        tile = int(assign_tiles(_wkb([LineString([(5, latitude), (5, latitude)])]))["tile"][0])
        west, south, east, north = tile_bounds(tile)
        geod_width = 111_319.0 * (east - west) * np.cos(np.radians(max(abs(south), abs(north))))
        assert (north - south) * 110_574.0 >= DEFAULT_TILE_M - 1e-6
        assert geod_width >= DEFAULT_TILE_M - 1e-6 or east - west == 360.0

    def test_the_halo_reaches_the_next_tile(self):
        tile = int(assign_tiles(_wkb([LineString([(5, 45), (5, 45)])]))["tile"][0])
        west, south, east, north = tile_bounds(tile)
        inside = LineString([(east - 0.0001, 45), (east - 0.0002, 45)])  # about 10 m in
        reached = assign_tiles(_wkb([inside]), halo_m=DEFAULT_HALO_M)["tiles"][0]
        assert len(reached) == 2
        assert assign_tiles(_wkb([inside]), halo_m=5.0)["tiles"][0] == [tile]

    def test_lines_across_the_antimeridian_stay_local(self):
        line = LineString([(179.9995, -16.8), (-179.9995, -16.8)])
        tiles = assign_tiles(_wkb([line]))["tiles"][0]
        assert 1 < len(tiles) <= 4
        west = assign_tiles(_wkb([LineString([(-179.9999, -16.8), (-179.9998, -16.8)])]))
        east = assign_tiles(_wkb([LineString([(179.9998, -16.8), (179.9999, -16.8)])]))
        assert {west["tile"][0], east["tile"][0]} <= set(tiles)

    def test_missing_lines_have_no_tile(self):
        tiles = assign_tiles(pd.Series([None, b"broken"], index=[5, 6], dtype=object))
        assert tiles.index.tolist() == [5, 6]
        assert tiles["tile"].tolist() == [NO_TILE, NO_TILE]
        assert tiles["tiles"].tolist() == [[NO_TILE], [NO_TILE]]

    def test_points_are_placed_too(self):
        tiles = assign_tiles(_wkb([shapely.Point(5, 45)]))
        assert tiles["tiles"][0] == [tiles["tile"][0]]

    @pytest.mark.parametrize("sizes", [(50.0, 250.0), (5000.0, -1.0)])
    def test_sizes_are_checked(self, sizes):
        with pytest.raises(ValueError):
            assign_tiles(_wkb([LineString([(5, 45), (5, 45.001)])]), *sizes)

    def test_degrees_are_checked(self):
        with pytest.raises(ValueError, match="degrees"):
            assign_tiles(_wkb([LineString([(500_000, 45), (500_100, 45)])]))


def test_regroup_matches_one_call(grid_pairs):
    expected = pick_links(grid_pairs, 0.5)
    shuffled = expected.sample(frac=1.0, random_state=1).assign(group="x", component=7)
    pd.testing.assert_frame_equal(regroup(shuffled), expected)
