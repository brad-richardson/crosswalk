"""Link picking one tile at a time gives what one call over the whole area gives."""

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import MEASURED_COLUMNS, decide_links, pick_links, screen_links
from crosswalk_engine.tiles import (
    DEFAULT_HALO_M,
    DEFAULT_TILE_M,
    NO_TILE,
    assign_pair_tiles,
    assign_tiles,
    inferred_segments,
    pick_links_by_tile,
    regroup,
    tile_bounds,
)
from shapely import LineString

from .helpers import (
    AREAS,
    antimeridian_pairs,
    chained_short_piece_pairs,
    derived_junctions,
    example_pairs,
    five_metre_overlap_pairs,
    junction_beyond_the_pairs_pairs,
    long_road_pairs,
    segment_in_two_zones_pairs,
    wkb_series,
)


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
@pytest.mark.parametrize("tile_m", [DEFAULT_TILE_M, 200.0])
def test_the_examples_come_out_the_same_by_tile(area, tile_m):
    pairs = example_pairs(area)
    floor = area["min_probability"]
    if tile_m < DEFAULT_TILE_M:  # the areas are small: cut them up
        assert assign_tiles(pairs["geometry"], tile_m)["tile"].nunique() > 3
    expected = pick_links(pairs, floor)
    actual = pick_links_by_tile(pairs, floor, tile_m=tile_m)
    pd.testing.assert_frame_equal(actual, expected)
    every = pick_links_by_tile(pairs, floor, tile_m=tile_m, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(pairs, floor, keep_dropped=True))


def test_the_drop_reason_column_must_be_free():
    pairs = example_pairs(AREAS[0]).assign(drop_reason="x")
    with pytest.raises(ValueError, match="drop_reason"):
        pick_links_by_tile(pairs, 0.5)


def test_no_pairs_give_no_links():
    pairs = example_pairs(AREAS[0]).iloc[:0]
    floor = AREAS[0]["min_probability"]
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, floor), pick_links(pairs, floor))
    every = pick_links_by_tile(pairs, floor, keep_dropped=True)
    pd.testing.assert_frame_equal(every, pick_links(pairs, floor, keep_dropped=True))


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


def test_a_long_road_brings_its_far_end():
    pairs = long_road_pairs()
    near = assign_tiles(pairs["geometry"])
    r_tile = near["tile"][0]
    assert all(r_tile not in tiles for tiles in near["tiles"][3:]), "N and X aren't near R's tile"
    every = pick_links(pairs, 0.5, keep_dropped=True)
    assert every["drop_reason"][1] == "shifted_junction"
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5, keep_dropped=True), every)
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5), pick_links(pairs, 0.5))
    road_junctions, segment_junctions = derived_junctions(pairs)
    assert len(road_junctions) and len(segment_junctions)
    given = {"road_junctions": road_junctions, "segment_junctions": segment_junctions}
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True, **given),
        pick_links(pairs, 0.5, keep_dropped=True, **given),
    )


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
    road_junctions, segment_junctions = derived_junctions(grid_pairs)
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
        tiles = assign_tiles(wkb_series([LineString([(10.0, 50.0), (10.0001, 50.0)])]), halo_m=0.0)
        assert tiles["tiles"][0] == [tiles["tile"][0]]

    def test_the_owner_is_the_midpoints_tile(self):
        line = LineString([(10.0, 50.0), (10.2, 50.0)])
        tiles = assign_tiles(wkb_series([line]))
        middle = assign_tiles(wkb_series([LineString([(10.1, 50.0), (10.1000001, 50.0)])]))
        assert tiles["tile"][0] == middle["tile"][0]
        assert tiles["tile"][0] in tiles["tiles"][0]
        assert len(tiles["tiles"][0]) >= 3  # 14 km: three tiles at least

    @pytest.mark.parametrize("latitude", [0.0, 45.0, 70.0, 89.9])
    def test_tiles_are_at_least_their_size(self, latitude):
        tile = int(
            assign_tiles(wkb_series([LineString([(5, latitude), (5, latitude)])]))["tile"][0]
        )
        west, south, east, north = tile_bounds(tile)
        geod_width = 111_319.0 * (east - west) * np.cos(np.radians(max(abs(south), abs(north))))
        assert (north - south) * 110_574.0 >= DEFAULT_TILE_M - 1e-6
        assert geod_width >= DEFAULT_TILE_M - 1e-6 or east - west == 360.0

    def test_the_halo_reaches_the_next_tile(self):
        tile = int(assign_tiles(wkb_series([LineString([(5, 45), (5, 45)])]))["tile"][0])
        west, south, east, north = tile_bounds(tile)
        inside = LineString([(east - 0.0001, 45), (east - 0.0002, 45)])  # about 10 m in
        reached = assign_tiles(wkb_series([inside]), halo_m=DEFAULT_HALO_M)["tiles"][0]
        assert len(reached) == 2
        assert assign_tiles(wkb_series([inside]), halo_m=5.0)["tiles"][0] == [tile]

    def test_lines_across_the_antimeridian_stay_local(self):
        line = LineString([(179.9995, -16.8), (-179.9995, -16.8)])
        tiles = assign_tiles(wkb_series([line]))["tiles"][0]
        assert 1 < len(tiles) <= 4
        west = assign_tiles(wkb_series([LineString([(-179.9999, -16.8), (-179.9998, -16.8)])]))
        east = assign_tiles(wkb_series([LineString([(179.9998, -16.8), (179.9999, -16.8)])]))
        assert {west["tile"][0], east["tile"][0]} <= set(tiles)

    def test_missing_lines_have_no_tile(self):
        tiles = assign_tiles(pd.Series([None, b"broken"], index=[5, 6], dtype=object))
        assert tiles.index.tolist() == [5, 6]
        assert tiles["tile"].tolist() == [NO_TILE, NO_TILE]
        assert tiles["tiles"].tolist() == [[NO_TILE], [NO_TILE]]

    def test_points_are_placed_too(self):
        tiles = assign_tiles(wkb_series([shapely.Point(5, 45)]))
        assert tiles["tiles"][0] == [tiles["tile"][0]]

    @pytest.mark.parametrize("sizes", [(50.0, 250.0), (5000.0, -1.0)])
    def test_sizes_are_checked(self, sizes):
        with pytest.raises(ValueError):
            assign_tiles(wkb_series([LineString([(5, 45), (5, 45.001)])]), *sizes)

    def test_degrees_are_checked(self):
        with pytest.raises(ValueError, match="degrees"):
            assign_tiles(wkb_series([LineString([(500_000, 45), (500_100, 45)])]))


def test_regroup_matches_one_call(grid_pairs):
    expected = pick_links(grid_pairs, 0.5)
    shuffled = expected.sample(frac=1.0, random_state=1).assign(group="x", component=7)
    pd.testing.assert_frame_equal(regroup(shuffled), expected)


def test_no_tile_has_no_place():
    with pytest.raises(ValueError, match="NO_TILE has no place"):
        tile_bounds(NO_TILE)


def test_junction_tables_with_nothing_in_any_tile_tile_as_a_whole():
    """Empty, far away or unreadable: no tile gets a row, and tiling changes nothing."""
    pairs = example_pairs(AREAS[0])
    far = shapely.to_wkb(shapely.Point(-120, -40))
    for geometry in ([], [far], [None]):
        junctions = pd.DataFrame({"geometry": pd.Series(geometry, dtype=object)})
        for name in ("road_junctions", "segment_junctions"):
            given = {name: junctions}
            pd.testing.assert_frame_equal(
                pick_links_by_tile(pairs, 0.5, keep_dropped=True, **given),
                pick_links(pairs, 0.5, keep_dropped=True, **given),
            )


def test_pairs_without_a_readable_road_tile_as_a_whole():
    """Every pair in NO_TILE: no tile has a reach, and every pair is unusable."""
    pairs = example_pairs(AREAS[0]).iloc[:5].assign(geometry=None)
    tiled = pick_links_by_tile(pairs, 0.5, keep_dropped=True)
    pd.testing.assert_frame_equal(tiled, pick_links(pairs, 0.5, keep_dropped=True))
    assert (tiled["drop_reason"] == "unusable").all()


def test_a_chain_of_rules_past_the_halo_comes_out_the_same():
    """From the external review: rule 6 made B's choice hang on C, 1 km away, which A's tile
    never saw, so A kept a link (AS) that one call drops. Rules 4 to 6 now run over the
    candidates of every tile together."""
    pairs = chained_short_piece_pairs()
    tiles = assign_pair_tiles(pairs)
    a_tile = tiles["tile"][pairs["id"] == "A"].iloc[0]
    assert (tiles["tile"][pairs["id"] != "A"] != a_tile).all()
    assert not tiles["tiles"][pairs["id"] == "C"].map(lambda t: a_tile in t).any()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    reasons = dict(zip(expected["id"] + expected["base_id"], expected["drop_reason"], strict=True))
    assert reasons["AS"] == "short_piece" and reasons["BV"] == "short_piece"
    assert reasons["BS"] is None and reasons["BU"] is None and reasons["CV"] is None
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected)
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5), pick_links(pairs, 0.5))
    # A's tile alone, as every tile used to decide: it keeps AS.
    alone = pick_links(pairs[pairs["id"] != "C"], 0.5, keep_dropped=True)
    assert alone.loc[(alone["id"] == "A"), "drop_reason"].tolist() == [None]


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
def test_screening_then_deciding_is_picking(area):
    pairs = example_pairs(area)
    floor = area["min_probability"]
    screened = screen_links(pairs, floor)
    assert screened.columns.tolist()[-len(MEASURED_COLUMNS) :] == list(MEASURED_COLUMNS)
    assert screened["group"].isna().all()
    for keep_dropped in (False, True):
        pd.testing.assert_frame_equal(
            decide_links(screened, floor, keep_dropped=keep_dropped),
            pick_links(pairs, floor, keep_dropped=keep_dropped),
        )


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
def test_components_of_candidates_are_decided_apart(area):
    """Candidates that share no road or segment don't affect each other: each connected
    component, decided alone and in any row order, gets the answers of all of them."""
    pairs = example_pairs(area)
    floor = area["min_probability"]
    screened = screen_links(pairs, floor)
    whole = decide_links(screened, floor, keep_dropped=True)["drop_reason"]
    candidates = screened[screened["drop_reason"].isna()]
    links = regroup(candidates.drop(columns=list(MEASURED_COLUMNS)).assign(drop_reason=None))
    component = links.set_index(["id", "base_id"])["component"]
    parts = candidates.groupby(
        [component[(r, s)] for r, s in zip(candidates["id"], candidates["base_id"], strict=True)]
    )
    assert parts.ngroups > 5
    for _, part in parts:
        alone = decide_links(part.sample(frac=1.0, random_state=1), floor, keep_dropped=True)
        assert alone["drop_reason"].sort_index().tolist() == whole[part.index].tolist()


def test_deciding_needs_the_screened_columns():
    pairs = example_pairs(AREAS[0])
    with pytest.raises(ValueError, match="missing the columns __crosswalk_road_start"):
        decide_links(pick_links(pairs, keep_dropped=True))
    with pytest.raises(ValueError, match="already has the columns __crosswalk_left"):
        screen_links(pairs.assign(__crosswalk_left=1.0))


def test_a_junction_made_by_another_tiles_segment_is_found():
    """From the review of #573: S ends on T, which makes a segment junction, but T's only
    pair is with B, 900 m east in the next tile, so A's tile never had T among its pairs and
    kept AS. Tiles now get every segment near them (``inferred_segments``)."""
    pairs = junction_beyond_the_pairs_pairs()
    tiles = assign_pair_tiles(pairs)
    a_tile = tiles["tile"][pairs["id"] == "A"].iloc[0]
    assert not tiles["tiles"][pairs["base_id"] == "T"].map(lambda t: a_tile in t).any()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    reasons = ["shifted_junction", "below_floor", "below_floor", None]
    assert expected["drop_reason"].tolist() == reasons
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected)


@pytest.mark.parametrize(
    "case", [segment_in_two_zones_pairs, five_metre_overlap_pairs], ids=["rule 6", "rule 1"]
)
def test_lines_are_measured_alike_in_every_tile(case):
    """From the review of #573: each tile projects to its own UTM zone. Positions along a
    line were its fractions of the projected length, so one segment measured in zones 31
    and 32 put A's stretch beside B's, not inside it (rule 6), and a 5 m overlap was 4.998 m
    in one zone and 5.026 m in another (rule 1). They are fractions of the line's length on
    the ellipsoid now, the same in every call."""
    pairs = case()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    pd.testing.assert_frame_equal(pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected)
    if case is segment_in_two_zones_pairs:
        assert expected["drop_reason"].tolist() == ["short_piece", None, "below_floor"]


def test_the_halo_must_reach_rule_2():
    pairs = example_pairs(AREAS[0])
    with pytest.raises(ValueError, match="halo_m must be at least 103 m"):
        pick_links_by_tile(pairs, 0.5, halo_m=100.0)


def test_inferred_segments_are_the_pairs_segments():
    pairs = example_pairs(AREAS[0]).assign(base_class="primary")
    pairs.loc[0, "base_geometry"] = None
    table = inferred_segments(pairs)
    assert table.columns.tolist() == ["id", "geometry", "class"]
    assert table["id"].is_unique
    readable = pairs.loc[pairs["base_geometry"].notna(), "base_id"]
    assert set(table["id"]) == set(readable)
