"""Link picking one tile at a time gives what one call over the whole area gives."""

import numpy as np
import pandas as pd
import pytest
import shapely
import shapely.affinity
from helpers import (
    AREAS,
    antimeridian_pairs,
    bowed_chord_pairs,
    carriageways_2_m_apart_pairs,
    chained_short_piece_pairs,
    class_beyond_the_pairs,
    class_in_a_row_without_a_line_pairs,
    derived_junctions,
    example_pairs,
    five_metre_overlap_pairs,
    junction_at_the_reach_pairs,
    junction_beyond_the_pairs_pairs,
    long_road_pairs,
    opposite_meridian_pairs,
    own_class_cases,
    segment_in_two_zones_pairs,
    with_a_broken_line,
    without_ids_cases,
    wkb_series,
)
from shapely import LineString

from crosswalk_engine.links import (
    MEASURED_COLUMNS,
    decide_links,
    pick_links,
    screen_links,
)
from crosswalk_engine.projection import line_utm_zones
from crosswalk_engine.tiles import (
    DEFAULT_HALO_M,
    DEFAULT_TILE_M,
    NO_TILE,
    assign_pair_tiles,
    assign_tiles,
    chord_pad_m,
    inferred_segments,
    pick_links_by_tile,
    regroup,
    tile_bounds,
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
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, floor), pick_links(pairs, floor)
    )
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
    owner = dict(
        zip(
            grid_pairs["id"],
            assign_tiles(grid_pairs["geometry"], 500.0)["tile"],
            strict=True,
        )
    )
    tiles_per_group = links.groupby("group")["id"].agg(
        lambda ids: len({owner[i] for i in ids})
    )
    assert (tiles_per_group > 1).any()


def test_a_long_road_brings_its_far_end():
    pairs = long_road_pairs()
    near = assign_tiles(pairs["geometry"])
    r_tile = near["tile"][0]
    assert all(r_tile not in tiles for tiles in near["tiles"][3:]), (
        "N and X aren't near R's tile"
    )
    every = pick_links(pairs, 0.5, keep_dropped=True)
    assert every["drop_reason"][1] == "shifted_junction"
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), every
    )
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5), pick_links(pairs, 0.5)
    )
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
    actual = pick_links_by_tile(
        grid_pairs, 0.5, roads=roads, segments=segments, tile_m=500.0
    )
    pd.testing.assert_frame_equal(actual, expected)
    road_junctions, segment_junctions = derived_junctions(grid_pairs)
    assert len(road_junctions) > 20 and len(segment_junctions) > 20
    given = {"road_junctions": road_junctions, "segment_junctions": segment_junctions}
    expected = pick_links(grid_pairs, 0.5, keep_dropped=True, **given)
    for tile_m in (DEFAULT_TILE_M, 500.0):
        actual = pick_links_by_tile(
            grid_pairs, 0.5, keep_dropped=True, tile_m=tile_m, **given
        )
        pd.testing.assert_frame_equal(actual, expected)


def test_every_row_comes_out_once(grid_pairs):
    pairs = grid_pairs.copy()
    pairs.iloc[0, pairs.columns.get_loc("geometry")] = None  # this row has no tile
    every = pick_links_by_tile(pairs, 0.5, tile_m=500.0, keep_dropped=True)
    assert every.index.equals(pairs.index)
    assert every["drop_reason"].iloc[0] == "unusable"


class TestAssignTiles:
    def test_a_short_line_is_in_its_own_tile_only(self):
        tiles = assign_tiles(
            wkb_series([LineString([(10.0, 50.0), (10.0001, 50.0)])]), halo_m=0.0
        )
        assert tiles["tiles"][0] == [tiles["tile"][0]]

    def test_the_owner_is_the_midpoints_tile(self):
        line = LineString([(10.0, 50.0), (10.2, 50.0)])
        tiles = assign_tiles(wkb_series([line]))
        middle = assign_tiles(
            wkb_series([LineString([(10.1, 50.0), (10.1000001, 50.0)])])
        )
        assert tiles["tile"][0] == middle["tile"][0]
        assert tiles["tile"][0] in tiles["tiles"][0]
        assert len(tiles["tiles"][0]) >= 3  # 14 km: three tiles at least

    @pytest.mark.parametrize("latitude", [0.0, 45.0, 70.0, 89.9])
    def test_tiles_are_at_least_their_size(self, latitude):
        tile = int(
            assign_tiles(wkb_series([LineString([(5, latitude), (5, latitude)])]))[
                "tile"
            ][0]
        )
        west, south, east, north = tile_bounds(tile)
        geod_width = (
            111_319.0 * (east - west) * np.cos(np.radians(max(abs(south), abs(north))))
        )
        assert (north - south) * 110_574.0 >= DEFAULT_TILE_M - 1e-6
        assert geod_width >= DEFAULT_TILE_M - 1e-6 or east - west == 360.0

    def test_the_halo_reaches_the_next_tile(self):
        tile = int(
            assign_tiles(wkb_series([LineString([(5, 45), (5, 45)])]))["tile"][0]
        )
        _, _, east, _ = tile_bounds(tile)
        inside = LineString([(east - 0.0001, 45), (east - 0.0002, 45)])  # about 10 m in
        reached = assign_tiles(wkb_series([inside]), halo_m=DEFAULT_HALO_M)["tiles"][0]
        assert len(reached) == 2
        assert assign_tiles(wkb_series([inside]), halo_m=5.0)["tiles"][0] == [tile]

    def test_lines_across_the_antimeridian_stay_local(self):
        line = LineString([(179.9995, -16.8), (-179.9995, -16.8)])
        tiles = assign_tiles(wkb_series([line]))["tiles"][0]
        assert 1 < len(tiles) <= 4
        west = assign_tiles(
            wkb_series([LineString([(-179.9999, -16.8), (-179.9998, -16.8)])])
        )
        east = assign_tiles(
            wkb_series([LineString([(179.9998, -16.8), (179.9999, -16.8)])])
        )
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
    reasons = dict(
        zip(expected["id"] + expected["base_id"], expected["drop_reason"], strict=True)
    )
    assert reasons["AS"] == "short_piece" and reasons["BV"] == "short_piece"
    assert reasons["BS"] is None and reasons["BU"] is None and reasons["CV"] is None
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5), pick_links(pairs, 0.5)
    )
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
    links = regroup(
        candidates.drop(columns=list(MEASURED_COLUMNS)).assign(drop_reason=None)
    )
    component = links.set_index(["id", "base_id"])["component"]
    parts = candidates.groupby(
        [
            component[(r, s)]
            for r, s in zip(candidates["id"], candidates["base_id"], strict=True)
        ]
    )
    assert parts.ngroups > 5
    for _, part in parts:
        alone = decide_links(
            part.sample(frac=1.0, random_state=1), floor, keep_dropped=True
        )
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
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )


@pytest.mark.parametrize(
    "case",
    [segment_in_two_zones_pairs, five_metre_overlap_pairs],
    ids=["rule 6", "rule 1"],
)
def test_lines_are_measured_alike_in_every_tile(case):
    """From the review of #573: each tile projects to its own UTM zone. Positions along a
    line were its fractions of the projected length, so one segment measured in zones 31
    and 32 put A's stretch beside B's, not inside it (rule 6), and a 5 m overlap was 4.998 m
    in one zone and 5.026 m in another (rule 1). They are fractions of the line's length on
    the ellipsoid now, the same in every call."""
    pairs = case()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )
    if case is segment_in_two_zones_pairs:
        assert expected["drop_reason"].tolist() == ["short_piece", None, "below_floor"]


def test_classes_are_resolved_over_every_tile():
    """From the review of d08e9f36: a tile got T's line from the segments table but not its
    class, which only BT's row in the next tile gave, so it took a footway for a street and
    dropped AS. And a class given only in a row without a line was lost with that row."""
    pairs, segments = class_beyond_the_pairs()
    expected = pick_links(pairs, 0.5, segments=segments, keep_dropped=True)
    assert expected["drop_reason"].tolist() == [
        None,
        "below_floor",
        "below_floor",
        None,
    ]
    picked = pick_links_by_tile(pairs, 0.5, segments=segments, keep_dropped=True)
    pd.testing.assert_frame_equal(picked, expected)
    pairs = class_in_a_row_without_a_line_pairs()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    assert expected["drop_reason"].tolist() == [None, "unusable"]
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )


def test_two_classes_are_refused_by_tile_too():
    """Two classes for one id are refused in one call, and by tile, where every network
    row's class is resolved over all the pairs before the tiles get them."""
    pairs, segments = class_beyond_the_pairs()
    far = pairs.iloc[[3]].assign(base_class="primary", probability=0.2)
    pairs = pd.concat([pairs, far], ignore_index=True)
    for picker in (pick_links, pick_links_by_tile):
        with pytest.raises(ValueError, match="id 'T' has the classes footway, primary"):
            picker(pairs, 0.5, segments=segments)


def test_rule_5_fails_past_its_time_limit():
    """Rule 5's integer program stops at ``milp_time_limit_s`` and the call fails, naming
    the conflicting candidates, rather than return a choice that may not be the best."""
    pairs, floor = example_pairs(AREAS[0]), AREAS[0]["min_probability"]
    match = (
        r"rule 5 took longer than milp_time_limit_s \(1e-09 s\) to choose among \d+ "
    )
    with pytest.raises(
        RuntimeError, match=match + r"conflicting candidates, \d+ conflicts"
    ):
        pick_links(pairs, floor, milp_time_limit_s=1e-9)
    with pytest.raises(RuntimeError, match=match):
        pick_links_by_tile(pairs, floor, milp_time_limit_s=1e-9)
    with pytest.raises(RuntimeError, match=match):
        decide_links(screen_links(pairs, floor), floor, milp_time_limit_s=1e-9)
    picked = pick_links(pairs, floor, milp_time_limit_s=None)
    pd.testing.assert_frame_equal(picked, pick_links(pairs, floor))


def test_a_chord_that_bows_out_of_its_box_reaches_the_tile():
    """From the review of d08e9f36: T, 2.4 degrees long at 60 degrees north, bows 607 m out
    of its box in degrees once projected, onto S's end. Tiles placed it by that box and kept
    AS, which one call drops. Each line's box is widened by ``chord_pad_m`` now."""
    pairs, segments = bowed_chord_pairs()
    expected = pick_links(pairs, 0.5, segments=segments, keep_dropped=True)
    assert expected["drop_reason"].tolist() == [
        "shifted_junction",
        "below_floor",
        "below_floor",
    ]
    picked = pick_links_by_tile(pairs, 0.5, segments=segments, keep_dropped=True)
    pd.testing.assert_frame_equal(picked, expected)


def _bow_out_of_box(edge, epsg):
    """How far, in metres, ``edge``'s chord in ``epsg`` strays out of its box in degrees."""
    from pyproj import Transformer

    there = Transformer.from_crs(4326, epsg, always_xy=True)
    back = Transformer.from_crs(epsg, 4326, always_xy=True)
    x0, y0, x1, y1 = edge.bounds
    ends = np.array(there.transform(*np.array(edge.coords).T)).T
    chord = ends[0] + np.linspace(0, 1, 2001)[:, None] * (ends[1] - ends[0])
    lon, lat = back.transform(*chord.T)
    out_lat = np.maximum(np.maximum(y0 - lat, lat - y1), 0) * 111_000
    cos = np.cos(np.radians(np.abs(lat)))
    out_lon = np.maximum(np.maximum(x0 - lon, lon - x1), 0) * 111_000 * cos
    return np.hypot(out_lat, out_lon).max()


def test_chord_pads_hold_the_projected_chords():
    """``chord_pad_m`` bounds how far an edge's chord, projected to any UTM zone within
    1,000 km, strays from the edge's box in degrees: checked on random edges up to 200 km
    long, up to 85 degrees from the equator."""
    rng = np.random.default_rng(573)
    worst = 0.0
    for _ in range(400):
        latitude = rng.uniform(-85, 85)
        length = rng.uniform(1, 200_000)
        heading = rng.uniform(0, 2 * np.pi)
        dlat = length * np.cos(heading) / 111_000
        dlon = length * np.sin(heading) / (111_000 * np.cos(np.radians(latitude)))
        lat0 = np.clip(latitude, -85, 85)
        lat1 = np.clip(lat0 + dlat, -85.5, 85.5)
        lon0 = rng.uniform(-3, 3)
        edge = shapely.LineString([(lon0, lat0), (lon0 + dlon, lat1)])
        pad = chord_pad_m(np.array([edge], dtype=object))[0]
        for offset in (
            -6,
            0,
            6,
        ):  # zones whose central meridian is 6 degrees away, or 0
            if (
                abs(offset) * 111_000 * np.cos(np.radians(max(abs(lat0), abs(lat1))))
                > 1e6
            ):
                continue
            epsg = (32600 if lat0 >= 0 else 32700) + 31 + offset // 6
            out = _bow_out_of_box(edge, epsg)
            assert out <= pad, (edge, epsg, out, pad)
            worst = max(worst, out / max(pad, 1e-9))
    assert 0.05 < worst < 1


def test_chord_pads_hold_past_the_latitude_limit():
    """From the review of f28bc926: above 89.9 degrees the pad took the curvature at 89.9
    degrees, and an edge at 89.99 degrees bowed 558 m out of its box against a 198 m pad.
    There the pad is half the most the edge's image can measure, which holds whatever its
    curvature. Checked as the tiles use it, on random edges up to 5 km long, 89.9 to 89.999
    degrees north or south, in their own zone and its neighbours: the chord stays in the
    edge's box widened by the pad."""
    from pyproj import Transformer

    from crosswalk_engine.projection import _halo_box

    rng = np.random.default_rng(574)
    for _ in range(300):
        latitude = rng.uniform(89.9, 89.999) * rng.choice([-1, 1])
        length = rng.uniform(1, 5_000)
        heading = rng.uniform(0, 2 * np.pi)
        lon0 = rng.uniform(-180, 180)
        lat1 = np.clip(latitude + length * np.cos(heading) / 111_000, -89.9999, 89.9999)
        dlon = length * np.sin(heading) / (111_000 * np.cos(np.radians(latitude)))
        edge = shapely.LineString(
            [(lon0, latitude), (np.clip(lon0 + dlon, -180, 180), lat1)]
        )
        pad = chord_pad_m(np.array([edge], dtype=object))[0]
        x0, y0, x1, y1 = _halo_box(np.array(edge.bounds), pad)[0]
        zone = int(line_utm_zones(np.array([edge], dtype=object))[0])
        for offset in (-1, 0, 1):
            epsg = (32600 if zone > 0 else 32700) + (abs(zone) - 1 + offset) % 60 + 1
            there = Transformer.from_crs(4326, epsg, always_xy=True)
            back = Transformer.from_crs(epsg, 4326, always_xy=True)
            ends = np.array(there.transform(*np.array(edge.coords).T)).T
            chord = ends[0] + np.linspace(0, 1, 2001)[:, None] * (ends[1] - ends[0])
            lon, lat = back.transform(*chord.T)
            inside = (lat >= y0) & (lat <= y1)
            inside &= np.any(
                [(lon + t >= x0) & (lon + t <= x1) for t in (-360, 0, 360)], axis=0
            )
            assert inside.all(), (edge, epsg, pad)


def test_a_pair_is_measured_in_its_roads_zone():
    """From the review of d08e9f36: a pair at 11 degrees east moved one call's zone from 31
    to 32, where carriageway C measured 1.9989 m from R, not 2.001 m, and rule 4 kept one
    carriageway where R's tile kept both. A pair is measured in its road's zone now."""
    pairs = carriageways_2_m_apart_pairs()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    assert expected["drop_reason"].tolist() == [None, None, "below_floor"]
    pd.testing.assert_frame_equal(
        pick_links(pairs.iloc[:2], 0.5, keep_dropped=True), expected.iloc[:2]
    )
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )


def test_a_road_on_a_zone_edge_is_measured_in_the_eastern_zone():
    """A road whose first point is exactly 6 degrees east is in zone 32 (which holds its
    western edge), whichever call or tile measures it, and both calls agree."""
    pairs = carriageways_2_m_apart_pairs()
    shift = 3.0
    for column in ("geometry", "base_geometry"):
        pairs[column] = [
            shapely.to_wkb(
                shapely.affinity.translate(shapely.from_wkb(g), shift if i < 2 else -11)
            )
            for i, g in enumerate(pairs[column])
        ]
    start = shapely.get_point(shapely.from_wkb(pairs["geometry"].iloc[0]), 0)
    assert start.x == 6.0
    # Zone 32 south: R starts 500 m south of the equator.
    assert (
        line_utm_zones(np.array([shapely.from_wkb(pairs["geometry"].iloc[0])]))[0]
        == -32
    )
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), expected
    )


@pytest.mark.parametrize(
    "column, line_id",
    [("geometry", "A"), ("base_geometry", "S")],
    ids=["road", "segment"],
)
def test_a_line_with_a_nan_coordinate_is_never_a_link(column, line_id):
    """From the review of f28bc926: a road with a NaN coordinate stopped the call with a
    ProjError, a segment with "reaches nan km", before any rule read the probability. Such
    a line's pairs read ``no_probability`` without one, as ``score_pairs`` gives them, as
    before; with one they are ``unusable``. Every other pair is picked as before."""
    pairs = junction_beyond_the_pairs_pairs()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    for probability, reason in ((np.nan, "no_probability"), (0.9, "unusable")):
        broken = with_a_broken_line(pairs, column, line_id, probability)
        rows = (
            broken["id" if column == "geometry" else "base_id"] == line_id
        ).to_numpy()
        whole = pick_links(broken, 0.5, keep_dropped=True)
        assert set(whole["drop_reason"][rows]) == {reason}
        assert (
            whole["drop_reason"][~rows].tolist()
            == expected["drop_reason"][~rows].tolist()
        )
        pd.testing.assert_frame_equal(
            pick_links_by_tile(broken, 0.5, keep_dropped=True), whole
        )
        tiles = pick_links_by_tile(broken, 0.5, keep_dropped=True, tile_m=200.0)
        pd.testing.assert_frame_equal(tiles, whole)


@pytest.mark.parametrize("case", range(5))
def test_a_line_without_an_id_still_makes_junctions(case):
    """From the review of a2948617: a2948617 left lines without an id out of the junction
    search, so with D's id missing nothing dropped AS, where main drops it (rule 2). A line
    without an id now takes part in every call and tile, placed by its geometry; it is never
    a link."""
    pairs, tables, reasons = without_ids_cases()[case]
    whole = pick_links(pairs, 0.5, keep_dropped=True, **tables)
    assert whole["drop_reason"].tolist() == reasons
    for sizes in ({}, {"tile_m": 100.0, "halo_m": 103.0}):
        tiles = pick_links_by_tile(pairs, 0.5, keep_dropped=True, **tables, **sizes)
        pd.testing.assert_frame_equal(tiles, whole)


@pytest.mark.parametrize("case", range(4))
def test_a_line_without_an_id_has_its_own_class(case):
    """From the review of f5b2f70e: a line without an id took its class from its id, so it
    had none, read as a street, and a footway made the junction that dropped AS; main kept
    AS. Its own row's class counts now, in one call and in the tiles."""
    pairs, tables, reasons = own_class_cases()[case]
    whole = pick_links(pairs, 0.5, keep_dropped=True, **tables)
    assert whole["drop_reason"].tolist() == reasons
    for sizes in ({}, {"tile_m": 100.0, "halo_m": 103.0}):
        tiles = pick_links_by_tile(pairs, 0.5, keep_dropped=True, **tables, **sizes)
        pd.testing.assert_frame_equal(tiles, whole)


@pytest.mark.parametrize("tile_m", [100.0, 250.0, DEFAULT_TILE_M])
def test_a_junction_at_rule_2s_reach_comes_through_the_halo(tile_m):
    """The roads meeting at P lie 95 m beyond A's tile's boxes, within the 103 m halo: the
    tile sees them and keeps AS, as one call does."""
    pairs = junction_at_the_reach_pairs()
    whole = pick_links(pairs, 0.5, keep_dropped=True)
    assert whole["drop_reason"].iloc[0] is None
    tiles = pick_links_by_tile(
        pairs, 0.5, keep_dropped=True, tile_m=tile_m, halo_m=103.0
    )
    pd.testing.assert_frame_equal(tiles, whole)


def test_a_line_opposite_a_zones_meridian_is_left_out_of_it():
    """From the review of f28bc926: projected to UTM zone 31, a line at 177 degrees west
    ran 40,000 km through S's end and made a junction there, and one call dropped AS (rule
    2); A's tile kept it. A zone now gets only the lines near the pairs measured in it."""
    pairs = opposite_meridian_pairs()
    whole = pick_links(pairs, 0.5, keep_dropped=True)
    assert whole["drop_reason"].tolist() == [None, "below_floor", "below_floor", None]
    pd.testing.assert_frame_equal(
        pick_links_by_tile(pairs, 0.5, keep_dropped=True), whole
    )


def faulty_inputs():
    """From the review of a2948617: inputs one call and the tiles refused with different
    errors. Road A and segment S have two classes each: one call names A, as it checks the
    roads first; the tiles named S. A segments table line with a NaN point and one past 180
    degrees: one call refused it; the tiles, finding no box for it, left it out."""
    clash = junction_beyond_the_pairs_pairs()
    clash["class"] = ["primary", "primary", "residential", "primary"]
    clash["base_class"] = ["primary", "primary", "footway", "primary"]
    clash = pd.concat(
        [clash, clash.iloc[[0]].assign(**{"class": "service", "probability": 0.2})],
        ignore_index=True,
    )
    pairs = junction_beyond_the_pairs_pairs()
    bad = LineString([(179.9, 10), (np.nan, np.nan), (180.0002, 10)])
    segments = pd.DataFrame(
        {
            "id": ["S", "T", "X"],
            "geometry": [*pairs["base_geometry"].iloc[[0, 3]], bad.wkb],
        }
    )
    return [
        (clash, {}, "id 'A' has the classes primary, service"),
        (pairs, {"segments": segments}, "coordinates must be longitude and latitude"),
    ]


@pytest.mark.parametrize("case", range(2))
def test_a_fault_raises_the_same_error_by_tile(case):
    pairs, tables, error = faulty_inputs()[case]
    with pytest.raises(ValueError, match=error):
        pick_links(pairs, 0.5, **tables)
    with pytest.raises(ValueError, match=error):
        pick_links_by_tile(pairs, 0.5, **tables)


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
