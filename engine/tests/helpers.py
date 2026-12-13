"""Helpers shared by the engine's tests. They use only the engine and its dependencies."""

import itertools
import json
import os
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
import shapely.affinity
import shapely.ops
from pyproj import Transformer
from shapely import LineString

from crosswalk_engine.contract import RULE_5_TIE_TOLERANCE
from crosswalk_engine.links import _first_lines, _read_lines, find_junctions
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import area_utm_zone, project_area_to_metres
from crosswalk_engine.scoring import score_pairs
from crosswalk_engine.tiles import DEFAULT_TILE_M, assign_tiles, tile_bounds

# The engine folder (``engine/``), which holds this file as ``tests/helpers.py``.
ENGINE = Path(__file__).parents[1]
EXAMPLES = ENGINE / "examples"
FIXTURES = Path(__file__).parent / "fixtures"

AREAS = json.loads((EXAMPLES / "picked_links.json").read_text(encoding="utf-8"))

# Metres east and north of a point in Missoula, to longitude and latitude.
TO_DEGREES = Transformer.from_crs(32612, 4326, always_xy=True)
ORIGIN = (272_000.0, 5_193_000.0)


def metric_line(*xy, origin=ORIGIN, to_degrees=TO_DEGREES):
    """A line through points given in metres east and north of ``origin``, in degrees."""
    coords = np.array(xy, dtype=float) + origin
    return LineString(np.column_stack(to_degrees.transform(*coords.T)))


def make_pairs(rows, roads, segments):
    """``rows`` is (road, segment, probability, start, end, base_start, base_end)."""
    table = pd.DataFrame(
        rows,
        columns=[
            "id",
            "base_id",
            "probability",
            "start",
            "end",
            "base_start",
            "base_end",
        ],
    )
    table["geometry"] = [shapely.to_wkb(roads[i]) for i in table["id"]]
    table["base_geometry"] = [shapely.to_wkb(segments[i]) for i in table["base_id"]]
    return table


def street_junction(x):
    """Two blocks of a street and a side street, meeting at ``x``."""
    return {
        "west": metric_line((x - 100, 0), (x, 0)),
        "east": metric_line((x, 0), (x + 100, 0)),
        "side": metric_line((x, 0), (x, 80)),
    }


def example_pairs(area):
    """One area of ``picked_links.json`` as pairs, with WKB geometry."""
    pairs = pd.DataFrame(area["pairs"], dtype=object)
    for column in ("geometry", "base_geometry"):
        pairs[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
        )
    return pairs


def wkb_series(lines):
    """Lines as a Series of WKB, None where a line is None."""
    return pd.Series(
        [None if line is None else shapely.to_wkb(line) for line in lines], dtype=object
    )


def derived_junctions(pairs):
    """The junctions pick_links finds among the pairs' lines, as points in degrees."""
    sides = []
    for prefix in ("", "base_"):
        lines = _read_lines(pairs[f"{prefix}geometry"])
        sides.append(
            _first_lines(pairs[f"{prefix}id"], lines, pairs.get(f"{prefix}class"))
        )
    zone = area_utm_zone(sides[0][1], sides[1][1])
    metres = project_area_to_metres(sides[0][1], sides[1][1])
    epsg = 32600 + zone if zone > 0 else 32700 - zone
    to_degrees = Transformer.from_crs(epsg, 4326, always_xy=True)
    tables = []
    for (_, _, classes), lines in zip(sides, metres, strict=True):
        xy = find_junctions(lines, classes)
        points = (
            shapely.points(np.column_stack(to_degrees.transform(*xy.T)))
            if len(xy)
            else []
        )
        tables.append(pd.DataFrame({"geometry": [shapely.to_wkb(p) for p in points]}))
    return tables


# A grid of streets around a corner of a default tile. The roads run two blocks between
# junctions, the segments one (some cut mid-block), a metre or two off and with their own
# vertices.
BLOCK_M = 100.0
STREETS = 13


def _street_grid(rng):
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
            for start, end in itertools.pairwise(cuts):
                offset = rng.uniform(-2.0, 2.0)
                xy = place(start, end, offset)
                middle = np.mean(xy, axis=0) + rng.uniform(-1.0, 1.0, 2)
                segments[f"s-{direction}{k}-{int(start)}"] = degrees(
                    [xy[0], middle, xy[1]]
                )
        # A sidewalk beside every third east-west street.
        if k % 3 == 0:
            segments[f"w-{k}"] = degrees([(0, at + 6), (span, at + 6)])
    return roads, segments


def _corner_tile():
    return int(
        assign_tiles(wkb_series([LineString([(-71.06, 42.36), (-71.059, 42.36)])]))[
            "tile"
        ][0]
    )


def make_grid_pairs():
    """Scored pairs of a street grid around a corner of a default tile, shuffled."""
    rng = np.random.default_rng(7)
    roads, segments = _street_grid(rng)
    road_ids, segment_ids = list(roads), list(segments)
    road_lines, segment_lines = (
        np.array(list(roads.values())),
        np.array(list(segments.values())),
    )
    near_road, near_segment = shapely.STRtree(segment_lines).query(
        road_lines, predicate="dwithin", distance=0.0003
    )
    pairs = pd.DataFrame(
        {
            "id": np.array(road_ids, dtype=object)[near_road],
            "base_id": np.array(segment_ids, dtype=object)[near_segment],
            "geometry": wkb_series(road_lines[near_road]).to_numpy(),
            "base_geometry": wkb_series(segment_lines[near_segment]).to_numpy(),
            "class": "residential",
            "base_class": [
                "footway" if i.startswith("w-") else "residential"
                for i in np.array(segment_ids)[near_segment]
            ],
        }
    )
    model = MatchModel.load_bundled()
    scored = score_pairs(
        pairs, model, pass_through=["geometry", "base_geometry", "class"]
    )
    return scored.assign(base_class=pairs["base_class"]).sample(
        frac=1.0, random_state=3
    )


def long_road_pairs():
    """A 2.5 km road R owned by one tile, ending 1 km into the next at a crossroads.

    Rule 2 drops (R, S): S runs past the junction where R ends. The cross streets N and X
    are owned by the next tile and come nowhere near R's: only R's reach brings them.
    """
    _, south, east, north = tile_bounds(_corner_tile())
    latitude = (south + north) / 2
    metre = 1 / (111_320 * np.cos(np.radians(latitude))), 1 / 110_574.0

    def line(*xy):
        xy = np.asarray(xy, dtype=float)
        return LineString(
            np.column_stack(
                [east + xy[:, 0] * metre[0], latitude + xy[:, 1] * metre[1]]
            )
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
        rows,
        columns=[
            "id",
            "base_id",
            "probability",
            "start",
            "end",
            "base_start",
            "base_end",
        ],
    )
    pairs["geometry"] = wkb_series([roads[i] for i in pairs["id"]]).to_numpy()
    pairs["base_geometry"] = wkb_series(
        [segments[i] for i in pairs["base_id"]]
    ).to_numpy()
    return pairs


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
    segments = {
        f"s{k}": shapely.affinity.translate(v, 0, 0.00001) for k, v in roads.items()
    }
    pairs = pd.DataFrame(
        {
            "id": list(roads),
            "base_id": list(segments),
            "probability": 0.9,
            "start": 0.0,
            "end": 1.0,
            "base_start": 0.0,
            "base_end": 1.0,
            "geometry": wkb_series(roads.values()).to_numpy(),
            "base_geometry": wkb_series(segments.values()).to_numpy(),
        }
    )
    return pairs


# Overture's names struct, as Spark tables give it.
NAMES = "struct<primary: string, common: map<string, string>>"


def create_roads(session, rows):
    """Create a table from (id, WKT, primary name, English name, class, subclass) rows."""
    columns = ("id", "wkt", "primary", "english", "class", "subclass")
    return session.createDataFrame(
        rows, ", ".join(f"{c} string" for c in columns)
    ).selectExpr(
        "id",
        "ST_GeomFromWKT(wkt) AS geometry",
        f"CAST(struct(primary, map('en', english)) AS {NAMES}) AS names",
        "class",
        "subclass",
    )


def network_tables(pairs):
    """The pairs' roads and segments as network tables (``id``, ``geometry``)."""
    roads = pairs[["id", "geometry"]].drop_duplicates("id")
    segments = pairs[["base_id", "base_geometry"]].drop_duplicates("base_id")
    return roads, segments.set_axis(["id", "geometry"], axis=1)


def missing_road_in_another_tile(missing=None):
    """A link near the origin; 20 km east, a pair whose road id is missing and one whose road
    isn't in the roads table, which does hold a row with the missing id."""
    east = 20_000
    roads = {
        "w": metric_line((0, 0.5), (60, 0.5)),
        "far": metric_line((east, 0.5), (east + 60, 0.5)),
        "v": metric_line((east + 200, 0.5), (east + 260, 0.5)),
    }
    segments = {
        "a": metric_line((0, 0), (60, 0)),
        "b": metric_line((east, 0), (east + 60, 0)),
        "c": metric_line((east + 200, 0), (east + 260, 0)),
    }
    rows = [
        (road, segment, 0.9, 0.0, 1.0, 0.0, 1.0)
        for road, segment in zip(roads, segments, strict=True)
    ]
    pairs = make_pairs(rows, roads, segments)
    pairs.loc[1, "id"] = missing
    road_table = pd.DataFrame(
        {
            "id": ["w", missing],
            "geometry": [shapely.to_wkb(roads[r]) for r in ("w", "far")],
        }
    )
    segment_table = network_tables(pairs)[1]
    return pairs, road_table, segment_table


def chained_short_piece_pairs():
    """The external review's case (at 02853f21): a decision in one tile that hangs on a road
    the tile's call never sees.

    On one east-west line, roads A [0, 6], B [0, 1049] and C [1040, 1070] metres and segments
    S [0, 110], T [100, 1000], U [990, 1049] and V [1040, 1070]; a default tile's eastern
    edge at 250 m, so A's tile (west) owns A, and B and C belong to the next one. Pairs
    within 50 m of each other, AS .90, BS .58, BT .52, BU .70, BV .90 and CV .90, the rest
    0.1 (whole lines). C's link to V makes B's 9 m on V a short piece (rule 6), so B keeps S
    and U, and A's 6 m on S gives way to B's 110 m (rule 6 again): AS is a ``short_piece``.
    A's tile reaches B but not C, 1 km on: without C, B links T and V, and A keeps S.
    """
    point = shapely.to_wkb(shapely.Point(3, 0))
    edge = tile_bounds(int(assign_tiles(pd.Series([point]))["tile"].iloc[0]))[2]

    def line(a, b):
        return LineString([(edge + (x - 250) / 111_319.0, 0.0) for x in (a, b)])

    roads = {"A": (0, 6), "B": (0, 1049), "C": (1040, 1070)}
    segments = {"S": (0, 110), "T": (100, 1000), "U": (990, 1049), "V": (1040, 1070)}
    likely = {"AS": 0.9, "BS": 0.58, "BT": 0.52, "BU": 0.7, "BV": 0.9, "CV": 0.9}
    rows = []
    for road, (a, b) in roads.items():
        for segment, (c, d) in segments.items():
            if max(a, c) - min(b, d) > 50:
                continue
            low, high = max(a, c), min(b, d)
            if road + segment in likely:
                spans = ((low - a) / (b - a), (high - a) / (b - a))
                spans += ((low - c) / (d - c), (high - c) / (d - c))
            else:
                spans = (0.0, 1.0, 0.0, 1.0)
            rows.append((road, segment, likely.get(road + segment, 0.1), *spans))
    lines = {k: line(*v) for k, v in roads.items()}
    return make_pairs(rows, lines, {k: line(*v) for k, v in segments.items()})


def _equator_line(edge, *xy):
    """A line through points given in metres east of the tile edge ``edge`` (a longitude)
    and north of the equator, at 111,319 m a degree."""
    return LineString([(edge + x / 111_319.0, y / 111_319.0) for x, y in xy])


def _tile_edge(longitude):
    """The eastern edge of the default tile holding ``longitude`` on the equator."""
    point = shapely.to_wkb(shapely.Point(longitude, 0))
    return tile_bounds(int(assign_tiles(pd.Series([point]))["tile"].iloc[0]))[2]


def junction_beyond_the_pairs_pairs():
    """The review of #573's rule-2 case: a segment junction made by a segment whose only
    pair belongs to a road 900 m away, in another tile.

    Roads A, L and D meet at the origin, 250 m west of a tile edge; segment S ends 0.4 m from
    segment T's middle, which makes a segment junction. AS overlaps 6 m at the two
    junctions: one call drops it as a ``shifted_junction``. T's only pair is BT, and B lies
    in the next tile, beyond A's reach, so A's tile never saw T among the pairs.
    """
    edge = _tile_edge(0.01)

    def line(*xy):
        return _equator_line(edge, *((x - 250, y) for x, y in xy))

    roads = {
        "A": line((0, 0), (100, 0)),
        "L": line((-100, 0), (0, 0)),
        "D": line((0, -100), (0, 0)),
        "B": line((900, 5.2), (1000, 5.2)),
    }
    segments = {"S": line((-94, 4.8), (6, 4.8)), "T": line((-20, 5.2), (1000, 5.2))}
    rows = [
        ("A", "S", 0.9, 0.0, 0.06, 0.94, 1.0),
        ("L", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
        ("D", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
        ("B", "T", 0.9, 0.0, 1.0, 920 / 1020, 1.0),
    ]
    return make_pairs(rows, roads, segments)


def without_ids_cases():
    """The junction case with lines that have no id: T's (BT's segment), D's, and D's in a
    roads table, and T's in a segments table. Each line still makes its junction."""
    base = junction_beyond_the_pairs_pairs()
    t_missing = base.copy()
    t_missing.loc[3, "base_id"] = None
    d_missing = base.copy()
    d_missing.loc[2, "id"] = None
    d_nan = base.astype({"id": object})
    d_nan.loc[2, "id"] = np.nan
    roads = pd.DataFrame(
        {"id": ["A", "L", None, "B"], "geometry": base["geometry"].tolist()}
    )
    segments = pd.DataFrame(
        {"id": [None, "S"], "geometry": base["base_geometry"].iloc[[3, 0]]}
    )
    shifted = "shifted_junction"
    return [
        (t_missing, {}, [shifted, "below_floor", "below_floor", "unusable"]),
        (
            t_missing,
            {"segments": segments},
            [shifted, "below_floor", "below_floor", "unusable"],
        ),
        (d_missing, {}, [shifted, "below_floor", "unusable", None]),
        (d_nan, {}, [shifted, "below_floor", "unusable", None]),
        (
            base[base["id"] != "D"].reset_index(drop=True),
            {"roads": roads},
            [shifted, "below_floor", None],
        ),
    ]


def junction_at_the_reach_pairs():
    """A rule-2 case whose deciding junction lies 95 m beyond the pairs' boxes: inside rule
    2's reach (103 m), outside a 90 m halo.

    Roads A, L and D meet at O; segments S, T and U meet at Q, 99 m north of O, all from
    below. AS overlaps 6 m at the two junctions, so it would be a ``shifted_junction``, but
    three roads meet at P, 96 m north of Q, nearer Q than O is: one call keeps AS. The
    roads at P are paired only with S, so A's tile sees them only through its halo.
    """
    edge = _tile_edge(0.01)

    def line(*xy):
        return _equator_line(edge, *((x - 250, y) for x, y in xy))

    roads = {
        "A": line((0, 0), (100, 0)),
        "L": line((-100, 0), (0, 0)),
        "D": line((0, -100), (0, 0)),
        **{f"P{i}": line((x, 225), (0, 195)) for i, x in enumerate((-20, 0, 20))},
    }
    segments = {
        "S": line((-100, 99), (0, 99)),
        "T": line((40, 39), (0, 99)),
        "U": line((-40, 39), (0, 99)),
    }
    rows = [("A", "S", 0.9, 0.0, 0.06, 0.94, 1.0)]
    rows += [(r, "S", 0.1, 0.0, 1.0, 0.0, 1.0) for r in roads if r != "A"]
    rows += [("A", s, 0.1, 0.0, 1.0, 0.0, 1.0) for s in ("T", "U")]
    return make_pairs(rows, roads, segments)


def own_class_cases():
    """The junction case with T's line footway and without an id: in the pairs' base_class,
    in a segments table, and twice in a table with two classes, in both orders. A footway
    is no street, so T's line makes no junction at S's end and AS is kept (as main keeps
    it): a line without an id has its own row's class. Copies of one such line count once,
    with the first of their classes in sorted order, whatever the rows' order."""
    base = junction_beyond_the_pairs_pairs()
    pairs = base.assign(base_class=["primary", "primary", "primary", "footway"])
    pairs.loc[3, "base_id"] = None
    t_line, s_line = base["base_geometry"].iloc[3], base["base_geometry"].iloc[0]
    kept = [None, "below_floor", "below_floor", "unusable"]

    def table(ids, lines, classes):
        return pd.DataFrame({"id": ids, "geometry": lines, "class": classes})

    copies = table(
        [None, None, "S"], [t_line, t_line, s_line], ["primary", "footway", "primary"]
    )
    return [
        (pairs, {}, kept),
        (
            pairs,
            {"segments": table([None, "S"], [t_line, s_line], ["footway", "primary"])},
            kept,
        ),
        (pairs, {"segments": copies}, kept),
        (pairs, {"segments": copies.iloc[[1, 0, 2]].reset_index(drop=True)}, kept),
    ]


def segment_in_two_zones_pairs():
    """The review of #573's rule-6 case: one segment measured in two UTM zones.

    On the equator, x in metres east of the tile edge at 6.0195 degrees: roads A [-7, -1],
    B [-8, 14] and C [1000, 1100]; segments S [-40000, 14] and T [50000, 1000] (drawn west).
    A lies within B, so one call drops AS as a ``short_piece`` of BS. A's tile (west) projects
    to UTM zone 31, B's tile (east, which C and T pull east) to zone 32, and 40 km along S
    the two projections place A's stretch beside B's, not inside it.
    """
    edge = _tile_edge(5.99)
    roads = {
        "A": _equator_line(edge, (-7, 0), (-1, 0)),
        "B": _equator_line(edge, (-8, 0), (14, 0)),
        "C": _equator_line(edge, (1000, 0), (1100, 0)),
    }
    segments = {
        "S": _equator_line(edge, (-40_000, 0.5), (14, 0.5)),
        "T": _equator_line(edge, (50_000, 0.5), (1000, 0.5)),
    }

    def on_s(x):
        return (x + 40_000) / 40_014

    rows = [
        ("A", "S", 0.9, 0.0, 1.0, on_s(-7), on_s(-1)),
        ("B", "S", 0.9, 0.0, 1.0, on_s(-8), 1.0),
        ("C", "T", 0.1, 0.0, 1.0, (50_000 - 1100) / 49_000, 1.0),
    ]
    return make_pairs(rows, roads, segments)


def five_metre_overlap_pairs():
    """The review of #573's threshold case: a 5 m overlap (rule 1's ``SLIVER_MAX_M``) at
    3 degrees east, and a link at 10 degrees east, in other tiles.

    UTM zone 31 (the near tile's) measures the overlap as 4.998 m, a sliver; zone 32 (one
    call's, the middle being 6.5 degrees) 5.026 m. On the ellipsoid it is 5.00002 m.
    """
    near, far = _tile_edge(2.99), _tile_edge(9.99)
    roads = {
        "R": _equator_line(near, (-100, 0), (-80, 0)),
        "F": _equator_line(far, (-200, 0), (-100, 0)),
    }
    segments = {
        "S": _equator_line(near, (-85, 0.5), (-65, 0.5)),
        "G": _equator_line(far, (-200, 0.5), (-100, 0.5)),
    }
    rows = [("R", "S", 0.9, 0.75, 1.0, 0.0, 0.25), ("F", "G", 0.9, 0.0, 1.0, 0.0, 1.0)]
    return make_pairs(rows, roads, segments)


def footway_class_in_one_row_pairs():
    """The review of #573's order case: a footway road whose class is given in one of its
    two rows. Road R and footway S overlap 4 m, a fifth of each: a sliver unless both are
    foot or cycle ways (rule 1), so the answer hung on which row came first."""
    roads = {"R": metric_line((0, 0), (20, 0))}
    segments = {
        "S": metric_line((16, 0.5), (36, 0.5)),
        "U": metric_line((0, 9), (20, 9)),
    }
    rows = [("R", "S", 0.9, 0.8, 1.0, 0.0, 0.2), ("R", "U", 0.1, 0.0, 1.0, 0.0, 1.0)]
    pairs = make_pairs(rows, roads, segments)
    pairs["class"] = ["footway", None]
    pairs["base_class"] = ["footway", "footway"]
    return pairs


def class_beyond_the_pairs():
    """The review of d08e9f36's class case: ``junction_beyond_the_pairs_pairs`` with S a
    primary road and T a footway, and a segments table without classes.

    A footway makes no junction, so one call keeps AS. T's class is given only in BT's row,
    in the next tile: A's tile got T's line from the table but not its class, took it for a
    street and dropped AS as a ``shifted_junction``. Returns the pairs and the table.
    """
    pairs = junction_beyond_the_pairs_pairs()
    pairs["base_class"] = pairs["base_id"].map({"S": "primary", "T": "footway"})
    segments = pairs[["base_id", "base_geometry"]].drop_duplicates("base_id")
    return pairs, segments.set_axis(["id", "geometry"], axis=1).reset_index(drop=True)


def class_in_a_row_without_a_line_pairs():
    """The review of d08e9f36's second class case: ``footway_class_in_one_row_pairs`` with
    both rows on segment S, the second row without S's line and the first without its class.
    S is a footway (the second row says so), so one call keeps RS; tiles dropped the row
    that gave the class, with its unreadable line, and called RS a ``sliver``."""
    pairs = footway_class_in_one_row_pairs()
    pairs["base_id"] = ["S", "S"]
    pairs["base_geometry"] = [pairs["base_geometry"].iloc[0], None]
    pairs["base_class"] = [None, "footway"]
    return pairs


def bowed_chord_pairs():
    """The review of d08e9f36's placement case: an unpaired segment T from (1.8, 60) to
    (4.2, 60), two vertices, in the segments table. In UTM zone 31 its straight chord passes
    607 m north of latitude 60 at 3 degrees east; ``junction_beyond_the_pairs_pairs``' roads
    A, L and D and segment S are drawn there, S ending 0.4 m from T's chord. One call drops
    AS as a ``shifted_junction``; tiles placed T by its box in degrees, all at latitude 60,
    and never gave it to A's tile. Returns the pairs and the segments table.
    """
    to_metres = Transformer.from_crs(4326, 32631, always_xy=True)
    to_degrees = Transformer.from_crs(32631, 4326, always_xy=True)
    ends = np.array(to_metres.transform([1.8, 4.2], [60.0, 60.0])).T
    origin = ends.mean(axis=0) - (0.0, 5.2)

    def line(*xy):
        return LineString(
            np.column_stack(to_degrees.transform(*(np.array(xy) + origin).T))
        )

    roads = {
        "A": line((0, 0), (100, 0)),
        "L": line((-100, 0), (0, 0)),
        "D": line((0, -100), (0, 0)),
    }
    segments = {
        "S": line((-94, 4.8), (6, 4.8)),
        "T": LineString([(1.8, 60.0), (4.2, 60.0)]),
    }
    rows = [
        ("A", "S", 0.9, 0.0, 0.06, 0.94, 1.0),
        ("L", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
        ("D", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
    ]
    pairs = make_pairs(rows, roads, {"S": segments["S"]})
    table = pd.DataFrame(
        {
            "id": list(segments),
            "geometry": [shapely.to_wkb(g) for g in segments.values()],
        }
    )
    return pairs, table


def carriageways_2_m_apart_pairs():
    """The review of d08e9f36's rule-4 case: a two-way road R running 1 km north along 3
    degrees east, centred on the equator, and its carriageways C (north-bound, 2.001 m east
    at its middle vertex) and D (south-bound, 3 m west). At 2 m or more apart, rule 4 keeps
    both. An unrelated pair below the floor at 11 degrees east moved one call's zone to 32,
    where C's offset measured 1.9989 m and only one carriageway was kept; R's tile, in zone
    31, kept both. Each pair is measured in its road's zone now.
    """
    metre = 1 / 111_319.49  # a degree of longitude or latitude at the equator, about

    def line(*xy, east=3.0):
        return LineString([(east + x * metre, y * metre) for x, y in xy])

    roads = {"R": line((0, -500), (0, 500)), "X": line((0, 0), (100, 0), east=11.0)}
    segments = {
        "C": line((0, -500), (2.001, 0), (0, 500)),
        "D": line((0, 500), (-3, 0), (0, -500)),
        "Y": line((0, 1), (100, 1), east=11.0),
    }
    rows = [
        ("R", "C", 0.9, 0.0, 1.0, 0.0, 1.0),
        ("R", "D", 0.8, 0.0, 1.0, 0.0, 1.0),
        ("X", "Y", 0.1, 0.0, 1.0, 0.0, 1.0),
    ]
    pairs = make_pairs(rows, roads, segments)
    pairs["oneway"] = None
    pairs["base_oneway"] = ["forward", "forward", None]
    return pairs


def opposite_meridian_pairs():
    """The review of f28bc926's projection case: a line 180 degrees from a zone's central
    meridian, which that zone draws 40,000 km long.

    Roads A, L and D meet on the equator 6 m west of 3 degrees east; segment S ends at 3
    degrees east, 4.8 m north, as in ``junction_beyond_the_pairs_pairs``. Road and segment
    T run 111 m north across the equator at 177 degrees west. Projected to UTM zone 31, A's
    zone, T's ends lie 19,996 km north and south of the equator on the central meridian,
    and the line between them passes through S's end: a third arm there, so one call
    dropped AS as a ``shifted_junction``; A's tile never had T, and kept it.
    """
    edge = 3.0 - 6 / 111_319.0

    def line(*xy):
        return _equator_line(edge, *xy)

    roads = {
        "A": line((0, 0), (100, 0)),
        "L": line((-100, 0), (0, 0)),
        "D": line((0, -100), (0, 0)),
        "T": LineString([(-177.0, -0.0005), (-177.0, 0.0005)]),
    }
    segments = {"S": line((-94, 4.8), (6, 4.8)), "T": roads["T"]}
    rows = [
        ("A", "S", 0.9, 0.0, 0.06, 0.94, 1.0),
        ("L", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
        ("D", "S", 0.1, 0.0, 1.0, 0.0, 1.0),
        ("T", "T", 0.9, 0.0, 1.0, 0.0, 1.0),
    ]
    return make_pairs(rows, roads, segments)


def with_a_broken_line(pairs, column, line_id, probability=np.nan):
    """``pairs`` with the line of ``line_id`` in ``column`` (``geometry`` or
    ``base_geometry``) given a NaN coordinate in its second vertex, and its rows given
    ``probability`` (missing by default, as ``score_pairs`` gives them)."""
    pairs = pairs.copy()
    ids = pairs["id" if column == "geometry" else "base_id"]
    rows = np.flatnonzero((ids == line_id).to_numpy())
    xy = shapely.get_coordinates(shapely.from_wkb(pairs[column].iloc[rows[0]]))
    xy[1, 0] = np.nan
    broken = shapely.to_wkb(LineString(xy))
    pairs[column] = [broken if i in rows else g for i, g in enumerate(pairs[column])]
    pairs.loc[pairs.index[rows], "probability"] = probability
    return pairs


# Where random_area puts its clusters of lines: anywhere, by the antimeridian, on a zone's
# edge, near a pole, on the equator, or by 177 degrees west (opposite zone 31's meridian).
_PLACES = ("anywhere", "antimeridian", "zone edge", "pole", "equator", "opposite")


def _random_place(rng):
    place = _PLACES[rng.integers(len(_PLACES))]
    if place == "antimeridian":
        return rng.choice([-1, 1]) * (180 - rng.uniform(0, 0.003)), rng.uniform(-60, 60)
    if place == "zone edge":
        return 6.0 * rng.integers(-29, 30) + rng.uniform(-0.003, 0.003), rng.uniform(
            -60, 60
        )
    if place == "pole":
        return rng.uniform(-180, 180), rng.choice([-1, 1]) * rng.uniform(84, 89.99)
    if place == "equator":
        return rng.uniform(-180, 180), rng.uniform(-0.002, 0.002)
    if place == "opposite":
        return rng.choice([3.0, -177.0]) + rng.uniform(-0.001, 0.001), rng.uniform(
            -0.001, 0.001
        )
    return rng.uniform(-180, 180), rng.uniform(-80, 80)


def _to_degrees(xy, centre):
    """Points given in metres east and north of ``centre``, in degrees (roughly, which is
    all a random area needs), longitudes wrapped to [-180, 180)."""
    lon0, lat0 = centre
    lat = np.clip(lat0 + xy[:, 1] / 110_574.0, -89.999, 89.999)
    lon = lon0 + xy[:, 0] / (111_319.0 * np.cos(np.radians(lat0)))
    return np.column_stack([(lon + 180) % 360 - 180, lat])


def _span(line, other):
    """The fractions of ``line`` that run within 8 m of ``other`` (else of its closest
    point), as scoring would align them, roughly."""
    near = line.intersection(other.buffer(8.0))
    points = shapely.get_coordinates(near) if not near.is_empty else []
    if not len(points):
        points = shapely.get_coordinates(shapely.ops.nearest_points(line, other)[0])
    at = [line.project(shapely.Point(p), normalized=True) for p in points]
    return min(at), max(at)


def _rule_2_scene(rng, centre, new_id, roads, segments, rows):
    """A junction case for rule 2 (``junction_beyond_the_pairs_pairs``, at random), added to
    ``roads`` and ``segments`` (``random_area``'s lists) and its pairs to ``rows`` (as
    ``(road, segment, probability, start, end, base_start, base_end)``, by list position).

    Roads A, L and (mostly) D meet at the origin; segment S ends at Q, 1 to 140 m away,
    on segment T's middle. AS overlaps a few metres at the two ends, so the junctions may
    drop it. Junctions of the other network sit about as far from each end, outward, just
    outside the pairs' boxes: paired with A or S, with a line 2 km away, or with nothing
    (then only a network table has them). A tile needs the halo to see the last two kinds.
    T is sometimes a long line whose only pair is with a road B 600 m to 1.5 km away, in
    another tile, its class given only there: a tile needs the other tiles' segments
    (``tiles.inferred_segments``) and classes (``tiles.with_classes``) to see it.
    """
    angle = rng.uniform(0, 2 * np.pi)
    u, w = (
        np.array([np.cos(angle), np.sin(angle)]),
        np.array([-np.sin(angle), np.cos(angle)]),
    )
    gap = rng.uniform(*[(1, 99), (30, 99), (99, 140)][rng.choice(3, p=[0.3, 0.5, 0.2])])
    outward = rng.uniform(0, 2 * np.pi)
    q = gap * np.array([np.cos(outward), np.sin(outward)])
    o = np.zeros(2)
    shift = rng.uniform(-500, 500, 2)  # so that tile edges fall anywhere

    def street():
        kinds = ["primary", "residential", None, "footway", "service"]
        return kinds[rng.choice(5, p=[0.4, 0.4, 0.14, 0.03, 0.03])]

    def add(network, prefix, *points, kind="street", named=True):
        line = shapely.affinity.translate(LineString(points), *shift)
        kind = street() if kind == "street" else kind
        network.append(
            (new_id(prefix) if named else None, line, centre, kind, None, True)
        )
        return len(network) - 1

    def toward(bearing):
        return np.array([np.cos(bearing), np.sin(bearing)])

    a = add(roads, "r", o, 100 * u)
    near = [add(roads, "r", -100 * u, o)]
    if rng.random() < 0.9:
        near.append(add(roads, "r", -100 * w, o))
    s = add(segments, "s", q - 100 * u, q)
    overlap = rng.uniform(
        0.05, 0.095
    )  # 5 to 9.5 m: not a sliver, short enough for rule 2
    rows.append((a, s, rng.uniform(0.75, 1.0), 0.0, overlap, 1 - overlap, 1.0))
    rows.extend((r, s, 0.1, 0.0, 1.0, 0.0, 1.0) for r in near)
    if rng.random() < 0.4:  # T reaches a far road B, its only pair
        far = rng.uniform(600, 1500)
        kind = ["footway", "service", "primary", None][rng.integers(4)]
        # Sometimes without an id: then only its own row gives its class.
        t = add(
            segments, "s", q - 50 * w, q + far * w, kind=kind, named=rng.random() > 0.25
        )
        b = add(roads, "r", q + (far - 100) * w + 1.5 * u, q + far * w + 1.5 * u)
        rows.append(
            (b, t, rng.uniform(0.75, 1.0), 0.0, 1.0, (far - 50) / (far + 50), 1.0)
        )
    else:
        half = rng.uniform(10, 50)
        t = add(segments, "s", q - half * w, q + half * w)
        rows.append((a, t, 0.1, 0.0, 1.0, 0.0, 1.0))
    # A segment junction about a gap from O, away from Q; a road junction likewise from Q.
    for network, prefix, end, bearing in (
        (segments, "s", o, outward + np.pi),
        (roads, "r", q, outward),
    ):
        if rng.random() < 0.15:
            continue
        bearing += rng.normal(0, 0.6)
        at = end + (gap + rng.uniform(-3, 1.5)) * toward(bearing)
        how = rng.random()
        if 0.15 <= how < 0.85:  # paired with a line 2 km away, in another tile
            away = at + 2_000 * toward(rng.uniform(0, 2 * np.pi))
            other = add(
                roads if prefix == "s" else segments,
                "r" if prefix == "s" else "s",
                away,
                away + 100 * u,
            )
        for arm in bearing + rng.uniform(-1.5, 1.5, 3):  # arms reaching away
            k = add(network, prefix, at + 30 * toward(arm), at)
            if how < 0.15:
                rows.append(
                    ((a, k) if prefix == "s" else (k, s)) + (0.1, 0.0, 1.0, 0.0, 1.0)
                )
            elif how < 0.85:
                rows.append(
                    ((other, k) if prefix == "s" else (k, other))
                    + (0.1, 0.0, 1.0, 0.0, 1.0)
                )


def _network_table(rng, lines, wkb, new_id, prefix, subtype=False):
    """A network table of every line (``random_area``'s list), shuffled, with a few lines
    of its own (copies moved some metres, some without an id), sometimes classes and, for
    segments, subtypes."""
    table = pd.DataFrame(
        {
            "id": pd.Series([line[0] for line in lines], dtype=object),
            "geometry": pd.Series(wkb, dtype=object),
            "class": pd.Series([line[3] for line in lines], dtype=object),
        }
    )
    extra = []
    for i in (
        rng.choice(len(lines), size=min(len(lines), 6), replace=False)
        if len(lines)
        else []
    ):
        _, line, centre, kind, _, _ = lines[i]
        moved = shapely.affinity.translate(line, *rng.normal(0, 30, 2))
        xy = _to_degrees(shapely.get_coordinates(moved), centre)
        extra.append((new_id(prefix), shapely.to_wkb(LineString(xy)), kind))
        if rng.random() < 0.3:  # copies without an id, of two classes
            extra += [
                (None, extra[-1][1], str(k))
                for k in rng.permutation(["footway", "primary"])
            ]
    table = pd.concat(
        [table, pd.DataFrame(extra, columns=["id", "geometry", "class"], dtype=object)],
        ignore_index=True,
    )
    if rng.random() < 0.5:
        table = table.drop(columns="class")
    if subtype and rng.random() < 0.5:
        table["subtype"] = np.where(rng.random(len(table)) < 0.1, "rail", "road")
    return table.sample(frac=1, random_state=int(rng.integers(2**31))).reset_index(
        drop=True
    )


def _junction_table(rng, wkb):
    """Some line ends (degrees), as points: given junctions, right or not."""
    points = []
    for line in wkb:
        xy = shapely.get_coordinates(shapely.from_wkb(line))
        end = xy[0 if rng.random() < 0.5 else -1]
        if rng.random() < 0.4 and np.isfinite(end).all():
            points.append(shapely.to_wkb(shapely.Point(end)))
    return pd.DataFrame({"geometry": pd.Series(points, dtype=object)})


def random_area(seed):
    """A small random area of scored pairs, and how to tile it, for differential tests:
    ``(pairs, min_probability, tile_m, halo_m, tables)``, where ``tables`` are keyword
    arguments for ``pick_links`` (network and junction tables).

    One to three clusters of streets around random places (``_PLACES``), each a few
    hundred metres across: roads meeting at shared nodes, segments drawn beside them
    (moved, cut short, stacked or not there at all) and a few of their own, every road and
    segment within 30 m paired, with spans from where the lines overlap. Most areas also
    have up to three junction cases for rule 2 (``_rule_2_scene``). Some ids are huge
    integers or missing (such lines still make junctions), some lines have a NaN
    coordinate, some probabilities are missing or repeated, some lines are stacked, some
    rows are physical conflicts or rail, and classes and directions are given in some rows
    only. Some areas have network tables with lines of their own, or junction tables. A
    few give one road or segment two classes, which every call refuses.
    """
    rng = np.random.default_rng(seed)
    big_ids = rng.random() < 0.4
    names = iter(range(10**6))

    def new_id(prefix):
        n = next(names)
        if rng.random() < 0.03:
            return None
        return 2**53 + 2 * n + (prefix == "s") if big_ids else f"{prefix}{n}"

    # (id, line in metres, centre, class, oneway, from a rule-2 case)
    roads, segments, scene_rows = [], [], []
    for _ in range(rng.integers(1, 4)):
        centre = _random_place(rng)
        nodes = rng.uniform(-300, 300, size=(rng.integers(3, 9), 2))
        # The segments' network has the roads' streets, each node drawn a few metres off.
        moved = nodes + rng.normal(0, 4, size=nodes.shape)
        for _ in range(rng.integers(2, 10)):
            path = rng.choice(len(nodes), size=rng.integers(2, 4), replace=False)
            road = LineString(nodes[path])
            kind = rng.choice(["primary", "residential", "footway", "service", None])
            way = rng.choice([None, "forward", "backward"])
            roads.append((new_id("r"), road, centre, kind, way, False))
            for _ in range(rng.choice([0, 1, 1, 1, 2])):  # its segments
                drawn = LineString(moved[path] if rng.random() < 0.7 else nodes[path])
                start, end = np.sort(rng.uniform(-0.3, 1.3, 2).clip(0, 1))
                if end - start < 0.05:
                    start, end = 0.0, 1.0
                piece = shapely.ops.substring(drawn, start, end, normalized=True)
                piece = shapely.affinity.translate(piece, *rng.normal(0, 1.5, 2))
                if piece.length > 0.5:
                    copies = 1 + (rng.random() < 0.1) * rng.integers(1, 4)  # stacked
                    for _ in range(copies):
                        segments.append((new_id("s"), piece, centre, kind, way, False))
        for _ in range(
            rng.integers(0, 5)
        ):  # segments of the next streets, with no road
            path = rng.choice(len(nodes), size=2, replace=False)
            segments.append(
                (new_id("s"), LineString(moved[path]), centre, None, None, False)
            )
    if rng.random() < 0.85:
        for _ in range(rng.integers(1, 5)):
            centre = _random_place(rng)
            _rule_2_scene(rng, centre, new_id, roads, segments, scene_rows)

    def wkb(line, centre):
        xy = _to_degrees(shapely.get_coordinates(line), centre)
        if rng.random() < 0.04:
            xy[rng.integers(len(xy)), rng.integers(2)] = np.nan
        return shapely.to_wkb(LineString(xy))

    road_wkb = [wkb(line, centre) for _, line, centre, *_ in roads]
    segment_wkb = [wkb(line, centre) for _, line, centre, *_ in segments]

    def row(r, s, probability, ends, base):
        return {
            "id": roads[r][0],
            "base_id": segments[s][0],
            "geometry": road_wkb[r],
            "base_geometry": segment_wkb[s],
            "probability": probability,
            "start": min(ends),
            "end": max(ends),
            "base_start": min(base),
            "base_end": max(base),
            "class": roads[r][3],
            "base_class": segments[s][3],
            "oneway": roads[r][4],
            "base_oneway": segments[s][4],
        }

    rows = []
    for r, (_, road, centre, _, _, scene) in enumerate(roads):
        for s, (_, segment, other, _, _, other_scene) in enumerate(segments):
            if (
                scene
                or other_scene
                or other is not centre
                or road.distance(segment) > 30
            ):
                continue
            ends, base = _span(road, segment), _span(segment, road)
            if rng.random() < 0.1:  # spans that don't follow the lines
                ends, base = rng.uniform(0, 1, 2), rng.uniform(0, 1, 2)
            probability = rng.uniform(0, 1) if rng.random() < 0.92 else np.nan
            rows.append(row(r, s, probability, ends, base))
            if rng.random() < 0.05:  # a repeated pair
                rows.append({**rows[-1], "probability": rng.uniform(0, 1)})
    for r, s, probability, *span in scene_rows:
        rows.append(row(r, s, probability, span[:2], span[2:]))
    rows = [rows[i] for i in rng.permutation(len(rows))]
    columns = [
        "id",
        "base_id",
        "geometry",
        "base_geometry",
        "probability",
        "start",
        "end",
    ]
    columns += [
        "base_start",
        "base_end",
        "class",
        "base_class",
        "oneway",
        "base_oneway",
    ]
    # Built column by column: from rows, pandas would make huge ids with a None floats.
    pairs = pd.DataFrame(
        {c: pd.Series([r[c] for r in rows], dtype=object) for c in columns}
    )
    numbers = ["probability", "start", "end", "base_start", "base_end"]
    pairs = pairs.astype({c: float for c in numbers})
    if len(pairs) and rng.random() < 0.5:  # classes in some rows only
        for column in ("class", "base_class"):
            pairs.loc[rng.random(len(pairs)) < 0.3, column] = None
    if len(pairs) and rng.random() < 0.3:
        rail = {i for i, _, _, _, _, _ in segments if rng.random() < 0.1}
        pairs["base_subtype"] = [
            "rail" if i in rail else "road" for i in pairs["base_id"]
        ]
    if len(pairs) and rng.random() < 0.2:
        pairs["physical_conflict"] = rng.random(len(pairs)) < 0.05
    for column in (
        "class",
        "base_class",
    ):  # two classes for one id: an error, in every call
        if len(pairs) and rng.random() < 0.03:
            pairs.loc[pairs.index[rng.integers(len(pairs))], column] = "track"
    tables = {}
    if rng.random() < 0.25:
        tables["roads"] = _network_table(rng, roads, road_wkb, new_id, "r")
    if rng.random() < 0.25:
        tables["segments"] = _network_table(
            rng, segments, segment_wkb, new_id, "s", True
        )
    if rng.random() < 0.15:
        tables["road_junctions"] = _junction_table(rng, road_wkb)
    if rng.random() < 0.15:
        tables["segment_junctions"] = _junction_table(rng, segment_wkb)
    floor = float(rng.choice([0.3, 0.5, 0.7]))
    tile_m = float(
        rng.choice([100.0, 250.0, 1_000.0, 5_000.0], p=[0.3, 0.3, 0.25, 0.15])
    )
    halo_m = float(rng.uniform(103.0, 400.0))
    return pairs, floor, tile_m, halo_m, tables


def road_beside_paired_far():
    """R with a footway 5 m off and Overture's road 1 m off, whose only pair is with a road
    Q 2 km north, in another tile: a tile of R must have the segments of other tiles'
    pairs (``tiles.inferred_segments``) to see the road beside R."""
    roads = {
        "R": metric_line((0, 0), (60, 0)),
        "Q": metric_line((0, 2_000), (60, 2_000)),
    }
    segments = {
        "road": metric_line((0, 1), (60, 1)),
        "walk": metric_line((0, 5), (60, 5)),
    }
    rows = [("R", "walk", 0.9, 0, 1, 0, 1), ("Q", "road", 0.1, 0, 1, 0, 1)]
    pairs = make_pairs(rows, roads, segments)
    pairs["class"] = "residential"
    pairs["base_class"] = pairs["base_id"].map(
        {"road": "residential", "walk": "footway"}
    )
    return pairs


def _foot_cycle_scene(rng, new_id, far):
    """One rule 3b scene, in metres (``foot_cycle_area``): a road R, an Overture road
    segment beside it (moved, cut, turned or not there) and a foot or cycle way segment
    near it, with their pairs as ``(road, segment, probability)``. The road segment's only
    pair is sometimes with a road ``far`` metres away, in another tile, so that R's tile
    needs the segments of other tiles' pairs to see it."""
    angle = rng.uniform(0, 2 * np.pi)
    shift = rng.uniform(-500, 500, 2)

    def place(line):
        turned = shapely.affinity.rotate(line, angle, origin=(0, 0), use_radians=True)
        return shapely.affinity.translate(turned, *shift)

    length = rng.uniform(20, 150)
    road_kind = rng.choice(
        ["residential", "primary", "unknown", "service", "footway", "pedestrian", None]
    )
    roads = [(new_id("r"), place(LineString([(0, 0), (length, 0)])), road_kind)]
    segments, rows = [], []
    side = rng.choice([-1, 1])
    if rng.random() < 0.85:  # the road segment, within some 12 m, over part of R or all
        offset = side * rng.uniform(0, 12)
        start = rng.uniform(-0.3, 0.6) * length
        end = start + rng.uniform(0.2, 1.3) * length
        line = LineString([(start, offset), (end, offset)])
        if rng.random() < 0.4:  # turned, around the threshold's 30 degrees
            line = shapely.affinity.rotate(line, rng.uniform(-50, 50))
        kind = rng.choice(
            ["residential", "primary", "service", "unknown", None, "path"]
        )
        segments.append((new_id("s"), place(line), kind, None))
        if rng.random() < 0.3:
            away = LineString([(0, far), (length, far)])
            roads.append((new_id("r"), place(away), "residential"))
            rows.append((len(roads) - 1, len(segments) - 1, 0.1))
        else:
            # Mostly under the floor, so that rule 3 (a road candidate on the stretch)
            # leaves the foot ways to rule 3b.
            likely = rng.random() < 0.3
            rows.append(
                (0, len(segments) - 1, rng.uniform(*(0.5, 1) if likely else (0, 0.45)))
            )
    if rng.random() < 0.25:  # a street across R, near it
        x = rng.uniform(0, length)
        across = LineString([(x, -rng.uniform(0, 20)), (x, rng.uniform(0, 20))])
        segments.append((new_id("s"), place(across), "residential", None))
        rows.append((0, len(segments) - 1, rng.uniform(0.0, 0.6)))
    for _ in range(rng.integers(1, 3)):  # foot or cycle ways
        offset = -side * rng.uniform(0, 15) if rng.random() < 0.7 else side * 3
        start, end = rng.uniform(-0.2, 0.3) * length, rng.uniform(0.6, 1.2) * length
        kind = rng.choice(["footway", "cycleway", "path", "steps", "residential"])
        subclass = rng.choice(
            [
                None,
                None,
                "sidewalk",
                "crosswalk",
                "cycle_crossing",
                " Sidewalk",
                "alley",
            ]
        )
        line = LineString([(start, offset), (end, offset)])
        segments.append((new_id("s"), place(line), kind, subclass))
        rows.append((0, len(segments) - 1, rng.uniform(0.3, 1.0)))
    return roads, segments, rows


def foot_cycle_area(seed):
    """``random_area(seed)`` with rule 3b's cases, for differential tests: returns what
    ``random_area`` returns, and ``tables`` also holds ``network_kind`` (one of
    ``contract.NETWORK_KINDS``, now and then a wrong one, which every call refuses).

    Adds a few scenes (``_foot_cycle_scene``) at random places: roads with foot and cycle
    way segments beside them, Overture road segments within some 12 m of the road or
    farther, over part of it or all, sometimes turned past 30 degrees or across it, and
    ``base_subclass`` on some rows (sidewalks and crossings, in any case). Their lines join
    the network tables when the area has them.
    """
    from crosswalk_engine.contract import NETWORK_KINDS

    pairs, floor, tile_m, halo_m, tables = random_area(seed)
    rng = np.random.default_rng([seed, 3])
    big = any(isinstance(i, int) for i in [*pairs["id"], *pairs["base_id"]])
    names = iter(range(10**6))

    def new_id(prefix):
        n = next(names)
        if big:
            return 2**53 + 2 * (5 * 10**6 + n) + (prefix == "s")
        return f"f{prefix}{n}"

    rows, road_lines, segment_lines = [], [], []
    for _ in range(rng.integers(1, 5)):
        centre = _random_place(rng)
        roads, segments, scene = _foot_cycle_scene(rng, new_id, rng.uniform(600, 1500))

        def wkb(line, centre=centre):
            return shapely.to_wkb(
                LineString(_to_degrees(shapely.get_coordinates(line), centre))
            )

        road_wkb = [wkb(line) for _, line, _ in roads]
        segment_wkb = [wkb(line) for _, line, _, _ in segments]
        road_lines += [(i, w, k) for (i, _, k), w in zip(roads, road_wkb, strict=True)]
        segment_lines += [
            (i, w, k) for (i, _, k, _), w in zip(segments, segment_wkb, strict=True)
        ]
        for r, s, probability in scene:
            ends = _span(roads[r][1], segments[s][1])
            base = _span(segments[s][1], roads[r][1])
            rows.append(
                {
                    "id": roads[r][0],
                    "base_id": segments[s][0],
                    "geometry": road_wkb[r],
                    "base_geometry": segment_wkb[s],
                    "probability": probability,
                    "start": min(ends),
                    "end": max(ends),
                    "base_start": min(base),
                    "base_end": max(base),
                    "class": roads[r][2],
                    "base_class": segments[s][2],
                    "base_subclass": segments[s][3],
                }
            )
    added = pd.DataFrame(
        {c: pd.Series([r[c] for r in rows], dtype=object) for c in rows[0]}
    ).astype(
        {c: float for c in ("probability", "start", "end", "base_start", "base_end")}
    )
    if "base_subtype" in pairs:
        added["base_subtype"] = "road"
    if "physical_conflict" in pairs:
        added["physical_conflict"] = False
    if "base_subclass" not in pairs:  # the random area's own foot ways, now and then
        foot = pairs["base_class"].isin(["footway"]).to_numpy()
        pairs["base_subclass"] = np.where(
            foot & (rng.random(len(pairs)) < 0.5), "sidewalk", None
        )
    pairs = pd.concat([pairs, added], ignore_index=True)
    pairs = pairs.iloc[rng.permutation(len(pairs))].reset_index(drop=True)
    for name, lines in (("roads", road_lines), ("segments", segment_lines)):
        if name in tables:
            table = tables[name]
            extra = pd.DataFrame(
                lines, columns=["id", "geometry", "class"], dtype=object
            )
            if "class" not in table:
                extra = extra.drop(columns="class")
            if "subtype" in table:
                extra["subtype"] = "road"
            tables[name] = pd.concat([table, extra], ignore_index=True)
    kinds = [*NETWORK_KINDS, "streets"]
    tables["network_kind"] = str(rng.choice(kinds, p=[0.38, 0.3, 0.15, 0.15, 0.02]))
    return pairs, floor, tile_m, halo_m, tables


# Rule 5's near ties, as multiples of RULE_5_TIE_TOLERANCE by which a copy's weight is off:
# well inside it, at its edge either side, well outside it.
_NEAR_TIES = (0.5, 0.999, 1.001, 2.0)


def tied_area(seed, edges=True):
    """``random_area(seed)`` with rule 5's ties: some candidates get a copy or two on a new
    segment with the same line and spans, at the same probability (an exact tie, as stacked
    copies of one way are) or at one that puts the copy's weight off by a multiple of
    ``RULE_5_TIE_TOLERANCE`` (``_NEAR_TIES``, either way; ``edges=False`` leaves out those
    at the tolerance's edge), and some pairs of copies make a three-way near tie (0.6 and
    1.2 times the tolerance above the first). Areas with a segments table get no copies,
    which the table wouldn't hold. Returns what ``random_area`` returns."""
    pairs, floor, tile_m, halo_m, tables = random_area(seed)
    rng = np.random.default_rng([seed, 5])
    steps = [m for m in _NEAR_TIES if edges or m in (0.5, 2.0)]

    def probability(p, multiple):
        """The probability that puts a candidate's weight ``multiple`` tolerances above
        one at ``p`` (``links._decide`` weighs metres times p - floor + 1e-6)."""
        if multiple == 0:
            return p
        return floor - 1e-6 + (p - floor + 1e-6) * (1 + multiple * RULE_5_TIE_TOLERANCE)

    copies, named = [], {}
    likely = pairs["probability"].to_numpy() >= floor
    if "segments" not in tables:
        for i in np.flatnonzero(likely & pairs["base_id"].notna()):
            if rng.random() > 0.4:
                continue
            row, p = pairs.iloc[i], pairs["probability"].iat[i]
            kind = rng.choice(["tie", "near", "three"])
            if kind == "tie":
                multiples = [0] * int(rng.integers(1, 3))
            elif kind == "near":
                multiples = [float(rng.choice(steps)) * rng.choice([-1, 1])]
            else:
                multiples = [0.6, 1.2]
            for j, multiple in enumerate(multiples):
                # The j-th copy of a segment is one line, whichever road it has.
                base = row["base_id"]
                new = named.setdefault((base, j), len(named))
                if isinstance(base, int):
                    new = 2**53 + 2 * (10**7 + new) + 1
                else:
                    new = f"{base}c{j}"
                copies.append(
                    {**row, "base_id": new, "probability": probability(p, multiple)}
                )
    if copies:
        # Column by column, as in random_area, so huge ids stay integers.
        extra = pd.DataFrame(
            {c: pd.Series([r[c] for r in copies], dtype=object) for c in pairs}
        ).astype(pairs.dtypes.to_dict())
        pairs = pd.concat([pairs, extra], ignore_index=True)
        pairs = pairs.iloc[rng.permutation(len(pairs))].reset_index(drop=True)
    for road in pairs["id"].dropna().unique():  # a road's candidates at one probability
        if rng.random() < 0.15:
            mine = ((pairs["id"] == road) & (pairs["probability"] >= floor)).to_numpy()
            if mine.any():
                pairs.loc[mine, "probability"] = pairs.loc[mine, "probability"].max()
    return pairs, floor, tile_m, halo_m, tables


# --- Spark -------------------------------------------------------------------------------
# The Spark tests need the engine's spark extra (pyspark and apache-sedona) and a JDK.
# Without them they skip; select them with ``-m spark``.


def _java_available() -> bool:
    """True if a JDK or JRE is reachable (JAVA_HOME/bin/java or java on PATH)."""
    java_home = os.environ.get("JAVA_HOME")
    if java_home and os.path.exists(os.path.join(java_home, "bin", "java")):
        return True
    return shutil.which("java") is not None


def _pyspark_needs_distutils() -> bool:
    """True if this pyspark can't build a DataFrame from pandas on this Python.

    pyspark 3.5 imports ``distutils`` in ``createDataFrame(pandas_df)``, and Python 3.12
    removed it. pyspark 4 doesn't.
    """
    if sys.version_info < (3, 12):
        return False
    try:
        major = int(version("pyspark").split(".")[0])
    except PackageNotFoundError:
        return False
    return major < 4


SPARK = [
    pytest.mark.spark,
    pytest.mark.skipif(
        not _java_available(), reason="no JDK found (need Java for Spark)"
    ),
    pytest.mark.skipif(
        _pyspark_needs_distutils(),
        reason="pyspark 3.5 needs distutils, removed in Python 3.12: use 3.11 or pyspark 4",
    ),
]


def _default_sedona_packages() -> str:
    """Sedona 1.9's jars for the installed pyspark: Spark 3.5 (Scala 2.12), 4.0 or 4.1 (2.13).

    The shaded jar bundles Sedona, its GeoTools dependencies and GraphFrames 0.11 (for
    pick_links_by_tile); the geotools-wrapper supplies the remaining GeoTools classes.
    """
    try:
        major, minor = (int(part) for part in version("pyspark").split(".")[:2])
    except PackageNotFoundError:
        major, minor = 3, 5
    if major >= 4:
        spark = "4.0" if (major, minor) == (4, 0) else "4.1"
        return (
            f"org.apache.sedona:sedona-spark-shaded-{spark}_2.13:1.9.1,"
            "org.datasyslab:geotools-wrapper:1.9.1-33.5"
        )
    return (
        "org.apache.sedona:sedona-spark-shaded-3.5_2.12:1.9.0,"
        "org.datasyslab:geotools-wrapper:1.9.0-33.5"
    )


# CROSSWALK_SEDONA_PACKAGES runs the tests against other jars. With Sedona 1.7 or 1.8's,
# pick_links_by_tile falls back to its own grouping loop, and the tests that check the
# GraphFrames path fail (engine README, "Sedona and GraphFrames").
SEDONA_PACKAGES = os.environ.get(
    "CROSSWALK_SEDONA_PACKAGES", _default_sedona_packages()
)


def sedona_session(warehouse: Path, app_name: str = "crosswalk-engine-tests"):
    """Start a local single-worker SparkSession with Sedona registered.

    The first run downloads the Sedona jars from Maven Central. Stop it with ``.stop()``.
    """
    from sedona.spark import SedonaContext

    # Run the Python workers on this interpreter, which has the engine installed; a bare
    # ``python3`` from PATH may not.
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    builder = SedonaContext.builder()
    if os.environ.get("COVERAGE_PROCESS_START"):
        # Measure the code Spark runs in its Python workers too (spark_coverage_daemon).
        here = str(Path(__file__).parent)
        os.environ["PYTHONPATH"] = os.pathsep.join(
            p for p in (here, os.environ.get("PYTHONPATH")) if p
        )
        os.environ.setdefault(
            "CROSSWALK_ENGINE_COVERAGE_FILE", os.path.abspath(".coverage")
        )
        builder = builder.config("spark.python.daemon.module", "spark_coverage_daemon")
    spark = (
        builder.master("local[1]")
        .appName(app_name)
        .config("spark.jars.packages", SEDONA_PACKAGES)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config(
            "spark.kryo.registrator",
            "org.apache.sedona.core.serde.SedonaKryoRegistrator",
        )
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        # Small memory pages. One JVM runs every Spark test, and by default each broadcast
        # join, even of a few hundred rows, takes a 32 MB page, kept until Spark cleans the
        # broadcast up. Late in the run, building one more broadcast ran out of heap.
        .config("spark.buffer.pageSize", "1m")
        .config("spark.sql.warehouse.dir", str(warehouse))
        .getOrCreate()
    )
    return SedonaContext.create(spark)
