# SPDX-License-Identifier: MIT
"""Pick links over any area, one tile at a time, as if in one call.

``links.pick_links`` needs every candidate of an area at once, and projects the area to one
UTM zone, so a country or the planet has to be split. Splitting it naively changes links
near the cuts. Here each road is **owned** by the tile that holds its midpoint. A tile's
**reach** is the box around its own roads and all their candidate segments, widened by
``halo_m``; its call gets every pair of every road that touches the reach, and every network
line and junction in it. So a long road owned by one tile brings along the streets and
junctions at its far end, however far into the next tile that is. The call runs rules 0 to
3 only (``links.screen_links``), which read one pair or one road's pairs with the lines
around them, and keeps the rows of the roads it owns, so each input row comes out of exactly
one tile. Rules 4 to 6 compare candidates that share a road or a segment; their choices
chain from road to segment to road, past any halo, so they run over every tile's candidates
together (``links.decide_links``), as in one call. Groups, which lie within those chains,
come out as in one call too, a group that crosses a tile edge included.

A pair is measured in its road's UTM zone (``links.pick_links``) whichever call measures it,
and network classes are resolved over every pair before the tiles get them
(``with_classes``). Lines are placed by their boxes in degrees, widened by ``chord_pad_m``
to hold their edges as projected.

Tiles are ``tile_m`` or more on each side: rows of ``tile_m`` metres of latitude, each cut
into equal columns at least ``tile_m`` wide (fewer columns towards the poles). Ids are
``row * 2**32 + column``; ``NO_TILE`` holds the rows whose road has no readable line.

The halo must be at least twice the distance within which pairs were found
(``spark.find_nearby_pairs``' ``radius_m``): another road on one of a tile's segments can
lie beside it, outside every box of the tile's own. The defaults are 5 km and 250 m. Pass every candidate pair, not only
those above the floor: junctions are found among the pairs' lines, so dropping pairs
changes the answers even in one call.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import shapely

from .ids import check_one_line_per_id
from .links import (
    DROPPED_COLUMN,
    MEASURED_COLUMNS,
    MILP_TIME_LIMIT_S,
    OUTPUT_COLUMNS,
    RULE_2_REACH_M,
    _check_columns,
    _check_ids_found,
    _check_output_columns,
    _classes_of,
    _components,
    _first_lines,
    _group_ids,
    _is_other_subtype,
    _read_lines,
    _read_wkb,
    decide_links,
    screen_links,
)

DEFAULT_TILE_M = 5_000.0
DEFAULT_HALO_M = 250.0
MIN_TILE_M = 100.0
NO_TILE = -1
_COLUMN_BITS = 32

# Metres in a degree. Tiles use lower bounds, so they are never smaller than asked; the
# halo uses a slightly lower one still, so it is never narrower (as spark.find_nearby_pairs).
_LATITUDE_M = 110_574.0  # a degree of latitude, at the equator (its shortest)
_LONGITUDE_M = 111_319.0  # a degree of longitude at the equator, on the sphere
_HALO_M_PER_DEGREE = 110_500.0


def assign_tiles(
    geometry: pd.Series, tile_m: float = DEFAULT_TILE_M, halo_m: float = DEFAULT_HALO_M
) -> pd.DataFrame:
    """Each geometry's tile, and every tile it comes within ``halo_m`` of.

    Args:
        geometry: Lines or points as WKB (bytes or hex), in longitude and latitude.
        tile_m: The smallest side of a tile, in metres.
        halo_m: How far outside a tile a geometry still counts as near it, in metres.

    Returns:
        A table with the input's index and two columns: ``tile``, the tile that owns the
        geometry (that of a line's midpoint, half way along it in degrees), and ``tiles``,
        a sorted list of the tiles it comes within ``halo_m`` of, its own included. A
        missing or unreadable geometry gets ``NO_TILE`` and ``[NO_TILE]``. Which calls a
        pair goes to depends on its neighbours too: ``assign_pair_tiles``.
    """
    found = _read_wkb(geometry, None)
    owner, at, tile, _ = _assign(found, tile_m, halo_m)
    tiles: list[list[int]] = [[] for _ in range(len(found))]
    for i, t in zip(at.tolist(), tile.tolist(), strict=True):
        tiles[i].append(t)
    return pd.DataFrame({"tile": owner, "tiles": tiles}, index=geometry.index)


def assign_pair_tiles(
    pairs: pd.DataFrame, tile_m: float = DEFAULT_TILE_M, halo_m: float = DEFAULT_HALO_M
) -> pd.DataFrame:
    """Which tile owns each pair, and every tile whose call gets it (module docstring).

    Args:
        pairs: ``id``, ``base_id``, ``geometry`` and ``base_geometry`` (WKB, longitude and
            latitude), one row per candidate pair. A pair goes where its road does.
        tile_m: The smallest side of a tile, in metres.
        halo_m: How far beyond its roads and their segments a tile's call reaches.

    Returns:
        A table with the input's index and two columns: ``tile``, the tile that owns the
        pair's road, and ``tiles``, the sorted tiles whose call gets the pair, its own
        included. A road without a readable line gets ``NO_TILE`` and ``[NO_TILE]``.
    """
    work = pairs.reset_index(drop=True)
    owner, pair_row, pair_tile, _ = _plan(work, tile_m, halo_m)
    tiles: list[list[int]] = [[] for _ in range(len(work))]
    order = np.lexsort((pair_tile, pair_row))
    for i, t in zip(pair_row[order].tolist(), pair_tile[order].tolist(), strict=True):
        tiles[i].append(t)
    return pd.DataFrame({"tile": owner, "tiles": tiles}, index=pairs.index)


def _check_sizes(tile_m: float, halo_m: float) -> None:
    if not tile_m >= MIN_TILE_M:
        raise ValueError(f"tile_m must be at least {MIN_TILE_M:g} m")
    if not halo_m >= 0:
        raise ValueError("halo_m must be 0 or more")


def _assign(
    geometries: np.ndarray, tile_m: float, halo_m: float, check: bool = True, unwrap: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Owner tile per geometry, (geometry, tile) for every tile it comes within ``halo_m``
    of, sorted, and each geometry's bounds (NaN if unusable), across the antimeridian
    unwrapped (``_unwrap``).

    ``check`` refuses coordinates that aren't degrees and ``unwrap`` unwraps lines; boxes
    made here may pass 180 already and need neither.
    """
    _check_sizes(tile_m, halo_m)
    geometries = np.asarray(geometries, dtype=object)
    n = len(geometries)
    usable = ~shapely.is_missing(geometries) & ~shapely.is_empty(geometries)
    bounds = shapely.bounds(geometries)
    usable &= np.isfinite(bounds).all(axis=1)
    limit = (180 + 1e-6, 90 + 1e-6, 180 + 1e-6, 90 + 1e-6)
    if check and (np.abs(bounds[usable]) > limit).any():
        raise ValueError("coordinates must be longitude and latitude in degrees")
    owner = np.full(n, NO_TILE, dtype=np.int64)
    geometries = geometries.copy()
    if unwrap:
        geometries[usable] = _unwrap(geometries[usable])
    bounds[usable] = shapely.bounds(geometries[usable])
    # Rule 2 works on straight lines between projected vertices, not on these boxes'
    # straight lines between degrees: widen each line's box to hold them (``chord_pad_m``).
    bounds[usable] = _halo_box(bounds[usable], chord_pad_m(geometries[usable]))
    places = geometries[usable]
    is_line = shapely.get_type_id(places) == shapely.GeometryType.LINESTRING
    middle = places.copy()
    middle[is_line] = shapely.line_interpolate_point(places[is_line], 0.5, normalized=True)
    middle = shapely.centroid(middle)  # a point stays itself; anything else, its centre
    owner[usable] = _tile_of(shapely.get_x(middle), shapely.get_y(middle), tile_m)

    grid = _Grid(tile_m, halo_m)
    index = np.flatnonzero(usable)
    x0, y0, x1, y1 = bounds[usable].T
    first = grid.row(y0 - grid.halo_latitude)
    last = grid.row(y1 + grid.halo_latitude)
    at = np.repeat(index, last - first + 1)
    row = _ranges(first, last)
    x0, x1 = (np.repeat(v, last - first + 1) for v in (x0, x1))
    columns = grid.columns(row)
    width = 360.0 / columns
    halo = grid.halo_longitude(row)
    start = np.floor((x0 - halo + 180.0) / width).astype(np.int64)
    end = np.floor((x1 + halo + 180.0) / width).astype(np.int64)
    whole = end - start + 1 >= columns
    start, end = np.where(whole, 0, start), np.where(whole, columns - 1, end)
    repeat = end - start + 1
    at, row, columns, width, halo = (np.repeat(v, repeat) for v in (at, row, columns, width, halo))
    column = _ranges(start, end)
    south = -90.0 + row * grid.height
    boxes = shapely.box(
        -180.0 + column * width - halo,
        south - grid.halo_latitude,
        -180.0 + (column + 1) * width + halo,
        np.minimum(south + grid.height, 90.0) + grid.halo_latitude,
    )
    near = shapely.intersects(geometries[at], boxes)
    tile = row[near] * 2**_COLUMN_BITS + np.mod(column[near], columns[near])
    at = at[near]
    # The owner, whatever rounding did at a tile's edge; then once each, sorted.
    at, tile = (
        np.r_[at, np.flatnonzero(~usable), np.flatnonzero(usable)],
        np.r_[tile, owner[~usable], owner[usable]],
    )
    unique = np.unique(np.column_stack([at, tile]), axis=0)
    bounds[~usable] = np.nan
    return owner, unique[:, 0], unique[:, 1], bounds


# For chord_pad_m: the smallest radius of curvature of the WGS84 ellipsoid (the meridian's,
# at the equator, 6,335 km) and the largest (6,400 km at the poles), rounded outwards; the
# most a UTM zone (k0 = 0.9996) stretches metres within 2,000 km of its central meridian
# (5%, here 20%); and the highest latitude used, where tan(latitude) is finite.
_RADIUS_MIN_M = 6_300_000.0
_RADIUS_MAX_M = 6_400_000.0
_SCALE_MAX = 1.2
_LATITUDE_MAX = 89.9


def chord_pad_m(lines: np.ndarray) -> np.ndarray:
    """How far, in metres, a line projected to UTM can stray from its box in degrees: 0 for
    a point or polygon, and for a line a bound over its edges.

    Rule 2 finds junctions on straight lines between a line's vertices projected to a UTM
    zone (``links.pick_links``). A tile places a line by its vertices' box in degrees, which
    holds the edge drawn straight in degrees, S, but not the projected chord: a 2.4 degree
    edge at 60 degrees north bows 607 m north of its box in UTM zone 31. The chord stays
    within the sagitta of S's image, which bounds the pad:

    - S, linear in longitude and latitude with heading a, turns away from a geodesic by its
      geodesic curvature (sin a)(1 + cos^2 a) tan(lat) / R, at most 1.09 tan(lat) / R, with
      R the radius of curvature, at least ``_RADIUS_MIN_M``.
    - A conformal projection with scale k bends an image by the gradient of ln k across it:
      for transverse Mercator, about |x| / R^2, under 1 / R within 2,000 km of the central
      meridian (x is the distance from it). So S's image curves by at most
      kappa = (1.1 tan(lat) + 1) / (0.9996 R), lat the edge's highest latitude (capped at
      ``_LATITUDE_MAX``).
    - A curve of curvature at most kappa between two points ``c`` apart lies within
      kappa c^2 / 4 of their chord (a circle's sagitta, R - sqrt(R^2 - c^2/4), under
      c^2 / (4R) for c up to 2R): twice the usual kappa c^2 / 8, to spare.
    - c is at most the image's length, at most ``_SCALE_MAX`` times S's length, which is
      at most ``_RADIUS_MAX_M`` times sqrt(dlat^2 + cos^2(lat0) dlon^2) in radians, lat0
      the edge's lowest latitude (0 if it crosses the equator).

    The pad is the largest kappa c^2 / 4 over a line's edges, in projected metres, more than
    the ground metres it stands for. Assumptions: the edge lies within 2,000 km of the zone's
    central meridian, and c is at most 2 / kappa (thousands of km at 60 degrees). The
    tests check it on random edges up to 200 km long, up to 85 degrees from the equator.
    """
    lines = np.asarray(lines, dtype=object)
    pad = np.zeros(len(lines))
    is_line = shapely.get_type_id(lines) == shapely.GeometryType.LINESTRING
    xy, at = shapely.get_coordinates(lines[is_line], return_index=True)
    edge = np.flatnonzero(at[1:] == at[:-1])
    if not len(edge):
        return pad
    lon0, lat0 = xy[edge].T
    lon1, lat1 = xy[edge + 1].T
    high = np.minimum(np.maximum(np.abs(lat0), np.abs(lat1)), _LATITUDE_MAX)
    low = np.where(lat0 * lat1 <= 0, 0.0, np.minimum(np.abs(lat0), np.abs(lat1)))
    dlat, dlon = np.radians(lat1 - lat0), np.radians(lon1 - lon0)
    length = _RADIUS_MAX_M * np.hypot(dlat, np.cos(np.radians(low)) * dlon)
    kappa = (1.1 * np.tan(np.radians(high)) + 1) / (0.9996 * _RADIUS_MIN_M)
    sagitta = kappa * (_SCALE_MAX * length) ** 2 / 4
    found = np.zeros(int(is_line.sum()))
    np.maximum.at(found, at[edge], sagitta)
    pad[is_line] = found
    return pad


def _halo_box(bounds: np.ndarray, halo_m: float | np.ndarray) -> np.ndarray:
    """Boxes (x0, y0, x1, y1) in degrees widened by ``halo_m`` (one, or one per box) on
    every side, generously."""
    bounds = np.array(bounds, dtype=float).reshape(-1, 4)
    dy = halo_m / _HALO_M_PER_DEGREE
    edge = np.minimum(np.maximum(np.abs(bounds[:, 1]), np.abs(bounds[:, 3])) + dy, 90.0)
    cos = np.cos(np.radians(edge))
    with np.errstate(divide="ignore", invalid="ignore"):
        dx = np.where(cos > 1e-9, halo_m / (_HALO_M_PER_DEGREE * cos), 360.0)
    out = np.column_stack(
        [
            bounds[:, 0] - dx,
            np.maximum(bounds[:, 1] - dy, -90.0),
            bounds[:, 2] + dx,
            np.minimum(bounds[:, 3] + dy, 90.0),
        ]
    )
    whole = out[:, 2] - out[:, 0] >= 360.0
    out[whole, 0], out[whole, 2] = -180.0, 180.0
    return out


def _near_tile(tile: np.ndarray, bounds: np.ndarray, tile_m: float) -> np.ndarray:
    """Boxes moved by whole turns of 360 degrees to the copy nearest their tile's centre.

    A tile by the antimeridian can own lines on both sides of it, some unwrapped past 180
    (``_unwrap``); its reach must take them all in one frame.
    """
    tile = np.asarray(tile, dtype=np.int64)
    bounds = np.array(bounds, dtype=float).reshape(-1, 4)
    row, column = np.divmod(tile, 2**_COLUMN_BITS)
    width = 360.0 / _Grid(tile_m, 0.0).columns(row)
    centre = -180.0 + (column + 0.5) * width
    turns = np.round(((bounds[:, 0] + bounds[:, 2]) / 2 - centre) / 360.0)
    turns = np.where(np.isfinite(turns), turns, 0.0)
    bounds[:, 0] -= turns * 360.0
    bounds[:, 2] -= turns * 360.0
    return bounds


def _reach(owner: np.ndarray, *bounds: np.ndarray, halo_m: float, tile_m: float) -> pd.DataFrame:
    """Each tile's reach: the box around the given bounds of its rows, widened by the halo.

    ``owner`` and each array of ``bounds`` have one entry per row; NaN bounds are skipped.
    Rows owned by ``NO_TILE`` have no reach.
    """
    rows = []
    for found in bounds:
        rows.append(pd.DataFrame(found, columns=["x0", "y0", "x1", "y1"]).assign(tile=owner))
    table = pd.concat(rows, ignore_index=True)
    table = table[(table["tile"] != NO_TILE) & table[["x0", "y0", "x1", "y1"]].notna().all(axis=1)]
    table[["x0", "y0", "x1", "y1"]] = _near_tile(
        table["tile"].to_numpy(), table[["x0", "y0", "x1", "y1"]].to_numpy(), tile_m
    )
    box = table.groupby("tile").agg(
        x0=("x0", "min"), y0=("y0", "min"), x1=("x1", "max"), y1=("y1", "max")
    )
    widened = _halo_box(box.to_numpy(), halo_m)
    return pd.DataFrame(widened, columns=["x0", "y0", "x1", "y1"], index=box.index).reset_index()


def _cells(bounds: np.ndarray, tile_m: float) -> tuple[np.ndarray, np.ndarray]:
    """(row, cell) for every tile-sized cell each box (x0, y0, x1, y1) touches.

    Rows whose bounds are NaN touch none. Cells are tiles, used to find boxes that overlap.
    """
    bounds = np.asarray(bounds, dtype=float).reshape(-1, 4)
    usable = np.flatnonzero(np.isfinite(bounds).all(axis=1))
    if not len(usable):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    boxes = shapely.box(*bounds[usable].T)
    _, at, cell, _ = _assign(boxes, tile_m, 0.0, check=False, unwrap=False)
    return usable[at], cell


def _overlap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Whether boxes overlap, row by row, also once moved round the globe."""
    y = (a[:, 1] <= b[:, 3]) & (a[:, 3] >= b[:, 1])
    x = np.zeros(len(a), dtype=bool)
    for shift in (-360.0, 0.0, 360.0):
        x |= (a[:, 0] + shift <= b[:, 2]) & (a[:, 2] + shift >= b[:, 0])
    return x & y


def _reached(
    bounds: np.ndarray, reach: pd.DataFrame, tile_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """(row, tile) for every tile whose reach a row's box (NaN for none) overlaps."""
    if not len(reach):
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    reach_box = reach[["x0", "y0", "x1", "y1"]].to_numpy()
    at, cell = _cells(bounds, tile_m)
    box_at, box_cell = _cells(reach_box, tile_m)
    joined = pd.DataFrame({"at": at, "cell": cell}).merge(
        pd.DataFrame({"box": box_at, "cell": box_cell}), on="cell"
    )
    joined = joined.drop_duplicates(["at", "box"])
    at, box = joined["at"].to_numpy(np.int64), joined["box"].to_numpy(np.int64)
    keep = _overlap(np.asarray(bounds, dtype=float)[at], reach_box[box])
    return at[keep], reach["tile"].to_numpy(np.int64)[box[keep]]


def _unwrap(geometries: np.ndarray) -> np.ndarray:
    """Lines across the antimeridian, with their western part moved east by 360 degrees.

    The engine takes such lines whole (``projection``). Drawn as they are, they would cross
    the globe and reach every tile of their rows.
    """
    xy, which = shapely.get_coordinates(geometries, return_index=True)
    jump = (np.abs(np.diff(xy[:, 0])) > 180.0) & (which[1:] == which[:-1])
    crossing = np.zeros(len(geometries), dtype=bool)
    crossing[which[1:][jump]] = True
    if not crossing.any():
        return geometries
    geometries = geometries.copy()
    geometries[crossing] = shapely.transform(
        geometries[crossing],
        lambda xy: np.column_stack([np.where(xy[:, 0] < 0, xy[:, 0] + 360.0, xy[:, 0]), xy[:, 1]]),
    )
    return geometries


def _ranges(first: np.ndarray, last: np.ndarray) -> np.ndarray:
    """first[0]..last[0], first[1]..last[1], ... as one array."""
    counts = last - first + 1
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    return np.repeat(first, counts) + offsets


class _Grid:
    """Rows of latitude, each cut into equal columns of longitude."""

    def __init__(self, tile_m: float, halo_m: float):
        self.height = tile_m / _LATITUDE_M
        self.rows = int(np.ceil(180.0 / self.height))
        self.tile_m = tile_m
        self.halo_latitude = halo_m / _HALO_M_PER_DEGREE
        self.halo_m = halo_m

    def row(self, latitude: np.ndarray) -> np.ndarray:
        row = np.floor((np.asarray(latitude, dtype=float) + 90.0) / self.height)
        return np.clip(row, 0, self.rows - 1).astype(np.int64)

    def _poleward(self, row: np.ndarray, margin: float = 0.0) -> np.ndarray:
        south = -90.0 + row * self.height
        north = np.minimum(south + self.height, 90.0)
        return np.minimum(np.maximum(np.abs(south), np.abs(north)) + margin, 90.0)

    def columns(self, row: np.ndarray) -> np.ndarray:
        """Columns in each row: as many as fit, at least ``tile_m`` wide at its poleward edge."""
        around = 360.0 * _LONGITUDE_M * np.cos(np.radians(self._poleward(row)))
        return np.maximum(np.floor(around / self.tile_m), 1).astype(np.int64)

    def halo_longitude(self, row: np.ndarray) -> np.ndarray:
        """The halo in degrees of longitude, wide enough anywhere it reaches."""
        cos = np.cos(np.radians(self._poleward(row, self.halo_latitude)))
        with np.errstate(divide="ignore"):
            halo = self.halo_m / (_HALO_M_PER_DEGREE * cos)
        return np.where(cos > 1e-9, np.minimum(halo, 360.0), 360.0)


def _tile_of(longitude: np.ndarray, latitude: np.ndarray, tile_m: float) -> np.ndarray:
    grid = _Grid(tile_m, 0.0)
    row = grid.row(latitude)
    columns = grid.columns(row)
    column = np.floor((np.asarray(longitude, dtype=float) + 180.0) / (360.0 / columns))
    return row * 2**_COLUMN_BITS + np.mod(column.astype(np.int64), columns)


def pick_links_by_tile(
    pairs: pd.DataFrame,
    min_probability: float = 0.5,
    roads: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
    *,
    road_junctions: pd.DataFrame | None = None,
    segment_junctions: pd.DataFrame | None = None,
    keep_dropped: bool = False,
    allow_physical_conflict: bool = False,
    tile_m: float = DEFAULT_TILE_M,
    halo_m: float = DEFAULT_HALO_M,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> pd.DataFrame:
    """``pick_links``, one tile at a time (module docstring), in one process.

    Takes and returns what ``pick_links`` does, with the same rows in the same order where
    the tiles change nothing. ``spark.pick_links_by_tile`` does the same on Spark's workers.
    A network or junction table's row goes to every tile whose reach it touches, and a
    network row also to every tile whose pairs name it. Without ``segments``, the pairs'
    segments are that table (``inferred_segments``): a tile needs every segment near its
    roads, those whose only pairs are with roads of other tiles included.
    """
    _check_halo(halo_m)
    _check_columns(pairs, ("id", "base_id", "geometry", "base_geometry"), "pairs")
    # The tiles' calls always say why rows are dropped, so the column must be free.
    _check_output_columns(pairs, keep_dropped=True)
    work = pairs.reset_index(drop=True)
    for prefix in ("", "base_"):
        lines = _read_lines(work[f"{prefix}geometry"])
        check_one_line_per_id(work[f"{prefix}id"], lines, "pairs")
    for name, table, ids in (("roads", roads, work["id"]), ("segments", segments, work["base_id"])):
        if table is not None:
            _check_columns(table, ("id", "geometry"), name)
            _check_ids_found(ids, table["id"], name)
    if not len(work):
        empty = _empty_output(work).drop(columns=list(MEASURED_COLUMNS))
        return regroup(empty, keep_dropped=keep_dropped)
    if segments is None:
        segments = inferred_segments(work)
    roads = with_classes(roads, work["id"], work.get("class"))
    segments = with_classes(segments, work["base_id"], work.get("base_class"))

    owner, pair_row, pair_tile, reach = _plan(work, tile_m, halo_m)
    tables = {}
    for name, table, ids in (("roads", roads, work["id"]), ("segments", segments, work["base_id"])):
        if table is not None:
            named = (ids.to_numpy(dtype=object)[pair_row], pair_tile)
            tables[name] = _with_tiles(table, tile_m, reach, named)
    for name, table in (
        ("road_junctions", road_junctions),
        ("segment_junctions", segment_junctions),
    ):
        if table is not None:
            tables[name] = _with_tiles(table, tile_m, reach)

    parts = []
    order = np.argsort(pair_tile, kind="stable")
    tiles, starts = np.unique(pair_tile[order], return_index=True)
    for tile, rows in zip(tiles, np.split(pair_row[order], starts[1:]), strict=True):
        rows = np.sort(rows)
        owned = owner[rows] == tile
        if not owned.any():
            continue
        given = {
            name: table[table["_tile"].to_numpy() == tile].drop(columns="_tile")
            for name, table in tables.items()
        }
        parts.append(
            screen_in_tile(
                work.iloc[rows],
                owned,
                min_probability,
                allow_physical_conflict=allow_physical_conflict,
                **given,
            )
        )
    every = pd.concat(parts) if parts else _empty_output(work)
    every = decide_links(
        every.sort_index(),
        min_probability,
        keep_dropped=True,
        milp_time_limit_s=milp_time_limit_s,
    )
    every.index = pairs.index[every.index.to_numpy()]
    return regroup(every, keep_dropped=keep_dropped)


def inferred_segments(pairs: pd.DataFrame) -> pd.DataFrame:
    """The segment network that ``pick_links`` finds in ``pairs`` without ``segments``: each
    segment's id and line (WKB) and, where the pairs have ``base_class``, its ``class``.

    A tile gets the pairs of every road near it, not of every segment, so a segment whose
    only pairs are with roads of other tiles would be missing from its call, and with it the
    junctions it makes (rule 2). The tiled pickers give this table to the tiles instead.
    It has one row for each id and line of the pairs, leaving out lines whose
    ``base_subtype`` is given and isn't a road (``pick_links`` leaves those out); a class is
    the id's own over every row (``with_classes``), a row without a line included.
    """
    names = {"base_id": "id", "base_geometry": "geometry"}
    table = pairs[list(names)].rename(columns=names)
    keep = table["id"].notna() & table["geometry"].notna()
    if "base_subtype" in pairs:
        keep &= ~_is_other_subtype(pairs["base_subtype"])
    table = table[keep.to_numpy()]
    table = table.drop_duplicates().reset_index(drop=True)
    if "base_class" not in pairs:
        return table
    return with_classes(table, pairs["base_id"], pairs["base_class"])


def with_classes(
    table: pd.DataFrame | None, pair_ids: pd.Series, pair_classes: pd.Series | None
) -> pd.DataFrame | None:
    """A network table with each row's class resolved over the whole table, or over all the
    pairs if it has no ``class`` column, as one ``pick_links`` call resolves it: the id's
    one class, from any row that gives it. Two classes for one id are a ValueError.

    A tile sees only some of the rows that give an id's class, so the tiled pickers resolve
    them here, before the rows go to the tiles. Without a ``class`` column or pairs' classes
    the table is returned as it is.
    """
    if table is None:
        return None
    if "class" in table:
        pair_ids, pair_classes = table["id"], table["class"]
    elif pair_classes is None:
        return table
    classes = _classes_of(table["id"], pair_ids, pair_classes).to_numpy(dtype=object)
    return table.assign(**{"class": classes})


def _check_halo(halo_m: float) -> None:
    """Rule 2 looks up to ``links.RULE_2_REACH_M`` from a candidate's lines (``links``)."""
    if not halo_m >= RULE_2_REACH_M:
        raise ValueError(
            f"halo_m must be at least {RULE_2_REACH_M:.0f} m, how far rule 2 looks for "
            "junctions (and at least twice find_nearby_pairs' radius_m)"
        )


def _plan(
    pairs: pd.DataFrame, tile_m: float, halo_m: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """The owner of each pair, (row, tile) for every tile whose call gets it, and the reaches.

    A pair goes where its road does. A road is placed by its first readable line, a segment
    measured by its first readable line.
    """
    ids = pairs["id"]
    first_ids, first_lines, _ = _first_lines(ids, _read_lines(pairs["geometry"]), None)
    road_owner, _, _, road_bounds = _assign(first_lines, tile_m, 0.0)
    road = _positions(ids, first_ids)
    known = road >= 0
    owner = np.full(len(pairs), NO_TILE, dtype=np.int64)
    owner[known] = road_owner[road[known]]
    segment_ids, segment_lines, _ = _first_lines(
        pairs["base_id"], _read_lines(pairs["base_geometry"]), None
    )
    segment_bounds = _assign(segment_lines, tile_m, 0.0)[3]
    segment = _positions(pairs["base_id"], segment_ids)
    pair_segment_bounds = np.full((len(pairs), 4), np.nan)
    pair_segment_bounds[segment >= 0] = segment_bounds[segment[segment >= 0]]
    pair_road_bounds = np.full((len(pairs), 4), np.nan)
    pair_road_bounds[known] = road_bounds[road[known]]
    reach = _reach(owner, pair_road_bounds, pair_segment_bounds, halo_m=halo_m, tile_m=tile_m)
    # (road, tile): every reach a road's box overlaps, and its own tile.
    reached_road, reached_tile = _reached(road_bounds, reach, tile_m)
    by_road = pd.DataFrame(
        {
            "road": np.r_[reached_road, np.arange(len(first_ids))],
            "tile": np.r_[reached_tile, road_owner],
        }
    ).drop_duplicates()
    rows = pd.DataFrame({"row": np.flatnonzero(known), "road": road[known]})
    long = rows.merge(by_road, on="road")
    pair_row = np.r_[long["row"].to_numpy(dtype=np.int64), np.flatnonzero(~known)]
    pair_tile = np.r_[long["tile"].to_numpy(dtype=np.int64), np.full((~known).sum(), NO_TILE)]
    return owner, pair_row, pair_tile.astype(np.int64), reach


def _positions(ids: pd.Series, first_ids: list) -> np.ndarray:
    """Each id's position in ``first_ids``, or -1."""
    key = pd.Series(np.arange(len(first_ids)), index=pd.Index(first_ids, dtype=object))
    found = pd.Series(ids.to_numpy(dtype=object)).map(key)
    return found.fillna(-1).to_numpy(dtype=np.int64)


def _with_tiles(
    table: pd.DataFrame,
    tile_m: float,
    reach: pd.DataFrame,
    named_in: tuple[np.ndarray, np.ndarray] | None = None,
) -> pd.DataFrame:
    """The table's rows, once for each tile they go to, with a ``_tile`` column.

    A row goes to every tile whose reach its geometry's box overlaps, and, with
    ``named_in`` (the ids the pairs name, and the tile of each), wherever its id is named.
    """
    bounds = _assign(_read_wkb(table["geometry"], None), tile_m, 0.0)[3]
    at, tile = _reached(bounds, reach, tile_m)
    if named_in is not None:
        # Every row of a named id, as Spark's join gives.
        rows = pd.DataFrame({"id": table["id"].to_numpy(dtype=object), "at": np.arange(len(table))})
        named = pd.DataFrame({"id": named_in[0], "tile": named_in[1]}).drop_duplicates()
        found = rows.merge(named, on="id")
        at = np.r_[at, found["at"].to_numpy(dtype=np.int64)]
        tile = np.r_[tile, found["tile"].to_numpy(dtype=np.int64)]
    if not len(at):
        return table.iloc[:0].assign(_tile=np.empty(0, dtype=np.int64))
    unique = np.unique(np.column_stack([at, tile]).astype(np.int64), axis=0)
    return table.iloc[unique[:, 0]].assign(_tile=unique[:, 1])


def screen_in_tile(
    pairs: pd.DataFrame,
    owned: np.ndarray,
    min_probability: float,
    *,
    allow_physical_conflict: bool = False,
    roads: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
    road_junctions: pd.DataFrame | None = None,
    segment_junctions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One tile's call: ``links.screen_links`` on its pairs, keeping the rows it owns
    (``owned``), every one, with ``drop_reason`` missing for candidates.

    Rules 4 to 6 are left to ``links.decide_links`` over the candidates of every tile: they
    chain from road to segment to road, which can reach past any halo.
    """
    # pick_links refuses a network holding none of the pairs' ids. Over a whole area that
    # means ids of another type; in a tile it can just mean roads without a table row. A
    # missing id matches nothing, as in pick_links (pandas 2's isin matches None to None).
    unusable = any(
        table is not None and not pairs[f"{prefix}id"].dropna().isin(table["id"]).any()
        for table, prefix in ((roads, ""), (segments, "base_"))
    )
    if unusable and len(pairs):
        every = pairs.assign(group=None, component=pd.NA, drop_reason="unusable")
        every = every.astype({"component": "Int64"})
        every = every.assign(**dict.fromkeys(MEASURED_COLUMNS, np.nan))
    else:
        every = screen_links(
            pairs,
            min_probability,
            roads,
            segments,
            road_junctions=road_junctions,
            segment_junctions=segment_junctions,
            allow_physical_conflict=allow_physical_conflict,
        )
    return every[np.asarray(owned, dtype=bool)]


def _empty_output(pairs: pd.DataFrame) -> pd.DataFrame:
    empty = pairs.iloc[:0].assign(group=None, component=pd.NA, drop_reason=None)
    empty = empty.assign(**dict.fromkeys(MEASURED_COLUMNS, np.nan))
    return empty.astype({"group": object, "component": "Int64", "drop_reason": object})


def regroup(links: pd.DataFrame, keep_dropped: bool | None = None) -> pd.DataFrame:
    """Rebuild ``group`` and ``component`` over links gathered from several calls.

    Links of different tiles can share a segment, so a group can cross tiles. This gives
    each link the group and component that one call over all of them would have, in the
    same order: groups one after another. With ``drop_reason`` rows (``keep_dropped``), the
    rows keep their order and only links get a group.

    Args:
        links: Rows with ``id`` and ``base_id``, and ``drop_reason`` if they include
            dropped ones. Existing ``group`` and ``component`` columns are replaced.
        keep_dropped: Whether to return the dropped rows too; by default, if there is a
            ``drop_reason`` column.
    """
    has_reasons = DROPPED_COLUMN in links.columns
    keep_dropped = has_reasons if keep_dropped is None else keep_dropped
    is_link = links[DROPPED_COLUMN].isna().to_numpy() if has_reasons else np.ones(len(links), bool)
    linked = np.flatnonzero(is_link)
    segment_ids = links["base_id"].to_numpy(dtype=object)[linked]
    road_ids = links["id"].to_numpy(dtype=object)[linked]
    # As in one call: candidates sorted by segment and road, then grouped.
    order = np.array(
        sorted(range(len(linked)), key=lambda i: (str(segment_ids[i]), str(road_ids[i]))),
        dtype=int,
    )
    linked, segment_ids, road_ids = linked[order], segment_ids[order], road_ids[order]
    components = _components(segment_ids, road_ids)
    groups = _group_ids(segment_ids, road_ids, components)
    base = links.drop(columns=[c for c in OUTPUT_COLUMNS if c in links.columns])
    if not keep_dropped:
        base = base.drop(columns=[DROPPED_COLUMN], errors="ignore")
        by_group = np.argsort(components, kind="stable")
        chosen = base.iloc[linked[by_group]].copy()
        chosen["group"] = pd.Series([groups[i] for i in by_group], index=chosen.index, dtype=object)
        chosen["component"] = components[by_group]
        return chosen
    group = np.full(len(links), None, dtype=object)
    group[linked] = groups
    component = pd.array([pd.NA] * len(links), dtype="Int64")
    component[linked] = components
    reasons = links[DROPPED_COLUMN] if has_reasons else pd.Series(None, index=links.index)
    every = base.drop(columns=[DROPPED_COLUMN], errors="ignore")
    every["group"] = pd.Series(group, index=every.index, dtype=object)
    every["component"] = pd.Series(component, index=every.index)
    every[DROPPED_COLUMN] = reasons.astype(object)
    return every


def tile_bounds(tile: int, tile_m: float = DEFAULT_TILE_M) -> tuple[float, float, float, float]:
    """A tile's west, south, east and north edges in degrees, to look at one."""
    if tile == NO_TILE:
        raise ValueError("NO_TILE has no place")
    grid = _Grid(tile_m, 0.0)
    row, column = divmod(int(tile), 2**_COLUMN_BITS)
    width = 360.0 / grid.columns(np.array([row]))[0]
    south = -90.0 + row * grid.height
    return (
        -180.0 + column * width,
        south,
        -180.0 + (column + 1) * width,
        min(south + grid.height, 90.0),
    )


__all__: Sequence[Any] = (
    "DEFAULT_HALO_M",
    "DEFAULT_TILE_M",
    "NO_TILE",
    "assign_pair_tiles",
    "assign_tiles",
    "chord_pad_m",
    "inferred_segments",
    "pick_links_by_tile",
    "regroup",
    "screen_in_tile",
    "tile_bounds",
    "with_classes",
)
