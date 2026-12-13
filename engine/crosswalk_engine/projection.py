# SPDX-License-Identifier: MIT
"""Project pairs of longitude/latitude lines to metres."""

from functools import lru_cache

import numpy as np
import shapely
from pyproj import Geod, Transformer

# UTM's x coordinate of the central meridian.
UTM_FALSE_EASTING_M = 500_000.0
# The farthest an area may reach east or west of its zone's central meridian. Lengths there
# are 1.2% too long.
MAX_AREA_EASTING_M = 1_000_000.0


_WGS84 = Geod(ellps="WGS84")


def geodesic_lengths(lines: np.ndarray) -> np.ndarray:
    """Each longitude/latitude line's length in metres on the WGS84 ellipsoid.

    NaN for a missing one.

    Unlike a projected length, it is the same in every projection and every call, so link
    picking measures positions along a line with it wherever different calls (tiles) must
    agree. A UTM zone stretches lengths by up to 1.2% across an area (``project_area_to_metres``).
    """
    lines = np.asarray(lines, dtype=object)
    lengths = np.full(len(lines), np.nan)
    known = np.flatnonzero(~shapely.is_missing(lines))
    if not len(known):
        return lengths
    xy, line = shapely.get_coordinates(lines[known], return_index=True)
    step = np.flatnonzero(line[1:] == line[:-1])
    _, _, metres = _WGS84.inv(
        xy[step, 0], xy[step, 1], xy[step + 1, 0], xy[step + 1, 1]
    )
    lengths[known] = np.bincount(line[step], weights=metres, minlength=len(known))
    return lengths


def project_pairs_to_metres(
    ref_lines: np.ndarray, target_lines: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Project both lines of each pair to the UTM zone of the reference line's first point.

    Choosing the zone per pair keeps results independent of how pairs are split into batches.
    Lines that cross the antimeridian come out whole, and broken ones as None.

    Raises:
        ValueError: If any coordinate isn't a longitude and latitude in degrees.
    """
    ref_lines, target_lines = _check_lines(ref_lines), _check_lines(target_lines)
    ref_projected, target_projected = np.full((2, len(ref_lines)), None, dtype=object)
    zones = line_utm_zones(ref_lines)
    for zone in np.unique(zones[zones != 0]):
        rows = np.flatnonzero(zones == zone)
        ref_projected[rows] = _project(ref_lines[rows], int(zone))
        target_projected[rows] = _project(target_lines[rows], int(zone))
    return ref_projected, target_projected


def line_utm_zones(lines: np.ndarray) -> np.ndarray:
    """The UTM zone of each longitude/latitude line's first point.

    Negative in the southern hemisphere (EPSG 32600 + zone, or 32700 - zone), 0 for a
    missing or broken line.

    ``project_pairs_to_metres`` projects each pair to its reference line's zone, and link
    picking measures each pair in its road's (``links.pick_links``). Zones are 6 degrees of
    longitude from -180, each holding its western edge: a point at 6 degrees east is in zone
    32, and both -180 and 180 are in zone 1. The equator is in the north. Norway's and
    Svalbard's exceptions aren't made.
    """
    lines = np.asarray(lines, dtype=object)
    start = shapely.get_point(lines, 0)
    longitude, latitude = shapely.get_x(start), shapely.get_y(start)
    usable = np.isfinite(longitude) & np.isfinite(latitude)
    zones = np.zeros(len(lines), dtype=int)
    zones[usable] = _utm_zones(longitude[usable], latitude[usable])
    return zones


def project_to_zone(lines: np.ndarray, zone: int) -> tuple[np.ndarray, np.ndarray]:
    """Geometries in one UTM zone, and each one's farthest distance from its meridian.

    The geometries are in longitude/latitude and the zone in ``line_utm_zones``' numbering.
    The distance is each one's farthest east or west of the zone's central meridian, in
    metres.

    Geometries that come out with an infinite or NaN coordinate (far round the globe) come
    out as None, with an infinite distance; missing ones as None, with NaN.
    """
    lines = _check_lines(np.asarray(lines, dtype=object))
    projected = _project(lines, zone)
    xy, at = shapely.get_coordinates(projected, return_index=True)
    reach = np.full(len(lines), np.nan)
    if len(at):
        finite = np.isfinite(xy).all(axis=1)
        easting = np.where(finite, np.abs(xy[:, 0] - UTM_FALSE_EASTING_M), np.inf)
        reach[np.unique(at)] = 0.0
        np.fmax.at(reach, at, easting)
    projected = projected.copy()
    projected[~np.isfinite(reach)] = None
    return projected, reach


def project_area_to_metres(
    *networks: np.ndarray, points: tuple[np.ndarray, ...] = ()
) -> tuple[np.ndarray, ...]:
    """Project lines of one area to a single UTM zone: the zone of the area's middle.

    Use this, not ``project_pairs_to_metres``, when lines of different pairs are compared
    with each other. The middle is the mean of the lines' first points, with longitudes
    averaged on the circle so that an area across the antimeridian keeps its zone.

    UTM stretches lengths more the farther a point is east or west of the zone's central
    meridian: by 0.04% at 250 km, 0.27% at 500 km (about 3 degrees outside the zone at the
    equator) and 1.2% at 1,000 km. Points farther than ``MAX_AREA_EASTING_M`` (1,000 km)
    are refused: split the area into smaller tiles.

    Args:
        *networks: Arrays of longitude/latitude lines, or None.
        points: More arrays of longitude/latitude geometries (junctions, say) to project to
            the same zone. They don't move the middle, so the lines come out the same with
            or without them, and aren't checked for distance: far from the zone they come
            out stretched, or infinite.

    Returns:
        The arrays in the same order, ``points`` last, in metres, with None for broken
        geometries.

    Raises:
        ValueError: If any coordinate isn't a longitude and latitude in degrees, or the area
            reaches farther than 1,000 km east or west of the zone's central meridian.
    """
    networks = tuple(
        _check_lines(np.asarray(lines, dtype=object)) for lines in networks
    )
    points = tuple(_check_lines(np.asarray(found, dtype=object)) for found in points)
    zone = _area_zone(networks)
    if zone is None:
        return tuple(
            np.full(len(lines), None, dtype=object) for lines in (*networks, *points)
        )
    projected = tuple(_project(lines, zone) for lines in (*networks, *points))
    lines = projected[: len(networks)]
    easting = shapely.get_coordinates(np.concatenate(lines))[:, 0] - UTM_FALSE_EASTING_M
    if not (np.abs(easting) <= MAX_AREA_EASTING_M).all():  # also catches inf and NaN
        raise ValueError(
            "the area is too wide for one projection (more than 1,000 km east or west of "
            "the middle's UTM zone): split it into smaller areas or tiles"
        )
    return projected


def area_utm_zone(*networks: np.ndarray) -> int | None:
    """The UTM zone ``project_area_to_metres`` projects these lines to.

    Negative in the southern hemisphere (EPSG 32600 + zone, or 32700 - zone), None if no
    line is usable. To compute junctions in the same metres as ``links.pick_links``, say.
    """
    return _area_zone(
        tuple(_check_lines(np.asarray(lines, dtype=object)) for lines in networks)
    )


def _area_zone(networks: tuple[np.ndarray, ...]) -> int | None:
    starts = shapely.get_point(np.concatenate(networks), 0) if networks else np.empty(0)
    longitude, latitude = shapely.get_x(starts), shapely.get_y(starts)
    usable = np.isfinite(longitude) & np.isfinite(latitude)
    if not usable.any():
        return None
    angle = np.radians(longitude[usable])
    middle = np.degrees(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean()))
    return int(_utm_zones(np.array([middle]), np.array([latitude[usable].mean()]))[0])


def _utm_zones(longitude: np.ndarray, latitude: np.ndarray) -> np.ndarray:
    """UTM zone numbers, negative in the southern hemisphere."""
    zones = np.floor((longitude + 180) / 6).astype(int) % 60 + 1
    return np.where(latitude < 0, -zones, zones)


def check_degrees(geometries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Refuse a finite point that isn't a longitude and latitude in degrees.

    Checks every geometry, one with a NaN or infinite coordinate elsewhere included. Returns
    each point's finiteness and geometry, as ``shapely.get_coordinates`` numbers them.
    """
    coords, geometry_of_point = shapely.get_coordinates(geometries, return_index=True)
    finite = np.isfinite(coords).all(axis=1)
    # Rounding can push a point at the antimeridian or a pole just past the limit.
    if (np.abs(coords[finite]) > (180 + 1e-6, 90 + 1e-6)).any():
        raise ValueError("coordinates must be longitude and latitude in degrees")
    return finite, geometry_of_point


def _check_lines(lines: np.ndarray) -> np.ndarray:
    """Return the lines, with None for those that have NaN or infinite coordinates."""
    finite, line_of_point = check_degrees(lines)
    lines = lines.copy()
    lines[line_of_point[~finite]] = None
    return lines


def _project(lines: np.ndarray, zone: int) -> np.ndarray:
    transformer = _get_transformer(zone)
    return shapely.transform(
        lines, lambda xy: np.column_stack(transformer.transform(*xy.T))
    )


@lru_cache(maxsize=120)
def _get_transformer(zone: int) -> Transformer:
    """Return the transformer for a UTM zone, negative in the southern hemisphere."""
    epsg = 32600 + zone if zone > 0 else 32700 - zone
    return Transformer.from_crs(4326, epsg, always_xy=True)


# Metres in a degree of latitude, rounded down (110,574 m at the equator), so that a widening
# in degrees made with it is generous.
_HALO_M_PER_DEGREE = 110_500.0
# For chord_pad_m: the smallest radius of curvature of the WGS84 ellipsoid (the meridian's,
# at the equator, 6,335 km) and the largest (6,400 km at the poles), rounded outwards; and
# the most a UTM zone (k0 = 0.9996) stretches metres within 2,000 km of its central meridian
# (5%, here 20%).
_RADIUS_MIN_M = 6_300_000.0
_RADIUS_MAX_M = 6_400_000.0
_SCALE_MAX = 1.2


def chord_pad_m(lines: np.ndarray) -> np.ndarray:
    """How far, in metres, a line projected to UTM can stray from its box in degrees.

    0 for a point or polygon, and for a line a bound over its edges.

    Rule 2 finds junctions on straight lines between a line's vertices projected to a UTM
    zone (``links.pick_links``). A line's box in degrees holds its edges drawn straight in
    degrees, but not their projected chords: a 2.4 degree edge at 60 degrees north bows
    607 m north of its box in UTM zone 31. Take one edge, S, straight in longitude and
    latitude, and its image in the zone, a curve of length L from one end of the chord to
    the other. Every point of the chord lies within the pad of a point of the image, so of
    a point of S, which is in the box:

    - L is at most ``_SCALE_MAX`` times S's length, which is at most ``_RADIUS_MAX_M`` times
      sqrt(dlat^2 + cos^2(lat0) dlon^2) in radians, lat0 the edge's lowest latitude (0 if
      it crosses the equator).
    - The image curves by at most kappa = (1.1 tan(lat) + 1) / (0.9996 R), lat the edge's
      highest latitude and R at least ``_RADIUS_MIN_M``. S, with heading a, turns away from
      a geodesic by its geodesic curvature (sin a)(1 + cos^2 a) tan(lat) / R, at most 1.09
      tan(lat) / R; a conformal projection with scale k (at least 0.9996) bends an image by
      the gradient of ln k across it, for transverse Mercator about |x| / R^2, under 1 / R
      within 2,000 km of the central meridian (x is the distance from it).
    - A curve of length L that curves by at most kappa stays within kappa L^2 / 8 of its
      chord, and passes each point of the chord that close. Measure the curve's offset from
      the chord, f(s), at arc length s: f is 0 at both ends and |f''| is at most kappa, so
      |f(s)| is at most kappa s (L - s) / 2, at most kappa L^2 / 8. The curve's position
      along the chord runs from one end to the other, so it passes every point of the chord.
    - Whatever the curvature, every point of the chord is within L / 2 of one of its ends,
      which are on the image.

    The pad is the smaller of kappa L^2 / 4 (twice the bound, to spare) and L / 2, the
    largest over the line's edges, in projected metres, more than the ground metres they
    stand for. Near the poles, where tan(lat) grows without bound, it is L / 2. Assumption:
    the edge lies within 2,000 km of the zone's central meridian (``links.pick_links``
    projects to a zone only the lines near the pairs it measures there, which lie within
    1,000 km). The tests check it on random edges up to 200 km long up to 85 degrees from
    the equator, and up to 5 km long from 89.9 to 89.999 degrees.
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
    high = np.minimum(np.maximum(np.abs(lat0), np.abs(lat1)), 90.0)
    low = np.where(lat0 * lat1 <= 0, 0.0, np.minimum(np.abs(lat0), np.abs(lat1)))
    dlat, dlon = np.radians(lat1 - lat0), np.radians(lon1 - lon0)
    image = _SCALE_MAX * _RADIUS_MAX_M * np.hypot(dlat, np.cos(np.radians(low)) * dlon)
    kappa = (1.1 * np.tan(np.radians(high)) + 1) / (0.9996 * _RADIUS_MIN_M)
    bound = np.minimum(kappa * image**2 / 4, image / 2)
    found = np.zeros(int(is_line.sum()))
    np.maximum.at(found, at[edge], bound)
    pad[is_line] = found
    return pad


def _halo_box(bounds: np.ndarray, halo_m: float | np.ndarray) -> np.ndarray:
    """Boxes (x0, y0, x1, y1) in degrees widened by ``halo_m`` on every side.

    ``halo_m`` is one, or one per box. The widening is generous.
    """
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


def _unwrap(geometries: np.ndarray) -> np.ndarray:
    """Lines across the antimeridian, with their western part moved east by 360 degrees.

    The engine takes such lines whole. Drawn as they are, they would cross the globe and
    reach every tile of their rows.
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
        lambda xy: np.column_stack(
            [np.where(xy[:, 0] < 0, xy[:, 0] + 360.0, xy[:, 0]), xy[:, 1]]
        ),
    )
    return geometries


def is_finite(geometries: np.ndarray) -> np.ndarray:
    """Which geometries are there, not empty, and have only finite coordinates.

    (A box leaves out a NaN coordinate: it isn't enough to check.)
    """
    geometries = np.asarray(geometries, dtype=object)
    usable = ~shapely.is_missing(geometries) & ~shapely.is_empty(geometries)
    xy, which = shapely.get_coordinates(geometries[usable], return_index=True)
    bad = np.zeros(int(usable.sum()), dtype=bool)
    bad[which[~np.isfinite(xy).all(axis=1)]] = True
    usable[usable] = ~bad
    return usable


def padded_boxes(geometries: np.ndarray) -> np.ndarray:
    """Each geometry's box in degrees (x0, y0, x1, y1), widened for UTM's chords.

    Across the antimeridian unwrapped (``_unwrap``) and widened by ``chord_pad_m`` to hold
    its edges as any UTM zone draws them; NaN for a missing geometry or one with a NaN or
    infinite coordinate.
    """
    geometries = np.asarray(geometries, dtype=object)
    bounds = np.full((len(geometries), 4), np.nan)
    usable = is_finite(geometries)
    if usable.any():
        unwrapped = _unwrap(geometries[usable])
        bounds[usable] = _halo_box(shapely.bounds(unwrapped), chord_pad_m(unwrapped))
    return bounds


def boxes_near(boxes: np.ndarray, reach: np.ndarray) -> np.ndarray:
    """Which ``boxes`` overlap at least one of the ``reach`` boxes.

    Also once moved round the globe by 360 degrees. Both are x0, y0, x1, y1 in degrees, NaN
    for none.

    Each box asks for one overlapping reach box, not all of them, so stacked lines cost no
    more than any others.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    reach = np.asarray(reach, dtype=float).reshape(-1, 4)
    reach = np.unique(reach[np.isfinite(reach).all(axis=1)], axis=0)
    found = np.zeros(len(boxes), dtype=bool)
    usable = np.flatnonzero(np.isfinite(boxes).all(axis=1))
    if not len(reach) or not len(usable):
        return found
    tree = shapely.STRtree(shapely.box(*reach.T))
    x0, y0, x1, y1 = boxes[usable].T
    for shift in (-360.0, 0.0, 360.0):
        query = shapely.box(x0 + shift, y0, x1 + shift, y1)
        at, _ = tree.query_nearest(query, max_distance=1e-9, all_matches=False)
        found[usable[at]] = True
    return found
