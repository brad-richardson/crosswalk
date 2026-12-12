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
    """Each longitude/latitude line's length in metres on the WGS84 ellipsoid, NaN for a
    missing one.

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
    _, _, metres = _WGS84.inv(xy[step, 0], xy[step, 1], xy[step + 1, 0], xy[step + 1, 1])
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
    """The UTM zone of each longitude/latitude line's first point: negative in the southern
    hemisphere (EPSG 32600 + zone, or 32700 - zone), 0 for a missing or broken line.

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
    """Longitude/latitude geometries in one UTM zone (``line_utm_zones``' numbering), and
    each one's farthest distance east or west of the zone's central meridian, in metres.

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
    networks = tuple(_check_lines(np.asarray(lines, dtype=object)) for lines in networks)
    points = tuple(_check_lines(np.asarray(found, dtype=object)) for found in points)
    zone = _area_zone(networks)
    if zone is None:
        return tuple(np.full(len(lines), None, dtype=object) for lines in (*networks, *points))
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
    return _area_zone(tuple(_check_lines(np.asarray(lines, dtype=object)) for lines in networks))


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


def _check_lines(lines: np.ndarray) -> np.ndarray:
    """Return the lines, with None for those that have NaN or infinite coordinates."""
    coords, line_of_point = shapely.get_coordinates(lines, return_index=True)
    finite = np.isfinite(coords).all(axis=1)
    # Rounding can push a point at the antimeridian or a pole just past the limit.
    if (np.abs(coords[finite]) > (180 + 1e-6, 90 + 1e-6)).any():
        raise ValueError("coordinates must be longitude and latitude in degrees")
    lines = lines.copy()
    lines[line_of_point[~finite]] = None
    return lines


def _project(lines: np.ndarray, zone: int) -> np.ndarray:
    transformer = _get_transformer(zone)
    return shapely.transform(lines, lambda xy: np.column_stack(transformer.transform(*xy.T)))


@lru_cache(maxsize=120)
def _get_transformer(zone: int) -> Transformer:
    """Return the transformer for a UTM zone, negative in the southern hemisphere."""
    epsg = 32600 + zone if zone > 0 else 32700 - zone
    return Transformer.from_crs(4326, epsg, always_xy=True)
