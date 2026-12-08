# SPDX-License-Identifier: MIT
"""Project pairs of longitude/latitude lines to metres."""

from functools import lru_cache

import numpy as np
import shapely
from pyproj import Transformer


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
    start = shapely.get_point(ref_lines, 0)
    longitude, latitude = shapely.get_x(start), shapely.get_y(start)
    ref_projected, target_projected = np.full((2, len(ref_lines)), None, dtype=object)

    usable = np.isfinite(longitude) & np.isfinite(latitude)
    zones = np.zeros(len(ref_lines), dtype=int)
    zones[usable] = np.floor((longitude[usable] + 180) / 6).astype(int) % 60 + 1
    zones[usable & (latitude < 0)] *= -1
    for zone in np.unique(zones[usable]):
        rows = np.flatnonzero(zones == zone)
        ref_projected[rows] = _project(ref_lines[rows], int(zone))
        target_projected[rows] = _project(target_lines[rows], int(zone))
    return ref_projected, target_projected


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
