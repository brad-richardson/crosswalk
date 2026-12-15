# SPDX-License-Identifier: MIT
"""Small rings and loops in one network's drivable lines, and what they drop or tag.

Everything but ``ring_tags`` works on lines already projected to metres. ``find_faces``
finds the small closed faces of a network; ``ring_crossings`` says which candidates on a
ring to drop; ``loop_entries`` finds lines of the other network that enter a loop;
``line_tags`` and ``ring_tags`` tag unlinked lines on or inside a ring.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .projection import project_area_to_metres

# The longest perimeter a ring (roundabout or ring2) may have.
RING_MAX_PERIMETER_M = 250.0
# The longest perimeter a loop may have.
LOOP_MAX_PERIMETER_M = 200.0
# The shortest perimeter any face may have.
FACE_MIN_PERIMETER_M = 12.0
# The lowest compactness (4 pi A / P^2) a ring may have.
RING_MIN_COMPACTNESS = 0.7
# The lowest compactness a loop may have, and the lowest any face is kept at.
LOOP_MIN_COMPACTNESS = 0.5
# A turn sharper than this many degrees counts against a round shape.
SHARP_TURN_DEG = 65.0
# A round shape has at most this many sharp turns.
RING_MAX_SHARP_TURNS = 1
# A round shape has at least this many vertices after simplifying.
RING_MIN_VERTICES = 5
# A round shape's farthest exterior point from its centroid is at most this many times
# as far as its nearest (an ellipse's ratio is its long axis over its short one).
RING_MAX_RADIUS_RATIO = 1.3
# The exterior ring is sampled at this many evenly spaced points for that ratio.
RADIUS_SAMPLES = 72
# The exterior ring is simplified by this many metres before its turns are counted.
SIMPLIFY_M = 0.5
# The widest face kept: twice its minimum bounding radius.
FACE_MAX_DIAMETER_M = 90.0
# A member lies on the exterior ring within this band.
MEMBER_BAND_M = 0.4
# A member is full when at least this share of it lies on its face.
FULL_SHARE = 0.9
# An arm piece outside the band is at least this long.
ARM_MIN_M = 2.0
# An arm piece, or another line at a dead end, is this close to what it touches.
ARM_REACH_M = 0.6
# Arm contacts this close, directly or through others, are one arm.
ARM_CLUSTER_M = 4.0
# A loop has no road but its own arm this close to its exterior ring.
LOOP_CLEAR_M = 3.0
# A loop at the end of a divided road: its two carriageway arms meet the rim at most this
# far apart, and head away within this many degrees of each other, measured over this
# many metres from the rim.
DIVIDED_MAX_GAP_M = 30.0
DIVIDED_MAX_ANGLE_DEG = 30.0
DIVIDED_DIRECTION_M = 15.0
# A face whose members are at least this share service metres is dropped.
SERVICE_MAX_SHARE = 0.5
# A loop entry may end this far outside the loop's polygon.
LOOP_END_TOLERANCE_M = 3.0
# A loop entry ends at least this far from the neck (or half the radius, if more).
LOOP_MIN_ENTRY_M = 5.0
# A loop entry crosses the loop's rim at most this far from the neck (or half the radius).
LOOP_NECK_REACH_M = 8.0
# The other network draws a ring when it covers at least this share of the exterior.
COUNTERPART_RING_SHARE = 0.6
# Classes that are not drivable; every other class is.
NOT_DRIVABLE = frozenset(
    {
        "footway",
        "sidewalk",
        "path",
        "pedestrian",
        "steps",
        "crossing",
        "cycleway",
        "bridleway",
        "track",
        "crosswalk",
    }
)

# The tags ``line_tags`` and ``ring_tags`` give, in the order they win.
RING_TAGS = ("ring_no_counterpart", "inside_ring")

# How far from a pair's lines the faces that decide it can reach: a face is at most
# FACE_MAX_DIAMETER_M across, and the rules read lines up to 5 m outside it (plus 1 m of
# slack), with 2% to spare as RULE_2_REACH_M has. Link picking checks that this is within
# the reach its tiles already have.
RING_REACH_M = (FACE_MAX_DIAMETER_M + 6.0) * 1.02


@dataclass(frozen=True)
class Faces:
    """Rings and loops of one network, in the lines' metres (``find_faces``)."""

    polygon: np.ndarray  # object array of shapely Polygons, normalised
    exterior: np.ndarray  # object array of LinearRings (each polygon's exterior)
    core: np.ndarray  # object array: polygon minus the exterior buffered by tolerance
    kind: np.ndarray  # object array of "roundabout" | "ring2" | "loop"
    perimeter: np.ndarray
    compactness: np.ndarray
    radius: np.ndarray
    tolerance: np.ndarray
    arms: np.ndarray  # int; 1 for a loop, every drivable arm (service too) for a ring
    neck: np.ndarray  # (n, 2) float; NaN unless kind == "loop" and arms == 1
    line_face: np.ndarray  # int, one per line of the network: its face, or -1
    line_full: (
        np.ndarray
    )  # bool, one per line: at least FULL_SHARE of it lies on that face

    @property
    def is_ring(self) -> np.ndarray:  # roundabout or ring2
        """Whether each face is a ring (``roundabout`` or ``ring2``), not a loop."""
        return np.isin(self.kind, ["roundabout", "ring2"])


def _normal_classes(classes: Sequence | np.ndarray | None, size: int) -> np.ndarray:
    """Each line's class, lower-cased and stripped; ``None`` or missing reads as ``""``."""
    if classes is None:
        return np.full(size, "", dtype=object)
    values = np.asarray(classes, dtype=object)
    return np.array(
        ["" if pd.isna(value) else str(value).strip().lower() for value in values],
        dtype=object,
    )


def _usable(lines: np.ndarray) -> np.ndarray:
    """Which lines are there and not empty."""
    return ~shapely.is_missing(lines) & ~shapely.is_empty(lines)


def _lengths(lines: np.ndarray) -> np.ndarray:
    """Each line's length, 0 for a missing or empty one."""
    lengths = shapely.length(lines)
    return np.where(np.isfinite(lengths), lengths, 0.0)


def _intersection_lengths(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """The length of each pair's intersection, 0 where either side is missing or empty."""
    out = np.zeros(len(first))
    known = _usable(first) & _usable(second)
    if known.any():
        out[known] = _lengths(shapely.intersection(first[known], second[known]))
    return out


def _empty_faces(n_lines: int) -> Faces:
    """Faces with no face, for a network of ``n_lines`` lines."""
    empty = np.empty(0, dtype=object)
    return Faces(
        polygon=empty,
        exterior=empty.copy(),
        core=empty.copy(),
        kind=empty.copy(),
        perimeter=np.empty(0),
        compactness=np.empty(0),
        radius=np.empty(0),
        tolerance=np.empty(0),
        arms=np.empty(0, dtype=int),
        neck=np.empty((0, 2)),
        line_face=np.full(n_lines, -1, dtype=int),
        line_full=np.zeros(n_lines, dtype=bool),
    )


def _turns(xy: np.ndarray) -> np.ndarray:
    """The turn angle in degrees at each vertex of a ring without its closing vertex."""
    incoming = xy - np.roll(xy, 1, axis=0)
    outgoing = np.roll(xy, -1, axis=0) - xy
    scale = np.hypot(*incoming.T) * np.hypot(*outgoing.T)
    cosine = (incoming * outgoing).sum(axis=1) / np.maximum(scale, 1e-9)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _cluster_count(points: list) -> int:
    """How many single-linkage clusters the points form at ``ARM_CLUSTER_M``."""
    if len(points) <= 1:
        return len(points)
    xy = np.asarray(points, dtype=float)
    pairs = cKDTree(xy).query_pairs(r=ARM_CLUSTER_M)
    if not pairs:
        return len(xy)
    rows, cols = zip(*pairs, strict=True)
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(xy), len(xy)))
    return int(connected_components(graph, directed=False)[0])


def _outward(part, ring) -> np.ndarray:
    """The unit direction of an arm piece away from the ring, over its first stretch."""
    xy = shapely.get_coordinates(part)
    if shapely.distance(shapely.Point(xy[-1]), ring) < shapely.distance(
        shapely.Point(xy[0]), ring
    ):
        xy = xy[::-1]
    reach = min(DIVIDED_DIRECTION_M, float(shapely.length(part)))
    far = shapely.get_coordinates(
        shapely.line_interpolate_point(shapely.LineString(xy), reach)
    )[0]
    step = far - xy[0]
    size = float(np.hypot(*step))
    return step / size if size > 0 else np.zeros(2)


def _is_divided_road(first: tuple, second: tuple) -> bool:
    """Whether two arms are the two carriageways of one road: close, heading one way."""
    gap = float(np.hypot(first[0] - second[0], first[1] - second[1]))
    cosine = float(np.dot(first[3], second[3]))
    return gap <= DIVIDED_MAX_GAP_M and cosine >= np.cos(
        np.radians(DIVIDED_MAX_ANGLE_DEG)
    )


def _dead_end_off(line, ring, tree, own: int) -> bool:
    """Whether a line's end away from a ring meets no other line in ``tree``.

    ``own`` is the line's own index in ``tree``.
    """
    ends = [shapely.get_point(line, 0), shapely.get_point(line, -1)]
    far = max(ends, key=lambda end: float(shapely.distance(end, ring)))
    hit = tree.query(far, predicate="dwithin", distance=ARM_REACH_M)
    return not any(int(other) != own for other in hit)


def _line_parts(geometry) -> list:
    """The LineString parts of a geometry, looking inside multi and collection parts."""
    parts, stack = [], list(shapely.get_parts(np.array([geometry], dtype=object)))
    while stack:
        part = stack.pop()
        if part.geom_type == "LineString":
            parts.append(part)
        elif part.geom_type in ("MultiLineString", "GeometryCollection"):
            stack.extend(shapely.get_parts(np.array([part], dtype=object)))
    return parts


def find_faces(
    lines: np.ndarray, classes: Sequence | np.ndarray | None = None
) -> Faces:
    """The small rings and loops among one network's drivable lines, in metres.

    The faces of the drivable lines (``shapely.polygonize`` of their union, so lines are
    noded at crossings) are kept when they are small, compact and not too wide, then
    named in ``kind``: a ``loop`` when it hangs from one road (one arm, or the two
    carriageways of one divided road; a service driveway that dead-ends off it is not an
    arm, a service line running on past its rim is) with no other road within
    ``LOOP_CLEAR_M``, and its perimeter is at most ``LOOP_MAX_PERIMETER_M``; otherwise, when it is round
    (few sharp turns, a radius ratio of at most ``RING_MAX_RADIUS_RATIO``) and compact,
    a ``roundabout`` with three or more arms or a ``ring2`` with two. A face
    whose members are mostly ``service`` metres, or with no member, is dropped. Faces
    are sorted by centroid x, then y, so the answer does not depend on the lines' order.
    """
    lines = np.asarray(lines, dtype=object)
    n_lines = len(lines)
    normalised = _normal_classes(classes, n_lines)
    drivable = _usable(lines) & ~np.isin(normalised, list(NOT_DRIVABLE))
    drive_at = np.flatnonzero(drivable)
    if not len(drive_at):
        return _empty_faces(n_lines)
    drive_lines = lines[drive_at]
    union = shapely.unary_union(drive_lines)
    polygons = shapely.get_parts(shapely.polygonize([union]))
    if not len(polygons):
        return _empty_faces(n_lines)
    polygons = shapely.normalize(polygons)
    perimeter = _lengths(polygons)
    area = shapely.area(polygons)
    with np.errstate(invalid="ignore", divide="ignore"):
        compactness = np.where(perimeter > 0, 4 * np.pi * area / perimeter**2, 0.0)
    diameter = 2 * shapely.minimum_bounding_radius(polygons)
    cheap = (
        (perimeter >= FACE_MIN_PERIMETER_M)
        & (perimeter <= RING_MAX_PERIMETER_M)
        & (compactness >= LOOP_MIN_COMPACTNESS)
        & (diameter <= FACE_MAX_DIAMETER_M)
    )
    if not cheap.any():
        return _empty_faces(n_lines)
    polygons, perimeter, area, compactness = (
        polygons[cheap],
        perimeter[cheap],
        area[cheap],
        compactness[cheap],
    )
    exteriors = shapely.get_exterior_ring(polygons)
    n_faces = len(polygons)

    vertices = np.zeros(n_faces, dtype=int)
    sharp_turns = np.zeros(n_faces, dtype=int)
    for at, ring in enumerate(exteriors):
        if ring is None or shapely.is_missing(ring) or shapely.is_empty(ring):
            continue
        xy = shapely.get_coordinates(shapely.simplify(ring, SIMPLIFY_M))
        if len(xy):
            xy = xy[:-1]  # drop the closing vertex
        vertices[at] = len(xy)
        if len(xy) >= 3:
            sharp_turns[at] = int((_turns(xy) > SHARP_TURN_DEG).sum())
    samples = (np.arange(RADIUS_SAMPLES) / RADIUS_SAMPLES)[None, :] * _lengths(
        exteriors
    )[:, None]
    points = shapely.line_interpolate_point(
        np.repeat(exteriors, RADIUS_SAMPLES), samples.ravel()
    )
    xy = shapely.get_coordinates(points).reshape(n_faces, RADIUS_SAMPLES, 2)
    centre = shapely.get_coordinates(shapely.centroid(polygons))
    distance = np.hypot(
        xy[:, :, 0] - centre[:, None, 0], xy[:, :, 1] - centre[:, None, 1]
    )
    radius_ratio = distance.max(axis=1) / np.maximum(distance.min(axis=1), 1e-9)
    round_shape = (
        (sharp_turns <= RING_MAX_SHARP_TURNS)
        & (vertices >= RING_MIN_VERTICES)
        & (radius_ratio <= RING_MAX_RADIUS_RATIO)
    )

    # Members and arm contacts, from one tree query over every face at once.
    bands = shapely.buffer(exteriors, MEMBER_BAND_M)
    tree = shapely.STRtree(drive_lines)
    pair_face, pair_drive = tree.query(
        shapely.buffer(exteriors, 1.0), predicate="intersects"
    )
    pair_line = drive_at[pair_drive]
    on = _intersection_lengths(drive_lines[pair_drive], bands[pair_face])
    near_length = _lengths(drive_lines[pair_drive])
    is_member = (on >= np.maximum(3.0, 0.5 * near_length)) | (on >= 10.0)
    is_full = on >= FULL_SHARE * near_length
    drive_class = normalised[pair_line]
    member_count = np.bincount(pair_face[is_member], minlength=n_faces)
    member_on = np.bincount(
        pair_face[is_member], weights=on[is_member], minlength=n_faces
    )
    service_on = np.bincount(
        pair_face[is_member & (drive_class == "service")],
        weights=on[is_member & (drive_class == "service")],
        minlength=n_faces,
    )
    service_share = np.where(
        member_on > 0, service_on / np.maximum(member_on, 1e-9), 0.0
    )

    # Arm contacts. Every drivable piece leaving the band near the ring is an arm of a
    # ring. For a loop, a service line is an arm only when it is part of the rim and runs
    # on past it, or when it leads on to another line: a driveway that dead-ends off a
    # turning circle is not an arm.
    contacts: list[list] = [[] for _ in range(n_faces)]
    loop_arms: list[list] = [[] for _ in range(n_faces)]  # (x, y, line, direction)
    outside = shapely.difference(drive_lines[pair_drive], bands[pair_face])
    counts_for_loop = (drive_class != "service") | is_member
    for pair in np.flatnonzero(~counts_for_loop):
        counts_for_loop[pair] = not _dead_end_off(
            drive_lines[pair_drive[pair]],
            exteriors[pair_face[pair]],
            tree,
            pair_drive[pair],
        )
    for pair, geometry in enumerate(outside):
        if (
            geometry is None
            or shapely.is_missing(geometry)
            or shapely.is_empty(geometry)
        ):
            continue
        ring = exteriors[pair_face[pair]]
        for part in _line_parts(geometry):
            if shapely.length(part) < ARM_MIN_M:
                continue
            if shapely.distance(part, ring) > ARM_REACH_M:
                continue
            shortest = shapely.shortest_line(part, ring)
            xy = shapely.get_coordinates(shortest)
            if len(xy) >= 2:
                contact = (float(xy[1, 0]), float(xy[1, 1]))
                contacts[pair_face[pair]].append(contact)
                if counts_for_loop[pair]:
                    loop_arms[pair_face[pair]].append(
                        (*contact, int(pair_line[pair]), _outward(part, ring))
                    )
    arms = np.array([_cluster_count(found) for found in contacts], dtype=int)

    # A loop hangs from one road: one arm leaves it, or the two carriageways of one
    # divided road (two arms side by side, heading the same way). No other road may
    # come within LOOP_CLEAR_M of its rim, so a small face inside a junction, or one
    # whose far side nearly meets another road, is not a loop.
    roads_near = [set() for _ in range(n_faces)]
    for found, near in zip(loop_arms, roads_near, strict=True):
        near.update(arm[2] for arm in found)
    near_face, near_drive = tree.query(
        shapely.buffer(exteriors, LOOP_CLEAR_M), predicate="intersects"
    )
    near_line = drive_at[near_drive]
    member_pairs_set = set(
        zip(pair_face[is_member].tolist(), pair_line[is_member].tolist(), strict=True)
    )
    for face, line, drive in zip(
        near_face.tolist(), near_line.tolist(), near_drive.tolist(), strict=True
    ):
        if (face, line) in member_pairs_set:
            continue
        if normalised[line] == "service" and _dead_end_off(
            drive_lines[drive], exteriors[face], tree, drive
        ):
            continue
        roads_near[face].add(line)
    neck = np.full((n_faces, 2), np.nan)
    one_road = np.zeros(n_faces, dtype=bool)
    for at, (found, near) in enumerate(zip(loop_arms, roads_near, strict=True)):
        if len(found) == 1 and near == {found[0][2]}:
            one_road[at] = True
            neck[at] = found[0][:2]
        elif (
            len(found) == 2
            and found[0][2] != found[1][2]
            and near == {found[0][2], found[1][2]}
            and _is_divided_road(found[0], found[1])
        ):
            one_road[at] = True
            neck[at] = np.mean([found[0][:2], found[1][:2]], axis=0)

    kind = np.full(n_faces, None, dtype=object)
    is_loop_face = one_road & (perimeter <= LOOP_MAX_PERIMETER_M)
    kind[is_loop_face] = "loop"
    arms[is_loop_face] = 1
    rest = np.array([value != "loop" for value in kind], dtype=bool)
    round_ring = (
        round_shape
        & (perimeter <= RING_MAX_PERIMETER_M)
        & (compactness >= RING_MIN_COMPACTNESS)
    )
    kind[rest & round_ring & (arms >= 3)] = "roundabout"
    kind[rest & round_ring & (arms == 2)] = "ring2"
    has_kind = np.array([value is not None for value in kind], dtype=bool)
    keep = has_kind & (member_count > 0) & (service_share < SERVICE_MAX_SHARE)
    if not keep.any():
        return _empty_faces(n_lines)
    kept = np.flatnonzero(keep)
    centroid = shapely.get_coordinates(shapely.centroid(polygons[kept]))
    kept = kept[np.lexsort((centroid[:, 1], centroid[:, 0]))]

    polygon = polygons[kept]
    exterior = exteriors[kept]
    radius = np.sqrt(area[kept] / np.pi)
    tolerance = np.clip(0.25 * radius, 2.5, 5.0)
    core = shapely.difference(polygon, shapely.buffer(exterior, tolerance))
    kept_neck = np.full((len(kept), 2), np.nan)
    is_loop = kind[kept] == "loop"
    loop_one = is_loop & (arms[kept] == 1)
    kept_neck[loop_one] = neck[kept][loop_one]

    line_face = np.full(n_lines, -1, dtype=int)
    line_full = np.zeros(n_lines, dtype=bool)
    new_face = np.full(n_faces, -1, dtype=int)
    new_face[kept] = np.arange(len(kept))
    pair_new = new_face[pair_face]
    member_pairs = np.flatnonzero(is_member & (pair_new >= 0))
    if len(member_pairs):
        order = member_pairs[
            np.lexsort(
                (pair_new[member_pairs], -on[member_pairs], pair_line[member_pairs])
            )
        ]
        seen = np.zeros(n_lines, dtype=bool)
        for pair in order:
            line = pair_line[pair]
            if not seen[line]:
                seen[line] = True
                line_face[line] = pair_new[pair]
                line_full[line] = bool(is_full[pair])
    return Faces(
        polygon=polygon,
        exterior=exterior,
        core=core,
        kind=kind[kept],
        perimeter=perimeter[kept],
        compactness=compactness[kept],
        radius=radius,
        tolerance=tolerance,
        arms=arms[kept],
        neck=kept_neck,
        line_face=line_face,
        line_full=line_full,
    )


def _spoke_pairs(faces: Faces, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every (line, ring face) pair where the line is a spoke of the face.

    A spoke lies mostly in the face's buffered polygon and reaches its core.
    The pairs come back sorted by line, then face.
    """
    lines = np.asarray(lines, dtype=object)
    ring_at = np.flatnonzero(faces.is_ring)
    if not len(lines) or not len(ring_at):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    buffered = shapely.buffer(faces.polygon[ring_at], faces.tolerance[ring_at])
    tree = shapely.STRtree(faces.polygon[ring_at])
    line_at, tree_at = tree.query(lines, predicate="intersects")
    if not len(line_at):
        return np.empty(0, dtype=int), np.empty(0, dtype=int)
    length = _lengths(lines[line_at])
    in_buffer = _intersection_lengths(lines[line_at], buffered[tree_at])
    in_core = _intersection_lengths(lines[line_at], faces.core[ring_at][tree_at])
    spoke = (length > 0) & (in_buffer >= 0.8 * length) & (in_core >= 1.0)
    line_at, face_at = line_at[spoke], ring_at[tree_at][spoke]
    order = np.lexsort((face_at, line_at))
    return line_at[order], face_at[order]


def spoke_faces(faces: Faces, lines: np.ndarray) -> np.ndarray:
    """The first ring face each line is a spoke of, or -1 (the test in ``ring_crossings``)."""
    lines = np.asarray(lines, dtype=object)
    found = np.full(len(lines), -1, dtype=int)
    line_at, face_at = _spoke_pairs(faces, lines)
    seen = np.zeros(len(lines), dtype=bool)
    for line, face in zip(line_at, face_at, strict=True):
        if not seen[line]:
            seen[line] = True
            found[line] = face
    return found


def _is_concentric(faces: Faces, face: int, stretch) -> bool:
    """Whether a stretch runs round its face's centre at a near steady radius."""
    if stretch is None or shapely.is_missing(stretch) or shapely.is_empty(stretch):
        return False
    length = float(shapely.length(stretch))
    if not length > 0:
        return False
    points = shapely.line_interpolate_point(
        np.full(9, stretch, dtype=object), np.linspace(0, length, 9)
    )
    xy = shapely.get_coordinates(points)
    if len(xy) != 9:
        return False
    centre = shapely.get_coordinates(shapely.centroid(faces.polygon[face]))[0]
    offset = xy - centre
    distance = np.hypot(offset[:, 0], offset[:, 1])
    angle = np.unwrap(np.arctan2(offset[:, 1], offset[:, 0]))
    sweep = float(np.degrees(abs(angle[-1] - angle[0])))
    radius = float(faces.radius[face])
    return bool(
        distance.max() - distance.min() <= 0.3 * radius
        and distance.min() >= 0.35 * radius
        and distance.max() <= 1.6 * radius
        and sweep >= 20.0
    )


def ring_crossings(
    faces: Faces,
    ring_lines: np.ndarray,
    ring_row: np.ndarray,
    other_lines: np.ndarray,
    other_stretch: np.ndarray,
) -> np.ndarray:
    """Whether each candidate pair is dropped by a ring of the first network.

    A pair is dropped when its first line is a full piece of a ring and the second
    line runs into that ring without running round it, or when the second line is a
    spoke of a ring and the first line is not inside that ring. Loops never drop.
    Lines that are missing or empty never drop.
    """
    ring_lines = np.asarray(ring_lines, dtype=object)
    ring_row = np.asarray(ring_row, dtype=int)
    other_lines = np.asarray(other_lines, dtype=object)
    other_stretch = np.asarray(other_stretch, dtype=object)
    dropped = np.zeros(len(ring_row), dtype=bool)
    if not len(ring_row) or not len(faces.polygon):
        return dropped
    row_ok = (ring_row >= 0) & (ring_row < len(ring_lines))
    safe_row = np.where(row_ok, ring_row, 0)
    face_of = np.full(len(ring_row), -1, dtype=int)
    known = row_ok & (safe_row < len(faces.line_face))
    face_of[known] = faces.line_face[safe_row[known]]
    full = np.zeros(len(ring_row), dtype=bool)
    full[known] = faces.line_full[safe_row[known]]

    # (a) A full ring piece against a line that enters the ring.
    on_ring = known & (face_of >= 0) & full
    if faces.is_ring.size:
        on_ring &= np.where(face_of >= 0, faces.is_ring[np.maximum(face_of, 0)], False)
    if on_ring.any():
        face = np.maximum(face_of, 0)
        bands = shapely.buffer(faces.exterior[face], faces.tolerance[face])
        core = faces.core[face]
        stretch_core = _intersection_lengths(other_stretch, core)
        other_core = _intersection_lengths(other_lines, core)
        other_band = _intersection_lengths(other_lines, bands)
        stretch_band = _intersection_lengths(other_stretch, bands)
        other_length = _lengths(other_lines)
        stretch_length = _lengths(other_stretch)
        radial = (stretch_core >= 2.0) | (
            other_core >= np.maximum(3.0, 0.3 * faces.radius[face])
        )
        ring_like = (
            (other_length > 0)
            & (stretch_length > 0)
            & (other_band >= 0.6 * other_length)
            & (stretch_band >= 0.5 * stretch_length)
        )
        for at in np.flatnonzero(on_ring & radial & ~ring_like):
            if _is_concentric(faces, int(face_of[at]), other_stretch[at]):
                ring_like[at] = True
        dropped |= on_ring & radial & ~ring_like

    # (b) A spoke of any ring against a line that is not inside that ring.
    spoke_line, spoke_face = _spoke_pairs(faces, other_lines)
    if len(spoke_line):
        first = ring_lines[safe_row[spoke_line]]
        first_length = _lengths(first)
        first_core = _intersection_lengths(first, faces.core[spoke_face])
        outside = (first_length > 0) & (first_core < 0.5 * first_length)
        outside &= row_ok[spoke_line]
        dropped[spoke_line[outside]] = True
    return dropped


def _crossing_points(geometry) -> np.ndarray:
    """The points of an intersection: points themselves, and the ends of any segments."""
    if geometry is None or shapely.is_missing(geometry) or shapely.is_empty(geometry):
        return np.empty((0, 2))
    points = []
    for part in shapely.get_parts(np.array([geometry], dtype=object)):
        if part.geom_type == "Point" or part.geom_type in ("LineString", "LinearRing"):
            points.extend(shapely.get_coordinates(np.array([part], dtype=object)))
        elif part.geom_type in ("MultiPoint", "MultiLineString", "GeometryCollection"):
            points.extend(_crossing_points(part))
    return np.asarray(points, dtype=float).reshape(-1, 2)


def loop_entries(
    faces: Faces,
    lines: np.ndarray,
    classes: Sequence | np.ndarray | None,
) -> np.ndarray:
    """The loop face each line of the other network enters, or -1.

    A line enters a one-armed loop when one of its ends stops in the loop away from
    the neck, that end meets no other line, the line crosses the loop's rim only near
    the neck, and the other network does not draw the loop itself.
    """
    lines = np.asarray(lines, dtype=object)
    found = np.full(len(lines), -1, dtype=int)
    normalised = _normal_classes(classes, len(lines))
    drivable = _usable(lines) & ~np.isin(normalised, list(NOT_DRIVABLE))
    loop_at = np.flatnonzero((faces.kind == "loop") & (faces.arms == 1))
    if not len(lines) or not len(loop_at):
        return found
    buffered = shapely.buffer(faces.polygon[loop_at], LOOP_END_TOLERANCE_M)

    # Whether the other network draws each loop itself.
    drive_at = np.flatnonzero(drivable)
    draws_itself = np.zeros(len(loop_at), dtype=bool)
    if len(drive_at):
        drive_tree = shapely.STRtree(lines[drive_at])
        for at, face in enumerate(loop_at):
            hit = drive_tree.query(
                shapely.buffer(faces.polygon[face], 5.0), predicate="intersects"
            )
            if not len(hit):
                continue
            near = lines[drive_at[hit]]
            union = shapely.unary_union(near)
            cover = _intersection_lengths(
                np.array([faces.exterior[face]], dtype=object),
                np.array([shapely.buffer(union, faces.tolerance[face])], dtype=object),
            )[0]
            draws_itself[at] = cover >= COUNTERPART_RING_SHARE * faces.perimeter[face]
    else:
        drive_tree = None

    # Every line end, and which ends meet no other line.
    present = np.flatnonzero(~shapely.is_missing(lines) & ~shapely.is_empty(lines))
    dead = {}
    if len(present):
        ends_tree = shapely.STRtree(lines[present])
        first = shapely.get_point(lines, 0)
        last = shapely.get_point(lines, -1)
        for side, end_points in enumerate((first, last)):
            known = np.flatnonzero(_usable(end_points))
            if not len(known):
                continue
            hit_line, hit_tree = ends_tree.query(
                end_points[known], predicate="dwithin", distance=ARM_REACH_M
            )
            other = np.zeros(len(known), dtype=bool)
            for row, tree_row in zip(hit_line, hit_tree, strict=True):
                if present[tree_row] != known[row]:
                    other[row] = True
            for row, line in enumerate(known):
                dead[(int(line), side)] = not other[row]

    tree = shapely.STRtree(buffered)
    line_at, loop_row = tree.query(lines, predicate="intersects")
    order = (
        np.lexsort((loop_at[np.maximum(loop_row, 0)], line_at)) if len(line_at) else []
    )
    seen = np.zeros(len(lines), dtype=bool)
    for at in order:
        line, row = int(line_at[at]), int(loop_row[at])
        face = int(loop_at[row])
        if seen[line] or draws_itself[row] or not drivable[line]:
            continue
        neck = faces.neck[face]
        if not np.isfinite(neck).all():
            continue
        radius = float(faces.radius[face])
        line_geom = lines[line]
        ends = [shapely.get_point(line_geom, 0), shapely.get_point(line_geom, -1)]
        enters = False
        for side, end in enumerate(ends):
            if end is None or shapely.is_missing(end) or shapely.is_empty(end):
                continue
            if not shapely.intersects(end, buffered[row]):
                continue
            xy = shapely.get_coordinates(np.array([end], dtype=object))
            if not len(xy):
                continue
            if np.hypot(*(xy[0] - neck)) < max(LOOP_MIN_ENTRY_M, 0.5 * radius):
                continue
            if not dead.get((line, side), False):
                continue
            enters = True
            break
        if not enters:
            continue
        boundary = shapely.boundary(buffered[row])
        crossing = shapely.intersection(line_geom, boundary)
        points = _crossing_points(crossing)
        if len(points):
            distance = np.hypot(points[:, 0] - neck[0], points[:, 1] - neck[1])
            if (distance > max(LOOP_NECK_REACH_M, 0.5 * radius)).any():
                continue
        seen[line] = True
        found[line] = face
    return found


def _face_cover_and_inner(
    faces: Faces, face: int, other_lines: np.ndarray, other_drive: np.ndarray, tree
) -> tuple[float, float]:
    """How much of a face's exterior the other network draws, and its metres in the core.

    ``tree`` is an STRtree of ``other_lines[other_drive]``.
    """
    if not len(other_drive):
        return 0.0, 0.0
    hit = tree.query(shapely.buffer(faces.polygon[face], 5.0), predicate="intersects")
    if not len(hit):
        return 0.0, 0.0
    near = other_lines[other_drive[hit]]
    union = shapely.unary_union(near)
    cover = _intersection_lengths(
        np.array([faces.exterior[face]], dtype=object),
        np.array([shapely.buffer(union, faces.tolerance[face])], dtype=object),
    )[0]
    near_core = np.full(len(near), faces.core[face], dtype=object)
    inner = float(_intersection_lengths(near, near_core).sum())
    return float(cover), inner


def _inner_in_core(
    faces: Faces, face: int, lines: np.ndarray, drive: np.ndarray, tree
) -> float:
    """The total drivable metres of one network inside a face's core.

    ``tree`` is an STRtree of ``lines[drive]``.
    """
    core = faces.core[face]
    if (
        core is None
        or shapely.is_missing(core)
        or shapely.is_empty(core)
        or not len(drive)
    ):
        return 0.0
    hit = tree.query(core, predicate="intersects")
    if not len(hit):
        return 0.0
    near = lines[drive[hit]]
    return float(
        _intersection_lengths(near, np.full(len(near), core, dtype=object)).sum()
    )


def _one_way_tags(
    faces: Faces,
    lines: np.ndarray,
    classes: Sequence | np.ndarray | None,
    other_lines: np.ndarray,
    other_classes: Sequence | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """``ring_no_counterpart`` on this network's lines, ``inside_ring`` on the other's."""
    lines = np.asarray(lines, dtype=object)
    other_lines = np.asarray(other_lines, dtype=object)
    ring_here = np.zeros(len(lines), dtype=bool)
    inside_other = np.zeros(len(other_lines), dtype=bool)
    ring_at = np.flatnonzero(faces.is_ring)
    if not len(ring_at):
        return ring_here, inside_other
    normalised = _normal_classes(classes, len(lines))
    other_normalised = _normal_classes(other_classes, len(other_lines))
    drive = np.flatnonzero(_usable(lines) & ~np.isin(normalised, list(NOT_DRIVABLE)))
    other_drive = np.flatnonzero(
        _usable(other_lines) & ~np.isin(other_normalised, list(NOT_DRIVABLE))
    )
    no_counterpart = np.zeros(len(faces.polygon), dtype=bool)
    no_inside = np.zeros(len(faces.polygon), dtype=bool)
    other_tree = shapely.STRtree(other_lines[other_drive])
    tree = shapely.STRtree(lines[drive])
    for face in ring_at:
        cover, inner = _face_cover_and_inner(
            faces, int(face), other_lines, other_drive, other_tree
        )
        share = cover / faces.perimeter[face] if faces.perimeter[face] > 0 else 0.0
        no_counterpart[face] = (share < COUNTERPART_RING_SHARE) and (inner >= 1.0)
        no_inside[face] = _inner_in_core(faces, int(face), lines, drive, tree) < 1.0
    if len(faces.line_face) == len(lines):
        face_of = faces.line_face
    else:
        face_of = np.full(len(lines), -1)
    for line in range(len(lines)):
        face = face_of[line] if line < len(face_of) else -1
        if face >= 0 and faces.is_ring[face] and faces.line_full[line]:
            ring_here[line] = bool(no_counterpart[face])
    spoke = spoke_faces(faces, other_lines)
    for line, face in enumerate(spoke):
        if face >= 0:
            inside_other[line] = bool(no_inside[face])
    return ring_here, inside_other


def line_tags(
    faces_a: Faces,
    lines_a: np.ndarray,
    classes_a: Sequence | np.ndarray | None,
    faces_b: Faces,
    lines_b: np.ndarray,
    classes_b: Sequence | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """The tag of each line of both networks, or None.

    ``ring_no_counterpart`` wins over ``inside_ring`` (``RING_TAGS``). A full piece
    of a ring with no counterpart ring in the other network, whose core
    the other network does enter, is ``ring_no_counterpart``. A spoke of a ring with
    nothing of the ring's own network inside it is ``inside_ring``.
    """
    lines_a = np.asarray(lines_a, dtype=object)
    lines_b = np.asarray(lines_b, dtype=object)
    ring_a, inside_b = _one_way_tags(faces_a, lines_a, classes_a, lines_b, classes_b)
    ring_b, inside_a = _one_way_tags(faces_b, lines_b, classes_b, lines_a, classes_a)
    tags_a = np.full(len(lines_a), None, dtype=object)
    tags_b = np.full(len(lines_b), None, dtype=object)
    tags_a[inside_a] = "inside_ring"
    tags_a[ring_a] = "ring_no_counterpart"
    tags_b[inside_b] = "inside_ring"
    tags_b[ring_b] = "ring_no_counterpart"
    return tags_a, tags_b


_HEX = re.compile(r"[0-9A-Fa-f]*")


def _is_hex(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


def _read_lines(wkb: pd.Series) -> np.ndarray:
    """Parse WKB (bytes or hex), with None for anything unreadable or not a single line."""
    values = wkb.to_numpy(dtype=object, na_value=None)
    values = [bytes(v) if isinstance(v, (bytearray, memoryview)) else v for v in values]
    if not all(v is None or isinstance(v, bytes) or _is_hex(v) for v in values):
        raise ValueError(f"{wkb.name} must hold WKB bytes or hex (or None)")
    found = shapely.from_wkb(np.array(values, dtype=object), on_invalid="ignore")
    other = shapely.get_type_id(found) != shapely.GeometryType.LINESTRING
    found[other | shapely.is_empty(found)] = None
    return found


def ring_tags(
    links: pd.DataFrame, roads: pd.DataFrame, segments: pd.DataFrame
) -> pd.DataFrame:
    """``RING_TAGS`` for the unlinked lines of two networks, in longitude and latitude.

    ``roads`` and ``segments`` hold ``id`` and ``geometry`` (WKB), and may hold
    ``class``. ``links`` is ``pick_links`` output; only its ``id`` and ``base_id``
    are read, and rows with a ``drop_reason`` are not links. The result holds one
    row per tagged line with no link, roads first, each network in input order,
    with columns ``network``, ``id`` and ``tag``.
    """
    road_lines = (
        _read_lines(roads["geometry"]) if len(roads) else np.empty(0, dtype=object)
    )
    segment_lines = (
        _read_lines(segments["geometry"])
        if len(segments)
        else np.empty(0, dtype=object)
    )
    road_classes = roads.get("class", None)
    segment_classes = segments.get("class", None)
    projected_roads, projected_segments = project_area_to_metres(
        road_lines, segment_lines
    )
    faces_roads = find_faces(projected_roads, road_classes)
    faces_segments = find_faces(projected_segments, segment_classes)
    tags_roads, tags_segments = line_tags(
        faces_roads,
        projected_roads,
        road_classes,
        faces_segments,
        projected_segments,
        segment_classes,
    )
    if "drop_reason" in links:
        is_link = links["drop_reason"].isna().to_numpy()
    else:
        is_link = np.ones(len(links), dtype=bool)
    linked_roads = set(links.loc[is_link, "id"]) if "id" in links else set()
    linked_segments = (
        set(links.loc[is_link, "base_id"]) if "base_id" in links else set()
    )
    rows = []
    for network, table, tags, linked in (
        ("roads", roads, tags_roads, linked_roads),
        ("segments", segments, tags_segments, linked_segments),
    ):
        ids = (
            table["id"].to_numpy(dtype=object)
            if "id" in table
            else np.empty(0, dtype=object)
        )
        for at, tag in enumerate(tags):
            if tag is not None and ids[at] not in linked:
                rows.append((network, ids[at], tag))
    return pd.DataFrame(rows, columns=["network", "id", "tag"])


def stretches(
    lines: np.ndarray, start: np.ndarray, end: np.ndarray, points: int = 17
) -> np.ndarray:
    """Each line's stretch from ``start`` to ``end`` metres along it.

    The stretch is a polyline through ``points`` evenly spaced points
    (``shapely.line_interpolate_point``, vectorised, then
    ``shapely.linestrings(coords, indices=...)``). None where the line is
    missing, and None for a point-like stretch (``start`` == ``end``).
    """
    lines = np.asarray(lines, dtype=object)
    start = np.broadcast_to(np.asarray(start, dtype=float), (len(lines),))
    end = np.broadcast_to(np.asarray(end, dtype=float), (len(lines),))
    out = np.full(len(lines), None, dtype=object)
    known = np.flatnonzero(_usable(lines) & (start != end))
    if not len(known) or points < 2:
        return out
    fraction = np.linspace(0.0, 1.0, points)
    distances = (
        start[known, None] + (end[known] - start[known])[:, None] * fraction[None, :]
    )
    repeated = np.repeat(lines[known], points)
    found = shapely.line_interpolate_point(repeated, distances.ravel())
    coords = shapely.get_coordinates(found)
    if len(coords) != len(known) * points:
        return out
    indices = np.repeat(np.arange(len(known)), points)
    out[known] = shapely.linestrings(coords, indices=indices)
    return out
