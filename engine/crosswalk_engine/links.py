# SPDX-License-Identifier: MIT
"""Pick links from scored pairs, so that each stretch of road gets its best segment.

``scoring.score_pairs`` judges each pair on its own. Where several segments match the same
stretch of a road, or a match is only a piece of a junction, the choice depends on the
other pairs nearby, so it needs every candidate of an area at once. Rules, in order:

1. A pair is used once, in its row with the highest probability (the first on ties), and
   only if that probability is at least ``min_probability`` and the pair isn't a junction
   sliver: under half of both lines (a tenth when both are foot or cycle ways) and under
   5 m of either.
2. Dropped: an overlap that exists only because both networks show the same junction a few
   metres apart (under 10 m and under half of both lines, reaching one end of each, where
   three or more streets meet in both networks).
3. Dropped: a foot or cycle way segment for a street that also has a road segment on the
   same stretch. If the road's class is unknown, the road segment must be about as likely.
4. Two links compete when they cover the same stretch of one road, unless they are two
   one-way segments in opposite directions on either side of it (one centreline for two
   carriageways). Links of different roads never compete: parallel roads may all link to
   one segment.
5. Among competing links, keep the set with the largest sum of aligned metres times the
   probability above ``min_probability``. Solved exactly for each connected group.
6. Dropped: a chosen link that covers under 10 m of a segment, when a longer chosen link
   covers the same stretch of it (and they share less than half of the longer one). These
   are mostly stubs in junctions. Rule 5 then runs again without them, so their roads can
   get another link.

The input is the scoring table, after ``score_pairs`` has filled in its columns:

=====================================  =====================================================
``id``, ``base_id``                    The road and the Overture segment
``geometry``, ``base_geometry``        LineStrings as WKB, in longitude and latitude
``class``, ``base_class``              Optional. Overture road classes
``probability``                        From ``score_pairs``. Rows without one are never
                                       chosen
``start``, ``end``                     The overlap, as fractions of the road's length. A
                                       missing fraction means the line's start or end
``base_start``, ``base_end``           The overlap, as fractions of the segment's length
``oneway``, ``base_oneway``            Optional. ``"forward"`` or ``"backward"`` if the
                                       line is one-way along the overlap, relative to its
                                       own direction; anything else means both ways
=====================================  =====================================================

The output has the chosen rows, with every input column and the input's index, plus
``group``: links that share a road or a segment, directly or through other links, have the
same group, an 8-character hash of their ids. Rows come one group after another.

``min_probability`` is the caller's policy, not part of the engine. Crosswalk's own pipeline
uses 0.5 with its 83-feature model; the probabilities of the 34-feature model that
``score_pairs`` uses aren't on the same scale. Set the floor from your own labels.
"""

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import shapely
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely import LineString

from .projection import project_area_to_metres

# Rule 1: a junction sliver covers less than this fraction of both lines, and less than
# SLIVER_MAX_M of either.
SLIVER_MAX_FRACTION = 0.5
SLIVER_FOOT_BIKE_MAX_FRACTION = 0.1  # when both lines are foot or cycle ways
SLIVER_MAX_M = 5.0
SLIVER_FOOT_BIKE_CLASSES = frozenset(
    {"footway", "sidewalk", "path", "pedestrian", "steps", "crossing", "cycleway"}
)

# Links may share this much of a line without competing: alignments of neighbouring
# segments overlap a little at their common end.
SHARED_MAX_M = 5.0
SHARED_MAX_FRACTION = 0.3

# A road that covers less of a segment than this is a short piece.
SHORT_PIECE_MAX_M = 10.0

# Rule 2: the same junction drawn in two places.
JUNCTION_OVERLAP_MAX_M = 10.0
JUNCTION_OVERLAP_MAX_FRACTION = 0.5
JUNCTION_MIN_ARMS = 3
JUNCTION_SNAP_M = 0.6  # line ends this close meet
END_TOLERANCE_M = 1.5  # an overlap this close to a line's end reaches it

# Rule 3 when the road's class doesn't say whether it is a street: how much less likely the
# road segment may be.
UNKNOWN_CLASS_MARGIN = 0.05
UNKNOWN_CLASSES = frozenset({"", "unknown", "trail"})

FOOT_BIKE_CLASSES = SLIVER_FOOT_BIKE_CLASSES | {"bridleway"}
NOT_A_STREET = FOOT_BIKE_CLASSES | {"service", "track"}  # these don't make a junction


@dataclass(frozen=True)
class Network:
    """Every line of one network in an area, in metres.

    Junctions are found among these lines, so include the lines that have no candidate.
    If an id appears twice, its last line is used.
    """

    ids: Sequence[Any]
    lines: Sequence[LineString | None]
    classes: Sequence[str | None] | None = None


def pick_links(pairs: pd.DataFrame, min_probability: float = 0.5) -> pd.DataFrame:
    """Pick the links among scored pairs of one area.

    The lines are projected to one UTM zone for the whole table (see
    ``projection.project_area_to_metres``), because the rules compare ends of different
    lines. Junctions are found among the lines in the table only, so pass every candidate
    pair of the area, not only the likely ones.

    Args:
        pairs: Scored pairs, as described in the module docstring.
        min_probability: The lowest probability a link may have.

    Returns:
        The chosen rows, with a ``group`` column.

    Raises:
        ValueError: If any coordinate isn't a longitude and latitude in degrees.
    """
    roads, segments = project_area_to_metres(
        _read_lines(pairs["geometry"]), _read_lines(pairs["base_geometry"])
    )

    def network(prefix: str, lines: np.ndarray) -> Network:
        """Each id's first readable line."""
        ids = pd.Series(pairs[f"{prefix}id"].to_numpy(dtype=object))
        readable = ~shapely.is_missing(lines)
        keep = readable & ~ids.where(readable).duplicated().to_numpy()
        classes = (
            pairs[f"{prefix}class"].to_numpy(dtype=object)[keep]
            if f"{prefix}class" in pairs
            else None
        )
        return Network(ids[keep].tolist(), lines[keep], classes)

    usable = ~shapely.is_missing(roads) & ~shapely.is_missing(segments)
    return pick_links_in_metres(
        pairs[usable], network("", roads), network("base_", segments), min_probability
    )


def pick_links_in_metres(
    pairs: pd.DataFrame,
    roads: Network,
    segments: Network,
    min_probability: float = 0.5,
) -> pd.DataFrame:
    """Pick links, with the lines already in one metric projection.

    Args:
        pairs: Scored pairs, as for ``pick_links``. Geometry and class columns are ignored:
            they come from ``roads`` and ``segments``.
        roads: Every road of the area, found by ``id``.
        segments: Every segment of the area, found by ``base_id``.
        min_probability: The lowest probability a link may have.

    Returns:
        The chosen rows, with a ``group`` column.

    Raises:
        ValueError: If a pair that could be chosen has an id that isn't in its network.
    """
    probability = _numbers(pairs, "probability")
    road_ids = pairs["id"].to_numpy(dtype=object)
    segment_ids = pairs["base_id"].to_numpy(dtype=object)
    road_span = np.column_stack([_numbers(pairs, "start"), _numbers(pairs, "end")])
    segment_span = np.column_stack([_numbers(pairs, "base_start"), _numbers(pairs, "base_end")])

    candidates = _best_rows(segment_ids, road_ids, probability, min_probability)
    road_lines, segment_lines = _Lines.build(roads), _Lines.build(segments)
    sliver = _is_sliver(
        segment_lines.find(segment_ids[candidates], must=False),
        road_lines.find(road_ids[candidates], must=False),
        segment_span[candidates],
        road_span[candidates],
        segment_lines,
        road_lines,
    )
    candidates = candidates[~sliver]
    candidates = np.array(
        sorted(candidates, key=lambda i: (str(segment_ids[i]), str(road_ids[i]))), dtype=int
    )
    if len(candidates) == 0:
        return _with_groups(pairs, candidates, [])

    segment = _make_side(
        segment_lines,
        segment_lines.find(segment_ids[candidates]),
        segment_span[candidates],
        _directions_of_travel(pairs, "base_oneway", candidates),
    )
    road = _make_side(
        road_lines,
        road_lines.find(road_ids[candidates]),
        road_span[candidates],
        _directions_of_travel(pairs, "oneway", candidates),
    )
    shifted = _find_shifted_junctions(segment, road, _compare_lines(segment, road)[0])
    segment, road = segment.take(~shifted), road.take(~shifted)
    confidence = probability[candidates][~shifted]
    fallback = _find_sidewalk_fallbacks(segment, road, confidence)
    segment, road, confidence = segment.take(~fallback), road.take(~fallback), confidence[~fallback]
    kept = np.flatnonzero(~shifted)[~fallback]
    metres = np.minimum(segment.overlap, road.overlap).clip(0.5)
    weight = metres * (confidence - min_probability + 1e-6)
    chosen = _choose_without_short_pieces(
        weight, _find_conflicts(segment, road), _find_short_pieces(segment)
    )
    links = candidates[kept[chosen]]
    return _with_groups(pairs, links, _group_ids(segment_ids[links], road_ids[links]))


def _read_lines(wkb: pd.Series) -> np.ndarray:
    """Parse WKB, with None for anything unreadable or not a single line."""
    values = wkb.to_numpy(dtype=object, na_value=None)
    values = [bytes(value) if isinstance(value, bytearray) else value for value in values]
    lines = shapely.from_wkb(np.array(values, dtype=object), on_invalid="ignore")
    is_line = shapely.get_type_id(lines) == shapely.GeometryType.LINESTRING
    lines[~is_line | shapely.is_empty(lines)] = None
    return lines


def _numbers(pairs: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(pairs[column]).to_numpy(dtype=float, na_value=np.nan)


def _normal_classes(classes: Sequence[Any] | None, size: int) -> np.ndarray:
    if classes is None:
        return np.full(size, "", dtype=object)
    return np.array(["" if pd.isna(c) else str(c).strip().lower() for c in classes], dtype=object)


@dataclass(frozen=True)
class _Lines:
    """A network, with its lines and classes as arrays and its ids as a lookup."""

    lines: np.ndarray
    classes: np.ndarray
    length: np.ndarray
    row_of: dict[Any, int]

    @classmethod
    def build(cls, network: Network) -> "_Lines":
        lines = np.empty(len(network.lines), dtype=object)
        lines[:] = list(network.lines)
        row_of = dict(zip(network.ids, range(len(lines)), strict=True))
        return cls(
            lines, _normal_classes(network.classes, len(lines)), shapely.length(lines), row_of
        )

    def find(self, ids: np.ndarray, must: bool = True) -> np.ndarray:
        """Row of each id, or -1 where ``must`` is false and the id isn't there."""
        if must:
            missing = [i for i in ids if i not in self.row_of]
            if missing:
                raise ValueError(
                    f"{len(missing)} candidates aren't in the network, e.g. {missing[0]}"
                )
        return np.array([self.row_of.get(i, -1) for i in ids], dtype=int)


def _best_rows(
    segment_ids: np.ndarray, road_ids: np.ndarray, probability: np.ndarray, floor: float
) -> np.ndarray:
    """Positions of each pair's most likely row, if it reaches the floor."""
    rows = pd.DataFrame({"s": segment_ids, "r": road_ids, "p": probability})
    rows = rows[rows["p"] >= floor].reset_index(names="at")
    rows = rows.sort_values("p", ascending=False, kind="stable")
    return np.sort(rows.drop_duplicates(["s", "r"])["at"].to_numpy(dtype=int))


def _is_sliver(
    segment_row: np.ndarray,
    road_row: np.ndarray,
    segment_span: np.ndarray,
    road_span: np.ndarray,
    segments: _Lines,
    roads: _Lines,
) -> np.ndarray:
    """Rule 1: pairs that barely overlap. A missing fraction or length never makes one."""

    def side(rows: np.ndarray, span: np.ndarray, lines: _Lines) -> tuple:
        fraction = np.abs(span[:, 1] - span[:, 0])
        fraction = np.where(np.isnan(fraction), 1.0, fraction)
        known = rows >= 0
        length, foot = np.full(len(rows), np.nan), np.zeros(len(rows), dtype=bool)
        length[known] = lines.length[rows[known]]
        length = np.where(np.isnan(length) | (length <= 0), np.inf, length)
        foot[known] = np.isin(lines.classes[rows[known]], list(SLIVER_FOOT_BIKE_CLASSES))
        with np.errstate(invalid="ignore"):
            return fraction, fraction * length, foot

    segment_fraction, segment_m, segment_foot = side(segment_row, segment_span, segments)
    road_fraction, road_m, road_foot = side(road_row, road_span, roads)
    limit = np.where(segment_foot & road_foot, SLIVER_FOOT_BIKE_MAX_FRACTION, SLIVER_MAX_FRACTION)
    # Like Python's max(a, b): a NaN product (zero times an unknown length) on the segment
    # side is kept, one on the road side is ignored.
    overlap_m = np.where(road_m > segment_m, road_m, segment_m)
    return (np.maximum(segment_fraction, road_fraction) < limit) & (overlap_m < SLIVER_MAX_M)


def _directions_of_travel(pairs: pd.DataFrame, column: str, rows: np.ndarray) -> np.ndarray:
    """1 if one-way along the line, -1 against it, 0 both ways."""
    if column not in pairs:
        return np.zeros(len(rows), dtype=int)
    values = pairs[column].to_numpy(dtype=object)[rows]
    return np.select([values == "forward", values == "backward"], [1, -1], 0)


@dataclass
class _Side:
    """One network, and for each candidate the stretch of its line that is aligned."""

    lines: np.ndarray  # every line of the network
    classes: np.ndarray
    row: np.ndarray  # candidate -> line
    start: np.ndarray  # metres along the line
    end: np.ndarray
    length: np.ndarray  # of the whole line
    oneway: np.ndarray  # 1 along the line, -1 against it, 0 neither

    @property
    def overlap(self) -> np.ndarray:
        return self.end - self.start

    @property
    def fraction(self) -> np.ndarray:
        return self.overlap / np.maximum(self.length, 1e-9)

    def take(self, keep: np.ndarray) -> "_Side":
        picked = (getattr(self, f)[keep] for f in ("row", "start", "end", "length", "oneway"))
        return _Side(self.lines, self.classes, *picked)


def _make_side(network: _Lines, row: np.ndarray, spans: np.ndarray, oneway: np.ndarray) -> _Side:
    length = network.length[row]
    spans = np.where(np.isnan(spans), [0.0, 1.0], spans)
    low, high = spans.min(axis=1), spans.max(axis=1)
    return _Side(network.lines, network.classes, row, low * length, high * length, length, oneway)


def _line_ends(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return shapely.get_point(lines, 0), shapely.get_point(lines, -1)


def _find_junctions(side: _Side) -> np.ndarray:
    """Coordinates of street ends where at least three street arms meet.

    A line that ends at the point is one arm. A line that passes through, or a loop that
    closes there, is two.
    """
    usable = ~shapely.is_missing(side.lines)
    streets = side.lines[usable & ~np.isin(side.classes, list(NOT_A_STREET))]
    if len(streets) == 0:
        return np.empty((0, 2))
    first, last = _line_ends(streets)
    ends = np.r_[first, last]
    at, line = shapely.STRtree(streets).query(ends, predicate="dwithin", distance=JUNCTION_SNAP_M)
    to_end = np.minimum(
        shapely.distance(ends[at], first[line]), shapely.distance(ends[at], last[line])
    )
    one_arm = (to_end <= JUNCTION_SNAP_M * 1.5) & ~shapely.is_closed(streets)[line]
    arms = np.bincount(at, weights=np.where(one_arm, 1, 2), minlength=len(ends))
    return np.unique(shapely.get_coordinates(ends[arms >= JUNCTION_MIN_ARMS]).round(1), axis=0)


def _find_shifted_junctions(segment: _Side, road: _Side, same_way: np.ndarray) -> np.ndarray:
    """Rule 2: candidates that overlap only because one junction is drawn in two places.

    The overlap reaches one end of each line, so that sliding one line along the street
    would remove it. Both ends are junctions, and each is the other network's nearest one.
    """
    short = (np.maximum(segment.overlap, road.overlap) < JUNCTION_OVERLAP_MAX_M) & (
        np.maximum(segment.fraction, road.fraction) < JUNCTION_OVERLAP_MAX_FRACTION
    )
    at_start = (segment.start <= END_TOLERANCE_M, road.start <= END_TOLERANCE_M)
    at_end = (
        segment.end >= segment.length - END_TOLERANCE_M,
        road.end >= road.length - END_TOLERANCE_M,
    )
    one_end = (at_start[0] != at_end[0]) & (at_start[1] != at_end[1])
    opposite = (at_end[0] != at_end[1]) == same_way
    found = short & one_end & opposite
    if not found.any():
        return found
    segment_junctions, road_junctions = _find_junctions(segment), _find_junctions(road)
    if len(segment_junctions) == 0 or len(road_junctions) == 0:
        return np.zeros(len(found), dtype=bool)

    def end_points(side: _Side, last: np.ndarray) -> np.ndarray:
        lines = side.lines[side.row]
        return shapely.get_coordinates(shapely.get_point(lines, np.where(last, -1, 0)))

    segment_end, road_end = end_points(segment, at_end[0]), end_points(road, at_end[1])
    gap = np.hypot(*(segment_end - road_end).T)
    in_segments, in_roads = cKDTree(segment_junctions), cKDTree(road_junctions)
    slack = JUNCTION_SNAP_M + 0.1  # junction coordinates are rounded
    return (
        found
        & (in_segments.query(segment_end)[0] <= slack)
        & (in_roads.query(road_end)[0] <= slack)
        & (in_segments.query(road_end)[0] >= gap - slack)
        & (in_roads.query(segment_end)[0] >= gap - slack)
    )


def _pairs_on_one_line(side: _Side) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Candidate pairs that use the same line, and how many metres of it they share."""
    order = np.argsort(side.row, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(side.row[order])) + 1)
    pairs = [g[np.stack(np.triu_indices(len(g), 1))] for g in groups if len(g) > 1]
    if not pairs:
        none = np.empty(0, dtype=int)
        return none, none, np.empty(0)
    a, b = np.concatenate(pairs, axis=1)
    return a, b, np.minimum(side.end[a], side.end[b]) - np.maximum(side.start[a], side.start[b])


def _share_a_stretch(side: _Side) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like ``_pairs_on_one_line``, plus whether they share more than neighbours would."""
    a, b, shared = _pairs_on_one_line(side)
    shorter = np.minimum(side.overlap[a], side.overlap[b])
    return a, b, shared > np.minimum(SHARED_MAX_M, SHARED_MAX_FRACTION * shorter), shared


def _find_sidewalk_fallbacks(segment: _Side, road: _Side, confidence: np.ndarray) -> np.ndarray:
    """Rule 3: foot and cycle ways offered to a street that has a road on the same stretch."""
    unknown = np.isin(road.classes[road.row], list(UNKNOWN_CLASSES))
    foot = np.isin(segment.classes[segment.row], list(FOOT_BIKE_CLASSES))
    street = ~np.isin(road.classes[road.row], list(FOOT_BIKE_CLASSES))
    found = np.zeros(len(foot), dtype=bool)
    a, b, shared = _pairs_on_one_line(road)
    for way, other in ((a, b), (b, a)):
        hit = foot[way] & street[way] & ~foot[other] & (shared >= 0.5 * road.overlap[way])
        hit &= ~unknown[way] | (confidence[other] >= confidence[way] - UNKNOWN_CLASS_MARGIN)
        found[way[hit]] = True
    return found


def _directions(line: np.ndarray, middle: np.ndarray, reach: np.ndarray) -> np.ndarray:
    ahead = shapely.line_interpolate_point(line, np.minimum(middle + reach, shapely.length(line)))
    behind = shapely.line_interpolate_point(line, np.maximum(middle - reach, 0))
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def _compare_lines(segment: _Side, road: _Side) -> tuple[np.ndarray, np.ndarray]:
    """Whether the lines run the same way, and on which side of the road the segment is."""
    segment_lines, road_lines = segment.lines[segment.row], road.lines[road.row]
    middle = (road.start + road.end) / 2
    reach = np.maximum(road.overlap / 4, 1)
    heading = _directions(road_lines, middle, reach)
    segment_heading = _directions(segment_lines, (segment.start + segment.end) / 2, reach)
    point = shapely.line_interpolate_point(road_lines, middle)
    near = shapely.line_interpolate_point(
        segment_lines, shapely.line_locate_point(segment_lines, point)
    )
    offset = shapely.get_coordinates(near) - shapely.get_coordinates(point)
    side = np.sign(heading[:, 0] * offset[:, 1] - heading[:, 1] * offset[:, 0])
    return (heading * segment_heading).sum(axis=1) >= 0, side


def _find_conflicts(segment: _Side, road: _Side) -> np.ndarray:
    """Rule 4: pairs of candidates that can't both be links."""
    same_way, side = _compare_lines(segment, road)
    travel = segment.oneway * np.where(same_way, 1, -1)
    a, b, compete, _ = _share_a_stretch(road)
    carriageways = (
        (road.oneway[a] == 0)
        & (road.oneway[b] == 0)
        & (travel[a] * travel[b] < 0)
        & (side[a] * side[b] < 0)
    )
    compete &= ~carriageways
    return np.stack([a[compete], b[compete]], axis=1)


def _find_short_pieces(segment: _Side) -> np.ndarray:
    """Rule 6: pairs of a short piece and a longer link on one stretch, longest link first."""
    a, b, same_stretch, shared = _share_a_stretch(segment)
    a_is_short = segment.overlap[a] < segment.overlap[b]
    short, longer = np.where(a_is_short, a, b), np.where(a_is_short, b, a)
    hit = same_stretch & (segment.overlap[short] < SHORT_PIECE_MAX_M)
    hit &= shared < 0.5 * segment.overlap[longer]
    pairs = np.stack([short[hit], longer[hit]], axis=1)
    return pairs[np.argsort(-segment.overlap[pairs[:, 1]], kind="stable")]


def _choose(weight: np.ndarray, conflicts: np.ndarray) -> np.ndarray:
    """Rule 5: return the conflict-free set with the largest total weight."""
    chosen = np.ones(len(weight), dtype=bool)
    if len(conflicts) == 0:
        return chosen
    graph = coo_matrix((np.ones(len(conflicts)), conflicts.T), shape=(len(weight),) * 2)
    group = connected_components(graph, directed=False)[1][conflicts[:, 0]]
    order = np.argsort(group, kind="stable")
    for pairs in np.split(conflicts[order], np.flatnonzero(np.diff(group[order])) + 1):
        nodes, local = np.unique(pairs, return_inverse=True)
        n = len(pairs)
        rows = np.repeat(np.arange(n), 2)
        at_most_one = coo_matrix((np.ones(2 * n), (rows, local.ravel())), shape=(n, len(nodes)))
        solution = milp(
            -weight[nodes],
            constraints=LinearConstraint(at_most_one, -np.inf, 1),
            integrality=np.ones(len(nodes)),
            bounds=Bounds(0, 1),
        )
        if solution.x is None:
            raise RuntimeError(f"Link picking failed for {len(nodes)} links: {solution.message}")
        chosen[nodes] = solution.x > 0.5
    return chosen


def _choose_without_short_pieces(
    weight: np.ndarray, conflicts: np.ndarray, short_pieces: np.ndarray
) -> np.ndarray:
    """Choose links, drop short pieces that a chosen longer link covers, and repeat."""
    dropped = np.zeros(len(weight), dtype=bool)
    while True:
        chosen = _choose(weight, conflicts[~dropped[conflicts].any(axis=1)]) & ~dropped
        before = dropped.sum()
        for short, longer in short_pieces[chosen[short_pieces].all(axis=1)]:
            if not dropped[longer]:
                dropped[short] = True
        if dropped.sum() == before:
            return chosen


def _group_ids(segment_ids: np.ndarray, road_ids: np.ndarray) -> list[str]:
    """Links that share a line, directly or through others, get one id: a hash of their ids."""
    segments = {s: i for i, s in enumerate(dict.fromkeys(segment_ids))}
    roads = {r: i for i, r in enumerate(dict.fromkeys(road_ids))}
    a = [segments[s] for s in segment_ids]
    b = [len(segments) + roads[r] for r in road_ids]
    size = len(segments) + len(roads)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(size, size))
    label = connected_components(graph, directed=False)[1][a]
    members: dict[int, tuple[set, set]] = {}
    for i, s, r in zip(label, segment_ids, road_ids, strict=True):
        group = members.setdefault(i, (set(), set()))
        group[0].add(s)
        group[1].add(r)
    ids = {}
    for i, (group_segments, group_roads) in members.items():
        key = "|".join(sorted(str(s) for s in group_segments))
        key += "||" + "|".join(sorted(str(r) for r in group_roads))
        ids[i] = hashlib.sha256(key.encode()).hexdigest()[:8]
    return [ids[i] for i in label]


def _with_groups(pairs: pd.DataFrame, rows: np.ndarray, groups: list[str]) -> pd.DataFrame:
    """The chosen rows with their group, one group after another in order of first link."""
    first = {g: i for i, g in reversed(list(enumerate(groups)))}
    order = sorted(range(len(groups)), key=lambda i: first[groups[i]])
    chosen = pairs.iloc[rows[order]].copy()
    chosen["group"] = pd.Series([groups[i] for i in order], index=chosen.index, dtype=object)
    return chosen
