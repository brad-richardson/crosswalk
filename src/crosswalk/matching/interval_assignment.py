"""Pick links by interval assignment: each stretch of road gets its best link.

An alternative to ``optimizer.optimize_matches_with_grouping``, used when
``settings.link_assignment`` is ``"interval"``. Rules:

1. Candidates have a confidence of at least 0.5 and aren't junction slivers.
2. Dropped: an overlap that exists only because both networks show the same
   junction a few metres apart (rule MI-3).
3. Dropped: a foot or cycle way for a street that also has a road candidate on
   the same stretch. Otherwise a street that loses its road to another line
   would fall back to the sidewalk.
4. Two links compete when they cover the same stretch of one line, except:
   - two target lines that run along the same stretch of a reference line;
   - two one-way lines in opposite directions, on either side of a line that
     isn't one-way (one centreline for two carriageways, rule MI-2).
5. Among competing links, keep the set with the largest sum of aligned metres
   times confidence above 0.5. Solved exactly for each connected group.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from loguru import logger
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from ..config import CLASS_COLUMN, ONEWAY_LR_COLUMN, SLIVER_FOOT_BIKE_CLASSES
from ..utils.linear_ref import extract_lr_value
from .optimizer import (
    _create_group_results,
    _match_result_rank,
    compute_sliver_candidate_edges,
)
from .types import MatchDecision, MatchResult, MatchType

MIN_CONFIDENCE = 0.5

# Links may share this much of a line without competing: alignments of
# neighbouring segments overlap a little at their common end.
SHARED_MAX_M = 5.0
SHARED_MAX_FRACTION = 0.3

# Rule MI-3: the same junction drawn in two places.
JUNCTION_OVERLAP_MAX_M = 10.0
JUNCTION_OVERLAP_MAX_FRACTION = 0.5
JUNCTION_MIN_ARMS = 3
JUNCTION_SNAP_M = 0.6  # line ends this close meet
END_TOLERANCE_M = 1.5  # an overlap this close to a line's end reaches it

FOOT_BIKE_CLASSES = SLIVER_FOOT_BIKE_CLASSES | {"bridleway"}
NOT_A_STREET = FOOT_BIKE_CLASSES | {"service", "track"}  # these don't make a junction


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

    def take(self, keep: np.ndarray) -> _Side:
        picked = (getattr(self, f)[keep] for f in ("row", "start", "end", "length", "oneway"))
        return _Side(self.lines, self.classes, *picked)


def _make_side(
    frame: gpd.GeoDataFrame, id_column: str, ids: list[Any], fractions: list[tuple]
) -> _Side:
    keys = frame[id_column] if id_column in frame.columns else frame.index
    row_of = dict(zip(keys, range(len(frame)), strict=True))
    row = np.array([row_of[i] for i in ids], dtype=int)
    lines = frame.geometry.to_numpy()
    classes = (
        np.array([str(c).strip().lower() for c in frame[CLASS_COLUMN]], dtype=object)
        if CLASS_COLUMN in frame.columns
        else np.full(len(frame), "", dtype=object)
    )
    length = shapely.length(lines)[row]
    spans = np.array([(0.0 if a is None else a, 1.0 if b is None else b) for a, b in fractions])
    low, high = spans.min(axis=1), spans.max(axis=1)
    oneway = np.zeros(len(row), dtype=int)
    if ONEWAY_LR_COLUMN in frame.columns:
        values = frame[ONEWAY_LR_COLUMN].to_numpy()
        sign = {"forward": 1, "backward": -1}
        oneway = np.array(
            [sign.get(extract_lr_value(values[r], a, b), 0) for r, a, b in zip(row, low, high)]
        )
    return _Side(lines, classes, row, low * length, high * length, length, oneway)


def _line_ends(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return shapely.get_point(lines, 0), shapely.get_point(lines, -1)


def _find_junctions(side: _Side) -> np.ndarray:
    """Coordinates of street ends where at least three street arms meet.

    A line that ends at the point is one arm, a line that passes through is two.
    """
    streets = side.lines[~np.isin(side.classes, list(NOT_A_STREET))]
    if len(streets) == 0:
        return np.empty((0, 2))
    first, last = _line_ends(streets)
    ends = np.r_[first, last]
    at, line = shapely.STRtree(streets).query(ends, predicate="dwithin", distance=JUNCTION_SNAP_M)
    to_end = np.minimum(
        shapely.distance(ends[at], first[line]), shapely.distance(ends[at], last[line])
    )
    arms = np.bincount(
        at, weights=np.where(to_end <= JUNCTION_SNAP_M * 1.5, 1, 2), minlength=len(ends)
    )
    return np.unique(shapely.get_coordinates(ends[arms >= JUNCTION_MIN_ARMS]).round(1), axis=0)


def _find_shifted_junctions(ref: _Side, target: _Side, same_way: np.ndarray) -> np.ndarray:
    """Candidates that overlap only because one junction is drawn in two places.

    The overlap reaches one end of each line, so that sliding one line along the
    street would remove it. Both ends are junctions, and each is the other
    network's nearest one.
    """
    short = (np.minimum(ref.overlap, target.overlap) < JUNCTION_OVERLAP_MAX_M) & (
        np.maximum(ref.fraction, target.fraction) < JUNCTION_OVERLAP_MAX_FRACTION
    )
    at_start, at_end = (
        {"ref": ref.start <= END_TOLERANCE_M, "target": target.start <= END_TOLERANCE_M},
        {
            "ref": ref.end >= ref.length - END_TOLERANCE_M,
            "target": target.end >= target.length - END_TOLERANCE_M,
        },
    )
    one_end = (at_start["ref"] != at_end["ref"]) & (at_start["target"] != at_end["target"])
    opposite = (at_end["ref"] != at_end["target"]) == same_way
    found = short & one_end & opposite
    ref_junctions, target_junctions = _find_junctions(ref), _find_junctions(target)
    if not found.any() or len(ref_junctions) == 0 or len(target_junctions) == 0:
        return np.zeros(len(found), dtype=bool)

    def end_points(side: _Side, last: np.ndarray) -> np.ndarray:
        lines = side.lines[side.row]
        return shapely.get_coordinates(shapely.get_point(lines, np.where(last, -1, 0)))

    ref_end, target_end = end_points(ref, at_end["ref"]), end_points(target, at_end["target"])
    gap = np.hypot(*(ref_end - target_end).T)
    in_ref, in_target = cKDTree(ref_junctions), cKDTree(target_junctions)
    slack = JUNCTION_SNAP_M + 0.1  # junction coordinates are rounded
    return (
        found
        & (in_ref.query(ref_end)[0] <= slack)
        & (in_target.query(target_end)[0] <= slack)
        & (in_ref.query(target_end)[0] >= gap - slack)
        & (in_target.query(ref_end)[0] >= gap - slack)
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


def _find_sidewalk_fallbacks(ref: _Side, target: _Side) -> np.ndarray:
    """Foot and cycle ways offered to a street that has a road on the same stretch."""
    foot = np.isin(ref.classes[ref.row], list(FOOT_BIKE_CLASSES))
    street = ~np.isin(target.classes[target.row], list(FOOT_BIKE_CLASSES))
    found = np.zeros(len(foot), dtype=bool)
    a, b, shared = _pairs_on_one_line(target)
    for way, road in ((a, b), (b, a)):
        hit = foot[way] & street[way] & ~foot[road] & (shared >= 0.5 * target.overlap[way])
        found[way[hit]] = True
    return found


def _directions(line: np.ndarray, middle: np.ndarray, reach: np.ndarray) -> np.ndarray:
    ahead = shapely.line_interpolate_point(line, np.minimum(middle + reach, shapely.length(line)))
    behind = shapely.line_interpolate_point(line, np.maximum(middle - reach, 0))
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def _compare_lines(ref: _Side, target: _Side) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Whether the lines run the same way, and on which side of each the other is."""
    lines = {"ref": ref.lines[ref.row], "target": target.lines[target.row]}
    middle = {"ref": (ref.start + ref.end) / 2, "target": (target.start + target.end) / 2}
    reach = np.maximum(target.overlap / 4, 1)
    heading = {k: _directions(lines[k], middle[k], reach) for k in lines}

    def side_of(line: str, other: str) -> np.ndarray:
        point = shapely.line_interpolate_point(lines[line], middle[line])
        near = shapely.line_interpolate_point(
            lines[other], shapely.line_locate_point(lines[other], point)
        )
        offset = shapely.get_coordinates(near) - shapely.get_coordinates(point)
        return np.sign(_cross(heading[line], offset))

    along = (heading["ref"] * heading["target"]).sum(axis=1) >= 0
    return along, side_of("ref", "target"), side_of("target", "ref")


def _find_conflicts(ref: _Side, target: _Side) -> np.ndarray:
    """Pairs of candidates that can't both be links."""
    same_way, side_of_ref, side_of_target = _compare_lines(ref, target)
    direction = np.where(same_way, 1, -1)
    found = []
    for line, other, side in ((ref, target, side_of_ref), (target, ref, side_of_target)):
        a, b, shared = _pairs_on_one_line(line)
        shorter = np.minimum(line.overlap[a], line.overlap[b])
        compete = shared > np.minimum(SHARED_MAX_M, SHARED_MAX_FRACTION * shorter)
        travel = other.oneway * direction
        carriageways = (
            (line.oneway[a] == 0)
            & (line.oneway[b] == 0)
            & (travel[a] * travel[b] < 0)
            & (side[a] * side[b] < 0)
        )
        compete &= ~carriageways
        if line is ref:  # target lines side by side along the same stretch all link
            compete &= shared < 0.5 * np.maximum(line.overlap[a], line.overlap[b])
        found.append(np.stack([a[compete], b[compete]], axis=1))
    return np.unique(np.concatenate(found), axis=0)


def _choose(weight: np.ndarray, conflicts: np.ndarray) -> np.ndarray:
    """Return the conflict-free set with the largest total weight."""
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
            raise RuntimeError(f"Link assignment failed for {len(nodes)} links: {solution.message}")
        chosen[nodes] = solution.x > 0.5
    return chosen


def _tag_groups(links: list[MatchResult]) -> list[MatchResult]:
    """Give links that share a line the same group, as the grouping optimizer does."""
    refs = {r: i for i, r in enumerate(dict.fromkeys(link.ref_id for link in links))}
    targets = {t: i for i, t in enumerate(dict.fromkeys(link.target_id for link in links))}
    a = [refs[link.ref_id] for link in links]
    b = [len(refs) + targets[link.target_id] for link in links]
    size = len(refs) + len(targets)
    graph = coo_matrix((np.ones(len(links)), (a, b)), shape=(size, size))
    label = connected_components(graph, directed=False)[1][a]
    groups: dict[int, list[MatchResult]] = {}
    for i, link in zip(label, links, strict=True):
        groups.setdefault(i, []).append(replace(link, decision=MatchDecision.MATCH))
    tagged = []
    for group in groups.values():
        if len(group) == 1:
            tagged += group
            continue
        one_ref = len({link.ref_id for link in group}) == 1
        one_target = len({link.target_id for link in group}) == 1
        kind = MatchType.ONE_TO_N if one_ref else MatchType.N_TO_ONE if one_target else None
        tagged += _create_group_results(group, kind or MatchType.M_TO_N)
    return tagged


def assign_links_by_interval(
    results: list[MatchResult],
    reference: gpd.GeoDataFrame,
    target: gpd.GeoDataFrame,
    ref_id_column: str = "id",
    target_id_column: str = "local_id",
) -> list[MatchResult]:
    """Pick links so that each stretch of road gets its best one.

    Args:
        results: Scored candidates
        reference: Reference lines, in a metric CRS
        target: Target lines, in the same CRS
        ref_id_column: Column name for reference ids
        target_id_column: Column name for target ids

    Returns:
        The chosen links, all with decision MATCH and tagged with their group
    """
    if reference.crs is not None and reference.crs.is_geographic:
        raise ValueError("Interval assignment needs lines in a metric CRS")
    slivers = compute_sliver_candidate_edges(
        results, reference, target, ref_id_column, target_id_column
    )
    best: dict[tuple[Any, Any], MatchResult] = {}
    for result in results:
        pair = (result.ref_id, result.target_id)
        if not result.confidence >= MIN_CONFIDENCE or pair in slivers:  # also drops NaN
            continue
        if pair not in best or _match_result_rank(result) < _match_result_rank(best[pair]):
            best[pair] = result
    links = [best[pair] for pair in sorted(best, key=lambda pair: (str(pair[0]), str(pair[1])))]
    if not links:
        return []

    ref = _make_side(
        reference,
        ref_id_column,
        [link.ref_id for link in links],
        [(link.gers_start_frac, link.gers_end_frac) for link in links],
    )
    tgt = _make_side(
        target,
        target_id_column,
        [link.target_id for link in links],
        [(link.local_start_frac, link.local_end_frac) for link in links],
    )
    shifted = _find_shifted_junctions(ref, tgt, _compare_lines(ref, tgt)[0])
    ref, tgt = ref.take(~shifted), tgt.take(~shifted)
    fallback = _find_sidewalk_fallbacks(ref, tgt)
    ref, tgt = ref.take(~fallback), tgt.take(~fallback)
    kept = np.flatnonzero(~shifted)[~fallback]
    confidence = np.array([links[i].confidence for i in kept])
    metres = np.minimum(ref.overlap, tgt.overlap).clip(0.5)
    chosen = _choose(metres * (confidence - MIN_CONFIDENCE + 1e-6), _find_conflicts(ref, tgt))
    logger.info(
        f"  Interval assignment: {len(links)} candidates, {shifted.sum()} shifted junctions and "
        f"{fallback.sum()} sidewalk fallbacks dropped, {chosen.sum()} links chosen"
    )
    return _tag_groups([links[i] for i in kept[chosen]])
