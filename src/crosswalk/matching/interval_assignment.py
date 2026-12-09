"""Pick links by interval assignment: each stretch of road gets its best link.

An alternative to ``optimizer.optimize_matches_with_grouping``, used when
``settings.link_assignment`` is ``"interval"``. Rules:

1. Candidates have a confidence of at least 0.5 and aren't junction slivers.
2. Dropped: an overlap that exists only because both networks show the same
   junction a few metres apart (rule MI-3).
3. Dropped: a foot or cycle way for a street that also has a road candidate on
   the same stretch. If the target's class is unknown, the road must be about as
   likely.
4. Two links compete when they cover the same stretch of one target line, unless
   they are two one-way lines in opposite directions on either side of it (one
   centreline for two carriageways, rule MI-2). Links of different target lines
   never compete: parallel target lines may all link to one reference line.
5. Among competing links, keep the set with the largest sum of aligned metres
   times confidence above 0.5. Solved exactly for each connected group.
6. Dropped: a chosen link that covers under 10 m of a reference line, when a
   longer chosen link covers the same stretch (and they share less than half of
   the longer one). These are mostly stubs in junctions. Rule 5 then runs again
   without them, so their target lines can get another link.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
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

# A target line that covers less of a reference line than this is a short piece.
SHORT_PIECE_MAX_M = 10.0

# Rule MI-3: the same junction drawn in two places.
JUNCTION_OVERLAP_MAX_M = 10.0
JUNCTION_OVERLAP_MAX_FRACTION = 0.5
JUNCTION_MIN_ARMS = 3
JUNCTION_SNAP_M = 0.6  # line ends this close meet
END_TOLERANCE_M = 1.5  # an overlap this close to a line's end reaches it

# Rule 3 when the target's class doesn't say whether it is a street: how much less
# likely the road may be.
UNKNOWN_CLASS_MARGIN = 0.05
UNKNOWN_CLASSES = frozenset({"", "unknown", "trail"})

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
    missing = [i for i in ids if i not in row_of]
    if missing:
        raise ValueError(f"{len(missing)} candidates aren't in the network, e.g. {missing[0]}")
    row = np.array([row_of[i] for i in ids], dtype=int)
    lines = frame.geometry.to_numpy()
    classes = (
        np.array(
            ["" if pd.isna(c) else str(c).strip().lower() for c in frame[CLASS_COLUMN]],
            dtype=object,
        )
        if CLASS_COLUMN in frame.columns
        else np.full(len(frame), "", dtype=object)
    )
    length = shapely.length(lines)[row]
    spans = np.array(fractions, dtype=float)  # None becomes NaN
    spans = np.where(np.isnan(spans), [0.0, 1.0], spans)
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

    A line that ends at the point is one arm. A line that passes through, or a
    loop that closes there, is two.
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
    one_arm = (to_end <= JUNCTION_SNAP_M * 1.5) & ~shapely.is_closed(streets)[line]
    arms = np.bincount(at, weights=np.where(one_arm, 1, 2), minlength=len(ends))
    return np.unique(shapely.get_coordinates(ends[arms >= JUNCTION_MIN_ARMS]).round(1), axis=0)


def _find_shifted_junctions(ref: _Side, target: _Side, same_way: np.ndarray) -> np.ndarray:
    """Candidates that overlap only because one junction is drawn in two places.

    The overlap reaches one end of each line, so that sliding one line along the
    street would remove it. Both ends are junctions, and each is the other
    network's nearest one.
    """
    short = (np.maximum(ref.overlap, target.overlap) < JUNCTION_OVERLAP_MAX_M) & (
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


def _share_a_stretch(side: _Side) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like ``_pairs_on_one_line``, plus whether they share more than neighbours would."""
    a, b, shared = _pairs_on_one_line(side)
    shorter = np.minimum(side.overlap[a], side.overlap[b])
    return a, b, shared > np.minimum(SHARED_MAX_M, SHARED_MAX_FRACTION * shorter), shared


def _find_sidewalk_fallbacks(ref: _Side, target: _Side, confidence: np.ndarray) -> np.ndarray:
    """Foot and cycle ways offered to a street that has a road on the same stretch."""
    unknown = np.isin(target.classes[target.row], list(UNKNOWN_CLASSES))
    foot = np.isin(ref.classes[ref.row], list(FOOT_BIKE_CLASSES))
    street = ~np.isin(target.classes[target.row], list(FOOT_BIKE_CLASSES))
    found = np.zeros(len(foot), dtype=bool)
    a, b, shared = _pairs_on_one_line(target)
    for way, road in ((a, b), (b, a)):
        hit = foot[way] & street[way] & ~foot[road] & (shared >= 0.5 * target.overlap[way])
        hit &= ~unknown[way] | (confidence[road] >= confidence[way] - UNKNOWN_CLASS_MARGIN)
        found[way[hit]] = True
    return found


def _directions(line: np.ndarray, middle: np.ndarray, reach: np.ndarray) -> np.ndarray:
    ahead = shapely.line_interpolate_point(line, np.minimum(middle + reach, shapely.length(line)))
    behind = shapely.line_interpolate_point(line, np.maximum(middle - reach, 0))
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def _compare_lines(ref: _Side, target: _Side) -> tuple[np.ndarray, np.ndarray]:
    """Whether the lines run the same way, and on which side of the target the reference is."""
    ref_lines, target_lines = ref.lines[ref.row], target.lines[target.row]
    middle = (target.start + target.end) / 2
    reach = np.maximum(target.overlap / 4, 1)
    heading = _directions(target_lines, middle, reach)
    ref_heading = _directions(ref_lines, (ref.start + ref.end) / 2, reach)
    point = shapely.line_interpolate_point(target_lines, middle)
    near = shapely.line_interpolate_point(ref_lines, shapely.line_locate_point(ref_lines, point))
    offset = shapely.get_coordinates(near) - shapely.get_coordinates(point)
    side = np.sign(heading[:, 0] * offset[:, 1] - heading[:, 1] * offset[:, 0])
    return (heading * ref_heading).sum(axis=1) >= 0, side


def _find_conflicts(ref: _Side, target: _Side) -> np.ndarray:
    """Pairs of candidates that can't both be links."""
    same_way, side = _compare_lines(ref, target)
    travel = ref.oneway * np.where(same_way, 1, -1)
    a, b, compete, _ = _share_a_stretch(target)
    carriageways = (
        (target.oneway[a] == 0)
        & (target.oneway[b] == 0)
        & (travel[a] * travel[b] < 0)
        & (side[a] * side[b] < 0)
    )
    compete &= ~carriageways
    return np.stack([a[compete], b[compete]], axis=1)


def _find_short_pieces(ref: _Side) -> np.ndarray:
    """Pairs of a short piece and a longer link on the same stretch, longest link first."""
    a, b, same_stretch, shared = _share_a_stretch(ref)
    a_is_short = ref.overlap[a] < ref.overlap[b]
    short, longer = np.where(a_is_short, a, b), np.where(a_is_short, b, a)
    hit = same_stretch & (ref.overlap[short] < SHORT_PIECE_MAX_M)
    hit &= shared < 0.5 * ref.overlap[longer]
    pairs = np.stack([short[hit], longer[hit]], axis=1)
    return pairs[np.argsort(-ref.overlap[pairs[:, 1]], kind="stable")]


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
        groups.setdefault(i, []).append(link)
    tagged = []
    for group in groups.values():
        if len(group) == 1:
            tagged += group
            continue
        one_ref = len({link.ref_id for link in group}) == 1
        one_target = len({link.target_id for link in group}) == 1
        kind = MatchType.ONE_TO_N if one_ref else MatchType.N_TO_ONE if one_target else None
        tagged += _create_group_results(group, kind or MatchType.M_TO_N)
    return [replace(link, decision=MatchDecision.MATCH) for link in tagged]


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
    confidence = np.array([link.confidence for link in links])[~shifted]
    fallback = _find_sidewalk_fallbacks(ref, tgt, confidence)
    ref, tgt, confidence = ref.take(~fallback), tgt.take(~fallback), confidence[~fallback]
    kept = np.flatnonzero(~shifted)[~fallback]
    metres = np.minimum(ref.overlap, tgt.overlap).clip(0.5)
    weight = metres * (confidence - MIN_CONFIDENCE + 1e-6)
    chosen = _choose_without_short_pieces(
        weight, _find_conflicts(ref, tgt), _find_short_pieces(ref)
    )
    logger.info(
        f"  Interval assignment: {len(links)} candidates, {shifted.sum()} shifted junctions and "
        f"{fallback.sum()} sidewalk fallbacks dropped, {chosen.sum()} links chosen"
    )
    return _tag_groups([links[i] for i in kept[chosen]])
