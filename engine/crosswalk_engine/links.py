# SPDX-License-Identifier: MIT
"""Pick links from scored pairs, so that each stretch of road gets its best segment.

``scoring.score_pairs`` judges each pair on its own. Where several segments match the same
stretch of a road, or a match is only a piece of a junction, the choice depends on the
other pairs nearby, so it needs every candidate of an area at once. Rules, in order:

0. Dropped: a pair whose ``physical_conflict`` is true (stacked ways: a viaduct over a
   street, a passage under a sidewalk), whatever its probability, unless the caller passes
   ``allow_physical_conflict=True``.
1. A pair is used once, in its row with the highest probability, and only if that
   probability is at least ``min_probability`` and the pair isn't a junction sliver: under
   half of both lines (a tenth when both are foot or cycle ways) and under 5 m of either.
   Rows of one pair with the same probability are ordered by ``start``, ``end``,
   ``base_start``, ``base_end`` (smallest first, missing last), then direction of travel,
   so the row used doesn't depend on the input's order.
2. Dropped: an overlap that exists only because both networks show the same junction a few
   metres apart (under 10 m and under half of both lines, reaching one end of each, where
   three or more streets meet in both networks).
3. Dropped: a foot or cycle way segment for a street that also has a road segment on the
   same stretch. If the road's class is unknown, the road segment must be about as likely.
   In a network of sidewalks (below) no line is a street, so this never applies there.
3b. Dropped, by the kind of network the roads are, which the caller declares
   (``network_kind``, one of ``contract.NETWORK_KINDS``; the default is ``roads``):

   - In a network of ``sidewalks`` (a sidewalk inventory), a segment whose class is known
     and isn't a foot or cycle way's: a sidewalk line never links to the street beside it
     (``sidewalk_network``).
   - In a network of ``roads`` or ``mixed``, for a road whose class isn't a foot or cycle
     way's (a street, or unknown): a segment whose ``base_subclass`` is a sidewalk or
     crossing, whatever its class (``contract.SIDEWALK_SUBCLASSES``; ``sidewalk_segment``),
     and a foot or cycle way segment when an Overture road runs beside the road: at points
     every 3 m along the road's stretch, a road segment within 8 m, parallel within 30
     degrees and alongside the point (not ending before it), at half of them or more
     (``contract.ROADWAY_BESIDE_M`` and the constants with it; ``roadway_beside``). A path
     that a city draws as a street, with no road beside it, is still linked.
   - A network of ``routes`` (walking or cycling routes and lanes, which may be drawn on a
     street) is left to the model: a route line matches what it is drawn on.

   The dropped rows say why (``keep_dropped``), so a caller who wants the street beside a
   sidewalk can find it there.
4. Two links compete when they cover the same stretch of one road, unless they are two
   one-way segments in opposite directions, each at least 2 m to either side of it (one
   centreline for two carriageways), and the road is known to run both ways (an
   ``oneway`` column is given and is neither ``"forward"`` nor ``"backward"`` for it). Links of different roads never
   compete: parallel roads may all link to one segment.
5. Among competing links, keep the set with the largest sum of aligned metres times the
   probability above ``min_probability``. Solved exactly for each connected group. Sets
   within ``contract.RULE_5_TIE_TOLERANCE`` of the largest sum, relative to it, are tied:
   of those, the one kept holds the first candidate in key order (segment id, then road
   id, as text) if any does, then the next, and so on, so rounding well inside the
   tolerance never picks the winner.
6. Dropped: a chosen link that covers under 10 m of a segment, when a longer chosen link
   covers the same stretch of it (and they share less than half of the longer one). These
   are mostly stubs in junctions. Rule 5 then runs again without them, so their roads can
   get another link.

The input is the scoring table, after ``score_pairs`` has filled in its columns:

=====================================  =====================================================
``id``, ``base_id``                    The road and the Overture segment
``geometry``, ``base_geometry``        LineStrings as WKB (bytes or hex), in longitude
                                       and latitude
``class``, ``base_class``              Optional. Overture road classes
``base_subtype``                       Optional. The segment's Overture subtype. A segment
                                       whose subtype is given and isn't ``road`` is never
                                       chosen, nor used to find junctions
``base_subclass``                      Optional. The segment's Overture subclass, read by
                                       rule 3b. Missing means none
``probability``                        From ``score_pairs``. Rows without one are never
                                       chosen
``physical_conflict``                  Optional. From ``score_pairs``: true for stacked
                                       ways, which are never chosen (rule 0). Missing
                                       means no conflict
``start``, ``end``                     The overlap, as fractions of the road's length. A
                                       missing fraction means the line's start or end
``base_start``, ``base_end``           The overlap, as fractions of the segment's length
``oneway``, ``base_oneway``            Optional. ``"forward"`` or ``"backward"`` if the
                                       line is one-way along the overlap, relative to its
                                       own direction; anything else means both ways.
                                       Without ``oneway``, a road isn't known to run both
                                       ways, so it never links to two carriageways
=====================================  =====================================================

The output has the chosen rows, with every input column (named or not, of any type) copied
as it is and the input's index, plus two columns. Links that share a road or a segment,
directly or through other links, form a group. ``group`` identifies the group: the first 16
hex digits (``GROUP_ID_HEX_DIGITS``) of a SHA-256 hash of its segment and road ids, written
without ambiguity by ``group_key``. The same roads and segments give the same ``group`` in
every run, and it changes whenever a road or segment joins or leaves; a link between roads
and segments already in the group changes nothing. It isn't a key for a link: join links on
(``id``, ``base_id``). ``component`` numbers the groups of this call 0, 1, ... and always
tells them apart, even if two hashes collide. Rows come one group after another, in
``component`` order.

With ``keep_dropped``, the output has every input row instead, in input order, and a third
column, ``drop_reason``: missing for a link, otherwise why the row isn't one (``DROP_REASONS``).
``group`` and ``component`` are missing for those rows.

``min_probability`` is the caller's policy, not part of the engine. The default is a
calibrated ``probability`` of 0.5, where the v1.0 test-set read, the stitch gate and the scale
rehearsal were measured; the cross-region numbers use the raw score at 0.5. The 83-feature
model's probabilities aren't on the same scale, so its thresholds don't carry over. To use
another floor, set it from your own labels.
"""

import hashlib
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import pandas as pd
import shapely
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from shapely import LineString

from .contract import (
    DEFAULT_NETWORK_KIND,
    NETWORK_KINDS,
    ROAD_SUBTYPE,
    ROADWAY_BESIDE_M,
    ROADWAY_BESIDE_MAX_ANGLE_DEG,
    ROADWAY_BESIDE_SHARE,
    ROADWAY_BESIDE_STEP_M,
    RULE_5_TIE_TOLERANCE,
    SIDEWALK_SUBCLASSES,
)
from .ids import check_one_line_per_id
from .projection import (
    MAX_AREA_EASTING_M,
    _check_lines,
    _halo_box,
    boxes_near,
    geodesic_lengths,
    line_utm_zones,
    padded_boxes,
    project_to_zone,
)

# ``group`` is this many hex digits of a SHA-256 hash of the group's ids. At 64 bits, a
# billion groups expect fewer than 0.03 pairs sharing an id; at 32 bits it was over 100
# million.
GROUP_ID_HEX_DIGITS = 16

# Rule 1: a junction sliver covers less than this fraction of both lines, and less than
# SLIVER_MAX_M of either.
SLIVER_MAX_FRACTION = 0.5
SLIVER_FOOT_BIKE_MAX_FRACTION = 0.1  # when both lines are foot or cycle ways
SLIVER_MAX_M = 5.0
SLIVER_FOOT_BIKE_CLASSES = frozenset(
    {"footway", "sidewalk", "path", "pedestrian", "steps", "crossing", "cycleway"}
)

# Rule 4: each carriageway is at least this far to its side of the centreline. A road
# drawn on one carriageway is a few decimetres off it, which says nothing about its side.
CARRIAGEWAY_MIN_OFFSET_M = 2.0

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
# The two drawings of a junction are at most this far apart. It bounds how far from a
# candidate's line ends rule 2 looks for junctions, so a tile that has every line within
# ``RULE_2_REACH_M`` of its candidates' lines finds the junctions one call would: a junction
# there depends only on the lines within JUNCTION_SNAP_M of it.
JUNCTION_GAP_MAX_M = 100.0
# Rule 5 solves an integer program per set of conflicting candidates; past this many
# seconds (by default) it stops and the call fails, rather than return a choice that may
# not be the best one.
MILP_TIME_LIMIT_S = 600.0
# The junction search asks which lines lie within JUNCTION_SNAP_M of each line end in batches
# of ends that give at most this many answers (one end gives at most one per line).
JUNCTION_HITS_PER_BATCH = 1_000_000
END_TOLERANCE_M = 1.5  # an overlap this close to a line's end reaches it

# Rule 3 when the road's class doesn't say whether it is a street: how much less likely the
# road segment may be.
UNKNOWN_CLASS_MARGIN = 0.05
UNKNOWN_CLASSES = frozenset({"", "unknown", "trail"})

FOOT_BIKE_CLASSES = SLIVER_FOOT_BIKE_CLASSES | {"bridleway"}
NOT_A_STREET = FOOT_BIKE_CLASSES | {"service", "track"}  # these don't make a junction


# Why a row isn't a link (``keep_dropped``), in the order the rules are applied.
DROP_REASONS = {
    "unusable": "a line is missing or unreadable (a NaN or infinite coordinate, where the "
    "pair has a probability), the segment isn't a road, or an id is missing or isn't in its "
    "network",
    "no_probability": "the pair has no probability (it couldn't be scored)",
    "physical_conflict": "the two are stacked ways: bridge, tunnel or level disagree over "
    "most of the overlap (rule 0)",
    "below_floor": "the probability is under min_probability",
    "repeated_pair": "another row of the same pair is more likely (rule 1)",
    "sliver": "the overlap is a junction sliver (rule 1)",
    "shifted_junction": "the overlap is one junction drawn in two places (rule 2)",
    "sidewalk": "a foot or cycle way beside a street that has a road segment (rule 3)",
    "sidewalk_network": "the road is in a network declared as sidewalks and the segment "
    "is a street (rule 3b)",
    "sidewalk_segment": "the segment is an Overture sidewalk or crossing and the road isn't "
    "a foot or cycle way (rule 3b)",
    "roadway_beside": "the segment is a foot or cycle way, the road isn't, and an Overture "
    "road runs beside the road (rule 3b)",
    "conflict": "a better link has this stretch of the road (rules 4 and 5)",
    "short_piece": "a short piece of a segment that a longer link covers (rule 6)",
}


@dataclass(frozen=True)
class Network:
    """Every line of one network in an area, in metres.

    Junctions are found among these lines, so include the lines that have no candidate.
    Give each id once: if an id appears twice, ``pick_links_in_metres`` uses its last line.
    (``pick_links`` builds these from WKB and refuses an id with two different lines.)

    ``junctions`` replaces that search where the network's topology is already known: the
    x and y (an array of shape (n, 2), in the lines' metres) of every point where at least
    three street arms meet (``find_junctions`` says what counts). Junctions are only looked
    for near the candidates' ends, so those within a few hundred metres of them are enough.

    ``lengths`` gives each line's length as every call measures it, so that calls in
    different projections (tiles) place a fraction of a line at the same metre.
    """

    ids: Sequence[Any]
    lines: Sequence[LineString | None]
    classes: Sequence[str | None] | None = None
    junctions: np.ndarray | None = None
    # Each line's length in metres, measured the same way in every call (``pick_links``
    # gives the geodesic length): positions along a line are its fractions of this.
    # Without it, the lines' own (projected) lengths.
    lengths: Sequence[float] | None = None


@dataclass(frozen=True)
class _Frames:
    """The projections each pair is measured in (``pick_links``).

    The UTM zone of each pair's road, and the networks projected to each zone.
    """

    zone: np.ndarray  # one per pair
    networks: dict[int, tuple[Network, Network]]  # zone -> (roads, segments)


def pick_links(
    pairs: pd.DataFrame,
    min_probability: float = 0.5,
    roads: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
    *,
    road_junctions: pd.DataFrame | None = None,
    segment_junctions: pd.DataFrame | None = None,
    keep_dropped: bool = False,
    allow_physical_conflict: bool = False,
    network_kind: str = DEFAULT_NETWORK_KIND,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> pd.DataFrame:
    """Pick the links among scored pairs of one area.

    Rules 2 and 4 work on the lines' shapes in metres: each pair is measured with the lines
    projected to the UTM zone of its road's first point (``projection.line_utm_zones``),
    which depends on the pair alone, so a call over a whole area and one over a tile of it
    measure a pair alike, and a call may span many zones. A pair that may be a link (at or
    above the floor) whose road or segment reaches more than 1,000 km east or west of that
    zone's central meridian is refused. A zone gets only the lines near the pairs measured
    in it. A line with a NaN or infinite coordinate is never linked, and a line without an
    id makes no junction.
    Positions along a line are its fractions of its length on the WGS84 ellipsoid
    (``projection.geodesic_lengths``), the same in every projection.

    Junctions (rule 2) are found among the networks' lines. By default those are the lines
    in ``pairs``, so pass every candidate pair of the area, not only the likely ones. A
    street without any candidate is missing from the junctions, which mostly means rule 2
    finds fewer shifted junctions and keeps more doubtful links; it can also make a farther
    junction look like the nearest one. Pass ``roads`` and ``segments`` to use every line,
    or, where the networks' topology is known, their junctions.

    Args:
        pairs: Scored pairs, as described in the module docstring.
        min_probability: The lowest probability a link may have.
        roads: Optional. Every road of the area: ``id``, ``geometry`` (WKB in longitude and
            latitude) and optionally ``class`` (without it, the classes in ``pairs`` are
            used). Pairs whose road isn't here are never chosen, but at least one must be.
            Ids must be of the same type as in ``pairs``.
        segments: Optional. Every segment of the area, with the same columns and optionally
            ``subtype``: segments whose subtype is given and isn't ``road`` are left out.
        road_junctions: Optional. The roads' junctions, instead of finding them among the
            lines: a ``geometry`` column of points as WKB in longitude and latitude, one per
            point where at least three street arms meet (``find_junctions`` says what
            counts). Given the junctions that would be found, the links are the same.
            Points more than ``JUNCTION_REACH_M`` (1 km) outside the lines' area are
            ignored, so a table for a wider area will do.
        segment_junctions: Optional. The segments' junctions, likewise. Overture's
            connectors where three or more street segments end or pass are these.
        keep_dropped: Return every row, with ``drop_reason`` (module docstring).
        allow_physical_conflict: Let stacked ways (``physical_conflict``) be linked like
            any other pair, instead of dropping them (rule 0).
        network_kind: What the roads' network holds, as the caller knows it (rule 3b):
            ``roads`` (the default), ``sidewalks`` (a sidewalk inventory), ``routes``
            (walking or cycling routes and lanes, which may be drawn on a street) or
            ``mixed`` (``contract.NETWORK_KINDS``).
        milp_time_limit_s: The most seconds rule 5 may spend on one set of conflicting
            candidates (``MILP_TIME_LIMIT_S``, 600, by default); None for no limit. Past it
            the call raises a RuntimeError naming the set, rather than return a choice that
            may not be the best.

    Returns:
        The chosen rows, with ``group`` and ``component`` columns; with ``keep_dropped``,
        every row, with ``drop_reason`` too.

    Raises:
        ValueError: If ``network_kind`` isn't one of ``contract.NETWORK_KINDS``, a column
            is missing or already taken by the output, a geometry isn't
            WKB, a coordinate isn't a longitude and latitude in degrees, a pair's line
            reaches over 1,000 km from its zone's central meridian, one id has two
            different lines (in ``pairs``, in a network, or between the two) or two
            different classes, or ``pairs`` isn't empty but none of its ids is in ``roads``
            or ``segments``.
    """
    check_network_kind(network_kind)

    def pick(
        usable: pd.DataFrame, road_network: Network, segment_network: Network, frames
    ):
        return _pick_in_metres(
            usable,
            road_network,
            segment_network,
            min_probability,
            keep_dropped,
            allow_physical_conflict,
            milp_time_limit_s,
            frames,
            network_kind,
        )

    return _in_degrees(
        pairs,
        roads,
        segments,
        road_junctions,
        segment_junctions,
        keep_dropped,
        min_probability,
        pick,
    )


def screen_links(
    pairs: pd.DataFrame,
    min_probability: float = 0.5,
    roads: pd.DataFrame | None = None,
    segments: pd.DataFrame | None = None,
    *,
    road_junctions: pd.DataFrame | None = None,
    segment_junctions: pd.DataFrame | None = None,
    allow_physical_conflict: bool = False,
    network_kind: str = DEFAULT_NETWORK_KIND,
) -> pd.DataFrame:
    """The first half of ``pick_links``: rules 0 to 3b. ``decide_links`` does the rest.

    Rules 0 to 3b read one pair or one road at a time with the lines around it.

    Takes what ``pick_links`` does. Returns every row, as ``pick_links(...,
    keep_dropped=True)`` does, but with ``drop_reason`` missing for every **candidate**: a
    row that rules 0 to 3b keep, which rules 4 to 6 may still drop. Candidates carry what
    those rules read of them in the ``MEASURED_COLUMNS``, so ``decide_links`` needs neither
    the lines nor the projection. ``group`` and ``component`` are missing.

    Rules 4 to 6 compare candidates that share a road or a segment, so any set of
    candidates closed under sharing one (a connected component of roads and segments
    joined by candidates) can be decided apart from the rest. A tile screens the rows of
    the roads it owns, and the candidates of all tiles are decided together.
    """
    check_network_kind(network_kind)

    def screen(
        usable: pd.DataFrame, road_network: Network, segment_network: Network, frames
    ):
        _check_columns(
            usable, [c for c in PAIR_COLUMNS if "geometry" not in c], "pairs"
        )
        reasons, candidates, measured = _screen(
            usable,
            road_network,
            segment_network,
            min_probability,
            allow_physical_conflict,
            frames,
            network_kind,
        )
        every = _output(
            usable, np.empty(0, dtype=int), np.empty(0, dtype=int), [], reasons
        )
        for name, field in zip(MEASURED_COLUMNS, fields(_Measured), strict=True):
            column = np.full(len(usable), np.nan)
            column[candidates] = getattr(measured, field.name)
            every[name] = column
        return every

    taken = [name for name in MEASURED_COLUMNS if name in pairs.columns]
    if taken:
        raise ValueError(f"pairs already has the columns {', '.join(taken)}")
    every = _in_degrees(
        pairs,
        roads,
        segments,
        road_junctions,
        segment_junctions,
        True,
        min_probability,
        screen,
    )
    # Without one usable row, the rows come back without them.
    return every.assign(
        **{c: np.nan for c in MEASURED_COLUMNS if c not in every.columns}
    )


def decide_links(
    screened: pd.DataFrame,
    min_probability: float = 0.5,
    *,
    keep_dropped: bool = False,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> pd.DataFrame:
    """The second half of ``pick_links``: rules 4 to 6 over ``screen_links``' candidates.

    Args:
        screened: Rows as ``screen_links`` returns them, from one call or several (tiles),
            with their ``MEASURED_COLUMNS``. Every candidate that shares a road or a segment
            with one given must be given too; then each candidate gets the answer that one
            ``pick_links`` call over all of them would give.
        min_probability: As given to ``screen_links``.
        keep_dropped: Return every row, with ``drop_reason``, as ``pick_links`` does.
        milp_time_limit_s: As for ``pick_links``.

    Returns:
        What ``pick_links`` returns for these rows, in their order: the links, or with
        ``keep_dropped`` every row, with ``group`` and ``component`` (numbered in order of
        the first link, as ``regroup`` numbers them).
    """
    missing = [
        c
        for c in ("id", "base_id", DROPPED_COLUMN, *MEASURED_COLUMNS)
        if c not in screened
    ]
    if missing:
        raise ValueError(f"screened is missing the columns {', '.join(missing)}")
    reasons = screened[DROPPED_COLUMN].to_numpy(dtype=object, na_value=None).copy()
    road_ids = screened["id"].to_numpy(dtype=object)
    segment_ids = screened["base_id"].to_numpy(dtype=object)
    candidates = _in_key_order(np.flatnonzero(pd.isna(reasons)), segment_ids, road_ids)
    values = [
        screened[name].to_numpy(dtype=float, na_value=np.nan)[candidates]
        for name in MEASURED_COLUMNS
    ]
    measured = _Measured(*values)
    measured = replace(
        measured,
        same_way=measured.same_way > 0.5,
        road_travel=measured.road_travel.astype(int),
        segment_travel=measured.segment_travel.astype(int),
    )
    reasons[candidates] = _decide(
        segment_ids[candidates],
        road_ids[candidates],
        measured,
        min_probability,
        "oneway" in screened,
        milp_time_limit_s,
    )
    linked = candidates[pd.isna(reasons[candidates])]
    order = _in_key_order(linked, segment_ids, road_ids)
    components = _components(segment_ids[order], road_ids[order])
    groups = _group_ids(segment_ids[order], road_ids[order], components)
    rows = screened.drop(
        columns=[*MEASURED_COLUMNS, *OUTPUT_COLUMNS, DROPPED_COLUMN], errors="ignore"
    )
    return _output(rows, order, components, groups, reasons if keep_dropped else None)


def read_inputs(
    pairs: pd.DataFrame,
    roads: pd.DataFrame | None,
    segments: pd.DataFrame | None,
    road_junctions: pd.DataFrame | None,
    segment_junctions: pd.DataFrame | None,
    keep_dropped: bool,
):
    """Check and read ``pick_links``' inputs.

    Gives the pairs' own lines (roads, segments), each network's (ids, lines, classes) as
    ``_first_lines`` gives them, with None for lines that have NaN or infinite coordinates,
    and the junction tables' points. Every error about the inputs comes from here, in one
    order, so the tiled pickers check with it too.
    """
    _check_columns(pairs, PAIR_COLUMNS, "pairs")
    _check_output_columns(pairs, keep_dropped)
    for name, table in (("roads", roads), ("segments", segments)):
        if table is not None:
            _check_columns(table, NETWORK_COLUMNS, name)
    for name, table in (
        ("road_junctions", road_junctions),
        ("segment_junctions", segment_junctions),
    ):
        if table is not None:
            _check_columns(table, ("geometry",), name)
    own = [_read_lines(pairs["geometry"]), _read_lines(pairs["base_geometry"])]
    if "base_subtype" in pairs:
        own[1][_is_other_subtype(pairs["base_subtype"])] = None
    sides = []
    for prefix, lines, table, name in (
        ("", own[0], roads, "roads"),
        ("base_", own[1], segments, "segments"),
    ):
        pair_ids = pairs[f"{prefix}id"]
        pair_classes = pairs.get(f"{prefix}class")
        check_one_line_per_id(pair_ids, lines, "pairs")
        if table is None:
            ids, classes = pair_ids, pair_classes
        else:
            ids, table_lines = table["id"], _read_lines(table["geometry"])
            check_one_line_per_id(ids, table_lines, name)
            _check_ids_found(pair_ids, ids, name)
            check_one_line_per_id(
                pd.concat([ids, pair_ids], ignore_index=True),
                np.concatenate([table_lines, lines]),
                f"pairs and {name}",
            )
            classes = table.get("class")
            if classes is None and pair_classes is not None:
                classes = _classes_of(ids, pair_ids, pair_classes)
            if prefix and "subtype" in table:
                table_lines[_is_other_subtype(table["subtype"])] = None
            lines = table_lines
        sides.append(_first_lines(ids, lines, classes))
    given = [
        (i, t)
        for i, t in enumerate((road_junctions, segment_junctions))
        if t is not None
    ]
    points = [(side, _check_lines(_read_points(t["geometry"]))) for side, t in given]
    sides = [(ids, _check_lines(lines), classes) for ids, lines, classes in sides]
    return own, sides, points


def _in_degrees(
    pairs: pd.DataFrame,
    roads: pd.DataFrame | None,
    segments: pd.DataFrame | None,
    road_junctions: pd.DataFrame | None,
    segment_junctions: pd.DataFrame | None,
    keep_dropped: bool,
    min_probability: float,
    in_metres,
) -> pd.DataFrame:
    """Read and project the lines, then call ``in_metres``.

    The call is ``in_metres(usable_pairs, roads, segments, frames)``; with
    ``keep_dropped``, the unusable rows are added back in input order.
    """
    own, sides, points = read_inputs(
        pairs, roads, segments, road_junctions, segment_junctions, keep_dropped
    )
    # Lengths on the ellipsoid, not in a projection: every call (tile) must agree on them.
    road_network, segment_network = (
        Network(ids, checked, classes, None, geodesic_lengths(checked))
        for ids, checked, classes in sides
    )
    usable = ~shapely.is_missing(own[0]) & ~shapely.is_missing(own[1])
    # A missing id (None or NaN) names no line. Drop it here: pandas 2's isin matches None
    # to None, and NaN never equals itself in the networks' lookup.
    for column, network in (("id", road_network), ("base_id", segment_network)):
        usable &= (
            pairs[column].notna().to_numpy()
            & pairs[column].isin(network.ids).to_numpy()
        )
    # A line with a NaN or infinite coordinate (``_check_lines`` dropped it) can't be
    # measured. Its pairs are never links: without a probability, as score_pairs gives them,
    # they read no_probability (below); with one, unusable.
    road_rows = _rows_of(road_network.ids, pairs["id"])
    segment_rows = _rows_of(segment_network.ids, pairs["base_id"])
    finite = _has_line(road_network, road_rows) & _has_line(
        segment_network, segment_rows
    )
    probability = _numbers(pairs, "probability")
    usable &= finite | np.isnan(probability)
    # Only a pair that rules 0 to 3b may keep is measured in a zone (``_measuring_frames``).
    with np.errstate(invalid="ignore"):
        measured = (usable & finite & (probability >= min_probability))[usable]
    frames = _measuring_frames(
        road_rows[usable],
        segment_rows[usable],
        measured,
        road_network,
        segment_network,
        points,
    )
    picked = in_metres(pairs[usable], road_network, segment_network, frames)
    if not keep_dropped:
        return picked
    unusable = pairs[~usable].assign(
        group=None, component=pd.NA, drop_reason="unusable"
    )
    unusable = unusable.astype(
        {"group": object, "component": "Int64", "drop_reason": object}
    )
    if not len(unusable):
        return picked
    if not len(picked):
        return unusable
    order = np.argsort(
        np.r_[np.flatnonzero(usable), np.flatnonzero(~usable)], kind="stable"
    )
    return pd.concat([picked, unusable]).iloc[order]


def _rows_of(ids: Sequence[Any], wanted: pd.Series) -> np.ndarray:
    """Each wanted id's position in ``ids`` (unique but for None), or -1."""
    rows = pd.Series(np.arange(len(ids)), index=pd.Index(ids, dtype=object))
    rows = rows[rows.index.notna()]
    found = rows.reindex(wanted.to_numpy(dtype=object))
    return found.fillna(-1).to_numpy(dtype=np.int64)


def _has_line(network: Network, rows: np.ndarray) -> np.ndarray:
    """Whether each row (-1 for none) has a line in the network."""
    lines = np.asarray(network.lines, dtype=object)
    found = np.zeros(len(rows), dtype=bool)
    known = rows >= 0
    found[known] = ~shapely.is_missing(lines[rows[known]])
    return found


def _measuring_frames(
    road_of: np.ndarray,
    segment_of: np.ndarray,
    measured: np.ndarray,
    roads: Network,
    segments: Network,
    points: list[tuple[int, np.ndarray]],
) -> _Frames:
    """Each measured pair's zone, and the networks and junction points in each zone.

    A pair's zone is its road's (``projection.line_utm_zones``, as scoring chooses one; 0
    for the others). The junction points are ``points``: (0 for roads, 1 for segments,
    longitude/latitude points). ``road_of`` and ``segment_of`` give each pair's lines'
    positions in the networks.

    A pair is measured in a projection that depends on its road alone, so every call that
    has the lines around it, one over a whole area or one of its tiles, measures it alike.
    Every pair of one road shares the zone, as rules 3 and 4 compare them.

    A zone gets only the lines and points near the lines measured in it: those whose boxes
    (``projection.padded_boxes``) come within ``RULE_2_REACH_M`` of their boxes, as a tile
    gets those within its halo. The rest can't change a link, and a zone may draw a line
    far from it in the wrong place: one 180 degrees from its central meridian that crosses
    the equator runs 40,000 km across it.

    Raises:
        ValueError: If a measured pair's road or segment reaches farther than 1,000 km
            (``projection.MAX_AREA_EASTING_M``) east or west of its zone's central
            meridian, where UTM stretches lengths by 1.2%.
    """
    road_lines = np.asarray(roads.lines, dtype=object)
    segment_lines = np.asarray(segments.lines, dtype=object)
    zone = np.zeros(len(measured), dtype=int)
    zone[measured] = line_utm_zones(road_lines[road_of[measured]])
    boxes = [padded_boxes(road_lines), padded_boxes(segment_lines)]
    networks = {}
    for z in np.unique(zone[measured]).tolist():
        here = measured & (zone == z)
        reach = _halo_box(
            np.r_[boxes[0][road_of[here]], boxes[1][segment_of[here]]], RULE_2_REACH_M
        )
        projected = []
        for kind, network, lines, box, rows in (
            ("road", roads, road_lines, boxes[0], road_of[here]),
            ("segment", segments, segment_lines, boxes[1], segment_of[here]),
        ):
            near = np.flatnonzero(boxes_near(box, reach))
            found = np.full(len(lines), None, dtype=object)
            reach_m = np.full(len(lines), np.nan)
            found[near], reach_m[near] = project_to_zone(lines[near], z)
            worst = rows[np.argmax(reach_m[rows])]
            if not reach_m[worst] <= MAX_AREA_EASTING_M:
                raise ValueError(
                    f"{kind} {network.ids[worst]!r} reaches {reach_m[worst] / 1000:,.0f} km east "
                    f"or west of the central meridian of UTM zone {abs(z)}{'S' if z < 0 else 'N'}, "
                    "where its pairs are measured (their road's first point is in it): more "
                    "than 1,000 km. Split it into shorter lines"
                )
            projected.append(found)
        junctions: list[np.ndarray | None] = [None, None]
        near_area = _near_area(*projected)
        for side, found in points:
            found = found[boxes_near(_point_boxes(found), reach)]
            found, _ = project_to_zone(found, z)
            xy = shapely.get_coordinates(found[~shapely.is_missing(found)])
            junctions[side] = xy[near_area(xy)]
        networks[z] = tuple(
            Network(network.ids, lines, network.classes, found, network.lengths)
            for network, lines, found in zip(
                (roads, segments), projected, junctions, strict=True
            )
        )
    return _Frames(zone, networks)


def _point_boxes(points: np.ndarray) -> np.ndarray:
    """Each point's box (x, y, x, y), NaN for a missing one."""
    boxes = np.full((len(points), 4), np.nan)
    known = ~shapely.is_missing(points)
    xy = shapely.get_coordinates(points[known])
    boxes[known] = np.c_[xy, xy]
    return boxes


# Junctions farther than this from every line's box can't be the nearest to a line's end.
JUNCTION_REACH_M = 1_000.0

# How far from a candidate's lines rule 2 can look: junctions up to JUNCTION_GAP_MAX_M from
# a line end, made by lines within JUNCTION_SNAP_M of them, coordinates rounded to 0.1 m;
# with 2% to spare, since a pair's zone stretches metres by up to 1.2% within the 1,000 km
# its lines may reach (``_measuring_frames``). A tile's halo must reach this far.
RULE_2_REACH_M = (JUNCTION_GAP_MAX_M + JUNCTION_SNAP_M + 0.1) * 1.02


def _near_area(*networks: np.ndarray):
    """A test for points within ``JUNCTION_REACH_M`` of the lines' bounding box.

    Rule 2 compares a line's end with the nearest junction, and only within metres of it,
    so dropping farther junctions changes nothing; it keeps a table of a wider area usable.
    """
    lines = np.concatenate(networks)
    lines = lines[~shapely.is_missing(lines)]
    if not len(lines):
        return lambda xy: np.zeros(len(xy), dtype=bool)
    x0, y0, x1, y1 = shapely.total_bounds(lines)

    def near(xy: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            return (
                (xy[:, 0] >= x0 - JUNCTION_REACH_M)
                & (xy[:, 0] <= x1 + JUNCTION_REACH_M)
                & (xy[:, 1] >= y0 - JUNCTION_REACH_M)
                & (xy[:, 1] <= y1 + JUNCTION_REACH_M)
            )

    return near


PAIR_COLUMNS = (
    "id",
    "base_id",
    "geometry",
    "base_geometry",
    "probability",
    "start",
    "end",
    "base_start",
    "base_end",
)
NETWORK_COLUMNS = ("id", "geometry")
OUTPUT_COLUMNS = ("group", "component")
DROPPED_COLUMN = "drop_reason"


def _check_columns(table: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [column for column in required if column not in table.columns]
    if missing:
        raise ValueError(f"{name} is missing the columns {', '.join(missing)}")


def _check_output_columns(pairs: pd.DataFrame, keep_dropped: bool) -> None:
    output = (*OUTPUT_COLUMNS, DROPPED_COLUMN) if keep_dropped else OUTPUT_COLUMNS
    taken = [column for column in output if column in pairs.columns]
    if taken:
        raise ValueError(f"pairs already has the output columns {', '.join(taken)}")


def _is_other_subtype(subtypes: pd.Series) -> np.ndarray:
    """Segments whose subtype is given and isn't a road (see ``contract.ROAD_SUBTYPE``)."""
    return (subtypes.notna() & (subtypes != ROAD_SUBTYPE)).to_numpy(dtype=bool)


def _check_ids_found(pair_ids: pd.Series, ids: pd.Series, name: str) -> None:
    """Refuse a network that has none of the pairs' ids, such as ints for strings."""
    pair_ids = pair_ids[pair_ids.notna()]  # a missing id matches nothing, not even None
    if len(pair_ids) == 0 or pair_ids.isin(ids).any():
        return
    types = sorted(
        {type(i).__name__ for i in pair_ids} | {type(i).__name__ for i in ids}
    )
    raise ValueError(
        f"none of the pairs' ids is in {name}; ids must be equal values of the same type "
        f"(found {', '.join(types)})"
    )


def _classes_of(
    ids: pd.Series, pair_ids: pd.Series, pair_classes: pd.Series
) -> pd.Series:
    """Each id's class given in the pairs (``_class_of_each_id``).

    For a network without a ``class`` column.
    """
    given = _class_of_each_id(pair_ids, pair_classes)
    return pd.Series(ids.to_numpy(dtype=object)).map(given)


def _class_of_each_id(ids: pd.Series, classes: pd.Series) -> pd.Series:
    """Each id's class, the same whatever the rows' order.

    Rows without one (missing or blank) take their id's class from the others. Two
    different classes for one id (after ``_normal_classes``) are a ValueError, as two
    different lines are.
    """
    found = pd.DataFrame(
        {
            "id": ids.to_numpy(dtype=object),
            "class": _normal_classes(classes.to_numpy(dtype=object), len(classes)),
        }
    )
    found = found[(found["class"] != "") & found["id"].notna()].drop_duplicates()
    clash = found[found["id"].duplicated(keep=False)]
    if len(clash):
        first = clash[clash["id"] == clash["id"].iloc[0]]
        raise ValueError(
            f"id {first['id'].iloc[0]!r} has the classes {', '.join(sorted(first['class']))}: "
            "give each id one class"
        )
    return pd.Series(
        found["class"].to_numpy(dtype=object), index=found["id"].to_numpy()
    )


def _first_lines(
    ids: pd.Series, lines: np.ndarray, classes: pd.Series | None
) -> tuple[list[Any], np.ndarray, np.ndarray | None]:
    """Each id's first readable line and its class, and the lines without an id.

    Gives each id's first readable line, and its class (``_class_of_each_id``), and each
    readable line without an id (None or NaN), once per shape, with the id None. A line
    without an id names no pair, so it is never a link, but its ends make junctions like any
    other line's, in every call and tile: the tiles place it by its geometry. Its class is
    its own row's; copies of one shape take the first of their classes in alphabetical
    order (blank last). The rule is arbitrary; it only has to be the same in every call and
    tile, whatever the rows' order.
    """
    ids = pd.Series(ids.to_numpy(dtype=object))
    readable = ~shapely.is_missing(lines)
    named = ids.notna().to_numpy()
    keep = readable & named & ~ids.where(readable & named).duplicated().to_numpy()
    anonymous = np.flatnonzero(readable & ~named)
    shapes = pd.Series(shapely.to_wkb(lines[anonymous]), dtype=object)
    keep[anonymous[~shapes.duplicated().to_numpy()]] = True
    kept_classes = None
    if classes is not None:
        kept_classes = (
            ids[keep].map(_class_of_each_id(ids, classes)).to_numpy(dtype=object)
        )
        if len(anonymous):
            own = _normal_classes(classes.to_numpy(dtype=object), len(classes))[
                anonymous
            ]
            first: dict[bytes, str] = {}
            for shape, kind in zip(shapes, own, strict=True):
                if kind and (
                    shape not in first or not first[shape] or kind < first[shape]
                ):
                    first[shape] = kind
                first.setdefault(shape, "")
            kept_classes[~named[keep]] = [
                first[shape] for shape in shapes.drop_duplicates()
            ]
    kept_ids = [i if n else None for i, n in zip(ids[keep], named[keep], strict=True)]
    return kept_ids, lines[keep], kept_classes


def pick_links_in_metres(
    pairs: pd.DataFrame,
    roads: Network,
    segments: Network,
    min_probability: float = 0.5,
    *,
    keep_dropped: bool = False,
    allow_physical_conflict: bool = False,
    network_kind: str = DEFAULT_NETWORK_KIND,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> pd.DataFrame:
    """Pick links, with the lines already in one metric projection.

    Args:
        pairs: Scored pairs, as for ``pick_links``. Geometry, class and subtype columns are
            ignored: they come from ``roads`` and ``segments``. ``base_subclass`` is read,
            as ``pick_links`` reads it.
        roads: Every road of the area, found by ``id``.
        segments: Every road segment of the area, found by ``base_id``. Leave out rail and
            water segments: nothing here checks the subtype.
        min_probability: The lowest probability a link may have.
        keep_dropped: Return every row, with ``drop_reason`` (module docstring).
        allow_physical_conflict: As for ``pick_links``.
        network_kind: As for ``pick_links``.
        milp_time_limit_s: As for ``pick_links``.

    Returns:
        The chosen rows, with ``group`` and ``component`` columns; with ``keep_dropped``,
        every row, with ``drop_reason`` too.

    A pair whose ``id`` or ``base_id`` is missing (None or NaN) is never chosen
    (``unusable``), even if a network holds a missing id.

    Raises:
        ValueError: If ``network_kind`` isn't one of ``contract.NETWORK_KINDS``, a column is
            missing or already taken by the output, or a pair that could be chosen has an
            id that isn't in its network.
    """
    check_network_kind(network_kind)
    _check_columns(pairs, [c for c in PAIR_COLUMNS if "geometry" not in c], "pairs")
    _check_output_columns(pairs, keep_dropped)
    return _pick_in_metres(
        pairs,
        roads,
        segments,
        min_probability,
        keep_dropped,
        allow_physical_conflict,
        milp_time_limit_s,
        None,
        network_kind,
    )


def _pick_in_metres(
    pairs: pd.DataFrame,
    roads: Network,
    segments: Network,
    min_probability: float,
    keep_dropped: bool,
    allow_physical_conflict: bool,
    milp_time_limit_s: float | None,
    frames: _Frames | None,
    network_kind: str = DEFAULT_NETWORK_KIND,
) -> pd.DataFrame:
    """``pick_links_in_metres``, measuring each pair in its own zone with ``frames``.

    With ``frames``, ``roads`` and ``segments`` give the ids, classes and lengths, and each
    pair is measured in its own zone's networks.
    """
    reasons, candidates, measured = _screen(
        pairs,
        roads,
        segments,
        min_probability,
        allow_physical_conflict,
        frames,
        network_kind,
    )
    road_ids = pairs["id"].to_numpy(dtype=object)[candidates]
    segment_ids = pairs["base_id"].to_numpy(dtype=object)[candidates]
    decided = _decide(
        segment_ids,
        road_ids,
        measured,
        min_probability,
        "oneway" in pairs,
        milp_time_limit_s,
    )
    reasons[candidates] = decided
    linked = pd.isna(decided)
    components = _components(segment_ids[linked], road_ids[linked])
    return _output(
        pairs,
        candidates[linked],
        components,
        _group_ids(segment_ids[linked], road_ids[linked], components),
        reasons if keep_dropped else None,
    )


@dataclass(frozen=True)
class _Measured:
    """What rules 4 to 6 read of each candidate, so they can run without the lines.

    Spans are in metres along each line; ``same_way`` and ``left`` are ``_compare_lines``'
    answers, and the travel directions ``_directions_of_travel``'.
    """

    road_start: np.ndarray
    road_end: np.ndarray
    segment_start: np.ndarray
    segment_end: np.ndarray
    same_way: np.ndarray
    left: np.ndarray
    road_travel: np.ndarray
    segment_travel: np.ndarray
    confidence: np.ndarray

    def take(self, keep: np.ndarray) -> "_Measured":
        return _Measured(*(getattr(self, f.name)[keep] for f in fields(self)))


# The columns ``screen_links`` adds for its candidates, one per field of ``_Measured``.
MEASURED_COLUMNS = tuple(f"__crosswalk_{f.name}" for f in fields(_Measured))


def _screen(
    pairs: pd.DataFrame,
    roads: Network,
    segments: Network,
    min_probability: float,
    allow_physical_conflict: bool,
    frames: _Frames | None = None,
    network_kind: str = DEFAULT_NETWORK_KIND,
) -> tuple[np.ndarray, np.ndarray, _Measured]:
    """Rules 0 to 3b: why each row isn't a candidate, and the candidates.

    Gives why each row isn't a candidate (None if it is), the candidates' positions, sorted
    by segment id then road id as text, and what rules 4 to 6 read of them.

    Each of these rules reads one pair, or the pairs of one road, and the lines and junctions
    around it; rules 4 to 6 compare candidates that share a road or a segment (``_decide``).
    Only ``_compare_lines``, rule 2 and rule 3b's roadway beside work on the lines' shapes:
    with ``frames`` each pair does in its own zone's networks; the rest reads lengths,
    positions and classes, which ``roads`` and ``segments`` give.
    """
    probability = _numbers(pairs, "probability")
    road_ids = pairs["id"].to_numpy(dtype=object)
    segment_ids = pairs["base_id"].to_numpy(dtype=object)
    road_span = np.column_stack([_numbers(pairs, "start"), _numbers(pairs, "end")])
    segment_span = np.column_stack(
        [_numbers(pairs, "base_start"), _numbers(pairs, "base_end")]
    )
    reasons = np.full(len(pairs), None, dtype=object)
    with np.errstate(invalid="ignore"):
        reasons[probability < min_probability] = "below_floor"
    reasons[np.isnan(probability)] = "no_probability"
    no_id = (pairs["id"].isna() | pairs["base_id"].isna()).to_numpy()
    reasons[no_id] = "unusable"
    probability = np.where(no_id, np.nan, probability)  # never a candidate
    if not allow_physical_conflict:
        # Rule 0: stacked ways are never links, and never a pair's best row either.
        stacked = _physical_conflicts(pairs) & ~np.isnan(probability)
        reasons[stacked] = "physical_conflict"
        probability = np.where(stacked, np.nan, probability)

    road_travel = _directions_of_travel(pairs, "oneway")
    segment_travel = _directions_of_travel(pairs, "base_oneway")
    tie_break = np.column_stack([road_span, segment_span, road_travel, segment_travel])
    candidates = _best_rows(
        segment_ids, road_ids, probability, min_probability, tie_break
    )
    above = np.flatnonzero(pd.isna(reasons))
    reasons[np.setdiff1d(above, candidates)] = "repeated_pair"
    road_lines, segment_lines = _Lines.build(roads), _Lines.build(segments)
    sliver = _is_sliver(
        segment_lines.find(segment_ids[candidates], must=False),
        road_lines.find(road_ids[candidates], must=False),
        segment_span[candidates],
        road_span[candidates],
        segment_lines,
        road_lines,
    )
    reasons[candidates[sliver]] = "sliver"
    candidates = _in_key_order(candidates[~sliver], segment_ids, road_ids)
    if len(candidates) == 0:
        none = np.empty(0)
        return reasons, candidates, _Measured(*[none] * len(fields(_Measured)))

    def sides(
        segment_lines: _Lines, road_lines: _Lines, at: np.ndarray
    ) -> tuple[_Side, _Side]:
        rows = candidates[at]
        return (
            _make_side(
                segment_lines,
                segment_lines.find(segment_ids[rows]),
                segment_span[rows],
                segment_travel[rows],
            ),
            _make_side(
                road_lines,
                road_lines.find(road_ids[rows]),
                road_span[rows],
                road_travel[rows],
            ),
        )

    segment, road = sides(segment_lines, road_lines, np.arange(len(candidates)))
    if frames is None:
        groups = [(np.arange(len(candidates)), roads, segments)]
    else:
        zone = frames.zone[candidates]
        groups = [
            (np.flatnonzero(zone == z), *frames.networks[z]) for z in np.unique(zone)
        ]
    same_way = np.zeros(len(candidates), dtype=bool)
    left = np.full(len(candidates), np.nan)
    shifted = np.zeros(len(candidates), dtype=bool)
    in_zones = []  # each zone's candidates, and their sides in its projection
    for at, zone_roads, zone_segments in groups:
        here = sides(_Lines.build(zone_segments), _Lines.build(zone_roads), at)
        in_zones.append((at, here))
        same_way[at], left[at] = _compare_lines(*here)
        shifted[at] = _find_shifted_junctions(
            *here,
            same_way[at],
            segment_junctions=zone_segments.junctions,
            road_junctions=zone_roads.junctions,
        )
    reasons[candidates[shifted]] = "shifted_junction"
    confidence = probability[candidates]
    unshifted = np.flatnonzero(~shifted)
    fallback = _find_sidewalk_fallbacks(
        segment.take(unshifted),
        road.take(unshifted),
        confidence[unshifted],
        streets=network_kind != "sidewalks",
    )
    reasons[candidates[unshifted[fallback]]] = "sidewalk"
    kept = unshifted[~fallback]
    subclasses = (
        _normal_classes(pairs["base_subclass"].to_numpy(dtype=object), len(pairs))
        if "base_subclass" in pairs
        else np.full(len(pairs), "", dtype=object)
    )
    refused = _refuse_by_network_kind(
        kept, segment, road, subclasses[candidates], network_kind, in_zones
    )
    hit = pd.notna(refused)
    reasons[candidates[kept[hit]]] = refused[hit]
    kept = kept[~hit]
    measured = _Measured(
        road.start[kept],
        road.end[kept],
        segment.start[kept],
        segment.end[kept],
        same_way[kept],
        left[kept],
        road.oneway[kept],
        segment.oneway[kept],
        confidence[kept],
    )
    return reasons, candidates[kept], measured


def _in_key_order(
    rows: np.ndarray, segment_ids: np.ndarray, road_ids: np.ndarray
) -> np.ndarray:
    """``rows`` sorted by segment id, then road id, as text: the order rules 4 to 6 see."""
    return np.array(
        sorted(rows, key=lambda i: (str(segment_ids[i]), str(road_ids[i]))), dtype=int
    ).reshape(-1)


def _decide(
    segment_ids: np.ndarray,
    road_ids: np.ndarray,
    measured: _Measured,
    min_probability: float,
    road_oneway_known: bool,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> np.ndarray:
    """Rules 4 to 6 over candidates in key order (``_in_key_order``).

    Gives None for each link, else ``conflict`` or ``short_piece``.

    Only candidates that share a road (rules 4 and 5) or a segment (rule 6) affect each
    other, so any set of candidates closed under sharing one, in the same order, gets the
    same answers as all of them: this is what lets tiles decide them apart.
    """
    reasons = np.full(len(road_ids), None, dtype=object)
    if len(road_ids) == 0:
        return reasons
    segment = _Side.of(
        pd.factorize(segment_ids)[0],
        measured.segment_start,
        measured.segment_end,
        measured.segment_travel,
    )
    road = _Side.of(
        pd.factorize(road_ids)[0],
        measured.road_start,
        measured.road_end,
        measured.road_travel,
    )
    metres = np.minimum(segment.overlap, road.overlap).clip(0.5)
    weight = metres * (measured.confidence - min_probability + 1e-6)
    conflicts = _find_conflicts(
        segment, road, measured.same_way, measured.left, road_oneway_known
    )
    chosen, short = _choose_without_short_pieces(
        weight, conflicts, _find_short_pieces(segment), road_ids, milp_time_limit_s
    )
    reasons[~chosen] = "conflict"
    reasons[short] = "short_piece"
    return reasons


def _physical_conflicts(pairs: pd.DataFrame) -> np.ndarray:
    """The ``physical_conflict`` column as booleans, missing (or no column) meaning false.

    Accepts what Spark and pandas give: bool, nullable boolean, or objects with None (and 0 or
    1). Anything else, text such as ``"False"`` for example, is refused rather than guessed.
    """
    if "physical_conflict" not in pairs:
        return np.zeros(len(pairs), dtype=bool)
    values = pairs["physical_conflict"].astype(object)
    values = values.where(values.notna(), False)
    readable = values.map(
        lambda v: isinstance(v, (bool, np.bool_)) or (_is_int(v) and v in (0, 1))
    )
    if not readable.all():
        raise ValueError(
            "physical_conflict must be boolean (or missing): got "
            f"{values[~readable].iloc[0]!r}. A text column, from CSV for example, isn't read."
        )
    return values.astype(bool).to_numpy()


def _is_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(
        value, (bool, np.bool_)
    )


def _read_lines(wkb: pd.Series) -> np.ndarray:
    """Parse WKB (bytes or hex), with None for anything unreadable or not a single line."""
    return _read_wkb(wkb, shapely.GeometryType.LINESTRING)


def _read_points(wkb: pd.Series) -> np.ndarray:
    """Parse WKB (bytes or hex), with None for anything unreadable or not a single point."""
    return _read_wkb(wkb, shapely.GeometryType.POINT)


def _read_wkb(wkb: pd.Series, kind: shapely.GeometryType | None) -> np.ndarray:
    """Parse WKB (bytes or hex), with None for anything unreadable, empty or not ``kind``."""
    values = wkb.to_numpy(dtype=object, na_value=None)
    values = [bytes(v) if isinstance(v, bytearray | memoryview) else v for v in values]
    if not all(v is None or isinstance(v, bytes) or _is_hex(v) for v in values):
        raise ValueError(f"{wkb.name} must hold WKB bytes or hex (or None)")
    found = shapely.from_wkb(np.array(values, dtype=object), on_invalid="ignore")
    other = (
        np.zeros(len(found), dtype=bool)
        if kind is None
        else shapely.get_type_id(found) != kind
    )
    found[other | shapely.is_empty(found)] = None
    return found


_HEX = re.compile(r"[0-9A-Fa-f]*")


def _is_hex(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


def _numbers(pairs: pd.DataFrame, column: str) -> np.ndarray:
    return pd.to_numeric(pairs[column]).to_numpy(dtype=float, na_value=np.nan)


def _normal_classes(classes: Sequence[Any] | None, size: int) -> np.ndarray:
    if classes is None:
        return np.full(size, "", dtype=object)
    return np.array(
        ["" if pd.isna(c) else str(c).strip().lower() for c in classes], dtype=object
    )


@dataclass(frozen=True)
class _Lines:
    """A network, with its lines and classes as arrays and its ids as a lookup."""

    lines: np.ndarray
    classes: np.ndarray
    length: np.ndarray  # as measured in every call (``Network.lengths``)
    projected: np.ndarray  # in this call's projection, for working on the lines
    row_of: dict[Any, int]

    @classmethod
    def build(cls, network: Network) -> "_Lines":
        lines = np.empty(len(network.lines), dtype=object)
        lines[:] = list(network.lines)
        row_of = {i: row for row, i in enumerate(network.ids) if i is not None}
        projected = shapely.length(lines)
        length = (
            projected if network.lengths is None else np.asarray(network.lengths, float)
        )
        classes = _normal_classes(network.classes, len(lines))
        return cls(lines, classes, length, projected, row_of)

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
    segment_ids: np.ndarray,
    road_ids: np.ndarray,
    probability: np.ndarray,
    floor: float,
    tie_break: np.ndarray,
) -> np.ndarray:
    """Positions of each pair's most likely row, if it reaches the floor.

    Rows of one pair with the same probability are told apart by ``tie_break``, the values
    link picking reads from a row (its spans and directions of travel), smallest first and
    NaN last, so that the choice doesn't depend on the rows' order. Rows equal in all of
    them give the same links; the first of those is kept, so which row's other columns come
    out follows the input order.
    """
    keys = [f"k{i}" for i in range(tie_break.shape[1])]
    rows = pd.DataFrame(tie_break, columns=keys).assign(
        s=segment_ids, r=road_ids, p=probability
    )
    rows = rows[rows["p"] >= floor].reset_index(names="at")
    rows = rows.sort_values(
        ["p", *keys],
        ascending=[False] + [True] * len(keys),
        kind="stable",
        na_position="last",
    )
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
        foot[known] = np.isin(
            lines.classes[rows[known]], list(SLIVER_FOOT_BIKE_CLASSES)
        )
        with np.errstate(invalid="ignore"):
            return fraction, fraction * length, foot

    segment_fraction, segment_m, segment_foot = side(
        segment_row, segment_span, segments
    )
    road_fraction, road_m, road_foot = side(road_row, road_span, roads)
    limit = np.where(
        segment_foot & road_foot, SLIVER_FOOT_BIKE_MAX_FRACTION, SLIVER_MAX_FRACTION
    )
    # Like Python's max(a, b): a NaN product (zero times an unknown length) on the segment
    # side is kept, one on the road side is ignored.
    overlap_m = np.where(road_m > segment_m, road_m, segment_m)
    return (np.maximum(segment_fraction, road_fraction) < limit) & (
        overlap_m < SLIVER_MAX_M
    )


def _directions_of_travel(pairs: pd.DataFrame, column: str) -> np.ndarray:
    """Each row's 1 if one-way along the line, -1 against it, 0 both ways.

    Missing values (None, NaN or pandas' NA) read as both ways.
    """
    if column not in pairs:
        return np.zeros(len(pairs), dtype=int)
    values = pairs[column].to_numpy(dtype=object, na_value=None)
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
    # The line's projected length over ``length``: turns metres along it into this call's
    # projected metres, to work on the line itself.
    scale: np.ndarray

    @property
    def overlap(self) -> np.ndarray:
        return self.end - self.start

    @property
    def fraction(self) -> np.ndarray:
        return self.overlap / np.maximum(self.length, 1e-9)

    def take(self, keep: np.ndarray) -> "_Side":
        names = ("row", "start", "end", "length", "oneway", "scale")
        return _Side(self.lines, self.classes, *(getattr(self, f)[keep] for f in names))

    @classmethod
    def of(
        cls, row: np.ndarray, start: np.ndarray, end: np.ndarray, oneway: np.ndarray
    ):
        """Stretches without their lines, for the rules that compare stretches only."""
        none, unknown = np.empty(0, dtype=object), np.full(len(row), np.nan)
        return cls(none, none, row, start, end, unknown, oneway, unknown)


def _make_side(
    network: _Lines, row: np.ndarray, spans: np.ndarray, oneway: np.ndarray
) -> _Side:
    length = network.length[row]
    spans = np.where(np.isnan(spans), [0.0, 1.0], spans)
    low, high = spans.min(axis=1), spans.max(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(length > 0, network.projected[row] / length, 1.0)
    return _Side(
        network.lines,
        network.classes,
        row,
        low * length,
        high * length,
        length,
        oneway,
        scale,
    )


def _line_ends(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return shapely.get_point(lines, 0), shapely.get_point(lines, -1)


def find_junctions(
    lines: Sequence[LineString | None], classes: Sequence[Any] | None = None
):
    """The x and y of every line end where at least three street arms meet, as for rule 2.

    Lines whose class is a foot or cycle way, ``service`` or ``track`` (``NOT_A_STREET``)
    aren't streets. A street that ends within ``JUNCTION_SNAP_M`` (0.6 m) of the point is
    one arm; one that passes through it, or a loop that closes there, is two. Coordinates
    are rounded to 0.1, in the lines' units (metres), and each point is given once.

    This is what ``pick_links`` finds by itself. A pipeline that knows the networks'
    topology can pass the same points instead (``road_junctions``, ``segment_junctions``).
    """
    lines = np.asarray(lines, dtype=object)
    return _find_junctions(lines, _normal_classes(classes, len(lines)))


def _find_junctions(lines: np.ndarray, classes: np.ndarray) -> np.ndarray:
    usable = ~shapely.is_missing(lines)
    streets = lines[usable & ~np.isin(classes, list(NOT_A_STREET))]
    if len(streets) == 0:
        return np.empty((0, 2))
    first, last = _line_ends(streets)
    ends = np.r_[first, last]
    tree, closed = shapely.STRtree(streets), shapely.is_closed(streets)
    arms = np.zeros(len(ends))
    # N stacked lines give 2N^2 (end, line) answers; ask in batches of ends that give at most
    # JUNCTION_HITS_PER_BATCH of them (one end gives at most N).
    step = max(1, JUNCTION_HITS_PER_BATCH // len(streets))
    for start in range(0, len(ends), step):
        batch = ends[start : start + step]
        at, line = tree.query(batch, predicate="dwithin", distance=JUNCTION_SNAP_M)
        to_end = np.minimum(
            shapely.distance(batch[at], first[line]),
            shapely.distance(batch[at], last[line]),
        )
        one_arm = (to_end <= JUNCTION_SNAP_M * 1.5) & ~closed[line]
        arms[start : start + len(batch)] = np.bincount(
            at, weights=np.where(one_arm, 1, 2), minlength=len(batch)
        )
    return _rounded_points(shapely.get_coordinates(ends[arms >= JUNCTION_MIN_ARMS]))


def _rounded_points(xy: np.ndarray) -> np.ndarray:
    """Points rounded to 0.1 and given once, as junctions are compared."""
    return np.unique(np.asarray(xy, dtype=float).reshape(-1, 2).round(1), axis=0)


def _find_shifted_junctions(
    segment: _Side,
    road: _Side,
    same_way: np.ndarray,
    segment_junctions: np.ndarray | None = None,
    road_junctions: np.ndarray | None = None,
) -> np.ndarray:
    """Rule 2: candidates that overlap only because one junction is drawn in two places.

    The overlap reaches one end of each line, so that sliding one line along the street
    would remove it. Both ends are junctions, and each is the other network's nearest one.
    Junctions are found among the lines unless they are given.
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
    segment_junctions, road_junctions = (
        _find_junctions(side.lines, side.classes)
        if given is None
        else _rounded_points(given)
        for side, given in ((segment, segment_junctions), (road, road_junctions))
    )
    if len(segment_junctions) == 0 or len(road_junctions) == 0:
        return np.zeros(len(found), dtype=bool)

    def end_points(side: _Side, last: np.ndarray) -> np.ndarray:
        lines = side.lines[side.row]
        return shapely.get_coordinates(shapely.get_point(lines, np.where(last, -1, 0)))

    segment_end, road_end = end_points(segment, at_end[0]), end_points(road, at_end[1])
    gap = np.hypot(*(segment_end - road_end).T)
    # Only junctions closer than the gap to an end decide (below), so this bounds the search.
    found &= gap <= JUNCTION_GAP_MAX_M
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
    """Candidate pairs whose stretches of the same line meet or overlap.

    Pairs that meet or overlap share 0 m or more. Gives how many metres of it they share,
    ordered by line, then first, then second candidate.

    Pairs farther apart share less than nothing, which no rule counts; leaving them out
    keeps the work to the pairs that meet, not every pair on a busy line.
    """
    order = np.argsort(side.row, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(side.row[order])) + 1)
    pairs = [_meeting(g, side.start[g], side.end[g]) for g in groups if len(g) > 1]
    if not pairs:
        none = np.empty(0, dtype=int)
        return none, none, np.empty(0)
    a, b = np.concatenate(pairs, axis=1)
    return (
        a,
        b,
        np.minimum(side.end[a], side.end[b]) - np.maximum(side.start[a], side.start[b]),
    )


def _meeting(rows: np.ndarray, start: np.ndarray, end: np.ndarray) -> np.ndarray:
    """The pairs (a, b), a < b, of ``rows`` (ascending) whose stretches meet, sorted.

    In order of start, a stretch meets each later one that starts before it ends.
    """
    by_start = np.argsort(start, kind="stable")
    last = np.searchsorted(start[by_start], end[by_start], side="right")
    first = np.arange(len(rows)) + 1
    count = np.maximum(last - first, 0)
    one = np.repeat(np.arange(len(rows)), count)
    other = (
        np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + first[one]
    )
    x, y = rows[by_start[one]], rows[by_start[other]]
    a, b = np.minimum(x, y), np.maximum(x, y)
    keep = np.lexsort((b, a))
    return np.stack([a[keep], b[keep]])


def _share_a_stretch(
    side: _Side,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Like ``_pairs_on_one_line``, plus whether they share more than neighbours would."""
    a, b, shared = _pairs_on_one_line(side)
    shorter = np.minimum(side.overlap[a], side.overlap[b])
    return (
        a,
        b,
        shared > np.minimum(SHARED_MAX_M, SHARED_MAX_FRACTION * shorter),
        shared,
    )


def _find_sidewalk_fallbacks(
    segment: _Side, road: _Side, confidence: np.ndarray, streets: bool = True
) -> np.ndarray:
    """Rule 3: foot and cycle ways offered to a street that has a road on the same stretch.

    Without ``streets`` (a network of sidewalks) no road is a street.
    """
    unknown = np.isin(road.classes[road.row], list(UNKNOWN_CLASSES))
    foot = np.isin(segment.classes[segment.row], list(FOOT_BIKE_CLASSES))
    street = ~np.isin(road.classes[road.row], list(FOOT_BIKE_CLASSES)) & streets
    found = np.zeros(len(foot), dtype=bool)
    a, b, shared = _pairs_on_one_line(road)
    for way, other in ((a, b), (b, a)):
        hit = (
            foot[way] & street[way] & ~foot[other] & (shared >= 0.5 * road.overlap[way])
        )
        hit &= ~unknown[way] | (
            confidence[other] >= confidence[way] - UNKNOWN_CLASS_MARGIN
        )
        found[way[hit]] = True
    return found


def check_network_kind(network_kind: Any) -> None:
    """Refuse a ``network_kind`` that isn't one of ``contract.NETWORK_KINDS``."""
    if not isinstance(network_kind, str) or network_kind not in NETWORK_KINDS:
        raise ValueError(
            f"network_kind must be one of {', '.join(NETWORK_KINDS)}: got {network_kind!r}"
        )


def _is_street_class(classes: np.ndarray) -> np.ndarray:
    """Classes (``_normal_classes``) that are known and aren't a foot or cycle way's."""
    return ~np.isin(classes, list(UNKNOWN_CLASSES | FOOT_BIKE_CLASSES))


def _refuse_by_network_kind(
    kept: np.ndarray,
    segment: _Side,
    road: _Side,
    subclasses: np.ndarray,
    network_kind: str,
    in_zones: list[tuple[np.ndarray, tuple[_Side, _Side]]],
) -> np.ndarray:
    """Rule 3b: why each kept candidate (positions in ``segment`` and ``road``) is refused.

    Gives None where it isn't. ``subclasses`` are every candidate's ``base_subclass``
    (``_normal_classes``); ``in_zones`` holds the candidates of each zone and their sides
    in its projection, where the roadway-beside test measures them.
    """
    refused = np.full(len(kept), None, dtype=object)
    segment_classes = segment.classes[segment.row[kept]]
    road_classes = road.classes[road.row[kept]]
    if network_kind == "sidewalks":
        refused[_is_street_class(segment_classes)] = "sidewalk_network"
        return refused
    if network_kind not in ("roads", "mixed"):
        return refused
    for_street = ~np.isin(road_classes, list(FOOT_BIKE_CLASSES))
    foot_for_street = np.isin(segment_classes, list(FOOT_BIKE_CLASSES)) & for_street
    # The subclass alone says sidewalk or crossing, whatever the segment's class (Overture
    # gives these subclasses only to foot and cycle ways).
    sidewalk = for_street & np.isin(subclasses[kept], list(SIDEWALK_SUBCLASSES))
    refused[sidewalk] = "sidewalk_segment"
    tested = np.zeros(len(segment.row), dtype=bool)
    tested[kept[foot_for_street & ~sidewalk]] = True
    beside = np.zeros(len(segment.row), dtype=bool)
    for at, (zone_segment, zone_road) in in_zones:
        here = tested[at]
        if here.any():
            beside[at[here]] = _roadway_beside(
                zone_segment.take(here), zone_road.take(here)
            )
    refused[beside[kept]] = "roadway_beside"
    return refused


# A point's nearest place on a segment closer than this to one of its ends is that end
# (``_roadway_beside``): positions along a line and its length are sums of the same
# pieces, which may round apart by far less.
_ALONGSIDE_MARGIN_M = 1e-3


def _headings(lines: np.ndarray, at: np.ndarray, length: np.ndarray) -> np.ndarray:
    """Each line's heading at ``at`` metres along it, in radians from 0 to pi (no sense)."""
    ahead = shapely.line_interpolate_point(lines, np.minimum(at + 1.0, length))
    behind = shapely.line_interpolate_point(lines, np.maximum(at - 1.0, 0.0))
    dx, dy = (shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)).T
    return np.arctan2(dy, dx) % np.pi


def _roadway_beside(segment: _Side, road: _Side) -> np.ndarray:
    """Rule 3b: whether an Overture road runs beside each candidate's road.

    Points every ``ROADWAY_BESIDE_STEP_M`` along the road's aligned stretch (at least its
    two ends; a stretch under a micrometre is widened to a metre) are beside a road where
    a segment whose class is a street's lies within ``ROADWAY_BESIDE_M`` of them, runs
    parallel within ``ROADWAY_BESIDE_MAX_ANGLE_DEG`` there (headings over 2 m, sense
    ignored), and runs alongside the point: the point's nearest place on the segment
    isn't one of its ends. A segment that ends near the road, as where Overture's road
    stops and a footway carries the street on in line, is beside none of the points past
    its end. The road has one beside it when at least ``ROADWAY_BESIDE_SHARE`` of its
    points are. Only the segments' network is read, not the candidates, so a road segment
    that isn't a candidate for the road counts too. Distances are in the sides' projection.
    """
    found = np.zeros(len(road.row), dtype=bool)
    streets = segment.lines[
        _is_street_class(segment.classes) & ~shapely.is_missing(segment.lines)
    ]
    if not len(road.row) or not len(streets):
        return found
    lines = road.lines[road.row]
    length = shapely.length(lines)
    low = np.clip(road.start * road.scale, 0.0, length)
    high = np.clip(road.end * road.scale, 0.0, length)
    point = high - low < 1e-6
    low = np.where(point, np.maximum(low - 0.5, 0.0), low)
    high = np.where(point, np.minimum(high + 0.5, length), high)
    count = np.maximum(2, np.ceil((high - low) / ROADWAY_BESIDE_STEP_M).astype(int) + 1)
    of = np.repeat(np.arange(len(lines)), count)
    step = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
    at = low[of] + (high - low)[of] * step / (count[of] - 1)
    points = shapely.line_interpolate_point(lines[of], at)
    heading = _headings(lines[of], at, length[of])
    near, hit = shapely.STRtree(streets).query(
        points, predicate="dwithin", distance=ROADWAY_BESIDE_M
    )
    other = streets[hit]
    along, other_length = (
        shapely.line_locate_point(other, points[near]),
        shapely.length(other),
    )
    other_heading = _headings(other, along, other_length)
    turn = np.abs(heading[near] - other_heading)
    turn = np.minimum(turn, np.pi - turn)
    alongside = (along > _ALONGSIDE_MARGIN_M) & (
        along < other_length - _ALONGSIDE_MARGIN_M
    )
    parallel = near[alongside & (np.degrees(turn) <= ROADWAY_BESIDE_MAX_ANGLE_DEG)]
    beside = np.zeros(len(points))
    beside[parallel] = 1.0
    share = np.bincount(of, weights=beside, minlength=len(lines)) / count
    return share >= ROADWAY_BESIDE_SHARE


def _directions(line: np.ndarray, middle: np.ndarray, reach: np.ndarray) -> np.ndarray:
    ahead = shapely.line_interpolate_point(
        line, np.minimum(middle + reach, shapely.length(line))
    )
    behind = shapely.line_interpolate_point(line, np.maximum(middle - reach, 0))
    return shapely.get_coordinates(ahead) - shapely.get_coordinates(behind)


def _compare_lines(segment: _Side, road: _Side) -> tuple[np.ndarray, np.ndarray]:
    """Whether the lines run the same way, and how far to the left of the road the segment is.

    The offset is in metres, at the middle of the road's aligned stretch, square to the
    road; negative is to the right. NaN where the road has no direction there.
    """
    segment_lines, road_lines = segment.lines[segment.row], road.lines[road.row]
    # The stretches are in the lines' common metres (``_Lines.length``); the lines are in
    # this call's projection, so work on them in its metres and give the offset back in
    # common ones.
    middle = (road.start + road.end) / 2 * road.scale
    reach = np.maximum(road.overlap / 4, 1)
    heading = _directions(road_lines, middle, reach * road.scale)
    segment_middle = (segment.start + segment.end) / 2 * segment.scale
    segment_heading = _directions(segment_lines, segment_middle, reach * segment.scale)
    point = shapely.line_interpolate_point(road_lines, middle)
    near = shapely.line_interpolate_point(
        segment_lines, shapely.line_locate_point(segment_lines, point)
    )
    offset = shapely.get_coordinates(near) - shapely.get_coordinates(point)
    cross = heading[:, 0] * offset[:, 1] - heading[:, 1] * offset[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        left = cross / np.hypot(heading[:, 0], heading[:, 1]) / road.scale
    return (heading * segment_heading).sum(axis=1) >= 0, left


def _find_conflicts(
    segment: _Side,
    road: _Side,
    same_way: np.ndarray,
    left: np.ndarray,
    road_oneway_known: bool,
) -> np.ndarray:
    """Rule 4: pairs of candidates that can't both be links.

    ``same_way`` and ``left`` are ``_compare_lines``' answers for the candidates.
    """
    a, b, compete, _ = _share_a_stretch(road)
    if road_oneway_known:
        travel = segment.oneway * np.where(same_way, 1, -1)
        apart = np.minimum(np.abs(left[a]), np.abs(left[b])) >= CARRIAGEWAY_MIN_OFFSET_M
        carriageways = (
            (road.oneway[a] == 0)
            & (road.oneway[b] == 0)
            & (travel[a] * travel[b] < 0)
            & (left[a] * left[b] < 0)
            & apart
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


def _choose(
    weight: np.ndarray,
    conflicts: np.ndarray,
    road_ids: np.ndarray,
    time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> np.ndarray:
    """Rule 5: return the first conflict-free set, in key order, among the best.

    Candidates must be in key order (``_in_key_order``): sets within
    ``RULE_5_TIE_TOLERANCE`` of the largest total count as tied, and ``_first_of_the_best``
    picks among them by that order.

    Raises:
        RuntimeError: If one set of conflicting candidates takes longer than
            ``time_limit_s`` (None for no limit), naming the set by its smallest road id.
    """
    chosen = np.ones(len(weight), dtype=bool)
    if len(conflicts) == 0:
        return chosen
    graph = coo_matrix((np.ones(len(conflicts)), conflicts.T), shape=(len(weight),) * 2)
    group = connected_components(graph, directed=False)[1][conflicts[:, 0]]
    order = np.argsort(group, kind="stable")
    for pairs in np.split(conflicts[order], np.flatnonzero(np.diff(group[order])) + 1):
        nodes, local = np.unique(pairs, return_inverse=True)
        chosen[nodes] = _first_of_the_best(
            weight[nodes], local.reshape(-1, 2), road_ids[nodes], time_limit_s
        )
    return chosen


def _first_of_the_best(
    weight: np.ndarray,
    conflicts: np.ndarray,
    road_ids: np.ndarray,
    time_limit_s: float | None,
) -> np.ndarray:
    """Rule 5 for one connected set of candidates (``conflicts`` index ``weight``).

    Every conflict-free set whose total weight is within ``RULE_5_TIE_TOLERANCE`` of the
    largest, relative to it, counts as the best. Of those, the one kept has the first
    candidate (in the given order) if any has it, then the second if any of those has it,
    and so on: the lexicographically first of them, so that weights that differ only by
    rounding (lengths measured another way, another maths library) give the same links.
    The largest total is found once; each candidate is then settled in order, keeping a
    set that shows the choice so far is among the best. Most candidates need no new
    integer program: one already in that set is kept, and one whose neighbours give way to
    it with the set still among the best, or that can't reach the best total even with
    every candidate it doesn't conflict with, is settled at once.
    """
    deadline = None if time_limit_s is None else time.monotonic() + time_limit_s
    size = len(weight)
    rows = np.repeat(np.arange(len(conflicts)), 2)
    at_most_one = coo_matrix(
        (np.ones(2 * len(conflicts)), (rows, conflicts.ravel())),
        shape=(len(conflicts), size),
    )
    adjacent = coo_matrix(
        (np.ones(len(conflicts)), conflicts.T), shape=(size, size)
    ).tocsr()
    adjacent = (adjacent + adjacent.T).tocsr()
    # The solver stops within an absolute gap of 1e-6 of the best (HiGHS' default
    # mip_abs_gap, which scipy's milp doesn't list among its options): with the heaviest
    # candidate at 1,000, that is 1e-9 of any total, far inside RULE_5_TIE_TOLERANCE, for
    # light candidates as for heavy ones. Only a set within about that of the tolerance's
    # edge could go either way.
    scaled = weight * (1_000 / weight.max())

    def best(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
        options: dict[str, float] = {"mip_rel_gap": 0.0}
        if deadline is not None:
            options["time_limit"] = max(deadline - time.monotonic(), 0.0)
        solution = milp(
            -scaled,
            constraints=LinearConstraint(at_most_one, -np.inf, 1),
            integrality=np.ones(size),
            bounds=Bounds(lower, upper),
            options=options,
        )
        if solution.status == 1:  # the time limit
            road = min(map(str, road_ids))
            raise RuntimeError(
                f"rule 5 took longer than milp_time_limit_s ({time_limit_s:g} s) to choose "
                f"among {size:,} conflicting candidates, {len(conflicts):,} conflicts (road "
                f"{road!r} is one of them): raise the limit, or pass None for none"
            )
        if solution.x is None:
            raise RuntimeError(
                f"Link picking failed for {size} links: {solution.message}"
            )
        return solution.x > 0.5

    lower, upper = np.zeros(size), np.ones(size)
    witness = best(lower, upper)
    enough = weight[witness].sum() * (1 - RULE_5_TIE_TOLERANCE)
    for i in range(size):
        if lower[i] == upper[i]:
            continue
        others = adjacent.indices[adjacent.indptr[i] : adjacent.indptr[i + 1]]
        if not witness[i]:
            possible = upper > 0
            possible[others] = False
            if weight[possible].sum() < enough:
                upper[i] = 0
                continue
            swapped = witness.copy()
            swapped[others] = False
            swapped[i] = True
            if weight[swapped].sum() < enough:
                forced_lower, forced_upper = lower.copy(), upper.copy()
                forced_lower[i], forced_upper[others] = 1, 0
                swapped = best(forced_lower, forced_upper)
                if weight[swapped].sum() < enough:
                    upper[i] = 0
                    continue
            witness = swapped
        lower[i] = 1
        upper[others] = 0
    return lower > 0


def _choose_without_short_pieces(
    weight: np.ndarray,
    conflicts: np.ndarray,
    short_pieces: np.ndarray,
    road_ids: np.ndarray,
    time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Choose links, drop short pieces that a chosen longer link covers, and repeat.

    Returns the chosen links and the dropped short pieces.
    """
    dropped = np.zeros(len(weight), dtype=bool)
    while True:
        remaining = conflicts[~dropped[conflicts].any(axis=1)]
        chosen = _choose(weight, remaining, road_ids, time_limit_s) & ~dropped
        before = dropped.sum()
        for short, longer in short_pieces[chosen[short_pieces].all(axis=1)]:
            if not dropped[longer]:
                dropped[short] = True
        if dropped.sum() == before:
            return chosen, dropped


def _components(segment_ids: np.ndarray, road_ids: np.ndarray) -> np.ndarray:
    """Links that share a line, directly or through others: 0, 1, ... in order of first link."""
    segments = {s: i for i, s in enumerate(dict.fromkeys(segment_ids))}
    roads = {r: i for i, r in enumerate(dict.fromkeys(road_ids))}
    a = [segments[s] for s in segment_ids]
    b = [len(segments) + roads[r] for r in road_ids]
    size = len(segments) + len(roads)
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(size, size))
    label = connected_components(graph, directed=False)[1][np.array(a, dtype=int)]
    first = dict.fromkeys(label.tolist())
    number = {old: new for new, old in enumerate(first)}
    return np.array([number[i] for i in label.tolist()], dtype=int)


def group_key(segment_ids: Iterable[Any], road_ids: Iterable[Any]) -> str:
    """The text a group's id hashes: its segment ids, then its road ids, without ambiguity.

    Each id is written as text (``str``), the ids of each side once each and sorted (by
    code point), and each one prefixed by its length in characters and a colon. A ``/``
    ends the segments. So ``{"a|b"}`` and ``{"a", "b"}`` give ``3:a|b`` and ``1:a1:b``, and
    no id, whatever its characters, can read as two or as a road.
    """

    def side(ids: Iterable[Any]) -> str:
        return "".join(f"{len(i)}:{i}" for i in sorted({str(i) for i in ids}))

    return f"{side(segment_ids)}/{side(road_ids)}"


def _group_hash(segment_ids: set, road_ids: set) -> str:
    key = group_key(segment_ids, road_ids)
    return hashlib.sha256(key.encode()).hexdigest()[:GROUP_ID_HEX_DIGITS]


def _group_ids(
    segment_ids: np.ndarray, road_ids: np.ndarray, components: np.ndarray
) -> list[str]:
    """Each component's id: a hash of its segment and road ids."""
    members: dict[int, tuple[set, set]] = {}
    for i, s, r in zip(components.tolist(), segment_ids, road_ids, strict=True):
        group = members.setdefault(i, (set(), set()))
        group[0].add(s)
        group[1].add(r)
    ids = {i: _group_hash(*group) for i, group in members.items()}
    return [ids[i] for i in components.tolist()]


def _output(
    pairs: pd.DataFrame,
    rows: np.ndarray,
    components: np.ndarray,
    groups: list[str],
    reasons: np.ndarray | None,
) -> pd.DataFrame:
    """The chosen rows with their groups, or with ``reasons`` every row and why it isn't one."""
    if reasons is None:
        return _with_groups(pairs, rows, components, groups)
    every = pairs.copy()
    group = np.full(len(pairs), None, dtype=object)
    group[rows] = groups
    component = pd.array([pd.NA] * len(pairs), dtype="Int64")
    component[rows] = components
    every["group"] = pd.Series(group, index=every.index, dtype=object)
    every["component"] = pd.Series(component, index=every.index)
    reasons = reasons.copy()
    reasons[rows] = None
    every[DROPPED_COLUMN] = pd.Series(reasons, index=every.index, dtype=object)
    return every


def _with_groups(
    pairs: pd.DataFrame, rows: np.ndarray, components: np.ndarray, groups: list[str]
) -> pd.DataFrame:
    """The chosen rows with their group, one group after another in order of first link."""
    order = np.argsort(components, kind="stable")
    chosen = pairs.iloc[rows[order]].copy()
    chosen["group"] = pd.Series(
        [groups[i] for i in order], index=chosen.index, dtype=object
    )
    chosen["component"] = components[order]
    return chosen
