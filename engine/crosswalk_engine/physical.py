# SPDX-License-Identifier: MIT
"""Bridge, tunnel and level agreement over the stretch where two lines overlap.

The four features compare a segment's Overture ``road_flags`` and ``level_rules`` with the
matched road's own bridge, tunnel and layer, over the aligned stretch only:

- **Overture rules keep their range.** A rule's ``between`` (fractions of the segment) says
  where it applies; a rule without one covers the whole segment. Where no rule applies the
  segment is known to be no bridge, no tunnel and at level 0 (Overture's convention). Only
  the part of each rule inside the segment's aligned stretch counts, so a short bridge on a
  long street doesn't make the whole street look elevated.
- **The road's tags cover the whole road** (OSM splits ways where a bridge or tunnel starts),
  and are compared over the road's aligned stretch.

A value is computed only where the road declares the domain (``physical_domains``): a road
that never says whether it is a bridge can't disagree with one. Without the declaration, or
without Overture's column, the feature is NaN, and the model falls back on geometry.

**Declare domains for OSM ways only.** The shipped model learned these features from OSM
pairs. On city road tables that recorded the domains it lost recall from the values' mere
presence (40 of 43 newly missed matches had all four deltas at 0), so other sources leave
``physical_domains`` empty (decided 2026-12-10; engine README).
"""

import functools
import itertools
import json
import math
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .contract import PHYSICAL_CONFLICT_SHARE, PHYSICAL_DOMAINS, PHYSICAL_FEATURE_NAMES
from .names import as_struct

_FLAG_OF_DOMAIN = {"bridge": "is_bridge", "tunnel": "is_tunnel"}
_FALSE_TAGS = frozenset({"", "no", "false", "0"})
_DIGITS = 7  # fractions are rounded like the training data's rules


def _missing(value: Any) -> bool:
    """None, NaN of any float type, or pandas' ``NA`` (string and Arrow columns)."""
    if value is None:
        return True
    pandas = sys.modules.get("pandas")  # pd.NA exists only if pandas made the value
    if pandas is not None and value is pandas.NA:
        return True
    return isinstance(value, (float, np.floating)) and math.isnan(value)


def parse_domains(value: Any) -> frozenset[str]:
    """Return the declared domains: a list of names, or one string of comma-separated names.

    Raises:
        ValueError: For a name that isn't ``bridge``, ``tunnel`` or ``layer``.
    """
    if _missing(value):
        return frozenset()
    if isinstance(value, str):
        names = value.split(",")
    else:
        names = list(value.tolist() if hasattr(value, "tolist") else value)
    domains = frozenset(str(n).strip().lower() for n in names if not _missing(n)) - {""}
    unknown = domains - set(PHYSICAL_DOMAINS)
    if unknown:
        raise ValueError(
            f"unknown physical domains {sorted(unknown)}; use {PHYSICAL_DOMAINS}"
        )
    return domains


def tag_is_set(value: Any) -> bool:
    """An OSM ``bridge`` tag: any value but ``no`` (absent means no)."""
    if _missing(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() not in _FALSE_TAGS


# The ``tunnel`` values that put the road itself in a tunnel, as Overture reads OSM (its
# transportation conversion sets ``is_tunnel`` for these two only). ``culvert`` is a pipe
# carrying water under the road, and ``passage`` isn't a tunnel there either.
_TUNNEL_TAGS = frozenset({"yes", "building_passage"})


def tunnel_is_set(value: Any) -> bool:
    """An OSM ``tunnel`` tag: ``yes`` or ``building_passage`` (or a true boolean).

    Text such as ``true`` or ``1`` isn't a tunnel, as in Overture's OSM conversion; a network
    that records tunnels as flags should pass booleans.
    """
    if _missing(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in _TUNNEL_TAGS


def layer_value(value: Any) -> int:
    """An OSM ``layer`` tag as a whole number; absent or unreadable means 0 (ground).

    Read as Overture reads it: one plain number (``-1``, ``2``, ``1.5``), truncated to an
    integer. Anything else, such as a list (``-1;0``), a value with a unit, ``+1`` or
    ``1e2``, gets no level from Overture, which means level 0, so it means 0 here too.
    """
    if _missing(value):
        return 0
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return int(value)
    text = str(value).strip()
    return int(float(text)) if _PLAIN_NUMBER.fullmatch(text) else 0


# Overture's tag reader takes a digit run, optionally signed with "-" and with a fraction:
# no "+", exponent, "inf" or digit separators.
_PLAIN_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


_IS_SET = {"bridge": tag_is_set, "tunnel": tunnel_is_set}


def segment_flag_ranges(road_flags: Any) -> list[tuple[float, float, frozenset[str]]]:
    """Overture ``road_flags`` as ranges covering the whole segment, gaps meaning no flag.

    Flags add up: where rules overlap, the stretch has the flags of all of them, so a bridge
    rule isn't lost under an overlapping rule with another flag.
    """
    return _ranges(road_flags, frozenset(), _rule_flags, combine=frozenset.union)


def segment_level_ranges(level_rules: Any) -> list[tuple[float, float, int]]:
    """Overture ``level_rules`` as ranges covering the whole segment, gaps meaning level 0.

    A stretch has one level: where rules overlap, the earlier rule wins.
    """
    return _ranges(level_rules, 0, _rule_level)


def compute_physical_features(
    alignments: Sequence[Any],
    *,
    segment_road_flags: Sequence[Any] | None,
    segment_level_rules: Sequence[Any] | None,
    bridge: Sequence[Any] | None,
    tunnel: Sequence[Any] | None,
    layer: Sequence[Any] | None,
    domains: Sequence[Any] | None,
) -> np.ndarray:
    """Return one row per pair, columns in ``PHYSICAL_FEATURE_NAMES`` order, NaN if unknown.

    Args:
        alignments: Each pair's ``AlignmentResult``, or None for a pair without one.
        segment_road_flags: The segments' Overture ``road_flags``, or None without the column.
        segment_level_rules: The segments' Overture ``level_rules``, or None without it.
        bridge: The roads' ``bridge`` tags, or None without the column.
        tunnel: The roads' ``tunnel`` tags, or None without the column.
        layer: The roads' ``layer`` tags, or None without the column.
        domains: What each road declares (``parse_domains``), or None without the column.
    """
    n = len(alignments)
    out = np.full((n, len(PHYSICAL_FEATURE_NAMES)), np.nan)
    if domains is None:
        return out
    for i, alignment in enumerate(alignments):
        declared = parse_domains(domains[i])
        if alignment is None or not declared:
            continue
        ref_span = (alignment.overture_start_frac, alignment.overture_end_frac)
        road_span = (alignment.dataset_start_frac, alignment.dataset_end_frac)
        if segment_road_flags is not None:
            ref_flags = _clip(segment_flag_ranges(segment_road_flags[i]), *ref_span)
            for k, (domain, tags) in enumerate(
                (("bridge", bridge), ("tunnel", tunnel))
            ):
                if domain not in declared:
                    continue
                flag = _FLAG_OF_DOMAIN[domain]
                road_set = tags is not None and _IS_SET[domain](tags[i])
                road_rules = _clip([(0.0, 1.0, road_set)], *road_span)
                ref_fraction = _fraction(ref_flags, lambda flags, f=flag: f in flags)
                road_fraction = _fraction(road_rules, bool)
                out[i, k] = abs(ref_fraction - road_fraction)
        if segment_level_rules is not None and "layer" in declared:
            ref_profile = _level_profile(
                _clip(segment_level_ranges(segment_level_rules[i]), *ref_span)
            )
            road_level = layer_value(layer[i]) if layer is not None else 0
            road_profile = _level_profile(_clip([(0.0, 1.0, road_level)], *road_span))
            if not any(math.isnan(v) for v in (*ref_profile, *road_profile)):
                out[i, 2] = abs(ref_profile[0] - road_profile[0])
                out[i, 3] = abs(ref_profile[1] - road_profile[1]) / 2.0
    return out


def _ranges(
    rules: Any, default: Any, extract, combine=None
) -> list[tuple[float, float, Any]]:
    """Disjoint ranges over [0, 1], gaps getting ``default``.

    Where rules overlap, ``combine`` merges their values (in rule order); without it the
    earlier rule wins.
    """
    if isinstance(rules, (str, bytes)):  # rules stored as JSON text
        try:
            rules = json.loads(rules)
        except ValueError as error:
            raise ValueError(f"unreadable Overture rules {rules!r:.80}") from error
        if rules is not None and not isinstance(rules, list):
            raise ValueError(
                f"Overture rules must be a list, got {type(rules).__name__}"
            )
    found = []
    for rule in map(as_struct, _plain_list(rules)):
        if not isinstance(rule, Mapping):
            continue
        value = extract(rule)
        if value is None:
            continue
        between = _plain_list(rule.get("between"))
        if len(between) != 2:
            between = [None, None]
        # A missing end is open: the rule runs to that end of the segment.
        start = 0.0 if _missing(between[0]) else float(between[0])
        end = 1.0 if _missing(between[1]) else float(between[1])
        found.append((start, end, value))
    if not found:
        return [(0.0, 1.0, default)]
    cuts = sorted({0.0, 1.0, *(r[0] for r in found), *(r[1] for r in found)})
    pieces: list[tuple[float, float, Any]] = []
    for start, end in itertools.pairwise(cuts):
        covering = [v for s, e, v in found if s <= start and end <= e]  # in rule order
        if not covering:
            value = default
        elif combine is None:
            value = covering[0]
        else:
            value = functools.reduce(combine, covering)
        if pieces and pieces[-1][2] == value:
            pieces[-1] = (pieces[-1][0], end, value)
        else:
            pieces.append((start, end, value))
    return pieces


def _rule_flags(rule: Mapping) -> frozenset[str] | None:
    values = rule.get("values")
    if values is None:
        return None
    values = values.tolist() if hasattr(values, "tolist") else values
    if not isinstance(values, (list, tuple)):
        return None
    return frozenset(str(v) for v in values if v)


def _rule_level(rule: Mapping) -> int | None:
    value = rule.get("value")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clip(ranges: Iterable[tuple[float, float, Any]], start: float, end: float) -> list:
    """The parts of ``ranges`` inside [start, end], with crosswalk's rounding and merging."""
    start, end = sorted((float(start), float(end)))
    start, end = max(0.0, start), min(1.0, end)
    if not end > start:
        return []
    normal: list[list] = []
    bounded = [(max(0.0, min(s, e)), min(1.0, max(s, e)), v) for s, e, v in ranges]
    for s, e, value in sorted(bounded, key=lambda r: (r[0], r[1])):
        if e <= s:
            continue
        s, e = round(s, _DIGITS), round(e, _DIGITS)
        if normal and normal[-1][2] == value and s <= normal[-1][1]:
            normal[-1][1] = max(normal[-1][1], e)
        else:
            normal.append([s, e, value])
    clipped = []
    for s, e, value in normal:
        s, e = max(start, s), min(end, e)
        if e > s:
            clipped.append((round(s, _DIGITS), round(e, _DIGITS), value))
    return clipped


def _union_length(spans: Iterable[tuple[float, float]]) -> float:
    total, current = 0.0, None
    for start, end in sorted((s, e) for s, e in spans if e > s):
        if current is None or start > current[1]:
            if current is not None:
                total += current[1] - current[0]
            current = [start, end]
        else:
            current[1] = max(current[1], end)
    return total + (current[1] - current[0] if current is not None else 0.0)


def _fraction(clipped: list, is_positive) -> float:
    known = _union_length((s, e) for s, e, _ in clipped)
    if known <= 0:
        return math.nan
    positive = _union_length((s, e) for s, e, v in clipped if is_positive(v))
    return min(max(positive / known, 0.0), 1.0)


def _level_profile(clipped: list) -> tuple[float, float]:
    """(Share of the stretch off the ground, mean sign of the level), NaN if unknown."""
    known = _union_length((s, e) for s, e, _ in clipped)
    if known <= 0:
        return math.nan, math.nan
    up = _union_length((s, e) for s, e, v in clipped if v > 0)
    down = _union_length((s, e) for s, e, v in clipped if v < 0)
    nonzero = _union_length((s, e) for s, e, v in clipped if v != 0) / known
    return min(max(nonzero, 0.0), 1.0), min(max((up - down) / known, -1.0), 1.0)


def _plain_list(value: Any) -> list:
    if _missing(value):
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    return list(value) if isinstance(value, (list, tuple)) else []


def whole_segment_road_flags(bridge: Any, tunnel: Any) -> list[dict[str, Any]]:
    """Overture ``road_flags`` for a segment whose tags cover all of it.

    For networks without Overture's rules (``base_bridge`` and ``base_tunnel`` in
    ``scoring``). The tags are read like a road's (``tag_is_set`` for the bridge,
    ``tunnel_is_set`` for the tunnel); the rule has no ``between``, so it covers the whole
    segment.
    """
    values = [
        f
        for f, tag, is_set in (
            ("is_bridge", bridge, tag_is_set),
            ("is_tunnel", tunnel, tunnel_is_set),
        )
        if is_set(tag)
    ]
    return [{"values": values}] if values else []


def whole_segment_level_rules(layer: Any) -> list[dict[str, Any]]:
    """Overture ``level_rules`` for a segment whose layer covers all of it (``base_layer``).

    The layer is read like a road's (``layer_value``); level 0 needs no rule.
    """
    level = layer_value(layer)
    return [{"value": level}] if level else []


def physical_conflict(physical: np.ndarray) -> np.ndarray:
    """Stacked ways: pairs whose declared bridge, tunnel or level says they are two ways.

    True where the road declares the domain (the value is present) and the two lines
    disagree over more than ``contract.PHYSICAL_CONFLICT_SHARE`` of the aligned stretch: one
    is on a bridge, in a tunnel or off level 0 and the other isn't, or they are on opposite
    sides of level 0. A viaduct over a street, or a subway passage under a sidewalk, is a
    different way however well the lines coincide (MI-1, MI-4). Missing values never
    conflict. This is evidence for the caller's policy, not a change to the probability:
    ``links.pick_links`` drops these pairs unless told not to.

    Args:
        physical: One row per pair, columns in ``PHYSICAL_FEATURE_NAMES`` order.
    """
    physical = np.asarray(physical, dtype=np.float64).reshape(
        -1, len(PHYSICAL_FEATURE_NAMES)
    )
    with np.errstate(invalid="ignore"):
        off_ground = np.fmax.reduce(physical[:, :3], axis=1) > PHYSICAL_CONFLICT_SHARE
        opposite_sides = physical[:, 3] > PHYSICAL_CONFLICT_SHARE
    return off_ground | opposite_sides
