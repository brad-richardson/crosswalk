# SPDX-License-Identifier: MIT
"""Score a table of road pairs.

The input has one row per pair. ``id`` is the road being matched and ``base_id`` the Overture
segment:

=====================================  =====================================================
``id``, ``base_id``                    Any identifiers, copied to the output
``geometry``, ``base_geometry``        LineStrings as WKB, in longitude and latitude
``names``, ``base_names``              Optional. Strings or Overture ``names`` structs
``class``, ``base_class``              Optional. Overture road classes
``subclass``, ``base_subclass``        Optional. Overture road subclasses
``base_subtype``                       Optional. The segment's Overture subtype. Only
                                       ``road`` segments are compared; without this column,
                                       pass road segments only
=====================================  =====================================================

Optional physical evidence: whether the two are on the same deck. It is compared over the
stretch where they overlap only (``physical``), and only for roads that declare it:

=====================================  =====================================================
``base_road_flags``                    The segment's Overture ``road_flags`` (``values`` and
                                       ``between``). Missing means no flag
``base_level_rules``                   The segment's Overture ``level_rules`` (``value`` and
                                       ``between``). Missing means level 0
``physical_domains``                   What the road declares: a list of ``bridge``,
                                       ``tunnel`` and ``layer``, or one string of them
                                       separated by commas. OSM ways declare all three;
                                       other sources declare none (engine README).
                                       Missing or empty: no physical features for that pair
``bridge``, ``tunnel``                 The road's tags, for the whole road. Any value but
                                       ``no`` (or false) is a bridge or tunnel; missing is not
``layer``                              The road's layer, for the whole road. Missing is 0
=====================================  =====================================================

Networks without Overture's rules may give the segment's tags for the whole segment instead,
which is less precise: a bridge on part of a long segment makes all of it a bridge.

=====================================  =====================================================
``base_bridge``, ``base_tunnel``       Optional. The segment's tags, for the whole segment,
                                       read like the road's ``bridge`` and ``tunnel``. Either
                                       stands for ``base_road_flags``: missing is no flag
``base_layer``                         Optional. The segment's layer, for the whole segment,
                                       read like ``layer``. Stands for ``base_level_rules``
=====================================  =====================================================

They give the features that the same whole-segment rules would (a rule without
``between``), so don't give both forms for one domain.

Without these columns every pair scores on geometry, names and classes alone, as before.

The output has the same rows in the same order. Every value but the ids and versions is missing for a pair
that can't be compared, because a line is missing, broken, empty, of zero length or not a
LineString, or because the segment's subtype is given and isn't ``road`` (rail and water):

=====================================  =====================================================
``id``, ``base_id``                    As in the input
``probability``                        That the two are the same road, where they overlap
``start``, ``end``                     The overlap, as fractions (0-1) of the road's length
``base_start``, ``base_end``           The overlap, as fractions of the segment's length
``is_reversed``                        Whether the two lines run in opposite directions
``raw_score``                          The model's score before calibration
``engine_version``                     ``crosswalk_engine.__version__``
``model_version``                      ``MatchModel.version``, a hash of the model's files
``feature_version``                    ``contract.FEATURE_VERSION``
``physical_conflict``                  Stacked ways: the road declares a domain and the two
                                       disagree on bridge, tunnel or level over most of the
                                       overlap (``physical.physical_conflict``). Evidence,
                                       not part of ``probability``: ``links.pick_links``
                                       never links these pairs unless told to. False when
                                       the road declares nothing; missing (NA) where the
                                       pair isn't scored, like ``is_reversed``. Last, so
                                       score tables from before engine 0.3.0 keep their
                                       column positions
=====================================  =====================================================

The versions are filled in on every row, scored or not. Columns named in ``pass_through``
follow, copied from the input as they are.

Fractions measure distance along each line projected into the UTM zone of the segment's
first point. Use that same projection to cut either line. Interpolating in longitude and
latitude instead can move the endpoints, especially where the line bends.
Fractions follow each line's own direction, so ``start`` is never above ``end``. When
``is_reversed`` is true, ``start`` lies beside ``base_end``.

**Each id names one line.** The fractions refer to it, so an id given with two different
lines (a road split at the antimeridian that kept its id, say) is refused: give each piece
its own id. The output keeps the input's index, which identifies each row even where a pair
of ids repeats. ``spark.score_nearby_pairs`` gives the same rows for the same pairs, but
Spark has no index: its rows are told apart by (``id``, ``base_id``) only, so
``spark.find_nearby_pairs`` refuses a repeated id.
"""

import re
from collections.abc import Sequence

import numpy as np
import pandas as pd
import shapely

from . import __version__
from .contract import FEATURE_VERSION, ROAD_SUBTYPE
from .features import PairFeatures, Roads, compute_features
from .ids import check_one_line_per_id
from .model import MatchModel
from .physical import (
    physical_conflict,
    whole_segment_level_rules,
    whole_segment_road_flags,
)
from .projection import project_pairs_to_metres

# The output's columns, before any pass-through ones.
OUTPUT_COLUMNS = (
    "id",
    "base_id",
    "probability",
    "start",
    "end",
    "base_start",
    "base_end",
    "is_reversed",
    "raw_score",
    "engine_version",
    "model_version",
    "feature_version",
    "physical_conflict",
)


def score_pairs(
    pairs: pd.DataFrame, model: MatchModel, pass_through: Sequence[str] = ()
) -> pd.DataFrame:
    """Return the match probability and the overlap for each pair of roads.

    Args:
        pairs: One row per pair, as in the module docstring.
        model: The model, from ``MatchModel.load`` or ``MatchModel.load_bundled``.
        pass_through: Input columns to copy to the output as they are, after the others.

    Raises:
        ValueError: If a geometry isn't WKB (as bytes or hex), any coordinate isn't a
            longitude and latitude in degrees, one id comes with two different lines, or a
            ``pass_through`` column is missing or has the name of an output column.
    """
    pass_through = check_pass_through(pairs.columns, pass_through, OUTPUT_COLUMNS)
    result = pair_features(pairs)
    overlaps = np.full((len(pairs), 4), np.nan)
    is_reversed = pd.array([None] * len(pairs), dtype="boolean")
    conflict = pd.array(physical_conflict(result.physical), dtype="boolean")
    for i, alignment in enumerate(result.alignments):
        if alignment is not None:
            overlaps[i] = (
                alignment.dataset_start_frac,
                alignment.dataset_end_frac,
                alignment.overture_start_frac,
                alignment.overture_end_frac,
            )
            is_reversed[i] = alignment.is_reversed
        else:
            conflict[i] = pd.NA
    raw_scores = model.predict_raw_scores(result.model_matrix)
    return pd.DataFrame(
        {
            "id": pairs["id"],
            "base_id": pairs["base_id"],
            "probability": model.calibrate(raw_scores),
            "start": overlaps[:, 0],
            "end": overlaps[:, 1],
            "base_start": overlaps[:, 2],
            "base_end": overlaps[:, 3],
            "is_reversed": is_reversed,
            "raw_score": raw_scores,
            "engine_version": pd.Series(__version__, index=pairs.index, dtype=object),
            "model_version": pd.Series(model.version, index=pairs.index, dtype=object),
            "feature_version": pd.Series(
                FEATURE_VERSION, index=pairs.index, dtype=object
            ),
            "physical_conflict": conflict,
            **{column: pairs[column] for column in pass_through},
        },
        index=pairs.index,
    )


def check_pass_through(
    columns: Sequence[str], pass_through: Sequence[str], taken: Sequence[str]
) -> list[str]:
    """Return the pass-through columns as a list, refusing missing or clashing names."""
    if isinstance(pass_through, str):
        raise ValueError(  # noqa: TRY004 - the error callers get
            "pass_through must be a list of column names, not one string"
        )
    pass_through = list(pass_through)
    missing = [c for c in pass_through if c not in columns]
    if missing:
        raise ValueError(
            f"pass_through names columns that aren't there: {', '.join(missing)}"
        )
    clashing = sorted(set(pass_through) & set(taken))
    if clashing:
        raise ValueError(f"pass_through names output columns: {', '.join(clashing)}")
    if len(set(pass_through)) != len(pass_through):
        raise ValueError("pass_through names a column twice")
    return pass_through


def pair_features(pairs: pd.DataFrame) -> PairFeatures:
    """Project each pair to metres and compute its features: ``score_pairs`` without the model.

    Takes the same table as ``score_pairs``.
    """
    target_lines = _read_lines(pairs["geometry"])
    ref_lines = _read_lines(pairs["base_geometry"])
    check_one_line_per_id(pairs["id"], target_lines, "pairs")
    check_one_line_per_id(pairs["base_id"], ref_lines, "pairs")
    if "base_subtype" in pairs:
        subtype = pairs["base_subtype"]
        ref_lines[
            (subtype.notna() & (subtype != ROAD_SUBTYPE)).to_numpy(dtype=bool)
        ] = None
    ref_lines, target_lines = project_pairs_to_metres(ref_lines, target_lines)
    return compute_features(
        _build_roads(
            pairs, ref_lines, "base_", _SEGMENT_PHYSICAL, _segment_physical(pairs)
        ),
        _build_roads(pairs, target_lines, "", _ROAD_PHYSICAL),
    )


# Physical columns each side reads, as named in ``Roads``.
_SEGMENT_PHYSICAL = ("road_flags", "level_rules")
_ROAD_PHYSICAL = ("bridge", "tunnel", "layer", "physical_domains")


def _segment_physical(pairs: pd.DataFrame) -> dict[str, list]:
    """Overture rules made from whole-segment tags (``base_bridge``, ...), where given.

    Raises:
        ValueError: If a domain is given both ways.
    """
    found: dict[str, list] = {}
    flags = [c for c in ("base_bridge", "base_tunnel") if c in pairs]
    if flags:
        if "base_road_flags" in pairs:
            raise ValueError(f"give base_road_flags or {' and '.join(flags)}, not both")
        bridge, tunnel = (
            pairs[c].to_list() if c in pairs else [None] * len(pairs)
            for c in ("base_bridge", "base_tunnel")
        )
        found["road_flags"] = [
            whole_segment_road_flags(b, t) for b, t in zip(bridge, tunnel, strict=True)
        ]
    if "base_layer" in pairs:
        if "base_level_rules" in pairs:
            raise ValueError("give base_level_rules or base_layer, not both")
        found["level_rules"] = [
            whole_segment_level_rules(v) for v in pairs["base_layer"]
        ]
    return found


def _read_lines(wkb: pd.Series) -> np.ndarray:
    """Parse WKB, with None for anything unreadable.

    Raises:
        ValueError: For a value that isn't WKB at all, such as WKT text or a shapely object,
            which would otherwise leave every row unscored.
    """
    values = wkb.to_numpy(dtype=object, na_value=None)
    # Spark's toPandas returns bytearrays when Arrow is off.
    values = [
        bytes(value) if isinstance(value, bytearray | memoryview) else value
        for value in values
    ]
    for value in values:
        if value is not None and not isinstance(value, bytes) and not _is_hex(value):
            shown = repr(value)[:40]
            raise ValueError(
                f"{wkb.name} must hold WKB bytes or hex (or None), not {shown}"
            )
    return shapely.from_wkb(np.array(values, dtype=object), on_invalid="ignore")


def _is_hex(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


_HEX = re.compile(r"[0-9A-Fa-f]*")


def _build_roads(
    pairs: pd.DataFrame,
    lines: np.ndarray,
    prefix: str,
    physical: tuple[str, ...],
    given: dict[str, list] | None = None,
) -> Roads:
    def column(name: str):
        if given and name in given:
            return given[name]
        return (
            pairs[f"{prefix}{name}"].to_list() if f"{prefix}{name}" in pairs else None
        )

    return Roads(
        lines,
        *(column(name) for name in ("names", "class", "subclass")),
        **{name: column(name) for name in physical},
    )
