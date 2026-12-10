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

Without these columns every pair scores on geometry, names and classes alone, as before.

The output has the same rows in the same order. Every value but the ids is missing for a pair
that can't be compared, because a line is missing, broken, empty, of zero length or not a
LineString, or because the segment's subtype is given and isn't ``road`` (rail and water):

=====================================  =====================================================
``id``, ``base_id``                    As in the input
``probability``                        That the two are the same road, where they overlap
``start``, ``end``                     The overlap, as fractions (0-1) of the road's length
``base_start``, ``base_end``           The overlap, as fractions of the segment's length
``is_reversed``                        Whether the two lines run in opposite directions
=====================================  =====================================================

Fractions follow each line's own direction, so ``start`` is never above ``end``. When
``is_reversed`` is true, ``start`` lies beside ``base_end``.
"""

import re

import numpy as np
import pandas as pd
import shapely

from .contract import ROAD_SUBTYPE
from .features import PairFeatures, Roads, compute_features
from .model import MatchModel
from .projection import project_pairs_to_metres


def score_pairs(pairs: pd.DataFrame, model: MatchModel) -> pd.DataFrame:
    """Return the match probability and the overlap for each pair of roads.

    Raises:
        ValueError: If a geometry isn't WKB (as bytes or hex), or any coordinate isn't a
            longitude and latitude in degrees.
    """
    result = pair_features(pairs)
    overlaps = np.full((len(pairs), 4), np.nan)
    is_reversed = pd.array([None] * len(pairs), dtype="boolean")
    for i, alignment in enumerate(result.alignments):
        if alignment is not None:
            overlaps[i] = (
                alignment.dataset_start_frac,
                alignment.dataset_end_frac,
                alignment.overture_start_frac,
                alignment.overture_end_frac,
            )
            is_reversed[i] = alignment.is_reversed
    return pd.DataFrame(
        {
            "id": pairs["id"],
            "base_id": pairs["base_id"],
            "probability": model.calibrate(model.predict_raw_scores(result.model_matrix)),
            "start": overlaps[:, 0],
            "end": overlaps[:, 1],
            "base_start": overlaps[:, 2],
            "base_end": overlaps[:, 3],
            "is_reversed": is_reversed,
        },
        index=pairs.index,
    )


def pair_features(pairs: pd.DataFrame) -> PairFeatures:
    """Project each pair to metres and compute its features: ``score_pairs`` without the model.

    Takes the same table as ``score_pairs``.
    """
    target_lines = _read_lines(pairs["geometry"])
    ref_lines = _read_lines(pairs["base_geometry"])
    if "base_subtype" in pairs:
        subtype = pairs["base_subtype"]
        ref_lines[(subtype.notna() & (subtype != ROAD_SUBTYPE)).to_numpy(dtype=bool)] = None
    ref_lines, target_lines = project_pairs_to_metres(ref_lines, target_lines)
    return compute_features(
        _build_roads(pairs, ref_lines, "base_", _SEGMENT_PHYSICAL),
        _build_roads(pairs, target_lines, "", _ROAD_PHYSICAL),
    )


# Physical columns each side reads, as named in ``Roads``.
_SEGMENT_PHYSICAL = ("road_flags", "level_rules")
_ROAD_PHYSICAL = ("bridge", "tunnel", "layer", "physical_domains")


def _read_lines(wkb: pd.Series) -> np.ndarray:
    """Parse WKB, with None for anything unreadable.

    Raises:
        ValueError: For a value that isn't WKB at all, such as WKT text or a shapely object,
            which would otherwise leave every row unscored.
    """
    values = wkb.to_numpy(dtype=object, na_value=None)
    # Spark's toPandas returns bytearrays when Arrow is off.
    values = [
        bytes(value) if isinstance(value, bytearray | memoryview) else value for value in values
    ]
    for value in values:
        if value is not None and not isinstance(value, bytes) and not _is_hex(value):
            shown = repr(value)[:40]
            raise ValueError(f"{wkb.name} must hold WKB bytes or hex (or None), not {shown}")
    return shapely.from_wkb(np.array(values, dtype=object), on_invalid="ignore")


def _is_hex(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX.fullmatch(value))


_HEX = re.compile(r"[0-9A-Fa-f]*")


def _build_roads(
    pairs: pd.DataFrame, lines: np.ndarray, prefix: str, physical: tuple[str, ...]
) -> Roads:
    def column(name: str):
        return pairs[f"{prefix}{name}"].to_list() if f"{prefix}{name}" in pairs else None

    return Roads(
        lines,
        *(column(name) for name in ("names", "class", "subclass")),
        **{name: column(name) for name in physical},
    )
