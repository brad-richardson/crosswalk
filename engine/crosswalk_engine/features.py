# SPDX-License-Identifier: MIT
"""Turn pairs of road lines into the model's feature matrix.

Every feature depends only on the two roads in a pair, so pairs can be split across workers
in any way. Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from shapely import LineString

from .alignment import (
    AlignmentResult,
    align_line_arrays,
    compute_coverage_features,
    create_subline,
)
from .contract import FEATURE_NAMES, PHYSICAL_FEATURE_NAMES
from .geometry import (
    MAX_DISTANCE_METERS,
    compute_collinear_gap_ratio,
    compute_edge_distance_rmse,
    compute_geometric_features_batch,
    compute_hausdorff_stats,
    compute_heading_consistency,
    compute_intersection_overlap_features,
    compute_perpendicular_offset_batch,
    compute_shape_complexity,
    compute_sinuosity,
)
from .names import (
    as_struct,
    compute_name_numeric_match,
    compute_name_similarity,
    resolve_best_name_variant,
)
from .physical import compute_physical_features
from .road_classes import compute_class_similarity, get_expected_half_width

# At or above this coverage the whole line is compared. It is close to 1 so that ends
# trimmed because the roads diverge stay out of the comparison.
FULL_COVERAGE = 0.995


@dataclass(frozen=True)
class Roads:
    """One side of the pairs, one entry per pair: lists, NumPy arrays, or pandas or Arrow columns.

    ``names`` holds Overture ``names`` structs, plain strings or None. ``classes`` and
    ``subclasses`` hold Overture road classes and subclasses, or None.

    Physical evidence (``physical``), all optional. The segments' side reads
    ``road_flags`` and ``level_rules``, Overture's rules with their ``between`` ranges (a
    missing value means no flag and level 0). The roads' side reads ``bridge``, ``tunnel``
    and ``layer``, tags of the whole road, and ``physical_domains``, which of the three each
    road declares. Without a column, the features that need it are NaN.
    """

    lines: Sequence[LineString | None]
    names: Sequence[Any] | None = None
    classes: Sequence[str | None] | None = None
    subclasses: Sequence[str | None] | None = None
    road_flags: Sequence[Any] | None = None
    level_rules: Sequence[Any] | None = None
    bridge: Sequence[Any] | None = None
    tunnel: Sequence[Any] | None = None
    layer: Sequence[Any] | None = None
    physical_domains: Sequence[Any] | None = None

    def __post_init__(self) -> None:
        """Reject columns of different lengths."""
        for column in (
            self.names,
            self.classes,
            self.subclasses,
            self.road_flags,
            self.level_rules,
            self.bridge,
            self.tunnel,
            self.layer,
            self.physical_domains,
        ):
            if column is not None and len(column) != len(self.lines):
                raise ValueError("every column needs one entry per line")


@dataclass(frozen=True)
class PairFeatures:
    """``matrix`` has one row per pair, with columns in ``FEATURE_NAMES`` order.

    ``physical`` has the same rows, with columns in ``PHYSICAL_FEATURE_NAMES`` order, and
    ``model_matrix`` is the two side by side, in ``MODEL_FEATURE_NAMES`` order, as the model
    reads them. A pair with an unusable line (missing, empty, zero length or not a
    LineString) has no alignment and a row of NaN. Don't score those rows: the model returns
    a number for them.
    """

    alignments: list[AlignmentResult | None]
    matrix: np.ndarray
    physical: np.ndarray

    @property
    def model_matrix(self) -> np.ndarray:
        """The columns the model reads, in ``MODEL_FEATURE_NAMES`` order."""
        return np.hstack([self.matrix, self.physical])


def compute_features(ref: Roads, target: Roads) -> PairFeatures:
    """Align each reference line with its target line, and compute the pair's features.

    Args:
        ref: The Overture segments.
        target: The roads being matched to them, in the same order.
    """
    n = len(ref.lines)
    if len(target.lines) != n:
        raise ValueError("ref and target need the same number of lines")
    matrix = np.full((n, len(FEATURE_NAMES)), np.nan)
    alignments: list[AlignmentResult | None] = [None] * n
    ref_names, ref_classes, ref_subclasses = _to_lists(ref)
    target_names, target_classes, target_subclasses = _to_lists(target)
    ref_lines, target_lines = _to_line_array(ref.lines), _to_line_array(target.lines)
    usable = np.flatnonzero(_is_usable(ref_lines) & _is_usable(target_lines))
    if not len(usable):
        return PairFeatures(
            alignments, matrix, np.full((n, len(PHYSICAL_FEATURE_NAMES)), np.nan)
        )

    ref_parts, target_parts = (
        np.empty(len(usable), object),
        np.empty(len(usable), object),
    )
    usable_alignments = align_line_arrays(ref_lines[usable], target_lines[usable])
    for k, i in enumerate(usable):
        alignment = alignments[i] = usable_alignments[k]
        ref_parts[k] = extract_aligned_part(
            ref_lines[i], alignment.overture_start_frac, alignment.overture_end_frac
        )
        target_parts[k] = extract_aligned_part(
            target_lines[i], alignment.dataset_start_frac, alignment.dataset_end_frac
        )

    shapes = compute_geometric_features_batch(ref_parts, target_parts)
    offsets = compute_perpendicular_offset_batch(target_parts, ref_parts)
    for k, i in enumerate(usable):
        alignment, ref_part, target_part = alignments[i], ref_parts[k], target_parts[k]
        ref_class, target_class = ref_classes[i], target_classes[i]
        hausdorff_mean, hausdorff_p95 = compute_hausdorff_stats(ref_part, target_part)
        half_width = (
            get_expected_half_width(ref_class) + get_expected_half_width(target_class)
        ) / 2
        row = {
            "hausdorff_distance_m": _cap(shapes.hausdorff_distances[k]),
            "mean_hausdorff_distance_m": _cap(hausdorff_mean),
            "hausdorff_p95_m": _cap(hausdorff_p95),
            "buffer_iou_5m": shapes.buffer_iou_5m[k],
            "buffer_iou_15m": shapes.buffer_iou_15m[k],
            "heading_delta": shapes.heading_deltas[k],
            "collinear_gap_ratio": compute_collinear_gap_ratio(ref_part, target_part),
            "edge_distance_rmse_m": _cap(
                compute_edge_distance_rmse(ref_part, target_part)
            ),
            "class_similarity": compute_class_similarity(
                ref_class, target_class, ref_subclasses[i], target_subclasses[i]
            ),
            "lateral_offset_m": _cap(offsets.mean[k]),
            "lateral_offset_iqr_m": _cap(offsets.iqr[k]),
            "lateral_offset_p95_m": _cap(offsets.p95[k]),
            "offset_over_expected_halfwidth": offsets.mean[k] / (half_width + 1e-6),
            "sinuosity_ref": compute_sinuosity(ref_part),
            "sinuosity_target": compute_sinuosity(target_part),
            "heading_consistency_target": compute_heading_consistency(target_part),
            "shape_complexity_target": compute_shape_complexity(target_part),
            "min_length_m": min(ref_part.length, target_part.length),
            "aligned_length_m": ref_lines[i].length * alignment.overture_coverage,
        }
        row |= compute_coverage_features(alignment)
        row |= compute_intersection_overlap_features(
            ref_lines[i], target_lines[i], alignment
        )
        row |= _compute_name_features(ref_names[i], target_names[i])
        matrix[i] = [row[name] for name in FEATURE_NAMES]
    physical = compute_physical_features(
        alignments,
        segment_road_flags=_as_list(ref.road_flags),
        segment_level_rules=_as_list(ref.level_rules),
        bridge=_as_list(target.bridge),
        tunnel=_as_list(target.tunnel),
        layer=_as_list(target.layer),
        domains=_as_list(target.physical_domains),
    )
    return PairFeatures(alignments, matrix, physical)


def extract_aligned_part(line: LineString, start: float, end: float) -> LineString:
    """Return the overlapping part of a line, or the whole line when nearly all of it overlaps.

    An overlap of a single point has no line to compare, so that also returns the whole line.
    """
    if end - start >= FULL_COVERAGE:
        return line
    return create_subline(line, start, end) or line


def _compute_name_features(ref_names: Any, target_names: Any) -> dict[str, float]:
    ref_name, target_name = resolve_best_name_variant(
        _to_names_struct(ref_names), _to_names_struct(target_names)
    )
    similarity = compute_name_similarity(ref_name, target_name)
    return {
        "name_levenshtein": similarity["levenshtein_ratio"],
        "name_jaro_winkler": similarity["jaro_winkler"],
        "name_token_sort": similarity["token_sort_ratio"],
        "name_soundex": similarity["soundex_match"],
        "name_metaphone": similarity["metaphone_similarity"],
        "has_name_ref": similarity["has_name_ref"],
        "has_name_target": similarity["has_name_target"],
        "name_is_generic": similarity["name_is_generic"],
        "name_numeric_match": compute_name_numeric_match(ref_name, target_name),
    }


def _to_names_struct(names: Any) -> Any:
    names = as_struct(names)  # a Spark Row, without Arrow
    if isinstance(names, str):
        return {"primary": names}
    # Tables with gaps hold NaN where a name is missing.
    if isinstance(names, Mapping) and not isinstance(names.get("primary"), str):
        return {**names, "primary": None}
    return names


def _to_line_array(lines: Sequence[LineString | None]) -> np.ndarray:
    array = np.empty(len(lines), dtype=object)
    array[:] = list(lines)
    return shapely.force_2d(array)


def _is_usable(lines: np.ndarray) -> np.ndarray:
    is_line = shapely.get_type_id(lines) == shapely.GeometryType.LINESTRING
    # Infinite or NaN coordinates make the length infinite or NaN.
    length = shapely.length(lines)
    return is_line & np.isfinite(length) & (length > 0)


def _to_lists(roads: Roads) -> list[list[Any]]:
    """Return names, classes and subclasses by position, whatever a pandas index says."""
    return [
        [None] * len(roads.lines) if column is None else _as_list(column)
        for column in (roads.names, roads.classes, roads.subclasses)
    ]


def _as_list(column: Sequence[Any] | None) -> list[Any] | None:
    """A column by position, whatever a pandas index says; None stays None."""
    if column is None:
        return None
    if hasattr(column, "to_pylist"):  # Arrow
        return column.to_pylist()
    return list(column)


def _cap(distance: float) -> float:
    return min(distance, MAX_DISTANCE_METERS)
