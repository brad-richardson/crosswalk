# SPDX-License-Identifier: MIT
"""Distance, offset and shape features for pairs of aligned lines.

Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

import math
from typing import NamedTuple

import numpy as np
import shapely
from shapely import LineString, get_coordinates

from .alignment import AlignmentResult, create_subline
from .kernels import (
    angle_diff_numba,
    collinear_gap_ratio_numba,
    compute_continuation_along_heading_numba,
    compute_heading_at_fraction_numba,
    compute_heading_consistency_numba,
    compute_shape_complexity_numba,
)

# Distance features are capped here, because XGBoost rejects infinity.
MAX_DISTANCE_METERS = 10000.0

# A target counts as fully aligned at an end when less than this fraction is left over.
_REMAINDER_TOLERANCE = 0.01
_HEADING_LOOK_AHEAD_M = 10.0
_CONTINUATION_MIN_DOT = 0.5


def percentile_sorted(sorted_values: np.ndarray, q: float) -> float:
    """Return ``np.percentile(values, q)`` for sorted, finite float64 values, bit for bit.

    NumPy's version costs about 50 microseconds a call, which dominates per-pair work.
    Keep both interpolation branches: NumPy uses them, and one alone changes the last bits.
    """
    n = sorted_values.shape[0]
    if n == 1:
        return float(sorted_values[0])
    virtual_index = (q / 100.0) * (n - 1)
    if virtual_index >= n - 1:
        return float(sorted_values[n - 1])
    previous = math.floor(virtual_index)
    gamma = virtual_index - previous
    a = float(sorted_values[int(previous)])
    b = float(sorted_values[int(previous) + 1])
    diff = b - a
    if gamma >= 0.5:
        return b - diff * (1.0 - gamma)
    return a + diff * gamma


class BatchGeometricResult(NamedTuple):
    """One value per pair."""

    hausdorff_distances: np.ndarray
    buffer_iou_15m: np.ndarray
    buffer_iou_5m: np.ndarray
    heading_deltas: np.ndarray


def compute_geometric_features_batch(
    lines_a: np.ndarray, lines_b: np.ndarray
) -> BatchGeometricResult:
    """Compute the features that Shapely can vectorize over arrays of line pairs."""
    iou_5m = np.zeros(len(lines_a), dtype=np.float64)
    # 5 m buffers can only intersect when the lines come within 10 m of each other.
    near = shapely.dwithin(lines_a, lines_b, 10.0)
    if near.any():
        iou_5m[near] = _compute_buffer_iou_batch(lines_a[near], lines_b[near], 5.0)
    return BatchGeometricResult(
        hausdorff_distances=shapely.hausdorff_distance(lines_a, lines_b),
        buffer_iou_15m=_compute_buffer_iou_batch(lines_a, lines_b, 15.0),
        buffer_iou_5m=iou_5m,
        heading_deltas=_compute_heading_deltas_batch(lines_a, lines_b),
    )


def _compute_buffer_iou_batch(
    lines_a: np.ndarray, lines_b: np.ndarray, radius: float
) -> np.ndarray:
    buffers_a = shapely.buffer(lines_a, radius, quad_segs=16)
    buffers_b = shapely.buffer(lines_b, radius, quad_segs=16)
    intersection = shapely.area(shapely.intersection(buffers_a, buffers_b))
    union = shapely.area(buffers_a) + shapely.area(buffers_b) - intersection
    return np.where(union > 0, intersection / union, 0.0)


def _compute_heading_deltas_batch(
    lines_a: np.ndarray, lines_b: np.ndarray
) -> np.ndarray:
    """Angle between end-to-end headings (0-90 degrees), ignoring digitising direction."""

    def headings(lines: np.ndarray) -> np.ndarray:
        start, end = shapely.get_point(lines, 0), shapely.get_point(lines, -1)
        dy = shapely.get_y(end) - shapely.get_y(start)
        dx = shapely.get_x(end) - shapely.get_x(start)
        return (np.degrees(np.arctan2(dy, dx)) + 360) % 360

    diff = np.abs(headings(lines_a) - headings(lines_b))
    diff = np.where(diff > 180, 360 - diff, diff)
    return np.minimum(diff, np.abs(180 - diff))


def compute_hausdorff_stats(
    line_a: LineString, line_b: LineString
) -> tuple[float, float]:
    """Return the mean and 95th percentile distance from each line's vertices to the other line."""
    distances = np.concatenate(
        [
            shapely.distance(shapely.points(get_coordinates(line_a)), line_b),
            shapely.distance(shapely.points(get_coordinates(line_b)), line_a),
        ]
    )
    ordered = np.sort(distances)
    # NaN sorts last, and percentile_sorted does not handle it.
    p95 = float("nan") if np.isnan(ordered[-1]) else percentile_sorted(ordered, 95.0)
    return float(np.mean(distances)), p95


def compute_heading_consistency(
    line: LineString, sample_interval: float = 10.0
) -> float:
    """Return how straight a line is, from 0 to 1 (1 is perfectly straight)."""
    length = line.length
    if length < sample_interval * 2:
        # Too short to sample: use the vertices, so a short bend isn't called straight.
        coords = get_coordinates(line)
        return compute_heading_consistency_numba(coords) if len(coords) >= 3 else 1.0
    distances = np.linspace(0, length, max(3, int(length / sample_interval)))
    samples = shapely.line_interpolate_point(line, distances)
    return compute_heading_consistency_numba(get_coordinates(samples))


def compute_sinuosity(line: LineString) -> float:
    """Return length divided by end-to-end distance (at least 1), or NaN for a closed loop."""
    length = line.length
    if length <= 0:
        return 1.0
    coords = get_coordinates(line)
    straight = np.sqrt(np.sum((coords[-1] - coords[0]) ** 2))
    return float("nan") if straight < 1e-9 else length / straight


def compute_shape_complexity(line: LineString, angle_threshold: float = 10.0) -> int:
    """Count the turns sharper than ``angle_threshold`` degrees."""
    return compute_shape_complexity_numba(get_coordinates(line), angle_threshold)


def compute_collinear_gap_ratio(
    line_a: LineString, line_b: LineString, heading_threshold: float = 15.0
) -> float:
    """Return how much two collinear lines overlap along their shared direction (0-1).

    Consecutive pieces of one street look alike but meet end to end, which gives 0.
    Lines that aren't collinear, or have no length, give 1.
    """
    if line_a.length <= 0 or line_b.length <= 0:
        return 1.0
    return collinear_gap_ratio_numba(
        get_coordinates(line_a), get_coordinates(line_b), heading_threshold
    )


def compute_edge_distance_rmse(
    line_a: LineString, line_b: LineString, sample_interval: float = 5.0
) -> float:
    """Return the RMS distance between lines, sampled evenly along both.

    Even sampling makes this independent of vertex density, unlike the Hausdorff statistics.
    """
    length_a, length_b = line_a.length, line_b.length
    if length_a <= 0 or length_b <= 0:
        return MAX_DISTANCE_METERS

    def distances(line: LineString, length: float, other: LineString) -> np.ndarray:
        along = np.linspace(0, length, max(3, int(length / sample_interval)))
        return shapely.distance(shapely.line_interpolate_point(line, along), other)

    both = np.concatenate(
        [distances(line_a, length_a, line_b), distances(line_b, length_b, line_a)]
    )
    return float(np.sqrt(np.mean(both**2)))


class OffsetStats(NamedTuple):
    """Distances in metres from points along one line to the other line."""

    mean: float
    iqr: float
    p95: float
    p25: float


def compute_offset_stats(offsets: np.ndarray) -> OffsetStats:
    """Summarise one pair's sampled offsets."""
    ordered = np.sort(offsets)
    if np.isnan(ordered[-1]):
        return OffsetStats(*[float("nan")] * 4)
    p25 = percentile_sorted(ordered, 25.0)
    p75 = percentile_sorted(ordered, 75.0)
    return OffsetStats(
        float(np.mean(offsets)), float(p75 - p25), percentile_sorted(ordered, 95.0), p25
    )


def compute_perpendicular_offset_batch(
    lines: np.ndarray, anchors: np.ndarray, sample_interval: float = 5.0
) -> OffsetStats:
    """Measure how far each line runs from its anchor, sampled evenly along the line.

    Returns:
        ``OffsetStats`` holding one array per statistic. Missing or empty lines give infinity.
    """
    stats = np.full((len(lines), 4), np.inf)
    usable = np.flatnonzero(
        ~(
            shapely.is_missing(lines)
            | shapely.is_missing(anchors)
            | shapely.is_empty(lines)
            | shapely.is_empty(anchors)
        )
    )
    if len(usable):
        lengths = shapely.length(lines[usable])
        counts = np.maximum(3, (lengths / sample_interval).astype(int))
        along = np.concatenate(
            [
                np.linspace(0, length, n)
                for length, n in zip(lengths, counts, strict=False)
            ]
        )
        samples = shapely.line_interpolate_point(
            np.repeat(lines[usable], counts), along
        )
        offsets = shapely.distance(samples, np.repeat(anchors[usable], counts))
        ends = np.cumsum(counts)
        for i, start, end in zip(usable, ends - counts, ends, strict=False):
            stats[i] = compute_offset_stats(offsets[start:end])
    return OffsetStats(*stats.T)


def compute_intersection_overlap_features(
    ref_line: LineString, target_line: LineString, alignment: AlignmentResult | None
) -> dict[str, float]:
    """Describe what the two full lines do where their overlap ends.

    Roads that only share a junction overlap briefly and then part ways:

    * ``post_node_continuation_m``: how far the rest of the target carries on in the
      reference's direction (the smaller end), or NaN when the target is fully aligned.
    * ``endpoint_heading_divergence``: the larger angle between the lines at the two ends.
    """
    if alignment is None:
        nan = float("nan")
        return {"post_node_continuation_m": nan, "endpoint_heading_divergence": nan}

    # Plain floats: NumPy scalars miss numba's fast dispatch (about 80 microseconds a call).
    # That is also why the calls below pass every argument.
    target_start = float(alignment.dataset_start_frac)
    target_end = float(alignment.dataset_end_frac)
    ref_coords, target_coords = get_coordinates(ref_line), get_coordinates(target_line)
    ref_lengths, target_lengths = (
        _segment_lengths(ref_coords),
        _segment_lengths(target_coords),
    )
    ref_length, target_length = ref_line.length, target_line.length

    def ref_heading(fraction: float) -> float:
        return compute_heading_at_fraction_numba(
            ref_coords, ref_lengths, ref_length, fraction, _HEADING_LOOK_AHEAD_M
        )

    def target_heading(fraction: float) -> float:
        return compute_heading_at_fraction_numba(
            target_coords,
            target_lengths,
            target_length,
            fraction,
            _HEADING_LOOK_AHEAD_M,
        )

    # Compare each target end with the reference end beside it, whichever way it was digitised.
    ref_heading_at_start = ref_heading(float(alignment.ref_frac_at_target_start))
    ref_heading_at_end = ref_heading(float(alignment.ref_frac_at_target_end))

    continuations = []
    if target_start > _REMAINDER_TOLERANCE:
        remainder = create_subline(target_line, 0.0, target_start)
        continuations += _measure_continuation(
            remainder, ref_heading_at_start, from_end=True
        )
    if target_end < 1.0 - _REMAINDER_TOLERANCE:
        remainder = create_subline(target_line, target_end, 1.0)
        continuations += _measure_continuation(
            remainder, ref_heading_at_end, from_end=False
        )

    return {
        "post_node_continuation_m": min(continuations, default=float("nan")),
        "endpoint_heading_divergence": max(
            angle_diff_numba(ref_heading_at_start, target_heading(target_start)),
            angle_diff_numba(ref_heading_at_end, target_heading(target_end)),
        ),
    }


def _segment_lengths(coords: np.ndarray) -> np.ndarray:
    steps = np.diff(coords, axis=0)
    return np.sqrt(steps[:, 0] ** 2 + steps[:, 1] ** 2)


def _measure_continuation(
    remainder: LineString | None, heading: float, *, from_end: bool
) -> list[float]:
    """Walk the unmatched piece away from the overlap; empty when it is too short to judge."""
    if remainder is None or remainder.length <= 0.5:
        return []
    coords = get_coordinates(remainder)
    if from_end:
        coords = coords[::-1].copy()
    angle = np.radians(heading)
    return [
        compute_continuation_along_heading_numba(
            coords, float(np.cos(angle)), float(np.sin(angle)), _CONTINUATION_MIN_DOT
        )
    ]
