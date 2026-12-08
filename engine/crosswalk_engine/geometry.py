# SPDX-License-Identifier: MIT
"""Distance, offset and shape features for pairs of aligned lines.

Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

import math
from typing import NamedTuple

import numpy as np
import shapely
from shapely import LineString, get_coordinates, line_interpolate_point, points
from shapely import distance as shapely_distance

from .alignment import AlignmentResult, create_subline
from .kernels import (
    angle_diff_numba,
    collinear_gap_ratio_numba,
    compute_continuation_along_heading_numba,
    compute_heading_at_fraction_numba,
    compute_heading_consistency_numba,
    compute_shape_complexity_numba,
)

# Maximum distance value for features (used instead of infinity to avoid XGBoost issues)
# 10km represents "very far" for road segment matching
MAX_DISTANCE_METERS = 10000.0


def percentile_sorted(sorted_values: np.ndarray, q: float) -> float:
    """Exact ``np.percentile(values, q)`` (linear method) on pre-sorted input.

    Args:
        sorted_values: 1-D float64 array sorted ascending, length >= 1,
            without NaNs.
        q: Percentile in [0, 100].

    Returns:
        The interpolated percentile, bitwise-equal to
        ``float(np.percentile(values, q))``.
    """
    n = sorted_values.shape[0]
    if n == 1:
        return float(sorted_values[0])

    # numpy: virtual_indexes = (n - 1) * quantiles, quantiles = q / 100
    virtual_index = (q / 100.0) * (n - 1)
    if virtual_index >= n - 1:
        return float(sorted_values[n - 1])

    previous = math.floor(virtual_index)
    gamma = virtual_index - previous
    a = float(sorted_values[int(previous)])
    b = float(sorted_values[int(previous) + 1])
    diff = b - a
    # numpy's _lerp: uses b - diff*(1-t) when t >= 0.5 for symmetry
    if gamma >= 0.5:
        return b - diff * (1.0 - gamma)
    return a + diff * gamma


def compute_buffer_iou_batch(
    buf_a_array: np.ndarray,
    buf_b_array: np.ndarray,
) -> np.ndarray:
    """Compute buffer IoU for arrays of buffer polygons using vectorized Shapely.

    Uses shapely.intersection and shapely.area on arrays to avoid per-element
    Python overhead. Typically 1.5-3x faster than looping _buffer_iou_from_buffers.

    Args:
        buf_a_array: Array of buffer polygons (dtype=object)
        buf_b_array: Array of buffer polygons (dtype=object)

    Returns:
        Array of IoU values (0-1)
    """
    intersections = shapely.intersection(buf_a_array, buf_b_array)
    int_areas = shapely.area(intersections)
    a_areas = shapely.area(buf_a_array)
    b_areas = shapely.area(buf_b_array)
    union_areas = a_areas + b_areas - int_areas
    return np.where(union_areas > 0, int_areas / union_areas, 0.0)


class BatchGeometricResult(NamedTuple):
    """Results from batch geometric computation.

    All arrays are shape (N,) where N is the number of pairs.
    """

    hausdorff_distances: np.ndarray  # (N,) float64
    buffer_iou_15m: np.ndarray  # (N,) float64
    buffer_iou_5m: np.ndarray  # (N,) float64
    heading_deltas: np.ndarray  # (N,) float64
    overlap_ratios: np.ndarray  # (N,) float64
    lengths_a: np.ndarray  # (N,) float64 - needed downstream
    lengths_b: np.ndarray  # (N,) float64 - needed downstream


def compute_geometric_features_batch(
    lines_a: np.ndarray,
    lines_b: np.ndarray,
) -> BatchGeometricResult:
    """Compute batchable geometric features using vectorized Shapely 2.0 operations.

    This function performs all geometry operations that can be vectorized across
    arrays of LineStrings, avoiding per-pair Python dispatch overhead.

    Note: Callers typically pass aligned portions (via create_subline)
    or full geometries when coverage >= 99.5%. See compute.py for the
    selection logic (ref_geom_aligned / target_geom_aligned).

    Args:
        lines_a: Array of LineString geometries (N,), dtype=object
        lines_b: Array of LineString geometries (N,), dtype=object

    Returns:
        BatchGeometricResult with all batchable geometric features.
    """
    N = len(lines_a)

    # 1. Hausdorff distance - single vectorized call
    hausdorff_dists = shapely.hausdorff_distance(lines_a, lines_b)

    # 2. Lengths - vectorized (needed for overlap_ratio denominator)
    lengths_a = shapely.length(lines_a)
    lengths_b = shapely.length(lines_b)

    # 3. Build 15m buffer arrays — vectorized
    bufs_a_15m = shapely.buffer(lines_a, 15.0, quad_segs=16)
    bufs_b_15m = shapely.buffer(lines_b, 15.0, quad_segs=16)

    # 4. Buffer IoU 15m - vectorized
    iou_15m = compute_buffer_iou_batch(bufs_a_15m, bufs_b_15m)

    # 5. Buffer IoU 5m with an exact short-circuit: the 5m buffers intersect
    # iff the lines come within 10m of each other, so dwithin (cheap, GEOS
    # short-circuits) skips only pairs whose true iou_5m is 0. Gating on
    # iou_15m > 0.3 (the previous heuristic) zeroed legitimate small overlaps.
    iou_5m = np.zeros(N, dtype=np.float64)
    qualifying_mask = shapely.dwithin(lines_a, lines_b, 10.0)
    if qualifying_mask.any():
        bufs_a_5m_q = shapely.buffer(lines_a[qualifying_mask], 5.0, quad_segs=16)
        bufs_b_5m_q = shapely.buffer(lines_b[qualifying_mask], 5.0, quad_segs=16)
        iou_5m[qualifying_mask] = compute_buffer_iou_batch(bufs_a_5m_q, bufs_b_5m_q)

    # 6. Overlap ratio: length(intersection(lines_a, bufs_b_15m)) / lengths_a
    intersections = shapely.intersection(lines_a, bufs_b_15m)
    intersection_lengths = shapely.length(intersections)
    overlap_ratios = np.where(lengths_a > 0, intersection_lengths / lengths_a, 0.0)

    # 7. Heading delta - vectorized via get_point + get_x/get_y + numpy arctan2
    heading_deltas = _compute_heading_deltas_batch(lines_a, lines_b)

    return BatchGeometricResult(
        hausdorff_distances=hausdorff_dists,
        buffer_iou_15m=iou_15m,
        buffer_iou_5m=iou_5m,
        heading_deltas=heading_deltas,
        overlap_ratios=overlap_ratios,
        lengths_a=lengths_a,
        lengths_b=lengths_b,
    )


def _compute_heading_deltas_batch(
    lines_a: np.ndarray,
    lines_b: np.ndarray,
) -> np.ndarray:
    """Compute heading deltas for arrays of LineStrings using vectorized Shapely.

    Uses shapely.get_point to extract first/last points, then numpy for
    arctan2 and angle difference computation.

    Args:
        lines_a: Array of LineString geometries (N,)
        lines_b: Array of LineString geometries (N,)

    Returns:
        Array of heading deltas in degrees (0-90), accounting for bidirectional roads.
    """
    # Get first and last points of each line
    start_a = shapely.get_point(lines_a, 0)
    end_a = shapely.get_point(lines_a, -1)
    start_b = shapely.get_point(lines_b, 0)
    end_b = shapely.get_point(lines_b, -1)

    # Extract x, y coordinates
    sx_a = shapely.get_x(start_a)
    sy_a = shapely.get_y(start_a)
    ex_a = shapely.get_x(end_a)
    ey_a = shapely.get_y(end_a)

    sx_b = shapely.get_x(start_b)
    sy_b = shapely.get_y(start_b)
    ex_b = shapely.get_x(end_b)
    ey_b = shapely.get_y(end_b)

    # Compute headings (0-360 degrees)
    heading_a = np.degrees(np.arctan2(ey_a - sy_a, ex_a - sx_a))
    heading_a = (heading_a + 360) % 360
    heading_b = np.degrees(np.arctan2(ey_b - sy_b, ex_b - sx_b))
    heading_b = (heading_b + 360) % 360

    # Angle difference (0-180)
    diff = np.abs(heading_a - heading_b)
    diff = np.where(diff > 180, 360 - diff, diff)

    # Account for bidirectional roads (0 and 180 both indicate alignment)
    opposite_diff = np.abs(180 - diff)
    return np.minimum(diff, opposite_diff)


def compute_hausdorff_stats(
    line_a: LineString,
    line_b: LineString,
    *,
    coords_a: np.ndarray | None = None,
    coords_b: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute mean and P95 Hausdorff distances (from min distances).

    Standard Hausdorff uses max(min_distances), which is sensitive to
    segmentation/outliers.

    Uses Shapely's vectorized distance function for efficient computation
    of distances from all vertices to the opposite line.

    Args:
        line_a: First geometry (LineString)
        line_b: Second geometry (LineString)
        coords_a: Pre-extracted coordinates for line_a (optional, avoids redundant extraction)
        coords_b: Pre-extracted coordinates for line_b (optional, avoids redundant extraction)

    Returns:
        Tuple of (mean_distance, p95_distance)
    """
    if coords_a is None:
        coords_a = np.array(line_a.coords)
    if coords_b is None:
        coords_b = np.array(line_b.coords)

    if len(coords_a) == 0 or len(coords_b) == 0:
        return float("inf"), float("inf")

    # Create point arrays from coordinates (vectorized)
    points_a = points(coords_a)
    points_b = points(coords_b)

    # Note: prepare() is not used here as it primarily optimizes predicate
    # operations (contains, intersects) in Shapely 2.0, not distance calculations.
    # The vectorized shapely.distance() is already optimized for batch operations.

    # Vectorized distance computation: all points in A to line B
    dists_a_to_b = shapely_distance(points_a, line_b)
    # Vectorized distance computation: all points in B to line A
    dists_b_to_a = shapely_distance(points_b, line_a)

    # Combine all distances
    all_min_dists = np.concatenate([dists_a_to_b, dists_b_to_a])

    mean_dist = float(np.mean(all_min_dists))
    # Exact scalar replacement for np.percentile(all_min_dists, 95) — avoids
    # ~50 µs of numpy quantile machinery per pair (see _exact_stats.py).
    # percentile_sorted contract: 1-D float64, finite (shapely.distance yields
    # finite floats), NaN handled by the fallback branch, q < 100 — the regime
    # where the replica is bitwise-equal to np.percentile (it diverges for
    # +inf inputs at q=100 and for float32; keep those unreachable).
    sorted_dists = np.sort(all_min_dists)
    if np.isnan(sorted_dists[-1]):
        p95_dist = float(np.percentile(all_min_dists, 95))
    else:
        p95_dist = percentile_sorted(sorted_dists, 95.0)

    return mean_dist, p95_dist


def compute_heading_consistency(
    line: LineString,
    sample_interval: float = 10.0,
    *,
    sampled_points: np.ndarray | None = None,
) -> float:
    """Compute how consistent the heading is along the line.

    Returns a value 0-1 where 1 means perfectly straight.

    For short segments (< 2 * sample_interval), uses the line's own vertices
    instead of interpolated samples. This avoids masking all short segments
    as "perfectly straight" (1.0) when they may actually have turns.

    Args:
        line: LineString geometry
        sample_interval: Distance between sample points (meters)
        sampled_points: Pre-extracted sampled points (optional, avoids redundant extraction)

    Returns:
        Consistency score (0-1) where 1 = perfectly straight
    """
    if sampled_points is not None:
        return compute_heading_consistency_numba(sampled_points)

    length = line.length  # hoisted: each .length access is a GEOS call

    if length < sample_interval * 2:
        # Short segment: use actual vertices instead of skipping entirely.
        # Need >= 3 vertices to compute any heading change.
        coords = get_coordinates(line)
        if len(coords) < 3:
            return 1.0  # Genuinely straight (only 2 points = a line)
        return compute_heading_consistency_numba(coords)

    # Normal path: sample points along the line using vectorized Shapely interpolation
    n_samples = max(3, int(length / sample_interval))
    distances = np.linspace(0, length, n_samples)
    pts = line_interpolate_point(line, distances)
    sampled_points = get_coordinates(pts)

    return compute_heading_consistency_numba(sampled_points)


def compute_sinuosity(
    line: LineString,
    *,
    coords: np.ndarray | None = None,
) -> float:
    """Compute sinuosity of a line (ratio of path length to straight-line distance).

    Sinuosity = line_length / straight_distance
    - 1.0 = perfectly straight
    - >1.0 = increasingly curvy
    - NaN for degenerate cases (loops where start == end)

    Args:
        line: LineString geometry
        coords: Pre-extracted coordinates (optional, avoids redundant extraction)

    Returns:
        Sinuosity ratio (>= 1.0), or NaN for degenerate loops.
    """
    if line is None or line.is_empty:
        return 1.0

    line_length = line.length
    if line_length <= 0:
        return 1.0

    if coords is None:
        coords = np.array(line.coords)
    if len(coords) < 2:
        return 1.0

    # Compute straight-line (Euclidean) distance between endpoints
    start = coords[0]
    end = coords[-1]
    straight_distance = np.sqrt(np.sum((end - start) ** 2))

    # Loop case (start == end) — sinuosity is undefined, let imputation handle it
    if straight_distance < 1e-9:
        return float("nan")

    return line_length / straight_distance


def compute_shape_complexity(
    line: LineString,
    angle_threshold: float = 10.0,
    *,
    coords: np.ndarray | None = None,
) -> int:
    """Count significant direction changes (turns) in a line.

    A "significant turn" is where the heading changes by more than
    angle_threshold degrees between consecutive segments.

    Args:
        line: LineString geometry
        angle_threshold: Minimum angle change to count as a turn (degrees)
        coords: Pre-extracted coordinates (optional, avoids redundant extraction)

    Returns:
        Number of significant turns (>= 0)
    """
    if line is None or line.is_empty:
        return 0

    if coords is None:
        coords = np.array(line.coords)

    if len(coords) < 3:
        return 0

    return compute_shape_complexity_numba(coords, angle_threshold)


def compute_collinear_gap_ratio(
    line_a: LineString,
    line_b: LineString,
    heading_threshold: float = 15.0,
    *,
    coords_a: np.ndarray | None = None,
    coords_b: np.ndarray | None = None,
) -> float:
    """Compute along-track overlap fraction for collinear segments.

    This feature addresses the problem where consecutive road segments
    (same street, same direction, but end-to-end) score artificially high
    because name similarity and heading alignment are perfect.

    Algorithm:
    1. Check if segments are collinear (heading_delta < threshold)
    2. If not collinear → return 1.0 (let other features decide)
    3. Project both segments onto their common direction axis
    4. Return the raw overlap fraction (0-1) along that axis

    Args:
        line_a: First geometry (LineString, projected CRS)
        line_b: Second geometry (LineString, projected CRS)
        heading_threshold: Max heading difference to consider collinear (degrees)
        coords_a: Pre-extracted coordinates for line_a (optional, avoids redundant extraction)
        coords_b: Pre-extracted coordinates for line_b (optional, avoids redundant extraction)

    Returns:
        1.0 = not collinear or degenerate (no penalty)
        0.0-1.0 = collinear overlap fraction (0.0 = no overlap, 1.0 = full overlap)

    Example:
        Segment A: (0,0) → (100,0)
        Segment B: (100,0) → (200,0)  # tip-to-tip
        → Returns ~0.0 (no overlap)

        Segment A: (0,0) → (100,0)
        Segment B: (25,0) → (75,0)  # contained within
        → Returns 1.0 (full overlap)
    """
    # Handle degenerate cases
    if line_a.is_empty or line_b.is_empty:
        return 1.0
    if line_a.length <= 0 or line_b.length <= 0:
        return 1.0

    # Use pre-extracted coords if provided, otherwise extract
    if coords_a is None:
        coords_a = np.array(line_a.coords)
    if coords_b is None:
        coords_b = np.array(line_b.coords)

    return collinear_gap_ratio_numba(coords_a, coords_b, heading_threshold)


def compute_edge_distance_rmse(
    line_a: LineString,
    line_b: LineString,
    sample_interval: float = 5.0,
) -> float:
    """Compute bidirectional RMSE of distances at fixed sample intervals.

    Samples points at regular intervals along both lines, measures distances
    to the opposite line, and aggregates with RMSE. This is Hootenanny's
    primary classifier feature for road matching.

    Unlike mean_hausdorff_distance which samples at vertices:
    - This samples at fixed intervals for consistency across different
      vertex densities (different digitization granularities)
    - Uses RMSE aggregation which penalizes large deviations more than mean

    Reuses patterns from:
    - relational.py:176-183 (vectorized line_interpolate_point sampling)
    - geometric.py:509-517 (vectorized shapely_distance)

    Args:
        line_a: First geometry (LineString, projected CRS with meter units)
        line_b: Second geometry (LineString, projected CRS with meter units)
        sample_interval: Distance between sample points in meters (default 5.0)

    Returns:
        RMSE of all bidirectional distances in meters.
        Returns MAX_DISTANCE_METERS for empty/invalid geometries.
    """
    if line_a.is_empty or line_b.is_empty:
        return MAX_DISTANCE_METERS

    len_a, len_b = line_a.length, line_b.length
    if len_a <= 0 or len_b <= 0:
        return MAX_DISTANCE_METERS

    # Sample points along each line (reuses relational.py pattern)
    n_samples_a = max(3, int(len_a / sample_interval))
    n_samples_b = max(3, int(len_b / sample_interval))

    distances_a = np.linspace(0, len_a, n_samples_a)
    distances_b = np.linspace(0, len_b, n_samples_b)

    # Vectorized sampling (reuses shapely pattern)
    points_a = line_interpolate_point(line_a, distances_a)
    points_b = line_interpolate_point(line_b, distances_b)

    # Vectorized distance (reuses compute_hausdorff_stats pattern)
    dists_a_to_b = shapely_distance(points_a, line_b)
    dists_b_to_a = shapely_distance(points_b, line_a)

    # RMSE aggregation (different from mean in hausdorff)
    all_dists = np.concatenate([dists_a_to_b, dists_b_to_a])
    return float(np.sqrt(np.mean(all_dists**2)))


def compute_offset_stats(
    offsets: np.ndarray,
    return_percentile: float | None = None,
) -> tuple[float, float, float, float]:
    """Compute (mean, iqr, p95, pN) offset statistics for one pair.

    Replaces three ``np.percentile`` calls (~50 µs of pure-Python machinery
    each) with one ``np.sort`` plus exact scalar interpolation
    (``percentile_sorted``, bitwise-equal to ``np.percentile``'s linear
    method). ``np.mean`` is kept as-is: its pairwise summation is not
    trivially reproducible, and it is already cheap.

    pN is ``inf`` when ``return_percentile`` is None.
    """
    mean_offset = float(np.mean(offsets))
    sorted_offsets = np.sort(offsets)
    if np.isnan(sorted_offsets[-1]):
        # NaNs present (sort places them last): preserve np.percentile's
        # NaN propagation exactly rather than interpolating around them.
        p25, p75 = np.percentile(offsets, [25, 75])
        offset_iqr = float(p75 - p25)
        offset_p95 = float(np.percentile(offsets, 95))
        offset_pn = (
            float(np.percentile(offsets, return_percentile))
            if return_percentile is not None
            else float("inf")
        )
        return mean_offset, offset_iqr, offset_p95, offset_pn

    # percentile_sorted contract: 1-D float64, finite (shapely.distance yields
    # finite floats), NaN handled by the fallback above, q < 100 — the regime
    # where the replica is bitwise-equal to np.percentile (it diverges for
    # +inf inputs at q=100 and for float32; keep those unreachable).
    p25 = percentile_sorted(sorted_offsets, 25.0)
    p75 = percentile_sorted(sorted_offsets, 75.0)
    offset_iqr = float(p75 - p25)
    offset_p95 = percentile_sorted(sorted_offsets, 95.0)
    offset_pn = (
        percentile_sorted(sorted_offsets, float(return_percentile))
        if return_percentile is not None
        else float("inf")
    )
    return mean_offset, offset_iqr, offset_p95, offset_pn


def compute_perpendicular_offset(
    target_geom: LineString,
    anchor_geom: LineString,
    sample_interval: float = 5.0,
    return_percentile: float | None = None,
) -> tuple[float, float, float] | tuple[float, float, float, float]:
    """Compute perpendicular offset from target to anchor line.

    Samples points along the target line and measures perpendicular
    distance to the anchor. Returns mean offset, IQR (interquartile range),
    and 95th percentile for robust outlier handling.

    Uses Shapely's vectorized functions for efficient batch computation.

    IMPORTANT: Geometries MUST be in a projected CRS (meters).
    Results will be incorrect if geometries are in geographic CRS (degrees).

    Args:
        target_geom: Target geometry (sidewalk, bike lane) in projected CRS
        anchor_geom: Anchor geometry (road centerline) in projected CRS
        sample_interval: Distance between sample points (meters)
        return_percentile: If provided, also return this percentile (e.g., 10 for p10)
            which is useful for diverging carriageways where lower percentiles
            capture the offset of the parallel portion rather than the diverging ends.

    Returns:
        If return_percentile is None:
            Tuple of (mean_offset, offset_iqr, offset_p95)
        If return_percentile is provided:
            Tuple of (mean_offset, offset_iqr, offset_p95, offset_pN)

        - mean_offset: Mean perpendicular distance (meters)
        - offset_iqr: Interquartile range (p75 - p25), robust to outliers
        - offset_p95: 95th percentile of offsets
        - offset_pN: Nth percentile of offsets (only if return_percentile provided)

    Example:
        A sidewalk 3m from a road with consistent offset:
        >>> offset, iqr, p95 = compute_perpendicular_offset(sidewalk, road)
        >>> print(f"Offset: {offset:.1f}m, IQR: {iqr:.2f}m, P95: {p95:.2f}m")
        Offset: 3.0m, IQR: 0.20m, P95: 3.5m
    """
    if target_geom.is_empty or anchor_geom.is_empty:
        if return_percentile is not None:
            return float("inf"), float("inf"), float("inf"), float("inf")
        return float("inf"), float("inf"), float("inf")

    # Sample points along target using vectorized interpolation
    n_samples = max(3, int(target_geom.length / sample_interval))
    distances_along = np.linspace(0, target_geom.length, n_samples)

    # Vectorized point creation using absolute distances (matches original behavior)
    points = line_interpolate_point(target_geom, distances_along, normalized=False)

    # Vectorized distance computation - all points to anchor line
    offsets = shapely_distance(points, anchor_geom)

    mean_offset, offset_iqr, offset_p95, offset_pN = compute_offset_stats(
        offsets, return_percentile
    )

    if return_percentile is not None:
        return mean_offset, offset_iqr, offset_p95, offset_pN

    return mean_offset, offset_iqr, offset_p95


def compute_perpendicular_offset_batch(
    target_geoms: np.ndarray,
    anchor_geoms: np.ndarray,
    sample_interval: float = 5.0,
    return_percentile: float | None = None,
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Batch perpendicular offset for multiple pairs.

    Concatenates sample points across all pairs into single vectorized
    line_interpolate_point and distance calls, reducing Python dispatch
    overhead from O(N) to O(1).

    Args:
        target_geoms: Array of target geometries (shape N).
        anchor_geoms: Array of anchor geometries (shape N).
        sample_interval: Distance between sample points (meters).
        return_percentile: If provided, also return this percentile (e.g., 25
            for p25) as a 4th array. Mirrors compute_perpendicular_offset's
            single-pair option, which sibling detection relies on to capture
            the parallel portion's offset for diverging carriageways.

    Returns:
        If return_percentile is None:
            Tuple of (mean_offsets, iqr_offsets, p95_offsets), each shape (N,).
        If return_percentile is provided:
            Tuple of (mean_offsets, iqr_offsets, p95_offsets, pN_offsets).
        Invalid pairs (empty/None geometries) get inf values.
    """
    N = len(target_geoms)
    mean_offsets = np.full(N, float("inf"))
    iqr_offsets = np.full(N, float("inf"))
    p95_offsets = np.full(N, float("inf"))
    pN_offsets = np.full(N, float("inf"))

    if N == 0:
        if return_percentile is not None:
            return mean_offsets, iqr_offsets, p95_offsets, pN_offsets
        return mean_offsets, iqr_offsets, p95_offsets

    # Determine valid pairs first. Vectorized: shapely.is_missing handles None
    # entries and shapely.is_empty returns False for None, so the combined mask
    # is identical to the previous per-element Python loop
    # (t is not None and a is not None and not is_empty(t) and not is_empty(a)).
    valid_mask = ~(
        shapely.is_missing(target_geoms)
        | shapely.is_missing(anchor_geoms)
        | shapely.is_empty(target_geoms)
        | shapely.is_empty(anchor_geoms)
    )

    if not valid_mask.any():
        if return_percentile is not None:
            return mean_offsets, iqr_offsets, p95_offsets, pN_offsets
        return mean_offsets, iqr_offsets, p95_offsets

    valid_indices = np.where(valid_mask)[0]
    valid_lengths = shapely.length(target_geoms[valid_indices])
    n_samples_per = np.maximum(3, (valid_lengths / sample_interval).astype(int))

    # Boundaries for splitting results back per pair
    boundaries = np.empty(len(valid_indices) + 1, dtype=int)
    boundaries[0] = 0
    np.cumsum(n_samples_per, out=boundaries[1:])
    total_points = int(boundaries[-1])

    # Build repeated geometry arrays using np.repeat (avoids Python loop)
    valid_targets = target_geoms[valid_indices]
    valid_anchors = anchor_geoms[valid_indices]
    repeated_targets = np.repeat(valid_targets, n_samples_per)
    repeated_anchors = np.repeat(valid_anchors, n_samples_per)

    # Build distance array — each pair needs linspace(0, length, n_samples).
    # Construct normalized fractions [0..1] per pair, then scale by length.
    all_distances = np.empty(total_points)
    for j in range(len(valid_indices)):
        start = boundaries[j]
        end = boundaries[j + 1]
        ns = n_samples_per[j]
        all_distances[start:end] = np.linspace(0, valid_lengths[j], ns)

    # Two vectorized Shapely calls for all points across all pairs
    all_points = line_interpolate_point(repeated_targets, all_distances, normalized=False)
    all_dists = shapely_distance(all_points, repeated_anchors)

    # Split by pair and compute per-pair statistics
    for j, vi in enumerate(valid_indices):
        start = boundaries[j]
        end = boundaries[j + 1]
        offsets = all_dists[start:end]

        mean_offsets[vi], iqr_offsets[vi], p95_offsets[vi], pn = compute_offset_stats(
            offsets, return_percentile
        )
        if return_percentile is not None:
            pN_offsets[vi] = pn

    if return_percentile is not None:
        return mean_offsets, iqr_offsets, p95_offsets, pN_offsets
    return mean_offsets, iqr_offsets, p95_offsets


def compute_intersection_overlap_features(
    ref_geom_full,
    target_geom_full,
    alignment: AlignmentResult | None,
) -> dict[str, float]:
    """Compute intersection overlap features for a candidate pair.

    These features encode the "overlap at intersection but doesn't continue"
    false positive pattern. They measure:
    1. How far the target continues past alignment boundary along ref heading
    2. Max heading divergence at alignment boundaries

    Args:
        ref_geom_full: Reference full geometry (LineString, projected CRS)
        target_geom_full: Target full geometry (LineString, projected CRS)
        alignment: Alignment result (None → defaults)

    Returns:
        Dict with post_node_continuation_m, endpoint_heading_divergence
    """
    nan = float("nan")

    if alignment is None:
        return {
            "post_node_continuation_m": nan,
            "endpoint_heading_divergence": nan,
        }

    # Coerce to Python floats: passing np.float64 scalars into @njit functions
    # misses numba's fast C dispatch path and falls back to _compile_for_args
    # on EVERY call (~80 µs of pure-Python overhead each; measured 4+ misses
    # per pair through compute_heading_at_fraction_numba alone). float() is
    # value-preserving, so results are bitwise identical. For the same reason,
    # the numba calls below pass their trailing defaults (look_ahead_m=10.0,
    # dot_threshold=0.5) explicitly — omitted-default calls also miss the fast
    # dispatch path on numba 0.63.
    ref_start = float(alignment.overture_start_frac)
    ref_end = float(alignment.overture_end_frac)
    target_start = float(alignment.dataset_start_frac)
    target_end = float(alignment.dataset_end_frac)
    # Reference boundary physically adjacent to each target boundary. Target
    # fractions are in the target's own digitisation order, so when the target
    # runs opposite to the reference (alignment.is_reversed, ~half of real
    # matches) its start boundary sits at the reference's END boundary.
    reversed_ = bool(alignment.is_reversed)
    ref_at_target_start = ref_end if reversed_ else ref_start
    ref_at_target_end = ref_start if reversed_ else ref_end

    # Pre-compute coordinate arrays and per-segment lengths
    ref_coords = np.array(ref_geom_full.coords)
    target_coords = np.array(target_geom_full.coords)
    ref_length_full = ref_geom_full.length
    target_length_full = target_geom_full.length

    def _seg_lengths(coords):
        """Compute per-segment lengths from coordinate array."""
        diffs = np.diff(coords, axis=0)
        return np.sqrt(diffs[:, 0] ** 2 + diffs[:, 1] ** 2)

    ref_seg_lens = _seg_lengths(ref_coords)
    target_seg_lens = _seg_lengths(target_coords)

    # Tolerance for "fully aligned" check
    FRAC_TOL = 0.01

    # ── 1. Post-node continuation ──────────────────────────────────
    # At each boundary where target has un-aligned remainder, measure
    # how far the remainder continues along the ref heading direction.
    continuation_values = []

    # Check start boundary (target_start > FRAC_TOL means remainder at start)
    has_start_remainder = target_start > FRAC_TOL
    has_end_remainder = target_end < (1.0 - FRAC_TOL)

    if not has_start_remainder and not has_end_remainder:
        # Target fully aligned — no remainder to measure
        post_node_continuation_m = nan
    else:
        if has_start_remainder:
            # Ref heading at the boundary adjacent to the target's start
            ref_heading_start = compute_heading_at_fraction_numba(
                ref_coords, ref_seg_lens, ref_length_full, ref_at_target_start, 10.0
            )
            rad = np.radians(ref_heading_start)
            # float(): np.cos/np.sin return np.float64, which misses numba's
            # fast dispatch (see comment above) — value-preserving coercion.
            hdx, hdy = float(np.cos(rad)), float(np.sin(rad))

            # Target remainder: from 0 to target_start (reversed — walk away from boundary)
            remainder_sub = create_subline(target_geom_full, 0.0, target_start)
            if remainder_sub is not None and remainder_sub.length > 0.5:
                rem_coords = np.array(remainder_sub.coords)
                # Reverse so we walk FROM boundary outward
                rem_coords = rem_coords[::-1].copy()
                cont = compute_continuation_along_heading_numba(rem_coords, hdx, hdy, 0.5)
                continuation_values.append(cont)

        if has_end_remainder:
            # Ref heading at the boundary adjacent to the target's end
            ref_heading_end = compute_heading_at_fraction_numba(
                ref_coords, ref_seg_lens, ref_length_full, ref_at_target_end, 10.0
            )
            rad = np.radians(ref_heading_end)
            hdx, hdy = float(np.cos(rad)), float(np.sin(rad))

            # Target remainder: from target_end to 1.0
            remainder_sub = create_subline(target_geom_full, target_end, 1.0)
            if remainder_sub is not None and remainder_sub.length > 0.5:
                rem_coords = np.array(remainder_sub.coords)
                cont = compute_continuation_along_heading_numba(rem_coords, hdx, hdy, 0.5)
                continuation_values.append(cont)

        if continuation_values:
            post_node_continuation_m = min(continuation_values)
        else:
            post_node_continuation_m = nan

    # ── 2. Endpoint heading divergence ─────────────────────────────
    # Max heading difference between ref and target at alignment boundaries,
    # comparing each target boundary with the physically adjacent ref boundary.
    divergence_values = []

    ref_heading_at_start = compute_heading_at_fraction_numba(
        ref_coords, ref_seg_lens, ref_length_full, ref_at_target_start, 10.0
    )
    target_heading_at_start = compute_heading_at_fraction_numba(
        target_coords, target_seg_lens, target_length_full, target_start, 10.0
    )
    divergence_values.append(angle_diff_numba(ref_heading_at_start, target_heading_at_start))

    ref_heading_at_end = compute_heading_at_fraction_numba(
        ref_coords, ref_seg_lens, ref_length_full, ref_at_target_end, 10.0
    )
    target_heading_at_end = compute_heading_at_fraction_numba(
        target_coords, target_seg_lens, target_length_full, target_end, 10.0
    )
    divergence_values.append(angle_diff_numba(ref_heading_at_end, target_heading_at_end))

    endpoint_heading_divergence = max(divergence_values)

    return {
        "post_node_continuation_m": post_node_continuation_m,
        "endpoint_heading_divergence": endpoint_heading_divergence,
    }
