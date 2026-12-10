# SPDX-License-Identifier: MIT
"""Find where two lines overlap, as fractions along each line.

Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

from dataclasses import dataclass

import numpy as np
import shapely
from shapely import LineString
from shapely.ops import substring

from ._jit import njit

# An overlap ends where the lines are further apart than the larger of 20 m and 3 scoring
# buffers, or where their directions differ by more than about 60 degrees.
DIVERGENCE_DISTANCE_MULTIPLIER = 3.0
DIVERGENCE_MIN_DISTANCE_M = 20.0
DIVERGENCE_PARALLELNESS_THRESHOLD = 0.5

# Overlaps shorter than this are checked for being two tips that touch at a junction.
JUNCTION_MAX_OVERLAP_M = 20.0

# Search from the target's ends too when that scores this many times better than its midpoint,
# which happens when the lines barely overlap.
_ENDPOINT_SEED_THRESHOLD = 5.0
_SEED_BUFFER_FRACTION = 0.5
_MIN_GRID_SAMPLES = 2
# An overlap shorter than this fraction of a line is one point (see ``_alignment_result``).
MIN_OVERLAP_FRACTION = 1e-9


@dataclass
class AlignmentResult:
    """Where two lines overlap, as fractions (0-1) along each line in its own direction.

    ``overture_*`` is the reference and ``dataset_*`` the target. Start is always below end.
    When ``is_reversed`` is true the lines were digitised in opposite directions, so the
    target's start lies beside the reference's end.
    """

    overture_start_frac: float
    overture_end_frac: float
    dataset_start_frac: float
    dataset_end_frac: float
    is_reversed: bool = False

    @property
    def overture_coverage(self) -> float:
        """Fraction of the reference that overlaps."""
        return self.overture_end_frac - self.overture_start_frac

    @property
    def dataset_coverage(self) -> float:
        """Fraction of the target that overlaps."""
        return self.dataset_end_frac - self.dataset_start_frac

    @property
    def target_from_frac(self) -> float:
        """Target fraction beside the reference's start."""
        return self.dataset_end_frac if self.is_reversed else self.dataset_start_frac

    @property
    def target_to_frac(self) -> float:
        """Target fraction beside the reference's end."""
        return self.dataset_start_frac if self.is_reversed else self.dataset_end_frac

    @property
    def ref_frac_at_target_start(self) -> float:
        """Reference fraction beside the target's start."""
        return self.overture_end_frac if self.is_reversed else self.overture_start_frac

    @property
    def ref_frac_at_target_end(self) -> float:
        """Reference fraction beside the target's end."""
        return self.overture_start_frac if self.is_reversed else self.overture_end_frac


@njit
def _interpolate_along_line(
    coords: np.ndarray, distances: np.ndarray, t: float
) -> tuple[float, float]:
    """Return the point ``t`` metres along a line, clamped to its ends."""
    if t <= 0:
        return coords[0, 0], coords[0, 1]
    if t >= distances[-1]:
        return coords[-1, 0], coords[-1, 1]

    # Binary search for the segment containing t
    idx = np.searchsorted(distances, t)
    if idx == 0:
        idx = 1

    # Linear interpolation within segment
    d0 = distances[idx - 1]
    d1 = distances[idx]
    frac = (t - d0) / (d1 - d0) if d1 > d0 else 0.0

    x = coords[idx - 1, 0] + frac * (coords[idx, 0] - coords[idx - 1, 0])
    y = coords[idx - 1, 1] + frac * (coords[idx, 1] - coords[idx - 1, 1])
    return x, y


@njit
def _get_score_numba(
    overture_coords: np.ndarray,
    overture_distances: np.ndarray,
    overture_length: float,
    dataset_coords: np.ndarray,
    dataset_distances: np.ndarray,
    dataset_length: float,
    dx: float,
    buffer_distance: float,
    num_samples: int = 16,
) -> float:
    """Score how well two lines agree when the target is slid ``dx`` metres along the reference.

    Samples that are close together and point the same way add more. An overlap shorter than
    ``buffer_distance`` is scaled down: its samples are nearly one point, so a touching end
    would otherwise outscore a real overlap.
    """
    # Determine the overlapping region
    comparison_start = max(0.0, dx)
    comparison_end = min(overture_length, dataset_length + dx)
    comparison_length = comparison_end - comparison_start

    if comparison_length <= 0.0:
        return 0.0

    sqsum = 0.0
    pa_x, pa_y = 0.0, 0.0
    pb_x, pb_y = 0.0, 0.0
    has_prev = False

    # Ensure at least 2 samples to avoid division by zero
    if num_samples < 2:
        num_samples = 2

    # Sample points along the overlapping portion
    for i in range(num_samples):
        t = comparison_start + (comparison_end - comparison_start) * i / (num_samples - 1)

        # Interpolate points
        a_x, a_y = _interpolate_along_line(overture_coords, overture_distances, t)
        b_x, b_y = _interpolate_along_line(dataset_coords, dataset_distances, t - dx)

        # Facing-the-same-way-ness check (dot product)
        dot2 = 1.0
        if has_prev:
            # Vector from previous to current for both lines
            va_x = a_x - pa_x
            va_y = a_y - pa_y
            vb_x = b_x - pb_x
            vb_y = b_y - pb_y

            va_norm = np.sqrt(va_x * va_x + va_y * va_y)
            vb_norm = np.sqrt(vb_x * vb_x + vb_y * vb_y)

            if va_norm > 1e-9 and vb_norm > 1e-9:
                # Normalize
                va_x /= va_norm
                va_y /= va_norm
                vb_x /= vb_norm
                vb_y /= vb_norm
                # Dot product
                dot = va_x * vb_x + va_y * vb_y
                dot2 = max(0.0, dot)

        # Distance between interpolated points
        point_distance = np.sqrt((a_x - b_x) ** 2 + (a_y - b_y) ** 2)
        sqsum += dot2 / (buffer_distance + point_distance)

        pa_x, pa_y = a_x, a_y
        pb_x, pb_y = b_x, b_y
        has_prev = True

    # When comparison_length is much smaller than buffer_distance, all samples
    # collapse to essentially the same point, artificially inflating the score.
    # A zero-length overlap at a shared endpoint scores num_samples/buffer,
    # which can outscore a legitimate full-length alignment at nonzero offset.
    # Penalize proportionally when samples aren't spread enough to be independent.
    sample_spread = comparison_length / buffer_distance
    if sample_spread < 1.0:
        return sqsum * sample_spread
    return sqsum


@njit
def _find_agreeing_stretch(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    offset: float,
    buffer_distance: float,
    num_samples: int = 32,
    distance_multiplier: float = 3.0,
    min_distance_threshold: float = 20.0,
    parallelness_threshold: float = 0.5,
) -> tuple[float, float, bool]:
    """Trim both ends of an overlap to where the lines stay close and parallel.

    Returns:
        Start and end fractions along the reference, and whether any part of it agrees.
        The fractions are unchanged when none does.
    """
    # Determine the overlapping region (same logic as _get_score_numba)
    comparison_start = max(0.0, offset)
    comparison_end = min(ref_length, target_length + offset)
    comparison_length = comparison_end - comparison_start

    if comparison_length <= 0.0:
        # No valid overlap, return defaults
        return comparison_start / ref_length, comparison_end / ref_length, False

    # Distance threshold: max of multiplier*buffer or minimum
    distance_threshold = max(min_distance_threshold, distance_multiplier * buffer_distance)

    # Ensure at least 4 samples for meaningful direction checks
    if num_samples < 4:
        num_samples = 4

    # Compute all sample points and their properties
    sample_fracs = np.zeros(num_samples)
    sample_distances = np.zeros(num_samples)
    sample_dot2 = np.zeros(num_samples)

    pa_x, pa_y = 0.0, 0.0
    pb_x, pb_y = 0.0, 0.0

    for i in range(num_samples):
        frac = i / (num_samples - 1)
        t = comparison_start + comparison_length * frac

        # Check if projected target parameter is out of bounds.
        # When t - offset falls outside [0, target_length], _interpolate_along_line
        # silently clamps to the target endpoint, making out-of-bounds samples
        # appear aligned when the ref actually loops far away and back.
        # A tolerance keeps the last sample of a line that ends exactly where the other does
        # from failing on rounding (t - offset a hair past target_length).
        target_param = t - offset
        if target_param < -1e-6 or target_param > target_length + 1e-6:
            sample_distances[i] = distance_threshold + 1.0
            sample_fracs[i] = t / ref_length if ref_length > 0 else 0.0
            sample_dot2[i] = 0.0
            pa_x, pa_y = _interpolate_along_line(ref_coords, ref_distances, t)
            pb_x, pb_y = pa_x, pa_y
            continue

        target_param = min(max(target_param, 0.0), target_length)

        # Interpolate points
        a_x, a_y = _interpolate_along_line(ref_coords, ref_distances, t)
        b_x, b_y = _interpolate_along_line(target_coords, target_distances, target_param)

        # Store sample fraction on reference
        sample_fracs[i] = t / ref_length if ref_length > 0 else 0.0

        # Point distance
        sample_distances[i] = np.sqrt((a_x - b_x) ** 2 + (a_y - b_y) ** 2)

        # Direction parallelness
        if i > 0:
            va_x = a_x - pa_x
            va_y = a_y - pa_y
            vb_x = b_x - pb_x
            vb_y = b_y - pb_y

            va_norm = np.sqrt(va_x * va_x + va_y * va_y)
            vb_norm = np.sqrt(vb_x * vb_x + vb_y * vb_y)

            if va_norm > 1e-9 and vb_norm > 1e-9:
                va_x /= va_norm
                va_y /= va_norm
                vb_x /= vb_norm
                vb_y /= vb_norm
                dot = va_x * vb_x + va_y * vb_y
                sample_dot2[i] = max(0.0, dot)
            else:
                sample_dot2[i] = 1.0
        else:
            sample_dot2[i] = 1.0  # First point has no direction

        pa_x, pa_y = a_x, a_y
        pb_x, pb_y = b_x, b_y

    # Find the first good sample from the start (for truncating divergent start)
    # If samples 0,1,2 are divergent and 3 is good, first_good_from_start = 3
    first_good_from_start = 0
    for i in range(num_samples):
        is_divergent = (
            sample_distances[i] > distance_threshold or sample_dot2[i] < parallelness_threshold
        )
        if not is_divergent:
            first_good_from_start = i
            break
        first_good_from_start = num_samples  # No good points found

    # Find the last good sample from the end (for truncating divergent end)
    # If samples N-1, N-2 are divergent and N-3 is good, last_good_from_end = N-3
    last_good_from_end = num_samples - 1
    for i in range(num_samples - 1, -1, -1):
        is_divergent = (
            sample_distances[i] > distance_threshold or sample_dot2[i] < parallelness_threshold
        )
        if not is_divergent:
            last_good_from_end = i
            break
        last_good_from_end = -1  # No good points found

    # If no good region exists, return original boundaries
    if first_good_from_start >= num_samples or last_good_from_end < 0:
        return comparison_start / ref_length, comparison_end / ref_length, False

    # If the good start comes after the good end, there's no contiguous good region
    if first_good_from_start > last_good_from_end:
        return comparison_start / ref_length, comparison_end / ref_length, False

    # The new boundaries are where the good region starts and ends
    new_start_frac = sample_fracs[first_good_from_start]
    new_end_frac = sample_fracs[last_good_from_end]

    return new_start_frac, new_end_frac, True


@njit
def _detect_divergence_endpoints(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    offset: float,
    buffer_distance: float,
    num_samples: int = 32,
    distance_multiplier: float = 3.0,
    min_distance_threshold: float = 20.0,
    parallelness_threshold: float = 0.5,
) -> tuple[float, float]:
    """Return ``_find_agreeing_stretch``'s fractions without whether anything agrees."""
    start, end, _ = _find_agreeing_stretch(
        ref_coords,
        ref_distances,
        ref_length,
        target_coords,
        target_distances,
        target_length,
        offset,
        buffer_distance,
        num_samples,
        distance_multiplier,
        min_distance_threshold,
        parallelness_threshold,
    )
    return start, end


@njit
def _nearest_along_line(
    px: float, py: float, coords: np.ndarray, distances: np.ndarray
) -> tuple[float, float]:
    """Return how far along a line its nearest point to ``(px, py)`` is, and the squared gap."""
    best_sq = np.inf
    best_at = 0.0
    for i in range(len(coords) - 1):
        ax, ay = coords[i, 0], coords[i, 1]
        dx, dy = coords[i + 1, 0] - ax, coords[i + 1, 1] - ay
        seg_sq = dx * dx + dy * dy
        u = 0.0
        if seg_sq > 0.0:
            u = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_sq))
        d_sq = (px - ax - u * dx) ** 2 + (py - ay - u * dy) ** 2
        if d_sq < best_sq:
            best_sq = d_sq
            best_at = distances[i] + u * (distances[i + 1] - distances[i])
    return best_at, best_sq


@njit
def _closest_approach(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    num_samples: int = 64,
) -> tuple[float, float]:
    """Return the distances along the reference and the target where the lines come closest.

    The reference is sampled every ``ref_length / num_samples``, and the nearest target point
    is then put back on the reference, which is exact where the lines cross.
    """
    best_sq = np.inf
    best_target = 0.0
    for k in range(num_samples + 1):
        px, py = _interpolate_along_line(ref_coords, ref_distances, ref_length * k / num_samples)
        target_at, d_sq = _nearest_along_line(px, py, target_coords, target_distances)
        if d_sq < best_sq:
            best_sq = d_sq
            best_target = target_at
    tx, ty = _interpolate_along_line(target_coords, target_distances, best_target)
    best_ref, _ = _nearest_along_line(tx, ty, ref_coords, ref_distances)
    return best_ref, best_target


@njit
def _find_best_alignment_numba(
    overture_coords: np.ndarray,
    overture_distances: np.ndarray,
    overture_length: float,
    dataset_coords: np.ndarray,
    dataset_distances: np.ndarray,
    dataset_length: float,
    grid_samples: int,
    refinement_steps: int,
    seed_offset: float = np.nan,
) -> tuple[float, float]:
    """Find the best offset with a grid search and then a local refinement.

    ``seed_offset`` is tried as well, because a coarse grid can miss a short target near the
    end of a long reference.

    Returns:
        The best offset and its score.
    """
    if overture_length == 0 or dataset_length == 0:
        return 0.0, 0.0

    # Ensure at least 2 grid samples to avoid division by zero
    if grid_samples < 2:
        grid_samples = 2

    # Grid search range
    lower = -dataset_length
    upper = overture_length
    buffer_distance = 0.5 * min(overture_length, dataset_length) / grid_samples

    best_score = 0.0
    best_offset = 0.0

    # Evaluate projection-based seed offset first (if provided)
    if not np.isnan(seed_offset):
        seed_score = _get_score_numba(
            overture_coords,
            overture_distances,
            overture_length,
            dataset_coords,
            dataset_distances,
            dataset_length,
            seed_offset,
            buffer_distance,
        )
        if seed_score > best_score:
            best_score = seed_score
            best_offset = seed_offset

    # Grid search
    for i in range(grid_samples):
        x = lower + (upper - lower) * i / (grid_samples - 1)
        score = _get_score_numba(
            overture_coords,
            overture_distances,
            overture_length,
            dataset_coords,
            dataset_distances,
            dataset_length,
            x,
            buffer_distance,
        )
        if score > best_score:
            best_score = score
            best_offset = x

    # Ternary search refinement
    dx = (upper - lower) / grid_samples / 2.0
    for _ in range(refinement_steps):
        if dx < 1e-6:
            break

        offset_left = best_offset - dx
        offset_right = best_offset + dx

        score_left = _get_score_numba(
            overture_coords,
            overture_distances,
            overture_length,
            dataset_coords,
            dataset_distances,
            dataset_length,
            offset_left,
            buffer_distance,
        )
        score_right = _get_score_numba(
            overture_coords,
            overture_distances,
            overture_length,
            dataset_coords,
            dataset_distances,
            dataset_length,
            offset_right,
            buffer_distance,
        )

        if score_left > best_score and score_left > score_right:
            best_offset = offset_left
            best_score = score_left
        elif score_right > best_score:
            best_offset = offset_right
            best_score = score_right

        dx /= 3.0

    return best_offset, best_score


def prepare_line_data(line: LineString) -> tuple[np.ndarray, np.ndarray, float]:
    """Return a line's coordinates, the distance along it to each vertex, and its length."""
    coords = np.array(line.coords)
    # Compute segment distances
    diffs = np.diff(coords, axis=0)
    segment_lengths = np.sqrt(np.sum(diffs**2, axis=1))
    # Cumulative distances (starting from 0)
    distances = np.zeros(len(coords))
    distances[1:] = np.cumsum(segment_lengths)
    total_length = distances[-1]
    return coords, distances, total_length


def _nearest_frac_on_line(
    px: float,
    py: float,
    coords: np.ndarray,
    distances: np.ndarray,
    total_length: float,
) -> float:
    """Return the fraction along a line nearest to a point."""
    best_dist_sq = float("inf")
    best_frac = 0.0
    for i in range(len(coords) - 1):
        ax, ay = coords[i]
        bx, by = coords[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq == 0:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
        cx, cy = ax + t * dx, ay + t * dy
        d_sq = (px - cx) ** 2 + (py - cy) ** 2
        if d_sq < best_dist_sq:
            best_dist_sq = d_sq
            best_frac = (distances[i] + t * (distances[i + 1] - distances[i])) / total_length
    return best_frac


def _tighten_junction_overlap(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    ref_start_frac: float,
    ref_end_frac: float,
    target_start_frac: float,
    target_end_frac: float,
) -> tuple[float, float, float, float]:
    """Shrink short overlaps that come from lines meeting end to end at a junction.

    Each end of the overlap is projected onto the other line. A real parallel overlap keeps
    its length, and one made by two touching tips collapses to a point. Near-closed loops are
    skipped, because projecting onto them gives misleading fractions.

    Returns:
        Reference start and end, then target start and end.
    """
    ref_overlap_length = (ref_end_frac - ref_start_frac) * ref_length
    target_overlap_length = (target_end_frac - target_start_frac) * target_length

    # Skip for closed loops — projections onto loops give misleading fractions.
    ref_is_loop = (
        (ref_coords[0, 0] - ref_coords[-1, 0]) ** 2 + (ref_coords[0, 1] - ref_coords[-1, 1]) ** 2
    ) < (ref_length * 0.1) ** 2
    tgt_is_loop = (
        (target_coords[0, 0] - target_coords[-1, 0]) ** 2
        + (target_coords[0, 1] - target_coords[-1, 1]) ** 2
    ) < (target_length * 0.1) ** 2

    if (
        ref_overlap_length <= 0
        or target_overlap_length <= 0
        or ref_overlap_length >= JUNCTION_MAX_OVERLAP_M
        or ref_is_loop
        or tgt_is_loop
    ):
        return ref_start_frac, ref_end_frac, target_start_frac, target_end_frac

    # Get overlap endpoint positions
    rs_x, rs_y = _interpolate_along_line(ref_coords, ref_distances, ref_start_frac * ref_length)
    re_x, re_y = _interpolate_along_line(ref_coords, ref_distances, ref_end_frac * ref_length)
    ts_x, ts_y = _interpolate_along_line(
        target_coords, target_distances, target_start_frac * target_length
    )
    te_x, te_y = _interpolate_along_line(
        target_coords, target_distances, target_end_frac * target_length
    )

    # Project ref overlap endpoints onto target → target frac range
    proj_rs_on_tgt = _nearest_frac_on_line(
        rs_x, rs_y, target_coords, target_distances, target_length
    )
    proj_re_on_tgt = _nearest_frac_on_line(
        re_x, re_y, target_coords, target_distances, target_length
    )
    # Project target overlap endpoints onto ref → ref frac range
    proj_ts_on_ref = _nearest_frac_on_line(ts_x, ts_y, ref_coords, ref_distances, ref_length)
    proj_te_on_ref = _nearest_frac_on_line(te_x, te_y, ref_coords, ref_distances, ref_length)

    # Intersect projection-based ranges with offset-based ranges
    proj_ref_lo = min(proj_ts_on_ref, proj_te_on_ref)
    proj_ref_hi = max(proj_ts_on_ref, proj_te_on_ref)
    proj_tgt_lo = min(proj_rs_on_tgt, proj_re_on_tgt)
    proj_tgt_hi = max(proj_rs_on_tgt, proj_re_on_tgt)

    new_ref_start = max(ref_start_frac, proj_ref_lo)
    new_ref_end = min(ref_end_frac, proj_ref_hi)
    new_tgt_start = max(target_start_frac, proj_tgt_lo)
    new_tgt_end = min(target_end_frac, proj_tgt_hi)

    if new_ref_start <= new_ref_end and new_tgt_start <= new_tgt_end:
        return new_ref_start, new_ref_end, new_tgt_start, new_tgt_end

    # Projections don't form a valid range — collapse to closest approach
    mid_ref = (ref_start_frac + ref_end_frac) / 2.0
    mid_tgt = (target_start_frac + target_end_frac) / 2.0
    return mid_ref, mid_ref, mid_tgt, mid_tgt


def linestring_alignment(
    reference: LineString,
    target: LineString,
    grid_samples: int = 24,
    refinement_steps: int = 16,
    detect_divergence: bool = True,
) -> AlignmentResult:
    """Find the best overlap between two lines, trying the target in both directions.

    The search can settle on a near-best overlap for lines that double back, like switchbacks.

    Args:
        reference: The Overture segment.
        target: The road being matched to it.
        grid_samples: Offsets to try before refining.
        refinement_steps: Steps used to refine the best offset.
        detect_divergence: Trim the overlap where the roads split apart.
    """
    ref_coords, ref_distances, ref_length = prepare_line_data(reference)
    target_coords, target_distances, target_length = prepare_line_data(target)

    if ref_length == 0 or target_length == 0:
        return AlignmentResult(0.0, 1.0, 0.0, 1.0)

    proj_start, proj_mid, proj_end = project_seed_points(
        reference, build_target_seed_points(target)
    )
    return align_prepared_lines(
        ref_coords,
        ref_distances,
        ref_length,
        target_coords,
        target_distances,
        target_length,
        proj_start,
        proj_mid,
        proj_end,
        grid_samples=grid_samples,
        refinement_steps=refinement_steps,
        detect_divergence=detect_divergence,
    )


def build_target_seed_points(target: LineString) -> np.ndarray:
    """Return the target's start, midpoint and end as points."""
    mid = shapely.line_interpolate_point(target, 0.5, normalized=True)
    c0 = target.coords[0]
    c1 = target.coords[-1]
    return shapely.points(np.array([[c0[0], c0[1]], [mid.x, mid.y], [c1[0], c1[1]]], dtype=float))


def project_seed_points(
    reference: LineString, seed_points: np.ndarray
) -> tuple[float, float, float]:
    """Return how far along the reference each seed point lies."""
    locs = shapely.line_locate_point(reference, seed_points)
    return float(locs[0]), float(locs[1]), float(locs[2])


def align_prepared_lines(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    proj_start: float,
    proj_mid: float,
    proj_end: float,
    grid_samples: int = 24,
    refinement_steps: int = 16,
    detect_divergence: bool = True,
) -> AlignmentResult:
    """Align lines from ``prepare_line_data`` and ``project_seed_points`` output.

    Callers that align one road many times can keep that output instead of recomputing it.
    Both lengths must be above zero.
    """
    buffer_distance_for_seed = (
        _SEED_BUFFER_FRACTION
        * min(ref_length, target_length)
        / max(grid_samples, _MIN_GRID_SAMPLES)
    )

    midpoint_seed = proj_mid - target_length / 2.0
    ref_mid_x, ref_mid_y = _interpolate_along_line(ref_coords, ref_distances, ref_length / 2.0)

    def _best_offset_with_endpoint_seeds(
        tgt_coords: np.ndarray,
        tgt_distances: np.ndarray,
        endpoint_seed_candidates: list[float],
    ) -> tuple[float, float]:
        """Search from both lines' midpoints, and from an end if that looks far better."""
        mp_score = _get_score_numba(
            ref_coords,
            ref_distances,
            ref_length,
            tgt_coords,
            tgt_distances,
            target_length,
            midpoint_seed,
            buffer_distance_for_seed,
        )

        # Check if any endpoint seed scores dramatically better than midpoint
        best_ep_seed = None
        best_ep_score = mp_score
        for s in endpoint_seed_candidates:
            score = _get_score_numba(
                ref_coords,
                ref_distances,
                ref_length,
                tgt_coords,
                tgt_distances,
                target_length,
                s,
                buffer_distance_for_seed,
            )
            if score > mp_score * _ENDPOINT_SEED_THRESHOLD and score > best_ep_score:
                best_ep_seed = s
                best_ep_score = score

        # Always run from midpoint seed
        best_offset, best_score = _find_best_alignment_numba(
            ref_coords,
            ref_distances,
            ref_length,
            tgt_coords,
            tgt_distances,
            target_length,
            grid_samples,
            refinement_steps,
            midpoint_seed,
        )

        # Also search from where the reference's midpoint lies on the target. The target's
        # seeds all land on one end of a reference much shorter than the target, and the
        # grid's step is a 24th of the target, so both can miss a short reference altogether.
        ref_at, _ = _nearest_along_line(ref_mid_x, ref_mid_y, tgt_coords, tgt_distances)
        rm_offset, rm_score = _find_best_alignment_numba(
            ref_coords,
            ref_distances,
            ref_length,
            tgt_coords,
            tgt_distances,
            target_length,
            grid_samples,
            refinement_steps,
            ref_length / 2.0 - ref_at,
        )
        if rm_score > best_score:
            best_offset, best_score = rm_offset, rm_score

        # If an endpoint seed qualified, also run from it and keep better result
        if best_ep_seed is not None:
            ep_offset, ep_score = _find_best_alignment_numba(
                ref_coords,
                ref_distances,
                ref_length,
                tgt_coords,
                tgt_distances,
                target_length,
                grid_samples,
                refinement_steps,
                best_ep_seed,
            )
            if ep_score > best_score:
                best_offset, best_score = ep_offset, ep_score

        return best_offset, best_score

    forward_offset, forward_score = _best_offset_with_endpoint_seeds(
        target_coords,
        target_distances,
        [proj_start, proj_end - target_length],
    )

    # Compare with the second linestring reversed
    target_coords_rev = target_coords[::-1].copy()
    target_distances_rev = target_length - target_distances[::-1]

    backward_offset, backward_score = _best_offset_with_endpoint_seeds(
        target_coords_rev,
        target_distances_rev,
        [proj_end, proj_start - target_length],
    )

    # Choose the best alignment (forward or backward)
    is_forward = forward_score >= backward_score
    offset = forward_offset if is_forward else backward_offset

    # Use the correct target coordinates based on direction
    used_target_coords = target_coords if is_forward else target_coords_rev
    used_target_distances = target_distances if is_forward else target_distances_rev

    # Calculate buffer distance (same as scoring uses)
    # Clamp grid_samples to at least 2 to avoid division by zero
    clamped_grid_samples = max(grid_samples, 2)
    buffer_distance = 0.5 * min(ref_length, target_length) / clamped_grid_samples

    # Calculate the initial fractional start/end of the alignment on reference
    ref_start_frac = float(max(offset, 0) / ref_length)
    ref_end_frac = float(min(offset + target_length, ref_length) / ref_length)

    # Calculate the initial fractional start/end of the alignment on target
    target_start_frac = float(max(-offset, 0) / target_length)
    target_end_frac = float(min(-offset + ref_length, target_length) / target_length)

    # Post-process: tighten short spurious overlaps at junctions.
    ref_start_frac, ref_end_frac, target_start_frac, target_end_frac = _tighten_junction_overlap(
        ref_coords,
        ref_distances,
        ref_length,
        used_target_coords,
        used_target_distances,
        target_length,
        ref_start_frac,
        ref_end_frac,
        target_start_frac,
        target_end_frac,
    )

    # Post-process: detect and truncate at divergence points.
    if detect_divergence and ref_end_frac > ref_start_frac:
        new_ref_start, new_ref_end, agrees = _find_agreeing_stretch(
            ref_coords,
            ref_distances,
            ref_length,
            used_target_coords,
            used_target_distances,
            target_length,
            offset,
            buffer_distance,
            num_samples=32,
            distance_multiplier=DIVERGENCE_DISTANCE_MULTIPLIER,
            min_distance_threshold=DIVERGENCE_MIN_DISTANCE_M,
            parallelness_threshold=DIVERGENCE_PARALLELNESS_THRESHOLD,
        )

        if not agrees:
            # Nowhere along this overlap are the lines close and parallel, so the offset is
            # not an overlap at all: the lines cross, or the search missed where they meet.
            return _realign_at_closest_approach(
                ref_coords,
                ref_distances,
                ref_length,
                target_coords,
                target_distances,
                target_length,
                buffer_distance,
                is_forward,
            )

        # Short overlaps keep their ends, as before. Only apply truncation if it actually
        # reduces coverage.
        if (ref_end_frac - ref_start_frac) > 0.1 and (
            new_ref_start > ref_start_frac or new_ref_end < ref_end_frac
        ):
            # Calculate how much of the original overlap was truncated
            original_ref_overlap = ref_end_frac - ref_start_frac
            original_target_overlap = target_end_frac - target_start_frac

            if original_ref_overlap > 0:
                # Calculate the proportional truncation from start and end
                start_truncation = (new_ref_start - ref_start_frac) / original_ref_overlap
                end_truncation = (ref_end_frac - new_ref_end) / original_ref_overlap

                # Apply same proportional truncation to target fractions
                target_start_frac = target_start_frac + start_truncation * original_target_overlap
                target_end_frac = target_end_frac - end_truncation * original_target_overlap

                # Update reference fractions
                ref_start_frac = new_ref_start
                ref_end_frac = new_ref_end

    return _alignment_result(
        ref_start_frac, ref_end_frac, target_start_frac, target_end_frac, is_forward
    )


def _alignment_result(
    ref_start: float, ref_end: float, target_start: float, target_end: float, forward: bool
) -> AlignmentResult:
    """Build the result, with the target fractions in the target's own direction.

    Fractions are clamped to [0, 1], and an overlap shorter than ``MIN_OVERLAP_FRACTION``
    (rounding can even put its end a hair before its start) becomes one point.
    """
    if not forward:
        target_start, target_end = 1.0 - target_end, 1.0 - target_start
    ref_start, ref_end = _ordered_span(ref_start, ref_end)
    target_start, target_end = _ordered_span(target_start, target_end)
    return AlignmentResult(ref_start, ref_end, target_start, target_end, is_reversed=not forward)


def _ordered_span(start: float, end: float) -> tuple[float, float]:
    start, end = max(0.0, min(1.0, start)), max(0.0, min(1.0, end))
    if end - start < MIN_OVERLAP_FRACTION:
        end = start
    return start, end


def _realign_at_closest_approach(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    buffer_distance: float,
    was_forward: bool,
) -> AlignmentResult:
    """Align two lines by sliding the target so that their closest points meet.

    Used when the searched offset has no stretch where the lines agree. Lines that run
    together somewhere get that stretch. Lines that only cross get an overlap of one point,
    at the crossing, so no stretch of either line is reported as shared.
    """
    ref_at, target_at = _closest_approach(
        ref_coords, ref_distances, ref_length, target_coords, target_distances
    )
    target_coords_rev = target_coords[::-1].copy()
    target_distances_rev = target_length - target_distances[::-1]

    best: tuple[float, float, float, float, float, bool] | None = None
    for forward in (True, False):
        coords = target_coords if forward else target_coords_rev
        distances = target_distances if forward else target_distances_rev
        offset = ref_at - (target_at if forward else target_length - target_at)
        ref_start, ref_end, agrees = _find_agreeing_stretch(
            ref_coords,
            ref_distances,
            ref_length,
            coords,
            distances,
            target_length,
            offset,
            buffer_distance,
            num_samples=32,
            distance_multiplier=DIVERGENCE_DISTANCE_MULTIPLIER,
            min_distance_threshold=DIVERGENCE_MIN_DISTANCE_M,
            parallelness_threshold=DIVERGENCE_PARALLELNESS_THRESHOLD,
        )
        if not agrees:
            continue
        score = _get_score_numba(
            ref_coords, ref_distances, ref_length, coords, distances, target_length,
            offset, buffer_distance,
        )  # fmt: skip
        if best is None or score > best[0]:
            # The target runs at the same pace as the reference, shifted by the offset.
            target_start = (ref_start * ref_length - offset) / target_length
            target_end = (ref_end * ref_length - offset) / target_length
            ref_start, ref_end, target_start, target_end = _tighten_junction_overlap(
                ref_coords, ref_distances, ref_length, coords, distances, target_length,
                ref_start, ref_end, max(0.0, target_start), min(1.0, target_end),
            )  # fmt: skip
            best = (score, ref_start, ref_end, target_start, target_end, forward)

    if best is None:
        ref_frac, target_frac = float(ref_at / ref_length), float(target_at / target_length)
        return AlignmentResult(
            max(0.0, min(1.0, ref_frac)),
            max(0.0, min(1.0, ref_frac)),
            max(0.0, min(1.0, target_frac)),
            max(0.0, min(1.0, target_frac)),
            is_reversed=not was_forward,
        )
    _, ref_start, ref_end, target_start, target_end, forward = best
    return _alignment_result(ref_start, ref_end, target_start, target_end, forward)


# An overlap shorter than this (metres) is a point: two lines that touch, or the two ends of
# an overlap one rounding error apart. It has no part of its own to compare.
MIN_PART_LENGTH_M = 1e-9
# Vertices closer than this (metres) are one vertex. A cut that lands on a vertex leaves a
# copy of it a rounding error away, whose step has no meaningful direction.
REPEATED_POINT_TOLERANCE_M = 1e-6


def create_subline(line: LineString, start_frac: float, end_frac: float) -> LineString | None:
    """Return the part of a line between two fractions, or None when it has no length.

    A part shorter than ``MIN_PART_LENGTH_M`` counts as none, and vertices of the part closer
    than ``REPEATED_POINT_TOLERANCE_M`` are merged.
    """
    if line is None or line.is_empty:
        return None

    length = line.length  # hoisted: each .length access is a GEOS call
    if length == 0:
        return None

    # Clamp fractions to valid range
    start_frac = max(0.0, min(1.0, start_frac))
    end_frac = max(0.0, min(1.0, end_frac))

    # Ensure start fraction is less than end fraction
    if start_frac > end_frac:
        start_frac, end_frac = end_frac, start_frac

    # Calculate absolute distances along the line
    start_dist = length * start_frac
    end_dist = length * end_frac

    # A point (equal fractions, or one rounding error apart) has no part.
    if end_dist - start_dist < MIN_PART_LENGTH_M:
        return None

    result = substring(line, start_dist, end_dist)
    if not isinstance(result, LineString) or result.is_empty:
        return None
    return shapely.remove_repeated_points(result, REPEATED_POINT_TOLERANCE_M)


def compute_coverage_features(alignment: AlignmentResult | None) -> dict[str, float]:
    """Describe how much of each line overlaps. A missing alignment gives NaN, not 0."""
    if alignment is None:
        names = (
            "ref_coverage",
            "target_coverage",
            "min_coverage",
            "coverage_ratio",
            "max_coverage",
        )
        return dict.fromkeys(names, float("nan"))
    ref, target = alignment.overture_coverage, alignment.dataset_coverage
    low, high = min(ref, target), max(ref, target)
    return {
        "ref_coverage": ref,
        "target_coverage": target,
        "min_coverage": low,
        "coverage_ratio": low / high if high > 0 else 0.0,
        "max_coverage": high,
    }
