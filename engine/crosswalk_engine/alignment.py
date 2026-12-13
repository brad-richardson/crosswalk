# SPDX-License-Identifier: MIT
"""Find where two lines overlap, as fractions along each line.

Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

import math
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

# The compiled functions use numba's "numpy" error model, so numba doesn't check every float
# division for a zero denominator (with the default "python" model those checks were most of
# the search's run time). A zero denominator can't occur with lines of length above zero. Where
# a direct call with a zero length or zero buffer could divide by zero, the function raises
# ZeroDivisionError itself, at the same point and for the same inputs as before.
_ZERO_DIVISION = "division by zero"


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


@njit(error_model="numpy")
def _interpolate_along_line(
    coords: np.ndarray, distances: np.ndarray, t: float
) -> tuple[float, float]:
    """Return the point ``t`` metres along a line, clamped to its ends."""
    if t <= 0:
        return coords[0, 0], coords[0, 1]
    if t >= distances[-1]:
        return coords[-1, 0], coords[-1, 1]

    # Binary search for the segment containing t: the first distance not below t, as
    # np.searchsorted gives it for any t that isn't NaN (written out, it compiles in a fraction
    # of the time). A NaN t gives NaN, where np.searchsorted gave an index past the end.
    lo, hi = 0, len(distances)
    while lo < hi:
        mid = (lo + hi) // 2
        if distances[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    idx = lo
    if idx == 0:
        idx = 1

    # Linear interpolation within segment
    d0 = distances[idx - 1]
    d1 = distances[idx]
    frac = (t - d0) / (d1 - d0) if d1 > d0 else 0.0

    x = coords[idx - 1, 0] + frac * (coords[idx, 0] - coords[idx - 1, 0])
    y = coords[idx - 1, 1] + frac * (coords[idx, 1] - coords[idx - 1, 1])
    return x, y


@njit(error_model="numpy")
def _interpolate_walk(
    coords: np.ndarray, distances: np.ndarray, t: float, hint: int
) -> tuple[float, float, int]:
    """``_interpolate_along_line`` for a run of ``t`` that never decreases, bit for bit.

    ``hint`` is the segment index the previous call returned (start with 0). Instead of a
    binary search it walks forward from there: every index before it is behind an earlier
    ``t`` and so behind this one, so the walk stops where ``np.searchsorted`` would.
    """
    if t <= 0:
        return coords[0, 0], coords[0, 1], hint
    if t >= distances[-1]:
        return coords[-1, 0], coords[-1, 1], hint

    idx = hint
    while distances[idx] < t:
        idx += 1
    if idx == 0:
        idx = 1

    d0 = distances[idx - 1]
    d1 = distances[idx]
    frac = (t - d0) / (d1 - d0) if d1 > d0 else 0.0

    x = coords[idx - 1, 0] + frac * (coords[idx, 0] - coords[idx - 1, 0])
    y = coords[idx - 1, 1] + frac * (coords[idx, 1] - coords[idx - 1, 1])
    return x, y, idx


@njit(error_model="numpy")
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
    if num_samples < 2:  # noqa: PLR1730 - compiled code, left as written
        num_samples = 2

    # Sample points along the overlapping portion. t only grows, so each line's segment is
    # found by walking on from the previous sample's.
    ia = 0
    ib = 0
    for i in range(num_samples):
        t = comparison_start + (comparison_end - comparison_start) * i / (
            num_samples - 1
        )

        # Interpolate points
        a_x, a_y, ia = _interpolate_walk(overture_coords, overture_distances, t, ia)
        b_x, b_y, ib = _interpolate_walk(dataset_coords, dataset_distances, t - dx, ib)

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
        if buffer_distance + point_distance == 0.0:
            raise ZeroDivisionError(_ZERO_DIVISION)
        sqsum += dot2 / (buffer_distance + point_distance)

        pa_x, pa_y = a_x, a_y
        pb_x, pb_y = b_x, b_y
        has_prev = True

    # When comparison_length is much smaller than buffer_distance, all samples
    # collapse to essentially the same point, artificially inflating the score.
    # A zero-length overlap at a shared endpoint scores num_samples/buffer,
    # which can outscore a legitimate full-length alignment at nonzero offset.
    # Penalize proportionally when samples aren't spread enough to be independent.
    if buffer_distance == 0.0:
        raise ZeroDivisionError(_ZERO_DIVISION)
    sample_spread = comparison_length / buffer_distance
    if sample_spread < 1.0:
        return sqsum * sample_spread
    return sqsum


@njit(error_model="numpy")
def _overlap_fractions(
    start: float, end: float, ref_length: float
) -> tuple[float, float]:
    """``start`` and ``end`` as fractions of the reference."""
    if ref_length == 0.0:
        raise ZeroDivisionError(_ZERO_DIVISION)
    return start / ref_length, end / ref_length


@njit(error_model="numpy")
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
        start, end = _overlap_fractions(comparison_start, comparison_end, ref_length)
        return start, end, False

    # Distance threshold: max of multiplier*buffer or minimum
    distance_threshold = max(
        min_distance_threshold, distance_multiplier * buffer_distance
    )

    # Ensure at least 4 samples for meaningful direction checks
    if num_samples < 4:  # noqa: PLR1730 - compiled code, left as written
        num_samples = 4

    # Compute all sample points and their properties
    sample_fracs = np.zeros(num_samples)
    sample_distances = np.zeros(num_samples)
    sample_dot2 = np.zeros(num_samples)

    pa_x, pa_y = 0.0, 0.0
    pb_x, pb_y = 0.0, 0.0
    ia = 0
    ib = 0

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
            pa_x, pa_y, ia = _interpolate_walk(ref_coords, ref_distances, t, ia)
            pb_x, pb_y = pa_x, pa_y
            continue

        target_param = min(max(target_param, 0.0), target_length)

        # Interpolate points
        a_x, a_y, ia = _interpolate_walk(ref_coords, ref_distances, t, ia)
        b_x, b_y, ib = _interpolate_walk(
            target_coords, target_distances, target_param, ib
        )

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
            sample_distances[i] > distance_threshold
            or sample_dot2[i] < parallelness_threshold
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
            sample_distances[i] > distance_threshold
            or sample_dot2[i] < parallelness_threshold
        )
        if not is_divergent:
            last_good_from_end = i
            break
        last_good_from_end = -1  # No good points found

    # If no good region exists, return original boundaries
    if first_good_from_start >= num_samples or last_good_from_end < 0:
        start, end = _overlap_fractions(comparison_start, comparison_end, ref_length)
        return start, end, False

    # If the good start comes after the good end, there's no contiguous good region
    if first_good_from_start > last_good_from_end:
        start, end = _overlap_fractions(comparison_start, comparison_end, ref_length)
        return start, end, False

    # The new boundaries are where the good region starts and ends
    new_start_frac = sample_fracs[first_good_from_start]
    new_end_frac = sample_fracs[last_good_from_end]

    return new_start_frac, new_end_frac, True


@njit(error_model="numpy")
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


@njit(error_model="numpy")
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


# Segments per box in ``_closest_approach``'s pruned scan.
_BOX_SEGMENTS = 8


@njit(error_model="numpy")
def _segment_boxes(coords: np.ndarray) -> np.ndarray:
    """Bounding box (min x, max x, min y, max y) of each run of ``_BOX_SEGMENTS`` segments."""
    n_seg = len(coords) - 1
    n_box = (n_seg + _BOX_SEGMENTS - 1) // _BOX_SEGMENTS
    boxes = np.empty((n_box, 4))
    for b in range(n_box):
        lo = b * _BOX_SEGMENTS
        hi = min(lo + _BOX_SEGMENTS, n_seg)
        min_x = max_x = coords[lo, 0]
        min_y = max_y = coords[lo, 1]
        for v in range(lo + 1, hi + 1):
            min_x = min(min_x, coords[v, 0])
            max_x = max(max_x, coords[v, 0])
            min_y = min(min_y, coords[v, 1])
            max_y = max(max_y, coords[v, 1])
        boxes[b, 0], boxes[b, 1], boxes[b, 2], boxes[b, 3] = min_x, max_x, min_y, max_y
    return boxes


@njit(error_model="numpy")
def _nearest_along_line_below(
    px: float,
    py: float,
    coords: np.ndarray,
    distances: np.ndarray,
    boxes: np.ndarray,
    limit_sq: float,
) -> tuple[float, float]:
    """``_nearest_along_line`` where only a gap below ``limit_sq`` matters, bit for bit there.

    A run of segments whose box is clearly farther than the best gap so far (and than
    ``limit_sq``) can't hold a smaller or equal gap, so it is skipped. Returns a gap of at least
    ``limit_sq`` (perhaps infinity) when nothing comes closer.
    """
    # Clearly: by far more than the rounding in a coordinate of this size.
    margin = 1e-6 + 1e-9 * (abs(px) + abs(py))
    n_seg = len(coords) - 1
    best_sq = np.inf
    best_at = 0.0
    for b in range(len(boxes)):
        gx = max(boxes[b, 0] - px, 0.0, px - boxes[b, 1])
        gy = max(boxes[b, 2] - py, 0.0, py - boxes[b, 3])
        bound = min(best_sq, limit_sq)
        if bound < np.inf and np.sqrt(gx * gx + gy * gy) > np.sqrt(bound) + margin:
            continue
        for i in range(
            b * _BOX_SEGMENTS, min(b * _BOX_SEGMENTS + _BOX_SEGMENTS, n_seg)
        ):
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


@njit(error_model="numpy")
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
    if num_samples == 0:
        raise ZeroDivisionError(_ZERO_DIVISION)
    best_sq = np.inf
    best_target = 0.0
    ia = 0
    boxes = _segment_boxes(target_coords)
    for k in range(num_samples + 1):
        px, py, ia = _interpolate_walk(
            ref_coords, ref_distances, ref_length * k / num_samples, ia
        )
        # Only a gap below best_sq is used, so the scan may skip what can't come that close.
        target_at, d_sq = _nearest_along_line_below(
            px, py, target_coords, target_distances, boxes, best_sq
        )
        if d_sq < best_sq:
            best_sq = d_sq
            best_target = target_at
    tx, ty = _interpolate_along_line(target_coords, target_distances, best_target)
    best_ref, _ = _nearest_along_line(tx, ty, ref_coords, ref_distances)
    return best_ref, best_target


@njit(error_model="numpy")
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
    if grid_samples < 2:  # noqa: PLR1730 - compiled code, left as written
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


# Passed into the compiled code as a value, never written there as a constant: with a constant
# exponent LLVM turns ``pow(x, 2.0)`` into ``x * x``, which differs from C's ``pow`` (and so from
# Python's ``x ** 2``) in the last bit for about 1 value in 1,000.
_POW_TWO = 2.0


@njit(error_model="numpy")
def _py_max(a: float, b: float) -> float:
    """Python's ``max(a, b)``: ``a`` unless ``b`` is greater (keeps the sign of a zero)."""
    return b if b > a else a  # noqa: FURB136 - Python's max, written out


@njit(error_model="numpy")
def _py_min(a: float, b: float) -> float:
    """Python's ``min(a, b)``: ``a`` unless ``b`` is smaller (keeps the sign of a zero)."""
    return b if b < a else a  # noqa: FURB136 - Python's min, written out


@njit(error_model="numpy")
def _unit_clamp(x: float) -> float:
    """``max(0.0, min(1.0, x))``, as Python evaluates it."""
    return _py_max(0.0, _py_min(1.0, x))


@njit(error_model="numpy")
def _nearest_frac_on_line_numba(
    px: float,
    py: float,
    coords: np.ndarray,
    distances: np.ndarray,
    total_length: float,
    two: float,
) -> float:
    """``_nearest_frac_on_line``, compiled for the search, bit for bit.

    ``two`` must be ``_POW_TWO``. Its lengths are above zero; the Python version, kept for
    direct calls, raises ZeroDivisionError for a length of Python's 0.0 as before.
    """
    best_dist_sq = np.inf
    best_frac = 0.0
    for i in range(len(coords) - 1):
        ax, ay = coords[i, 0], coords[i, 1]
        bx, by = coords[i + 1, 0], coords[i + 1, 1]
        dx, dy = bx - ax, by - ay
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq == 0:
            t = 0.0
        else:
            t = _py_max(
                0.0, _py_min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq)
            )
        cx, cy = ax + t * dx, ay + t * dy
        d_sq = math.pow(px - cx, two) + math.pow(py - cy, two)
        if d_sq < best_dist_sq:
            best_dist_sq = d_sq
            best_frac = (
                distances[i] + t * (distances[i + 1] - distances[i])
            ) / total_length
    return best_frac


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
            best_frac = (
                distances[i] + t * (distances[i + 1] - distances[i])
            ) / total_length
    return best_frac


@njit(error_model="numpy")
def _tighten_junction_overlap_numba(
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
    planar: bool,
    two: float,
) -> tuple[float, float, float, float]:
    """``_tighten_junction_overlap``, compiled for the search, bit for bit.

    ``two`` must be ``_POW_TWO``. Keep the two in step; a test checks that they agree.

    The coordinates are 2D here. ``planar`` says whether the caller's were: the Python version
    raises ValueError for 3D coordinates once it gets past the checks below, and so does this.
    """
    ref_overlap_length = (ref_end_frac - ref_start_frac) * ref_length
    target_overlap_length = (target_end_frac - target_start_frac) * target_length

    # Skip for closed loops — projections onto loops give misleading fractions.
    ref_is_loop = (
        math.pow(ref_coords[0, 0] - ref_coords[-1, 0], two)
        + math.pow(ref_coords[0, 1] - ref_coords[-1, 1], two)
    ) < math.pow(ref_length * 0.1, two)
    tgt_is_loop = (
        math.pow(target_coords[0, 0] - target_coords[-1, 0], two)
        + math.pow(target_coords[0, 1] - target_coords[-1, 1], two)
    ) < math.pow(target_length * 0.1, two)

    if (
        ref_overlap_length <= 0
        or target_overlap_length <= 0
        or ref_overlap_length >= JUNCTION_MAX_OVERLAP_M
        or ref_is_loop
        or tgt_is_loop
    ):
        return ref_start_frac, ref_end_frac, target_start_frac, target_end_frac
    if not planar:
        raise ValueError("too many values to unpack (expected 2)")

    # Get overlap endpoint positions
    rs_x, rs_y = _interpolate_along_line(
        ref_coords, ref_distances, ref_start_frac * ref_length
    )
    re_x, re_y = _interpolate_along_line(
        ref_coords, ref_distances, ref_end_frac * ref_length
    )
    ts_x, ts_y = _interpolate_along_line(
        target_coords, target_distances, target_start_frac * target_length
    )
    te_x, te_y = _interpolate_along_line(
        target_coords, target_distances, target_end_frac * target_length
    )

    # Project ref overlap endpoints onto target → target frac range
    proj_rs_on_tgt = _nearest_frac_on_line_numba(
        rs_x, rs_y, target_coords, target_distances, target_length, two
    )
    proj_re_on_tgt = _nearest_frac_on_line_numba(
        re_x, re_y, target_coords, target_distances, target_length, two
    )
    # Project target overlap endpoints onto ref → ref frac range
    proj_ts_on_ref = _nearest_frac_on_line_numba(
        ts_x, ts_y, ref_coords, ref_distances, ref_length, two
    )
    proj_te_on_ref = _nearest_frac_on_line_numba(
        te_x, te_y, ref_coords, ref_distances, ref_length, two
    )

    # Intersect projection-based ranges with offset-based ranges
    proj_ref_lo = _py_min(proj_ts_on_ref, proj_te_on_ref)
    proj_ref_hi = _py_max(proj_ts_on_ref, proj_te_on_ref)
    proj_tgt_lo = _py_min(proj_rs_on_tgt, proj_re_on_tgt)
    proj_tgt_hi = _py_max(proj_rs_on_tgt, proj_re_on_tgt)

    new_ref_start = _py_max(ref_start_frac, proj_ref_lo)
    new_ref_end = _py_min(ref_end_frac, proj_ref_hi)
    new_tgt_start = _py_max(target_start_frac, proj_tgt_lo)
    new_tgt_end = _py_min(target_end_frac, proj_tgt_hi)

    if new_ref_start <= new_ref_end and new_tgt_start <= new_tgt_end:
        return new_ref_start, new_ref_end, new_tgt_start, new_tgt_end

    # Projections don't form a valid range — collapse to closest approach
    mid_ref = (ref_start_frac + ref_end_frac) / 2.0
    mid_tgt = (target_start_frac + target_end_frac) / 2.0
    return mid_ref, mid_ref, mid_tgt, mid_tgt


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
        (ref_coords[0, 0] - ref_coords[-1, 0]) ** 2
        + (ref_coords[0, 1] - ref_coords[-1, 1]) ** 2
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
    rs_x, rs_y = _interpolate_along_line(
        ref_coords, ref_distances, ref_start_frac * ref_length
    )
    re_x, re_y = _interpolate_along_line(
        ref_coords, ref_distances, ref_end_frac * ref_length
    )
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
    proj_ts_on_ref = _nearest_frac_on_line(
        ts_x, ts_y, ref_coords, ref_distances, ref_length
    )
    proj_te_on_ref = _nearest_frac_on_line(
        te_x, te_y, ref_coords, ref_distances, ref_length
    )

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


@njit(error_model="numpy")
def _alignment_result(
    ref_start: float,
    ref_end: float,
    target_start: float,
    target_end: float,
    forward: bool,
) -> tuple[float, float, float, float, bool]:
    """The result's fractions, and whether the target runs the other way.

    The target's fractions are in the target's own direction.

    Fractions are clamped to [0, 1], and an overlap shorter than ``MIN_OVERLAP_FRACTION``
    (rounding can even put its end a hair before its start) becomes one point.
    """
    if not forward:
        target_start, target_end = 1.0 - target_end, 1.0 - target_start
    ref_start, ref_end = _ordered_span(ref_start, ref_end)
    target_start, target_end = _ordered_span(target_start, target_end)
    return ref_start, ref_end, target_start, target_end, not forward


@njit(error_model="numpy")
def _ordered_span(start: float, end: float) -> tuple[float, float]:
    start, end = _unit_clamp(start), _unit_clamp(end)
    if end - start < MIN_OVERLAP_FRACTION:
        end = start
    return start, end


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


def align_line_arrays(
    ref_lines: np.ndarray,
    target_lines: np.ndarray,
    grid_samples: int = 24,
    refinement_steps: int = 16,
    detect_divergence: bool = True,
) -> list[AlignmentResult]:
    """``linestring_alignment`` for each pair of two arrays of 2D LineStrings, in one call.

    Gives the same results, bit for bit, for lines whose lengths are finite. The lines'
    coordinates, distances and seed points are prepared for all pairs at once, and the search
    runs as one compiled loop. Every line must be
    a 2D LineString (not empty); a line of no length gives the whole of both lines.
    """
    n = len(ref_lines)
    if len(target_lines) != n:
        raise ValueError(f"{n} reference lines but {len(target_lines)} target lines")
    for lines in (ref_lines, target_lines):
        if not (
            (shapely.get_type_id(lines) == shapely.GeometryType.LINESTRING).all()
            and (shapely.get_num_coordinates(lines) >= 2).all()
            and not shapely.has_z(lines).any()
        ):
            raise ValueError(
                "align_line_arrays takes 2D LineStrings that are not empty"
            )
    if n == 0:
        return []
    ref_coords, ref_starts = _flat_coords(ref_lines)
    target_coords, target_starts = _flat_coords(target_lines)
    mid = shapely.line_interpolate_point(target_lines, 0.5, normalized=True)
    seeds = np.empty((n, 3, 2))
    seeds[:, 0] = target_coords[target_starts[:-1]]
    seeds[:, 1, 0], seeds[:, 1, 1] = shapely.get_x(mid), shapely.get_y(mid)
    seeds[:, 2] = target_coords[target_starts[1:] - 1]
    proj = shapely.line_locate_point(
        np.repeat(ref_lines, 3), shapely.points(seeds.reshape(-1, 2))
    ).reshape(n, 3)
    fracs, reversed_ = _align_batch_numba(
        ref_coords, ref_starts, target_coords, target_starts, proj,
        grid_samples, refinement_steps, detect_divergence, _POW_TWO,
    )  # fmt: skip
    return [
        AlignmentResult(rs, re, ts, te, rev)
        for (rs, re, ts, te), rev in zip(
            fracs.tolist(), reversed_.tolist(), strict=True
        )
    ]


def _flat_coords(lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All lines' coordinates in one array, and the index where each line starts.

    The starts have one more entry, the total, so line ``i`` is ``starts[i]:starts[i + 1]``.
    """
    coords = shapely.get_coordinates(lines)
    starts = np.zeros(len(lines) + 1, dtype=np.int64)
    np.cumsum(shapely.get_num_coordinates(lines), out=starts[1:])
    return np.ascontiguousarray(coords), starts


@njit(error_model="numpy")
def _line_distances(coords: np.ndarray) -> np.ndarray:
    """``prepare_line_data``'s distances, bit for bit."""
    distances = np.zeros(len(coords))
    total = 0.0
    for i in range(1, len(coords)):
        dx = coords[i, 0] - coords[i - 1, 0]
        dy = coords[i, 1] - coords[i - 1, 1]
        total += np.sqrt(dx * dx + dy * dy)
        distances[i] = total
    return distances


@njit(error_model="numpy")
def _align_batch_numba(
    ref_coords: np.ndarray,
    ref_starts: np.ndarray,
    target_coords: np.ndarray,
    target_starts: np.ndarray,
    proj: np.ndarray,
    grid_samples: int,
    refinement_steps: int,
    detect_divergence: bool,
    two: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Align each pair of flat lines (see ``_flat_coords``) from its seeds ``proj[i]``.

    Returns overture start and end and dataset start and end per pair, and whether the target
    runs the other way. A line of no length gives the whole of both lines, as in
    ``linestring_alignment``.
    """
    n = len(proj)
    fracs = np.empty((n, 4))
    reversed_ = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        rc = ref_coords[ref_starts[i] : ref_starts[i + 1]]
        tc = target_coords[target_starts[i] : target_starts[i + 1]]
        rd = _line_distances(rc)
        td = _line_distances(tc)
        rl, tl = rd[-1], td[-1]
        if rl == 0 or tl == 0:
            fracs[i, 0], fracs[i, 1], fracs[i, 2], fracs[i, 3] = 0.0, 1.0, 0.0, 1.0
            continue
        rs, re, ts, te, rev = _align_core(
            rc, rd, rl, tc, td, tl, proj[i, 0], proj[i, 1], proj[i, 2],
            grid_samples, refinement_steps, detect_divergence, True, two,
        )  # fmt: skip
        fracs[i, 0], fracs[i, 1], fracs[i, 2], fracs[i, 3] = rs, re, ts, te
        reversed_[i] = rev
    return fracs, reversed_


def build_target_seed_points(target: LineString) -> np.ndarray:
    """Return the target's start, midpoint and end as points."""
    mid = shapely.line_interpolate_point(target, 0.5, normalized=True)
    c0 = target.coords[0]
    c1 = target.coords[-1]
    return shapely.points(
        np.array([[c0[0], c0[1]], [mid.x, mid.y], [c1[0], c1[1]]], dtype=float)
    )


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
    Coordinates and distances are used as float64, as ``prepare_line_data`` gives them.
    Both lengths must be above zero.
    """
    # A length of zero divides by zero. As NumPy scalars (as ``prepare_line_data`` returns
    # them) that gives NaN or infinity, as it always did; Python numbers raise, as they did.
    for length in (ref_length, target_length):
        if length == 0 and not isinstance(length, np.generic):
            0.0 / length  # raises ZeroDivisionError, with Python's own message
    planar = ref_coords.shape[1] == 2 and target_coords.shape[1] == 2
    rs, re, ts, te, rev = _align_core(
        np.ascontiguousarray(ref_coords[:, :2], dtype=np.float64),
        np.ascontiguousarray(ref_distances, dtype=np.float64),
        float(ref_length),
        np.ascontiguousarray(target_coords[:, :2], dtype=np.float64),
        np.ascontiguousarray(target_distances, dtype=np.float64),
        float(target_length),
        float(proj_start), float(proj_mid), float(proj_end),
        int(grid_samples), int(refinement_steps), bool(detect_divergence), planar, _POW_TWO,
    )  # fmt: skip
    return AlignmentResult(rs, re, ts, te, rev)


@njit(error_model="numpy")
def _reversed_line(
    coords: np.ndarray, distances: np.ndarray, length: float
) -> tuple[np.ndarray, np.ndarray]:
    """``coords[::-1].copy()`` and ``length - distances[::-1]``."""
    n = len(coords)
    rev_coords = np.empty((n, 2))
    rev_distances = np.empty(n)
    for k in range(n):
        rev_coords[k, 0] = coords[n - 1 - k, 0]
        rev_coords[k, 1] = coords[n - 1 - k, 1]
        rev_distances[k] = length - distances[n - 1 - k]
    return rev_coords, rev_distances


@njit(error_model="numpy")
def _best_offset_with_endpoint_seeds(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    tgt_coords: np.ndarray,
    tgt_distances: np.ndarray,
    target_length: float,
    midpoint_seed: float,
    ref_mid_x: float,
    ref_mid_y: float,
    endpoint_seed_0: float,
    endpoint_seed_1: float,
    buffer_distance_for_seed: float,
    grid_samples: int,
    refinement_steps: int,
) -> tuple[float, float]:
    """Search from both lines' midpoints, and from an end if that looks far better."""
    mp_score = _get_score_numba(
        ref_coords, ref_distances, ref_length, tgt_coords, tgt_distances, target_length,
        midpoint_seed, buffer_distance_for_seed,
    )  # fmt: skip

    # Check if any endpoint seed scores dramatically better than midpoint
    has_ep_seed = False
    best_ep_seed = 0.0
    best_ep_score = mp_score
    for k in range(2):
        s = endpoint_seed_0 if k == 0 else endpoint_seed_1
        score = _get_score_numba(
            ref_coords, ref_distances, ref_length, tgt_coords, tgt_distances, target_length,
            s, buffer_distance_for_seed,
        )  # fmt: skip
        if score > mp_score * _ENDPOINT_SEED_THRESHOLD and score > best_ep_score:
            has_ep_seed = True
            best_ep_seed = s
            best_ep_score = score

    # Always run from midpoint seed
    best_offset, best_score = _find_best_alignment_numba(
        ref_coords, ref_distances, ref_length, tgt_coords, tgt_distances, target_length,
        grid_samples, refinement_steps, midpoint_seed,
    )  # fmt: skip

    # Also search from where the reference's midpoint lies on the target. The target's
    # seeds all land on one end of a reference much shorter than the target, and the
    # grid's step is a 24th of the target, so both can miss a short reference altogether.
    ref_at, _ = _nearest_along_line(ref_mid_x, ref_mid_y, tgt_coords, tgt_distances)
    rm_offset, rm_score = _find_best_alignment_numba(
        ref_coords, ref_distances, ref_length, tgt_coords, tgt_distances, target_length,
        grid_samples, refinement_steps, ref_length / 2.0 - ref_at,
    )  # fmt: skip
    if rm_score > best_score:
        best_offset, best_score = rm_offset, rm_score

    # If an endpoint seed qualified, also run from it and keep better result
    if has_ep_seed:
        ep_offset, ep_score = _find_best_alignment_numba(
            ref_coords, ref_distances, ref_length, tgt_coords, tgt_distances, target_length,
            grid_samples, refinement_steps, best_ep_seed,
        )  # fmt: skip
        if ep_score > best_score:
            best_offset, best_score = ep_offset, ep_score

    return best_offset, best_score


@njit(error_model="numpy")
def _align_core(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    proj_start: float,
    proj_mid: float,
    proj_end: float,
    grid_samples: int,
    refinement_steps: int,
    detect_divergence: bool,
    planar: bool,
    two: float,
) -> tuple[float, float, float, float, bool]:
    """``align_prepared_lines``, compiled.

    Returns overture start and end, dataset start and end, and whether the target runs the
    other way. ``planar`` says whether the caller's coordinates were 2D (these are), as
    ``_tighten_junction_overlap_numba`` needs. ``two`` must be ``_POW_TWO``.
    """
    buffer_distance_for_seed = (
        _SEED_BUFFER_FRACTION
        * min(ref_length, target_length)
        / max(grid_samples, _MIN_GRID_SAMPLES)
    )
    midpoint_seed = proj_mid - target_length / 2.0
    ref_mid_x, ref_mid_y = _interpolate_along_line(
        ref_coords, ref_distances, ref_length / 2.0
    )

    forward_offset, forward_score = _best_offset_with_endpoint_seeds(
        ref_coords, ref_distances, ref_length, target_coords, target_distances, target_length,
        midpoint_seed, ref_mid_x, ref_mid_y, proj_start, proj_end - target_length,
        buffer_distance_for_seed, grid_samples, refinement_steps,
    )  # fmt: skip

    # Compare with the second linestring reversed
    target_coords_rev, target_distances_rev = _reversed_line(
        target_coords, target_distances, target_length
    )
    backward_offset, backward_score = _best_offset_with_endpoint_seeds(
        ref_coords, ref_distances, ref_length, target_coords_rev, target_distances_rev,
        target_length, midpoint_seed, ref_mid_x, ref_mid_y, proj_end, proj_start - target_length,
        buffer_distance_for_seed, grid_samples, refinement_steps,
    )  # fmt: skip

    # Choose the best alignment (forward or backward)
    is_forward = forward_score >= backward_score
    offset = forward_offset if is_forward else backward_offset

    # Use the correct target coordinates based on direction
    used_target_coords = target_coords if is_forward else target_coords_rev
    used_target_distances = target_distances if is_forward else target_distances_rev

    # Calculate buffer distance (same as scoring uses)
    clamped_grid_samples = max(grid_samples, 2)
    buffer_distance = 0.5 * min(ref_length, target_length) / clamped_grid_samples

    # Calculate the initial fractional start/end of the alignment on reference
    ref_start_frac = _py_max(offset, 0.0) / ref_length
    ref_end_frac = _py_min(offset + target_length, ref_length) / ref_length

    # Calculate the initial fractional start/end of the alignment on target
    target_start_frac = _py_max(-offset, 0.0) / target_length
    target_end_frac = _py_min(-offset + ref_length, target_length) / target_length

    # Post-process: tighten short spurious overlaps at junctions.
    ref_start_frac, ref_end_frac, target_start_frac, target_end_frac = (
        _tighten_junction_overlap_numba(
            ref_coords, ref_distances, ref_length, used_target_coords, used_target_distances,
            target_length, ref_start_frac, ref_end_frac, target_start_frac, target_end_frac,
            planar, two,
        )
    )  # fmt: skip

    # Post-process: detect and truncate at divergence points.
    if detect_divergence and ref_end_frac > ref_start_frac:
        new_ref_start, new_ref_end, agrees = _find_agreeing_stretch(
            ref_coords, ref_distances, ref_length, used_target_coords, used_target_distances,
            target_length, offset, buffer_distance, 32, DIVERGENCE_DISTANCE_MULTIPLIER,
            DIVERGENCE_MIN_DISTANCE_M, DIVERGENCE_PARALLELNESS_THRESHOLD,
        )  # fmt: skip

        if not agrees:
            # Nowhere along this overlap are the lines close and parallel, so the offset is
            # not an overlap at all: the lines cross, or the search missed where they meet.
            return _realign_at_closest_approach(
                ref_coords, ref_distances, ref_length, target_coords, target_distances,
                target_length, buffer_distance, is_forward, planar, two,
            )  # fmt: skip

        # Short overlaps keep their ends, as before. Only apply truncation if it actually
        # reduces coverage.
        if (ref_end_frac - ref_start_frac) > 0.1 and (
            new_ref_start > ref_start_frac or new_ref_end < ref_end_frac
        ):
            original_ref_overlap = ref_end_frac - ref_start_frac
            original_target_overlap = target_end_frac - target_start_frac

            if original_ref_overlap > 0:
                start_truncation = (
                    new_ref_start - ref_start_frac
                ) / original_ref_overlap
                end_truncation = (ref_end_frac - new_ref_end) / original_ref_overlap

                target_start_frac = (
                    target_start_frac + start_truncation * original_target_overlap
                )
                target_end_frac = (
                    target_end_frac - end_truncation * original_target_overlap
                )

                ref_start_frac = new_ref_start
                ref_end_frac = new_ref_end

    return _alignment_result(
        ref_start_frac, ref_end_frac, target_start_frac, target_end_frac, is_forward
    )


@njit(error_model="numpy")
def _realign_at_closest_approach(
    ref_coords: np.ndarray,
    ref_distances: np.ndarray,
    ref_length: float,
    target_coords: np.ndarray,
    target_distances: np.ndarray,
    target_length: float,
    buffer_distance: float,
    was_forward: bool,
    planar: bool,
    two: float,
) -> tuple[float, float, float, float, bool]:
    """Align two lines by sliding the target so that their closest points meet.

    Used when the searched offset has no stretch where the lines agree. Lines that run
    together somewhere get that stretch. Lines that only cross get an overlap of one point,
    at the crossing, so no stretch of either line is reported as shared.
    """
    ref_at, target_at = _closest_approach(
        ref_coords, ref_distances, ref_length, target_coords, target_distances, 64
    )
    target_coords_rev, target_distances_rev = _reversed_line(
        target_coords, target_distances, target_length
    )

    found = False
    best_score = 0.0
    best_rs, best_re, best_ts, best_te = 0.0, 0.0, 0.0, 0.0
    best_forward = True
    for k in range(2):
        forward = k == 0
        coords = target_coords if forward else target_coords_rev
        distances = target_distances if forward else target_distances_rev
        offset = ref_at - (target_at if forward else target_length - target_at)
        ref_start, ref_end, agrees = _find_agreeing_stretch(
            ref_coords, ref_distances, ref_length, coords, distances, target_length, offset,
            buffer_distance, 32, DIVERGENCE_DISTANCE_MULTIPLIER, DIVERGENCE_MIN_DISTANCE_M,
            DIVERGENCE_PARALLELNESS_THRESHOLD,
        )  # fmt: skip
        if not agrees:
            continue
        score = _get_score_numba(
            ref_coords, ref_distances, ref_length, coords, distances, target_length,
            offset, buffer_distance,
        )  # fmt: skip
        if not found or score > best_score:
            # The target runs at the same pace as the reference, shifted by the offset.
            target_start = (ref_start * ref_length - offset) / target_length
            target_end = (ref_end * ref_length - offset) / target_length
            ref_start, ref_end, target_start, target_end = _tighten_junction_overlap_numba(
                ref_coords, ref_distances, ref_length, coords, distances, target_length,
                ref_start, ref_end, _py_max(0.0, target_start), _py_min(1.0, target_end),
                planar, two,
            )  # fmt: skip
            found = True
            best_score = score
            best_rs, best_re, best_ts, best_te = (
                ref_start,
                ref_end,
                target_start,
                target_end,
            )
            best_forward = forward

    if not found:
        ref_frac, target_frac = ref_at / ref_length, target_at / target_length
        return (
            _unit_clamp(ref_frac),
            _unit_clamp(ref_frac),
            _unit_clamp(target_frac),
            _unit_clamp(target_frac),
            not was_forward,
        )
    return _alignment_result(best_rs, best_re, best_ts, best_te, best_forward)


# An overlap shorter than this (metres) is a point: two lines that touch, or the two ends of
# an overlap one rounding error apart. It has no part of its own to compare.
MIN_PART_LENGTH_M = 1e-9
# Vertices closer than this (metres) are one vertex. A cut that lands on a vertex leaves a
# copy of it a rounding error away, whose step has no meaningful direction.
REPEATED_POINT_TOLERANCE_M = 1e-6


def create_subline(
    line: LineString, start_frac: float, end_frac: float
) -> LineString | None:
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
