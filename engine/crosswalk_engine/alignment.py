# SPDX-License-Identifier: MIT
"""Find where two lines overlap, as fractions along each line.

Coordinates must be in metres (a local projection such as UTM), never degrees.
"""

from dataclasses import dataclass

import numpy as np
import shapely
from numba import njit
from shapely import LineString
from shapely.ops import substring

# Alignment divergence detection thresholds
# Used to truncate alignment at points where roads diverge significantly
DIVERGENCE_DISTANCE_MULTIPLIER = 3.0  # Multiple of buffer_distance for distance threshold


DIVERGENCE_MIN_DISTANCE_M = 20.0  # Minimum absolute distance threshold (meters)


DIVERGENCE_PARALLELNESS_THRESHOLD = 0.5  # dot2 < this = diverging (>45 degrees)


# Junction overlap sanity check: when two segments meet at a junction, the
# alignment can report a small spurious overlap near the shared endpoint.
# Re-derive fractions via endpoint projection for overlaps shorter than this.
JUNCTION_MAX_OVERLAP_M = 20.0


# For barely-overlapping lines, endpoint seeds can dramatically outperform the
# midpoint seed. Only switch when the improvement is at least this factor,
# to avoid perturbing well-aligned pairs where the midpoint seed works fine.
_ENDPOINT_SEED_THRESHOLD = 5.0


# Buffer distance for seed scoring is a fraction of the shorter line's length,
# divided by the grid resolution. Controls how "wide" the scoring kernel is
# when evaluating candidate seed offsets.
_SEED_BUFFER_FRACTION = 0.5


_MIN_GRID_SAMPLES = 2


@dataclass
class AlignmentResult:
    """Result of aligning two linestrings."""

    overture_start_frac: float  # Where alignment starts on reference (0-1)
    overture_end_frac: float  # Where alignment ends on reference (0-1)
    dataset_start_frac: float  # Where alignment starts on target (0-1)
    dataset_end_frac: float  # Where alignment ends on target (0-1)
    # True when the best alignment was found with the target digitized in the
    # OPPOSITE direction to the reference (~half of real matches). The target
    # fractions above are always expressed in the target's own coordinate order
    # (start < end), so when reversed the target's coord[0] end (dataset_start_frac)
    # physically coincides with the reference's coord[-1] (overture_end_frac) end,
    # NOT its coord[0] (overture_start_frac) end. Directional consumers that pair a
    # reference "from" end with a target "from" end MUST account for this via the
    # target_from_frac / target_to_frac helpers below. Defaults False so pre-existing
    # pickles and callers constructing without the flag stay valid.
    is_reversed: bool = False

    @property
    def overture_coverage(self) -> float:
        """Fraction of reference line that is covered by alignment."""
        return self.overture_end_frac - self.overture_start_frac

    @property
    def dataset_coverage(self) -> float:
        """Fraction of target line that is covered by alignment."""
        return self.dataset_end_frac - self.dataset_start_frac

    @property
    def target_from_frac(self) -> float:
        """Target fraction physically nearest the reference's 'from' end.

        The reference's 'from' end is ``overture_start_frac`` (its coord[0]).
        For a forward alignment that is ``dataset_start_frac``; for a reversed
        alignment the target is digitized the opposite way, so the physically
        nearest target end is ``dataset_end_frac``.
        """
        return self.dataset_end_frac if self.is_reversed else self.dataset_start_frac

    @property
    def target_to_frac(self) -> float:
        """Target fraction physically nearest the reference's 'to' end.

        Mirror of :meth:`target_from_frac` for the reference's ``overture_end_frac``
        (coord[-1]) end.
        """
        return self.dataset_start_frac if self.is_reversed else self.dataset_end_frac


@njit(cache=True)
def _interpolate_along_line(
    coords: np.ndarray, distances: np.ndarray, t: float
) -> tuple[float, float]:
    """
    Interpolate a point at distance t along the line defined by coords.
    coords: Nx2 array of (x, y) coordinates
    distances: cumulative distances along the line (length N)
    t: distance along line to interpolate
    Returns: (x, y) tuple
    """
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


@njit(cache=True)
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
    """
    Numba-optimized scoring function for linestring alignment.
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


@njit(cache=True)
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
    """Detect divergence points at both ends of the alignment.

    This function scans along the aligned portion of two lines and detects
    where they diverge significantly at the start and end, based on either:
    1. Distance between corresponding points exceeding a threshold
    2. Direction vectors diverging (dot product below threshold)

    Args:
        ref_coords: Reference line coordinates (Nx2)
        ref_distances: Cumulative distances along reference
        ref_length: Total length of reference
        target_coords: Target line coordinates (Nx2)
        target_distances: Cumulative distances along target
        target_length: Total length of target
        offset: Best alignment offset (from _find_best_alignment_numba)
        buffer_distance: Scoring buffer distance
        num_samples: Number of sample points to check
        distance_multiplier: Multiply buffer_distance for distance threshold
        min_distance_threshold: Minimum distance threshold (meters)
        parallelness_threshold: Dot product below this indicates divergence

    Returns:
        Tuple of (start_frac, end_frac) as fractions along the reference line
        representing the truncated alignment boundaries.
    """
    # Determine the overlapping region (same logic as _get_score_numba)
    comparison_start = max(0.0, offset)
    comparison_end = min(ref_length, target_length + offset)
    comparison_length = comparison_end - comparison_start

    if comparison_length <= 0.0:
        # No valid overlap, return defaults
        return comparison_start / ref_length, comparison_end / ref_length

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
        target_param = t - offset
        if target_param < 0.0 or target_param > target_length:
            sample_distances[i] = distance_threshold + 1.0
            sample_fracs[i] = t / ref_length if ref_length > 0 else 0.0
            sample_dot2[i] = 0.0
            pa_x, pa_y = _interpolate_along_line(ref_coords, ref_distances, t)
            pb_x, pb_y = pa_x, pa_y
            continue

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
        return comparison_start / ref_length, comparison_end / ref_length

    # If the good start comes after the good end, there's no contiguous good region
    if first_good_from_start > last_good_from_end:
        return comparison_start / ref_length, comparison_end / ref_length

    # The new boundaries are where the good region starts and ends
    new_start_frac = sample_fracs[first_good_from_start]
    new_end_frac = sample_fracs[last_good_from_end]

    return new_start_frac, new_end_frac


@njit(cache=True)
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
    """
    Numba-optimized grid search + ternary refinement for best alignment.

    Args:
        seed_offset: Optional projection-based seed offset. When provided,
            evaluated alongside grid points to ensure the correct region is
            always considered (fixes edge cases where the target sits near
            the start/end of a much longer reference and grid points miss it).

    Returns: (best_offset, best_score)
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
    """
    Extract coordinates and compute cumulative distances for a LineString.
    Returns: (coords array, distances array, total_length)
    """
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
    """Return the fraction along a polyline nearest to point (px, py)."""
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
    """Tighten short spurious overlaps at junctions via endpoint projection.

    When two segments meet at a junction (tip-to-tip), the offset search can
    report a small overlap where corresponding points are on opposite sides
    of the junction.  This re-derives fractions by projecting each overlap
    endpoint onto the other line — legitimate parallel overlaps keep their
    fractions, while junction artifacts collapse to a single point.

    Skips closed-loop geometries (cul-de-sacs, roundabouts) where projections
    give misleading fractions.

    Returns:
        Updated (ref_start_frac, ref_end_frac, target_start_frac, target_end_frac).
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
    """
    Calculates the best alignment between two LineStrings.

    Compares reference with target, and reference with a reversed target,
    to find the best possible match. Optionally detects and truncates at
    divergence points where roads split apart.

    NOTE: The ternary search refinement assumes the score function is unimodal
    (has a single peak). Complex geometries like switchbacks might have multiple
    local optima. The initial grid search (24 samples) mitigates this by finding
    the right region first, but edge cases may be slightly suboptimal.
    Consider multi-start optimization if needed for complex road geometries.

    Args:
        reference: Reference LineString (e.g., Overture segment)
        target: Target LineString (e.g., local road segment)
        grid_samples: Number of samples for initial grid search
        refinement_steps: Number of ternary search refinement steps
        detect_divergence: If True, post-process to truncate at divergence points

    Returns:
        AlignmentResult with fractional start/end positions on each line
    """
    # Thin wrapper around the prepared-data implementation. Extracting coords and
    # the target seed points here (once) lets the hot batch path
    # (_compute_single_alignment) cache per-unique-segment work and call
    # align_prepared_lines directly, avoiding redundant
    # np.array(line.coords) and redundant GEOS round-trips on every pair.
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
    """Build the [start, midpoint, end] seed points for a target line.

    Returns a Shapely GeometryArray of three Points. Depends only on ``target``,
    so the batch path caches it per unique target segment (the midpoint requires
    a GEOS interpolate). ``line_interpolate_point`` is bit-identical to
    ``LineString.interpolate`` and ``coords[0]``/``coords[-1]`` are the exact
    endpoint coordinates, so seeds match the previous GEOS-based path exactly.
    """
    mid = shapely.line_interpolate_point(target, 0.5, normalized=True)
    c0 = target.coords[0]
    c1 = target.coords[-1]
    return shapely.points(np.array([[c0[0], c0[1]], [mid.x, mid.y], [c1[0], c1[1]]], dtype=float))


def project_seed_points(
    reference: LineString, seed_points: np.ndarray
) -> tuple[float, float, float]:
    """Project the [start, mid, end] seed points onto the reference line.

    A single vectorized ``line_locate_point`` call replaces three per-pair
    ``reference.project(Point(...))`` GEOS round-trips. ``line_locate_point`` uses
    the identical GEOS kernel as ``LineString.project`` and returns bit-identical
    distances (verified 0.0 max deviation over 50k random pairs), preserving exact
    numerical equivalence with the original seeding.
    """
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
    """Alignment core operating on pre-extracted line data and seed projections.

    Behaviorally identical to :func:`linestring_alignment` but accepts
    already-extracted ``(coords, distances, length)`` triples and the three seed
    projection distances (``reference.project`` of the target start/mid/end
    points). This lets the batch path cache the expensive per-segment work
    (coordinate extraction and the target midpoint interpolate) and issue a single
    batched projection per pair, while keeping the seeds bit-identical to the
    original GEOS-based computation.

    Callers must guarantee ``ref_length > 0`` and ``target_length > 0``; the
    zero-length short-circuit lives in the callers (which also skip seed
    computation for degenerate lines, matching the original control flow).
    """
    # Seed offset selection. The standard midpoint seed works well when lines
    # overlap substantially, but for barely-overlapping lines (e.g. two collinear
    # roads meeting at a junction), the midpoint projects far from the actual
    # overlap zone, and the grid search + ternary refinement can't bridge the gap.
    # We evaluate endpoint-based seeds and switch only when dramatically better.
    buffer_distance_for_seed = (
        _SEED_BUFFER_FRACTION
        * min(ref_length, target_length)
        / max(grid_samples, _MIN_GRID_SAMPLES)
    )

    midpoint_seed = proj_mid - target_length / 2.0

    def _best_offset_with_endpoint_seeds(
        tgt_coords: np.ndarray,
        tgt_distances: np.ndarray,
        endpoint_seed_candidates: list[float],
    ) -> tuple[float, float]:
        """Run grid+ternary from midpoint seed and optionally an endpoint seed.

        For barely-overlapping lines, endpoint seeds can score much better at the
        seed point, but a high seed score doesn't guarantee the grid+ternary search
        converges to a better final offset. So we run from both seeds and keep
        whichever produces the better final score.
        """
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

    def unit_clamp(x: float) -> float:
        return max(0.0, min(1.0, x))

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
    if detect_divergence and (ref_end_frac - ref_start_frac) > 0.1:
        new_ref_start, new_ref_end = _detect_divergence_endpoints(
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

        # Only apply truncation if it actually reduces coverage
        if new_ref_start > ref_start_frac or new_ref_end < ref_end_frac:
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

    if is_forward:
        return AlignmentResult(
            overture_start_frac=unit_clamp(ref_start_frac),
            overture_end_frac=unit_clamp(ref_end_frac),
            dataset_start_frac=unit_clamp(target_start_frac),
            dataset_end_frac=unit_clamp(target_end_frac),
        )
    else:
        # If the backward alignment was better, the target fractions must be flipped
        # back into the target's own coordinate order. Because the target was
        # digitized opposite to the reference, the resulting dataset_start_frac
        # (target coord[0]) is the physically OPPOSITE end from the reference's
        # overture_start_frac. Flag is_reversed so directional consumers can pair
        # the correct physical ends (see AlignmentResult.target_from_frac).
        return AlignmentResult(
            overture_start_frac=unit_clamp(ref_start_frac),
            overture_end_frac=unit_clamp(ref_end_frac),
            dataset_start_frac=unit_clamp(1.0 - target_end_frac),
            dataset_end_frac=unit_clamp(1.0 - target_start_frac),
            is_reversed=True,
        )


def create_subline(line: LineString, start_frac: float, end_frac: float) -> LineString | None:
    """
    Extracts a sub-linestring from a LineString given start and end fractions.

    Args:
        line: The input Shapely LineString.
        start_frac: The normalized start distance (0.0 to 1.0).
        end_frac: The normalized end distance (0.0 to 1.0).

    Returns:
        A new LineString representing the segment, or None if the input is invalid.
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

    # Degenerate case: equal fractions produce a Point, not a LineString
    if start_frac == end_frac:
        return None

    # Calculate absolute distances along the line
    start_dist = length * start_frac
    end_dist = length * end_frac

    result = substring(line, start_dist, end_dist)
    if not isinstance(result, LineString) or result.is_empty:
        return None
    return result


def compute_coverage_features(
    alignment: AlignmentResult | None, return_none_on_failure: bool = False
) -> dict[str, float | None]:
    """Compute coverage features from an alignment result.

    These features are used by the ML model to learn appropriate overlap
    thresholds rather than applying hard filters.

    Args:
        alignment: AlignmentResult from linestring_alignment, or None if the
                   alignment computation failed or is missing
        return_none_on_failure: If True, return None values when alignment is None
                                (for explicit failure handling). If False (default),
                                return 0.0 values for backward compatibility.

    Returns:
        Dict with coverage features:
        - ref_coverage: Fraction of reference covered (0-1)
        - target_coverage: Fraction of target covered (0-1)
        - min_coverage: Minimum of the two coverages
        - coverage_ratio: Symmetry of coverage (min/max)
        - max_coverage: Maximum of the two coverages (robust to asymmetric
          segmentation, where a short segment matched onto a much longer one
          yields a low min_coverage/coverage_ratio despite a genuine match)

        None values are not a normal feature output: they signal that the
        alignment computation failed or is missing (alignment=None with
        return_none_on_failure=True). Callers in the ML pipeline convert them
        to NaN — see compute_pair_features() in compute.py — which XGBoost
        routes natively as missing values (no imputation). This keeps a
        computation failure distinct from a genuine "no overlap" 0.0 signal.
    """
    if alignment is None:
        if return_none_on_failure:
            # Explicit failure - callers convert these Nones to NaN for
            # XGBoost's native missing-value handling (no imputation)
            return {
                "ref_coverage": None,
                "target_coverage": None,
                "min_coverage": None,
                "coverage_ratio": None,
                "max_coverage": None,
            }
        else:
            # Backward compatible - return 0.0 values
            return {
                "ref_coverage": 0.0,
                "target_coverage": 0.0,
                "min_coverage": 0.0,
                "coverage_ratio": 0.0,
                "max_coverage": 0.0,
            }

    ref_cov = alignment.overture_coverage
    target_cov = alignment.dataset_coverage

    min_cov = min(ref_cov, target_cov)
    max_cov = max(ref_cov, target_cov)
    coverage_ratio = min_cov / max_cov if max_cov > 0 else 0.0

    return {
        "ref_coverage": ref_cov,
        "target_coverage": target_cov,
        "min_coverage": min_cov,
        "coverage_ratio": coverage_ratio,
        "max_coverage": max_cov,
    }
