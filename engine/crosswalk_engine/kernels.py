# SPDX-License-Identifier: MIT
"""Compiled numeric helpers shared by the feature functions."""

import numpy as np

from ._jit import njit


@njit
def compute_heading_numba(dx: float, dy: float) -> float:
    """Compute heading in degrees (0-360) from delta x/y.

    Args:
        dx: Delta x (end_x - start_x)
        dy: Delta y (end_y - start_y)

    Returns:
        Heading in degrees from 0 to 360.
    """
    heading = np.degrees(np.arctan2(dy, dx))
    return (heading + 360.0) % 360.0


@njit
def angle_diff_numba(a: float, b: float) -> float:
    """Compute minimum angle difference in degrees (0-90).

    Handles the fact that roads can be traversed in either direction,
    so 0° and 180° are considered equivalent directions.

    Args:
        a: First heading in degrees (0-360)
        b: Second heading in degrees (0-360)

    Returns:
        Minimum angle difference from 0 to 90 degrees.
    """
    diff = abs(a - b)
    if diff > 180.0:
        diff = 360.0 - diff

    # Consider opposite direction (road could be traversed either way)
    opposite_diff = abs(180.0 - diff)

    return min(diff, opposite_diff)


@njit
def collinear_gap_ratio_numba(
    coords_a: np.ndarray,
    coords_b: np.ndarray,
    heading_threshold: float,
) -> float:
    """Compute collinear overlap fraction using JIT-compiled code.

    This is the complete JIT implementation that handles both the heading
    check and overlap computation. Expects pre-extracted coordinates.

    Args:
        coords_a: Nx2 array of coordinates for line A
        coords_b: Mx2 array of coordinates for line B
        heading_threshold: Max heading difference to consider collinear (degrees)

    Returns:
        Overlap fraction (0-1) for collinear pairs, 1.0 for non-collinear pairs.
    """
    # Compute headings
    dx_a = coords_a[-1, 0] - coords_a[0, 0]
    dy_a = coords_a[-1, 1] - coords_a[0, 1]
    heading_a = compute_heading_numba(dx_a, dy_a)

    dx_b = coords_b[-1, 0] - coords_b[0, 0]
    dy_b = coords_b[-1, 1] - coords_b[0, 1]
    heading_b = compute_heading_numba(dx_b, dy_b)

    # Check collinearity
    heading_diff = angle_diff_numba(heading_a, heading_b)
    if heading_diff > heading_threshold:
        return 1.0

    # Handle bidirectional case: if headings differ by ~180°, align them first
    heading_diff_raw = abs(heading_a - heading_b)
    if heading_diff_raw > 90.0 and heading_diff_raw < 270.0:
        heading_b_aligned = (heading_b + 180.0) % 360.0
    else:
        heading_b_aligned = heading_b

    avg_heading = (heading_a + heading_b_aligned) / 2.0
    ref_angle = np.radians(avg_heading)
    ref_dir_x = np.cos(ref_angle)
    ref_dir_y = np.sin(ref_angle)

    # Project all endpoints onto the reference direction
    a_start_proj = coords_a[0, 0] * ref_dir_x + coords_a[0, 1] * ref_dir_y
    a_end_proj = coords_a[-1, 0] * ref_dir_x + coords_a[-1, 1] * ref_dir_y
    b_start_proj = coords_b[0, 0] * ref_dir_x + coords_b[0, 1] * ref_dir_y
    b_end_proj = coords_b[-1, 0] * ref_dir_x + coords_b[-1, 1] * ref_dir_y

    # Compute 1D overlap
    a_min = min(a_start_proj, a_end_proj)
    a_max = max(a_start_proj, a_end_proj)
    b_min = min(b_start_proj, b_end_proj)
    b_max = max(b_start_proj, b_end_proj)

    overlap_start = max(a_min, b_min)
    overlap_end = min(a_max, b_max)
    overlap_length = max(0.0, overlap_end - overlap_start)

    # Use the smaller segment's extent as the denominator
    smaller_extent = min(a_max - a_min, b_max - b_min)
    if smaller_extent <= 0.0:
        return 1.0

    along_track_overlap = overlap_length / smaller_extent

    return along_track_overlap


@njit
def dedupe_coords_numba(coords: np.ndarray) -> np.ndarray:
    """Drop consecutive duplicate vertices (within 1e-9).

    A zero-length segment makes compute_heading_numba return arctan2(0,0)=0°,
    fabricating a phantom 0°-heading segment that corrupts turn-angle and
    heading-consistency statistics. Deduping (rather than skipping in the
    caller) preserves genuine turns at a duplicated vertex.
    """
    n = coords.shape[0]
    if n < 2:
        return coords
    # Copy rows one value at a time: assigning a whole row makes numba compile its
    # shape-mismatch error message, which costs about a second per process.
    out = np.empty_like(coords)
    for c in range(coords.shape[1]):
        out[0, c] = coords[0, c]
    m = 1
    for i in range(1, n):
        if (
            abs(coords[i, 0] - out[m - 1, 0]) > 1e-9
            or abs(coords[i, 1] - out[m - 1, 1]) > 1e-9
        ):
            for c in range(coords.shape[1]):
                out[m, c] = coords[i, c]
            m += 1
    return out[:m]


@njit
def compute_shape_complexity_numba(
    coords: np.ndarray,
    angle_threshold: float,
) -> int:
    """Count significant direction changes (turns) in a line.

    Args:
        coords: Nx2 array of coordinates
        angle_threshold: Minimum angle change to count as a turn (degrees)

    Returns:
        Number of significant turns
    """
    coords = dedupe_coords_numba(coords)
    n_points = coords.shape[0]
    if n_points < 3:
        return 0

    turn_count = 0
    for i in range(n_points - 2):
        # Heading from point i to i+1
        dx1 = coords[i + 1, 0] - coords[i, 0]
        dy1 = coords[i + 1, 1] - coords[i, 1]
        heading1 = compute_heading_numba(dx1, dy1)

        # Heading from point i+1 to i+2
        dx2 = coords[i + 2, 0] - coords[i + 1, 0]
        dy2 = coords[i + 2, 1] - coords[i + 1, 1]
        heading2 = compute_heading_numba(dx2, dy2)

        # Compute angle difference (not bidirectional - actual turn)
        angle_diff = abs(heading1 - heading2)
        if angle_diff > 180.0:
            angle_diff = 360.0 - angle_diff

        if angle_diff > angle_threshold:
            turn_count += 1

    return turn_count


@njit
def compute_heading_consistency_numba(
    points: np.ndarray,
) -> float:
    """Compute heading consistency from sampled points.

    Args:
        points: Nx2 array of sampled points along the line

    Returns:
        Consistency score (0-1) where 1 = perfectly straight
    """
    points = dedupe_coords_numba(points)
    n_points = points.shape[0]
    if n_points < 3:
        return 1.0

    # Compute headings between consecutive points
    n_headings = n_points - 1
    headings = np.empty(n_headings)

    for i in range(n_headings):
        dx = points[i + 1, 0] - points[i, 0]
        dy = points[i + 1, 1] - points[i, 1]
        headings[i] = compute_heading_numba(dx, dy)

    if n_headings < 2:
        return 1.0

    # Compute heading differences
    total_diff = 0.0
    for i in range(n_headings - 1):
        diff = angle_diff_numba(headings[i], headings[i + 1])
        total_diff += diff

    avg_diff = total_diff / (n_headings - 1)

    # Normalize to 0-1 (0 degrees diff = 1.0, 90 degrees diff = 0.0)
    return max(0.0, 1.0 - avg_diff / 90.0)


@njit
def compute_heading_at_fraction_numba(
    coords: np.ndarray,
    segment_lengths: np.ndarray,
    total_length: float,
    fraction: float,
    look_ahead_m: float = 10.0,
) -> float:
    """Compute heading at a fractional position along a line.

    Finds two points bracketing the fraction (+/- look_ahead) and computes
    the heading between them.

    Args:
        coords: Nx2 array of coordinates
        segment_lengths: (N-1,) array of per-segment lengths
        total_length: Total line length in meters
        fraction: Position along line (0.0 to 1.0)
        look_ahead_m: Distance to look ahead/behind for heading (meters)

    Returns:
        Heading in degrees (0-360).
    """
    n = coords.shape[0]
    if n < 2 or total_length < 1e-10:
        return 0.0

    target_dist = fraction * total_length
    before_dist = max(0.0, target_dist - look_ahead_m)
    after_dist = min(total_length, target_dist + look_ahead_m)

    # If look_ahead collapses to zero range, widen to segment endpoints
    if after_dist - before_dist < 1e-10:
        before_dist = 0.0
        after_dist = total_length

    # Interpolate point at before_dist
    bx, by = coords[0, 0], coords[0, 1]
    cum = 0.0
    for i in range(n - 1):
        seg_len = segment_lengths[i]
        if cum + seg_len >= before_dist:
            if seg_len > 1e-10:
                t = (before_dist - cum) / seg_len
            else:
                t = 0.0
            bx = coords[i, 0] + t * (coords[i + 1, 0] - coords[i, 0])
            by = coords[i, 1] + t * (coords[i + 1, 1] - coords[i, 1])
            break
        cum += seg_len

    # Interpolate point at after_dist
    ax, ay = coords[-1, 0], coords[-1, 1]
    cum = 0.0
    for i in range(n - 1):
        seg_len = segment_lengths[i]
        if cum + seg_len >= after_dist:
            if seg_len > 1e-10:
                t = (after_dist - cum) / seg_len
            else:
                t = 0.0
            ax = coords[i, 0] + t * (coords[i + 1, 0] - coords[i, 0])
            ay = coords[i, 1] + t * (coords[i + 1, 1] - coords[i, 1])
            break
        cum += seg_len

    return compute_heading_numba(ax - bx, ay - by)


@njit
def compute_continuation_along_heading_numba(
    remainder_coords: np.ndarray,
    heading_dx: float,
    heading_dy: float,
    dot_threshold: float = 0.5,
) -> float:
    """Walk remainder coords and accumulate distance along a heading direction.

    Projects each segment of the remainder onto the reference heading direction,
    accumulating along-heading distance until the direction diverges.

    Args:
        remainder_coords: Nx2 array of remainder coordinates
        heading_dx: X component of reference heading unit vector
        heading_dy: Y component of reference heading unit vector
        dot_threshold: Minimum dot product to continue (0.5 = ~60 degrees)

    Returns:
        Continuation distance in meters along the heading direction.
    """
    n = remainder_coords.shape[0]
    if n < 2:
        return 0.0

    total = 0.0
    for i in range(n - 1):
        dx = remainder_coords[i + 1, 0] - remainder_coords[i, 0]
        dy = remainder_coords[i + 1, 1] - remainder_coords[i, 1]
        seg_len = np.sqrt(dx * dx + dy * dy)
        # A step under a micrometre is a rounding leftover (a cut on a vertex): its direction
        # means nothing, and following it could stop the walk at once.
        if seg_len < 1e-6:
            continue

        # Normalize segment direction
        nx = dx / seg_len
        ny = dy / seg_len

        # Dot product with reference heading (both unit vectors)
        dot = nx * heading_dx + ny * heading_dy

        # Use absolute dot to handle reversed digitization
        if abs(dot) < dot_threshold:
            break

        # Accumulate the along-heading projection
        total += seg_len * abs(dot)

    return total
