"""
Linestring alignment for finding where two road geometries overlap.
Ported from overture_udfs with Numba JIT compilation for performance.

Key functions:
- linestring_alignment: Find where two lines overlap, returns fractional positions
- create_subline: Extract an aligned portion of a linestring given start/end fractions
- walk_distance: Integrated Euclidean distance between two aligned lines
- walk_parallelness: How parallel two aligned lines are (squared dot product)
- compute_alignment_batch: Parallel batch processing for multiple pairs
- geodetic_length: Compute geodetic length in meters (consistent with Overture)
"""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from crosswalk_engine.alignment import (
    AlignmentResult,
    _interpolate_along_line,
    align_prepared_lines,
    build_target_seed_points,
    prepare_line_data,
    project_seed_points,
)
from loguru import logger
from numba import njit
from pyproj import CRS, Geod, Transformer
from shapely.geometry import LineString
from shapely.ops import transform

from ..config import default_worker_count

# WGS84 ellipsoid for geodetic calculations (consistent with Overture)
_GEOD = Geod(ellps="WGS84")


def geodetic_length(line: LineString) -> float:
    """Compute geodetic length in meters on the WGS84 ellipsoid.

    This is consistent with how Overture computes linear references
    and is more accurate than planar/Euclidean calculations for
    geographic coordinates.

    Args:
        line: LineString geometry in WGS84 (EPSG:4326)

    Returns:
        Length in meters, or 0.0 if line is None/empty
    """
    if line is None or line.is_empty:
        return 0.0
    return abs(_GEOD.geometry_length(line))


@njit(cache=True)
def _walk_distance_numba(
    L1_coords: np.ndarray,
    L1_distances: np.ndarray,
    L1_length: float,
    L2_coords: np.ndarray,
    L2_distances: np.ndarray,
    L2_length: float,
    samples: int = 16,
) -> float:
    """Numba-optimized walk distance calculation."""
    # Ensure at least 2 samples to avoid division by zero
    if samples < 2:
        samples = 2
    cum_distance = 0.0
    for i in range(samples):
        x = i / (samples - 1)
        posA_x, posA_y = _interpolate_along_line(L1_coords, L1_distances, x * L1_length)
        posB_x, posB_y = _interpolate_along_line(L2_coords, L2_distances, x * L2_length)
        cum_distance += np.sqrt((posA_x - posB_x) ** 2 + (posA_y - posB_y) ** 2)
    return cum_distance / samples


def walk_distance(L1: LineString, L2: LineString, samples: int = 16) -> float:
    """
    Computes integrated Euclidean distance between two LineStrings by 'walking'
    along each line and accumulating the distances between them.

    Lower values indicate better geometric alignment.
    """
    L1_coords, L1_distances, L1_length = prepare_line_data(L1)
    L2_coords, L2_distances, L2_length = prepare_line_data(L2)

    return float(
        _walk_distance_numba(
            L1_coords,
            L1_distances,
            L1_length,
            L2_coords,
            L2_distances,
            L2_length,
            samples,
        )
    )


@njit(cache=True)
def _walk_parallelness_numba(
    L1_coords: np.ndarray,
    L1_distances: np.ndarray,
    L1_length: float,
    L2_coords: np.ndarray,
    L2_distances: np.ndarray,
    L2_length: float,
    samples: int = 16,
) -> float:
    """Numba-optimized walk parallelness calculation."""
    # Ensure at least 2 samples to avoid division by zero
    if samples < 2:
        samples = 2
    # Pre-compute all positions
    posA_arr = np.zeros((samples, 2))
    posB_arr = np.zeros((samples, 2))

    for i in range(samples):
        x = i / (samples - 1)
        posA_arr[i, 0], posA_arr[i, 1] = _interpolate_along_line(
            L1_coords, L1_distances, x * L1_length
        )
        posB_arr[i, 0], posB_arr[i, 1] = _interpolate_along_line(
            L2_coords, L2_distances, x * L2_length
        )

    cum_parallelness = 0.0
    for i in range(1, samples):
        va_x = posA_arr[i, 0] - posA_arr[i - 1, 0]
        va_y = posA_arr[i, 1] - posA_arr[i - 1, 1]
        vb_x = posB_arr[i, 0] - posB_arr[i - 1, 0]
        vb_y = posB_arr[i, 1] - posB_arr[i - 1, 1]

        va_norm = np.sqrt(va_x * va_x + va_y * va_y)
        vb_norm = np.sqrt(vb_x * vb_x + vb_y * vb_y)

        if va_norm == 0 or vb_norm == 0:
            dot2 = 0.0
        else:
            va_x /= va_norm
            va_y /= va_norm
            vb_x /= vb_norm
            vb_y /= vb_norm
            dot = va_x * vb_x + va_y * vb_y
            # Square in case lines are oriented in opposite directions
            dot2 = dot * dot
        cum_parallelness += dot2

    return cum_parallelness / (samples - 1)


def walk_parallelness(L1: LineString, L2: LineString, samples: int = 16) -> float:
    """
    Computes integrated squared dot product of directions between two LineStrings
    by 'walking' along each line.

    Values close to 1.0 indicate the lines are parallel.
    Values close to 0.0 indicate the lines are perpendicular.
    """
    L1_coords, L1_distances, L1_length = prepare_line_data(L1)
    L2_coords, L2_distances, L2_length = prepare_line_data(L2)

    return float(
        _walk_parallelness_numba(
            L1_coords,
            L1_distances,
            L1_length,
            L2_coords,
            L2_distances,
            L2_length,
            samples,
        )
    )


# Module-level globals for multiprocessing worker data
_alignment_worker_data = None

# Per-worker caches keyed by segment index. Blocking fan-out means each segment
# participates in many candidate pairs, so caching per unique segment avoids
# repeating the expensive per-segment work on every pair. Populated lazily and
# scoped to the worker process (reset in _init_alignment_worker).
#
# _ref_line_cache:    ref_idx    -> (coords, cumulative distances, length)
# _target_line_cache: target_idx -> (coords, cumulative distances, length, seed_points)
#   where seed_points is the [start, mid, end] GeometryArray used for seed
#   projection (its midpoint requires a GEOS interpolate, cached here per target).
#   seed_points is None only for degenerate zero-length targets, which short-circuit
#   before seed projection.
_ref_line_cache: dict[int, tuple[np.ndarray, np.ndarray, float]] = {}
_target_line_cache: dict[int, tuple[np.ndarray, np.ndarray, float, np.ndarray | None]] = {}


def _compute_centroid(geoms: np.ndarray) -> tuple[float, float] | None:
    """Compute average centroid from a collection of geometries.

    Args:
        geoms: Array of Shapely geometries

    Returns:
        (lon, lat) tuple or None if no valid geometries
    """
    lons, lats = [], []
    for g in geoms[:100]:  # Sample first 100 for efficiency
        if g is not None and not g.is_empty:
            c = g.centroid
            lons.append(c.x)
            lats.append(c.y)

    if not lons:
        return None

    return np.mean(lons), np.mean(lats)


def _is_geographic(geoms: np.ndarray) -> bool:
    """Check if geometries appear to be in geographic CRS (lat/lon).

    Args:
        geoms: Array of Shapely geometries

    Returns:
        True if coordinates look like WGS84 lat/lon
    """
    centroid = _compute_centroid(geoms)
    if centroid is None:
        return False

    lon, lat = centroid

    # Check if coordinates look like geographic (lat/lon in typical ranges)
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        return False

    # If longitude is in a small range that's plausible for projected coords,
    # assume it's already projected (e.g., UTM coordinates)
    return not (lon > 1000 or lon < -1000)


def _create_local_equidistant_crs(center_lon: float, center_lat: float) -> CRS:
    """Create local Azimuthal Equidistant CRS centered on given point.

    This projection has no zone boundaries (unlike UTM) and provides
    accurate distance measurements near the center point.

    Args:
        center_lon: Center longitude in degrees
        center_lat: Center latitude in degrees

    Returns:
        CRS object for local azimuthal equidistant projection
    """
    proj_string = f"+proj=aeqd +lat_0={center_lat} +lon_0={center_lon} +datum=WGS84 +units=m"
    return CRS.from_proj4(proj_string)


def _project_geometry(geom, transformer):
    """Project a single geometry using a Transformer."""
    if geom is None or geom.is_empty:
        return geom
    return transform(transformer.transform, geom)


def _project_geometries(
    geoms: np.ndarray,
    target_crs: CRS,
    source_crs: CRS | None = None,
) -> np.ndarray:
    """Project an array of geometries to a target CRS.

    Args:
        geoms: Array of Shapely geometries
        target_crs: Target CRS to project to
        source_crs: Source CRS of geometries. If None, assumes WGS84/EPSG:4326
                   for backward compatibility.

    Returns:
        Array of projected geometries
    """
    if source_crs is None:
        source_crs = CRS.from_epsg(4326)
    transformer = Transformer.from_crs(source_crs, target_crs, always_xy=True)
    projected = np.empty(len(geoms), dtype=object)
    for i, geom in enumerate(geoms):
        projected[i] = _project_geometry(geom, transformer)
    return projected


def _init_alignment_worker(data):
    """Initialize worker process with shared geometry data."""
    global _alignment_worker_data
    _alignment_worker_data = data
    # Fresh caches per worker process (prevents cross-run leakage when a worker
    # is reused; each worker only ever sees geometries from `data`).
    _ref_line_cache.clear()
    _target_line_cache.clear()


def _compute_single_alignment(args):
    """Compute alignment for a single pair (worker function).

    Args:
        args: Tuple of (ref_idx, target_idx)

    Returns:
        AlignmentResult or None if computation fails
    """
    ref_idx, target_idx = args

    try:
        ref_geom = _alignment_worker_data["ref_geoms_full"][ref_idx]
        if ref_geom is None or ref_geom.is_empty:
            return None

        ref_prepared = _ref_line_cache.get(ref_idx)
        if ref_prepared is None:
            ref_prepared = prepare_line_data(ref_geom)
            _ref_line_cache[ref_idx] = ref_prepared

        target_cached = _target_line_cache.get(target_idx)
        if target_cached is None:
            target_geom = _alignment_worker_data["target_geoms_full"][target_idx]
            if target_geom is None or target_geom.is_empty:
                return None
            t_coords, t_distances, t_length = prepare_line_data(target_geom)
            # Seed points depend only on the target; the midpoint needs a GEOS
            # interpolate, so cache the [start, mid, end] array per target.
            seed_points = build_target_seed_points(target_geom) if t_length > 0 else None
            target_cached = (t_coords, t_distances, t_length, seed_points)
            _target_line_cache[target_idx] = target_cached

        _ref_coords, _ref_distances, ref_length = ref_prepared
        t_coords, t_distances, t_length, seed_points = target_cached

        if ref_length == 0 or t_length == 0:
            return AlignmentResult(0.0, 1.0, 0.0, 1.0)

        # Past the zero-length short-circuit, t_length > 0 guarantees the cache
        # stored a real seed-point array (None is only cached for degenerate targets).
        assert seed_points is not None

        # Single batched projection of the (cached) target seed points onto this
        # ref — bit-identical to three per-pair reference.project(Point(...)) calls.
        proj_start, proj_mid, proj_end = project_seed_points(ref_geom, seed_points)

        return align_prepared_lines(
            _ref_coords,
            _ref_distances,
            ref_length,
            t_coords,
            t_distances,
            t_length,
            proj_start,
            proj_mid,
            proj_end,
        )
    except Exception as e:
        logger.debug(f"Alignment failed for ({ref_idx}, {target_idx}): {type(e).__name__}: {e}")
        return None


def compute_alignment_batch(
    candidates: list,
    ref_geoms: np.ndarray,
    target_geoms: np.ndarray,
    n_jobs: int = -1,
) -> dict[tuple[int, int], AlignmentResult]:
    """Compute alignments for multiple candidate pairs in parallel.

    This function is designed to be called after blocking but before feature
    computation. It processes alignment for all candidate pairs using parallel
    workers, then returns results as a dictionary keyed by (ref_idx, target_idx).

    Uses local Azimuthal Equidistant projection centered on data centroid for
    accurate distance calculations without UTM zone boundary issues.

    Args:
        candidates: List of CandidatePair objects with ref_idx and target_idx
        ref_geoms: NumPy array of reference geometries (assumed WGS84 if geographic)
        target_geoms: NumPy array of target geometries (assumed WGS84 if geographic)
        n_jobs: Number of parallel jobs (-1 for all cores minus 2)

    Returns:
        Dict mapping (ref_idx, target_idx) -> AlignmentResult
        Pairs that fail alignment computation are omitted from the result.
    """
    if not candidates:
        return {}

    # Determine number of workers
    if n_jobs == -1:
        n_workers = default_worker_count()
    else:
        n_workers = max(1, n_jobs)

    n_candidates = len(candidates)
    logger.info(f"Computing alignments for {n_candidates} candidates using {n_workers} workers...")

    # Check if geometries are in geographic CRS and need projection
    if _is_geographic(ref_geoms):
        # Compute centroid from all candidate geometries for projection center
        centroid = _compute_centroid(ref_geoms)
        if centroid is not None:
            center_lon, center_lat = centroid
            local_crs = _create_local_equidistant_crs(center_lon, center_lat)
            logger.info(
                f"Projecting geometries to local AEQD (center: {center_lon:.3f}, {center_lat:.3f})"
            )
            ref_geoms_for_alignment = _project_geometries(ref_geoms, local_crs)
            target_geoms_for_alignment = _project_geometries(target_geoms, local_crs)
        else:
            ref_geoms_for_alignment = ref_geoms
            target_geoms_for_alignment = target_geoms
    else:
        ref_geoms_for_alignment = ref_geoms
        target_geoms_for_alignment = target_geoms

    # Prepare worker data
    worker_data = {
        "ref_geoms_full": ref_geoms_for_alignment,
        "target_geoms_full": target_geoms_for_alignment,
    }

    # Prepare work items as simple tuples
    # Support both CandidateBatch (optimized) and list of CandidatePair
    from ..blocking.spatial_index import CandidateBatch

    if isinstance(candidates, CandidateBatch):
        work_items = list(zip(candidates.ref_idxs.tolist(), candidates.target_idxs.tolist()))
    else:
        work_items = [(cand.ref_idx, cand.target_idx) for cand in candidates]

    # Process with ProcessPoolExecutor
    chunk_size = max(1000, n_candidates // (n_workers * 4))
    results_list = []

    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_alignment_worker,
        initargs=(worker_data,),
    ) as executor:
        # Process in chunks for progress reporting
        for i in range(0, len(work_items), chunk_size * n_workers):
            batch = work_items[i : i + chunk_size * n_workers]
            batch_results = list(
                executor.map(_compute_single_alignment, batch, chunksize=chunk_size)
            )
            results_list.extend(batch_results)
            logger.debug(
                f"Alignment progress: {min(i + len(batch), len(work_items))}/{len(work_items)}"
            )

    # Build result dictionary
    alignments = {}
    successful = 0
    for i, result in enumerate(results_list):
        if result is not None:
            ref_idx, target_idx = work_items[i]
            alignments[(ref_idx, target_idx)] = result
            successful += 1

    logger.info(f"Computed {successful}/{n_candidates} alignments successfully")
    return alignments
