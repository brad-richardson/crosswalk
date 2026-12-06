"""Network-context features must not depend on the order of the input rows.

The platform computes features over Spark partitions in arbitrary order, and
`crosswalk backfill` re-run on row-reversed parquet files used to change
graphlet_similarity / endpoint_degree_similarity / clustering_coef_* and
max_endpoint_proximity_m for some labelled pairs. The cause was the inferred
connector graph (target side): each close segment pair was visited once as
(lower row, higher row), and ``nearest_points(a, b)`` differs from
``nearest_points(b, a)`` when the closest approach is not unique (collinear
overlaps), so the virtual connector landed on a different segment.
"""

import geopandas as gpd
import numpy as np
import pytest
from shapely import LineString

from crosswalk.features.compute import (
    compute_graphlet_similarity,
    precompute_graphlet_features,
)
from crosswalk.features.spatial_context import compute_clustering_coefficient_features

CRS = "EPSG:32619"  # projected metres


def _gdf(ids, geoms):
    return gpd.GeoDataFrame({"id": ids}, geometry=list(geoms), crs=CRS)


def _permuted(gdf, order):
    return gdf.iloc[list(order)].reset_index(drop=True)


def _overlap_network():
    """A and B overlap collinearly on x in [50, 100]; C and D hang off their outer ends.

    The closest approach of A and B is not unique, so GEOS picks (50, 0) — an
    interior point of A — for nearest_points(A, B), but (100, 0) — an interior
    point of B — for nearest_points(B, A). Before the fix, row order decided
    whether A or B received the virtual connector, flipping the degree at A's
    far end between 1 and 3.
    """
    return _gdf(
        ["A", "B", "C", "D"],
        [
            LineString([(0, 0), (100, 0)]),
            LineString([(50, 0), (150, 0)]),
            LineString([(0, 0), (0, 50)]),
            LineString([(150, 0), (150, -50)]),
        ],
    )


def _per_segment_view(graphlet_data, seg_ids):
    """Per segment: [(frac, feature vector)] — independent of node-id labels."""
    _, seg_to_connectors, node_features, _ = graphlet_data
    view = {}
    for sid in seg_ids:
        view[sid] = [
            (frac, tuple(np.asarray(node_features.get(node, [])).tolist()))
            for frac, node in seg_to_connectors.get(sid, [])
        ]
    return view


def _assert_same_graph(a, b, seg_ids):
    va, vb = _per_segment_view(a, seg_ids), _per_segment_view(b, seg_ids)
    for sid in seg_ids:
        ca, cb = va[sid], vb[sid]
        assert len(ca) == len(cb), f"{sid}: {ca} != {cb}"
        for (fa, xa), (fb, xb) in zip(ca, cb):
            assert fa == pytest.approx(fb, abs=1e-12), f"{sid}: {ca} != {cb}"
            np.testing.assert_array_equal(np.array(xa), np.array(xb), err_msg=sid)
    # Canonical processing order also makes the node-id labels reproducible.
    assert a[1] == b[1]
    assert a[2].keys() == b[2].keys()


def test_collinear_overlap_graph_independent_of_row_order():
    gdf = _overlap_network()
    fwd = precompute_graphlet_features(gdf)
    rev = precompute_graphlet_features(_permuted(gdf, reversed(range(len(gdf)))))
    _assert_same_graph(fwd, rev, list(gdf["id"]))


def test_pair_features_independent_of_target_row_order():
    """graphlet / degree / clustering features for a pair through the public API."""
    ref = precompute_graphlet_features(
        _gdf(
            ["r0", "r1", "r2"],
            [
                LineString([(0, 1), (100, 1)]),
                LineString([(100, 1), (100, 60)]),
                LineString([(100, 1), (100, -60)]),
            ],
        )
    )
    target = _overlap_network()
    results = []
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 3, 2]):
        tgt = precompute_graphlet_features(_permuted(target, order))
        sim = compute_graphlet_similarity("r0", "A", ref, tgt)
        clus = compute_clustering_coefficient_features("r0", "A", ref[2], tgt[2], ref[1], tgt[1])
        results.append({**sim, **clus})
    for other in results[1:]:
        assert other.keys() == results[0].keys()
        for k in results[0]:
            np.testing.assert_allclose(other[k], results[0][k], equal_nan=True, err_msg=k)


def _random_network(seed, n_grid=6, spacing=60.0):
    """Jittered grid plus collinear overlaps, near-misses, diagonals and a duplicated id."""
    rng = np.random.default_rng(seed)
    geoms = []

    def j():
        return rng.uniform(-2.0, 2.0)

    for i in range(n_grid):
        for k in range(n_grid):
            x, y = i * spacing, k * spacing
            geoms.append(LineString([(x + j(), y + j()), (x + spacing + j(), y + j())]))
            geoms.append(LineString([(x + j(), y + j()), (x + j(), y + spacing + j())]))
    # Collinear overlaps (non-unique nearest points), shifted along the street.
    for _ in range(12):
        x0 = rng.uniform(0, (n_grid - 1) * spacing)
        y0 = rng.integers(0, n_grid) * spacing + rng.uniform(-1.0, 1.0)
        geoms.append(LineString([(x0, y0), (x0 + rng.uniform(30, 120), y0)]))
    for _ in range(8):
        x0, y0 = rng.uniform(0, (n_grid - 1) * spacing, 2)
        geoms.append(LineString([(x0, y0), (x0 + rng.uniform(20, 90), y0 + rng.uniform(20, 90))]))
    ids = [f"t{i:04d}" for i in range(len(geoms))]
    # Two rows sharing an id (seen in augmented/multi-part targets).
    geoms.append(LineString([(5.0, 30.0), (55.0, 30.0)]))
    ids.append(ids[3])
    return _gdf(ids, geoms)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_random_network_graph_independent_of_row_order(seed):
    gdf = _random_network(seed)
    base = precompute_graphlet_features(gdf)
    rng = np.random.default_rng(100 + seed)
    for order in (np.arange(len(gdf))[::-1], rng.permutation(len(gdf))):
        other = precompute_graphlet_features(_permuted(gdf, order))
        _assert_same_graph(base, other, sorted(set(gdf["id"])))


def test_canonical_order_breaks_duplicate_ids_by_geometry():
    from crosswalk.features.spatial_context import _canonical_segment_order

    long_line = LineString([(i, (i % 7) * 0.1) for i in range(3000)])
    short_a = LineString([(0, 0), (1, 1)])
    short_b = LineString([(0, 0), (2, 2)])
    ids = np.array(["b", "a", "a", "c", "a"])
    geoms = [short_a, long_line, short_b, short_a, short_a]
    rng = np.random.default_rng(0)
    canon = None
    for _ in range(20):
        perm = rng.permutation(len(ids))
        order = _canonical_segment_order(ids[perm], [geoms[k] for k in perm])
        rows = [(ids[perm][k], geoms[perm[k]].wkb) for k in order]
        assert [r[0] for r in rows] == ["a", "a", "a", "b", "c"]
        if canon is None:
            canon = rows
        assert rows == canon
