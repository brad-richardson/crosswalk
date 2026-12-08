"""Feature engineering module for candidate pair comparison."""

from crosswalk_engine.geometry import compute_perpendicular_offset
from crosswalk_engine.names import compute_name_similarity
from crosswalk_engine.road_classes import compute_class_similarity

from .geometric import GeometricFeatures, compute_geometric_features
from .relational import (
    ParallelSiblingResult,
    RelationalFeatures,
    compute_endpoint_proximity,
    compute_neighbor_agreement,
    compute_parallel_alignment,
    compute_relational_features,
)
from .spatial_context import (
    AnchorMatch,
    AnchorRoadMatcher,
    SpatialContextIndex,
    compute_all_topology,
    compute_endpoint_features,
)
from .topological import compute_topological_features

__all__ = [
    "compute_geometric_features",
    "GeometricFeatures",
    "compute_name_similarity",
    "compute_class_similarity",
    "compute_topological_features",
    # Relational features
    "compute_relational_features",
    "compute_perpendicular_offset",
    "compute_parallel_alignment",
    "compute_endpoint_proximity",
    "compute_neighbor_agreement",
    "RelationalFeatures",
    "ParallelSiblingResult",
    # Spatial context
    "AnchorRoadMatcher",
    "AnchorMatch",
    "SpatialContextIndex",
    "compute_all_topology",
    "compute_endpoint_features",
]
