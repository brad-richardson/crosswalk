# SPDX-License-Identifier: MIT
"""The features the model reads, in the order it reads them, and the segments it takes."""

# XGBoost doesn't check column names, so a changed order mis-scores without an error.
# Distances and lengths are in metres, angles in degrees. Missing values are NaN.
FEATURE_NAMES = (
    "hausdorff_distance_m",
    "mean_hausdorff_distance_m",
    "hausdorff_p95_m",
    "buffer_iou_5m",
    "buffer_iou_15m",
    "heading_delta",
    "collinear_gap_ratio",
    "edge_distance_rmse_m",
    "name_levenshtein",
    "name_jaro_winkler",
    "name_token_sort",
    "name_soundex",
    "name_metaphone",
    "has_name_ref",
    "has_name_target",
    "name_is_generic",
    "name_numeric_match",
    "class_similarity",
    "lateral_offset_m",
    "lateral_offset_iqr_m",
    "lateral_offset_p95_m",
    "ref_coverage",
    "target_coverage",
    "min_coverage",
    "coverage_ratio",
    "sinuosity_ref",
    "sinuosity_target",
    "heading_consistency_target",
    "min_length_m",
    "aligned_length_m",
    "shape_complexity_target",
    "offset_over_expected_halfwidth",
    "post_node_continuation_m",
    "endpoint_heading_divergence",
)

# The model knows road segments only. Overture also has rail and water segments (subtype
# "rail" and "water"), which are never the same as a road however well they line up. Where a
# table has a subtype column (``base_subtype`` in pairs, ``subtype`` in a table of segments),
# a segment whose subtype is given and isn't this one is dropped: it is never scored, paired
# or linked. Without that column, callers must pass road segments only.
ROAD_SUBTYPE = "road"
