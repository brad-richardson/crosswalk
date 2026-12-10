# SPDX-License-Identifier: MIT
"""The features the model reads, in the order it reads them, and the segments it takes."""

# The version of the feature values: crosswalk's FEATURE_VERSION, which changes whenever a
# feature's value does. A model trained on other values must not load (MatchModel.load).
FEATURE_VERSION = "2026-12-10.3"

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

# Bridge, tunnel and level agreement over the aligned stretch (``physical``). They follow
# the 34 above in the model, and are NaN unless the road declares the domain.
PHYSICAL_FEATURE_NAMES = (
    "bridge_fraction_delta",
    "tunnel_fraction_delta",
    "vertical_nonzero_fraction_delta",
    "vertical_sign_delta",
)

# Stacked ways (``physical.physical_conflict``, the ``physical_conflict`` score column): the
# road declares a domain and the two lines disagree on bridge, tunnel or level over more than
# this share of the aligned stretch. Not a feature: the model never reads it, and
# ``links.pick_links`` never links such a pair unless the caller allows it.
PHYSICAL_CONFLICT_SHARE = 0.5

# Every column the model reads, in order.
MODEL_FEATURE_NAMES = FEATURE_NAMES + PHYSICAL_FEATURE_NAMES

# What a road can declare in ``physical_domains``: that its ``bridge``, ``tunnel`` or
# ``layer`` value is known, absent meaning no bridge, no tunnel or layer 0. OSM ways declare
# all three.
PHYSICAL_DOMAINS = ("bridge", "tunnel", "layer")

# The model knows road segments only. Overture also has rail and water segments (subtype
# "rail" and "water"), which are never the same as a road however well they line up. Where a
# table has a subtype column (``base_subtype`` in pairs, ``subtype`` in a table of segments),
# a segment whose subtype is given and isn't this one is dropped: it is never scored, paired
# or linked. Without that column, callers must pass road segments only.
ROAD_SUBTYPE = "road"
