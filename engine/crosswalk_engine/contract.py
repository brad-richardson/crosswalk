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

# Link picking, rule 5 (``links._choose``): sets of links whose total weight (aligned metres
# times probability above the floor) is within this fraction of the largest are tied, and
# the one holding the first candidate in key order (segment id, then road id, as text) is
# kept. Weights equal in theory differ by about 1e-7 of themselves on the ellipsoid, and
# lengths measured in a UTM zone instead move them by up to about 1e-6. On 55 development
# runs (11 cities, 5 seeds), 192 of 43,852 sets of competing links had an alternative within
# 2.7e-6 of the best, none between 2.7e-6 and 8.7e-6; every one within 1e-5 was a candidate
# at the same probability as the one it competed with, lengths apart by at most 0.21 mm, and
# the closest whose probabilities differed was 2.0e-5 apart. 5e-6 sits in that empty band:
# 50 times the rounding, 4 times below the closest choice that differs in probability, and
# 0.5 mm per 100 m, far below the 1 cm that coordinates are given to.
RULE_5_TIE_TOLERANCE = 5e-6

# Link picking, rule 3b (``links``): what kind of lines the roads' network holds, as the
# caller declares it (``pick_links``' ``network_kind``). A line's class can't say it: city
# files map classes unreliably, and a route drawn on a street is a street's line.
# - ``roads`` (the default): streets, perhaps with paths among them, told apart by class.
# - ``sidewalks``: a sidewalk inventory, physical sidewalk and crossing lines. Its lines
#   never link to a road segment, and none counts as a street (rule 3).
# - ``routes``: walking or cycling routes and lanes, which may be drawn on a street.
# - ``mixed``: streets and paths together.
# Link picking treats ``routes`` and ``mixed`` as ``roads`` today; they are declared so a
# dataset says what it holds.
NETWORK_KINDS = ("roads", "sidewalks", "routes", "mixed")
DEFAULT_NETWORK_KIND = "roads"
