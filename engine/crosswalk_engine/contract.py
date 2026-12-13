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
#   never link to a road segment, and none counts as a street.
# - ``routes``: walking or cycling routes and lanes, which may be drawn on a street. A
#   route line matches what it is drawn on, so rule 3b leaves these to the model.
# - ``mixed``: streets and paths together; link picking treats it as ``roads``.
NETWORK_KINDS = ("roads", "sidewalks", "routes", "mixed")
DEFAULT_NETWORK_KIND = "roads"

# Rule 3b, in a network of roads (or mixed): an Overture segment whose ``base_subclass`` is
# one of these is never linked to a road whose class isn't a foot or cycle way.
SIDEWALK_SUBCLASSES = frozenset({"sidewalk", "crosswalk", "cycle_crossing"})

# Rule 3b, in a network of roads (or mixed): a foot or cycle way segment is never linked to
# a road whose class isn't a foot or cycle way where an Overture road runs beside that road.
# "Beside": at points every ROADWAY_BESIDE_STEP_M along the road's aligned stretch, an
# Overture road segment (a known class that isn't a foot or cycle way) lies within
# ROADWAY_BESIDE_M, runs parallel within ROADWAY_BESIDE_MAX_ANGLE_DEG and runs alongside the
# point (the point's nearest place on it isn't one of its ends), at at least
# ROADWAY_BESIDE_SHARE of the points. So the road must run along the stretch, not merely
# end near it: where Overture's road stops and a footway carries the same street on in
# line, the city line past the road's end matches the footway (MI-2), and only points
# beside the road count. Half the stretch is rule 3's own test (a road segment on at least
# half the same stretch) and MI-3(d)'s for a line of its own. Distance and angle were
# chosen on development labels (the 2026-12 foot and cycle review): of 384 labelled pairs
# of a foot or cycle segment and a city road line, 278 of the 298 with a road within 8 m
# are no match and 63 of the 86 without one are match; at 6 m the first count is 269 of
# 285, at 15 m 285 of 315. Those counts are of a road within the distance anywhere along
# the stretch, before the share and alongside conditions were added.
ROADWAY_BESIDE_M = 8.0
ROADWAY_BESIDE_MAX_ANGLE_DEG = 30.0
ROADWAY_BESIDE_STEP_M = 3.0
ROADWAY_BESIDE_SHARE = 0.5
