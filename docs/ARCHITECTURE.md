# Crosswalk Architecture

Crosswalk links road lines (a city's dataset, or OSM ways) to Overture transportation
segments (GERS ids), with the stretch of each line that overlaps. This document covers how:
the engine, the two models, how links are picked, and every threshold. For usage see
[README.md](../README.md); for workflow see [AGENTS.md](../AGENTS.md) and
[DEVELOPMENT.md](DEVELOPMENT.md); for direction and decisions see [ROADMAP.md](ROADMAP.md).
Stitching labels and the LLM panel are in [LABELLING.md](LABELLING.md).

## Overview

Every run does four things:

1. **Candidates.** Find Overture segments near each road (`blocking/`, 50 m by default:
   `buffer_distance_m`, `crosswalk stitch -b`).
2. **Features.** Align each pair (find where the two lines overlap) and describe the pair with
   numbers: distances, angles, name and class similarity, coverage.
3. **Score.** An XGBoost model turns the features into a probability that the two are the
   same physical road, calibrated with an isotonic map.
4. **Pick links.** Decide which scored pairs become links, so that each stretch of road gets
   the right segment(s).

There are two implementations of this, sharing the alignment and pair-local feature code:

| | The engine | The lab pipeline |
|---|---|---|
| Code | `engine/crosswalk_engine/` | `src/crosswalk/` (`crosswalk stitch`, `crosswalk factory`) |
| Features | 38 (`crosswalk_engine.contract.MODEL_FEATURE_NAMES`): 34 pair-local plus 4 physical | 83 (`config.FEATURE_COLUMNS`): the 34 plus network context |
| Model | `spark_model.json` + `spark_manifest.json` | `matcher_model_combined.joblib` |
| Link picking | interval assignment (`links.pick_links`) | grouping optimizer (default) or the engine's interval assignment |
| Runs on | pandas, or Spark workers | one machine, with a process pool |
| Output | a scored table, then the chosen links | a bridge file, an unmatched report and a groups sidecar |

The lab computes the 34 pair-local features with the engine's own functions
(`features/compute.py` imports `crosswalk_engine.alignment`, `geometry`, `names` and
`road_classes`), so training and the engine see the same values.

## The engine

`crosswalk_engine` is a self-contained folder meant to be copied into other repos (decided
2026-12-08). It never imports `crosswalk`, and ships inside the `crosswalk-py` wheel. Its own
[README](../engine/README.md) is the reference; in short:

- **Pair-local.** Each score depends only on the two lines, their names and their classes,
  and optionally their bridge, tunnel and level values. No network, spatial index or file
  access, so pairs can be split across Spark workers freely.
- **Physical features** (`physical.py`, 2026-12-10): the share of the aligned stretch where
  one side is on a bridge, in a tunnel, off level 0 or across level 0 and the other isn't.
  Overture's `road_flags`/`level_rules` ranges are clipped to the alignment; the road's
  `bridge`/`tunnel`/`layer` tags cover the whole road. Each is computed only where the road
  declares the domain (`physical_domains`), otherwise missing. Only OSM ways declare it
  (the presence effect, decided 2026-12-10): in the lab, only the automatic OSM rows in
  `labels/auto` carry physical values, and city labels read NaN in training and evaluation
  even where a dataset's YAML maps bridge, tunnel or level columns. The 83-feature model
  doesn't use them.
- `scoring.score_pairs(pairs, model)` takes WKB lines in longitude and latitude, projects each
  pair to metres in the segment's UTM zone, aligns it, computes the 38 features, and returns
  `probability` and the overlap (`start`, `end`, `base_start`, `base_end`, `is_reversed`),
  and `physical_conflict`: the pair is stacked (one line on a bridge, in a tunnel or off level
  0 over most of the overlap where the other isn't). The probability doesn't change with it;
  `links.pick_links` never links a flagged pair by default, and a caller that thresholds
  `probability` itself must apply the flag too.
- **It always calibrates.** `probability` is the raw score through the manifest's isotonic map
  (`model.MatchModel.calibrate`). The manifest's `calibration.applied: false` only says the
  booster's own output is uncalibrated.
- `spark.find_nearby_pairs` and `spark.score_nearby_pairs` do the same from two Spark tables
  with Sedona.
- `links.pick_links` picks links among the scored pairs of one area (see "Link picking").
- `engine/examples/` holds 258 made-up pairs with expected features, raw scores and
  probabilities, and three areas with expected links, for checking a copy.

`crosswalk.spark` (`src/crosswalk/spark.py`) is older and smaller: it reads the shipped model
and manifest out of the wheel and offers `check_feature_columns`, for a job that computes the
features itself. Such a job calibrates with `MatchModel.calibrate`, or the same `np.interp`
over the manifest's `calibration` knots. Prefer the engine.

## The two models

The 83-feature model is committed under `src/crosswalk/_model/`, the engine model under
`engine/crosswalk_engine/_model/` (package data, so a copy of the engine carries it:
`MatchModel.load_bundled()`). Both ship in the wheel and carry
`feature_version` 2026-12-10.3. CI keeps them in step with `config.FEATURE_VERSION`
(`tests/unit/test_shipped_model.py`, `tests/unit/test_shipped_spark_model.py`). The numbers
below are from each artifact's `training_metadata`.

| | 83-feature model | Engine (Spark) model, 38 features |
|---|---|---|
| File | `matcher_model_combined.joblib` | `spark_model.json` + `spark_manifest.json` |
| Used by | `crosswalk stitch`, `crosswalk factory` | the engine |
| Trained on | 4,975 human labels from 34 datasets **and** 1,287 automatic OSM-drift examples (6,262 rows) | 4,689 human labels from 33 datasets **and** 43,779 automatic OSM rows (1,264 drift examples, 42,515 study pairs), weighted to equal the human rows, physical values hidden on half |
| Calibration | isotonic on 5-fold segment-grouped out-of-fold scores of all human rows and OSM-drift examples | isotonic on 5-fold segment-grouped out-of-fold scores of human rows only |
| Parameters | `matching/ml.py::DEFAULT_XGB_PARAMS` (170 trees, depth 10) | `config.SPARK_PORTABLE_XGB_PARAMS` (168 trees, depth 9) |
| Rebuild | `crosswalk train --ship` | `crosswalk export-spark-model --ship`, then `scripts/build_engine_examples.py` |
| Description | this document | [SPARK_MODEL_CARD.md](SPARK_MODEL_CARD.md) |

Things to know:

- **The v1.1 refit covers the engine only.** Its training inputs are available in
  the public tree. The lab model still includes two datasets removed for licence reasons.
- **Their probabilities aren't on the same scale.** A threshold tuned on one doesn't carry
  over to the other.
- **The OSM-drift examples** (`labels/auto/osm_drift`, decided 2026-12-07) are pairs of an OSM
  way that changed between July and November 2026 and an Overture segment, with the verdict
  taken from OSM history and Overture's `sources`. Nobody labelled them. They never enter a
  holdout. Since 2026-12-10 the engine model trains on them too, with the physical-feature
  study's OSM pairs (`labels/auto/osm_physical`, `labeling/osm_physical.py`);
  `crosswalk eval --feature-set spark` adds those rows to each training fold of the
  region-grouped schemes (`lodo`, `locity`, `locountry`, `loro`), never from a region the
  fold scores; `seg` and `spatial` folds span every region, so they use human labels only.
- **The 83-feature model stays in production for now** (Brad, 2026-12-07). The plan is to
  retire it for pair-local features only (roadmap 0.6), once the reduced model passes the
  harness and stitch gates. The 2026-12-06 ablation found the 34, with their own tuned
  parameters, equal to the 83 on leave-one-dataset-out pooled F1 (0.9005 vs 0.9005), except
  Boston bike (roadmap, evidence). `crosswalk eval --feature-set spark` fits the engine's 38 with those
  parameters too, as the export does.
- **Production loads the bundled model** even when `data/models/` holds a newer one. Opt in to
  another with `crosswalk stitch --model-path <path>` or `MATCHER_MODEL_PATH=<path>`; a missing
  explicit path fails instead of falling back. A model whose `feature_version` differs from
  `FEATURE_VERSION` is refused unless `--allow-version-mismatch` is given. The labelling UI
  loads `settings.local_model_path` instead, because its scores are only advice.
- **Provenance.** Both artifacts record `training_metadata.source_commit` (the source SHA and
  whether the tree was clean), fingerprints of the training data and split, and the holdout
  metrics of the reporting model.

### How a model is trained

1. **Labels.** `labels/human/dataset=*/data.csv` (curated ground truth),
   `labels/agent/` (LLM labels; weight 0 by default, so unused) and
   `labels/auto/osm_drift/` (the 83-feature model only; `--no-osm-examples` leaves them out).
2. **Features from a pinned snapshot.** `labels/features/dataset=*/data.parquet` holds each
   pair's features, computed by `crosswalk backfill --snapshot` from one snapshot (S1: Overture
   release 2026-11-18.0 plus the target files, hashed in `labels/snapshots/S1.json`). Each
   partition's `snapshot.json` records the snapshot and `FEATURE_VERSION`. Labels are mapped
   onto a snapshot with `crosswalk snapshot migrate` (carry, re-id or park, in
   `labels/migrations/`); parked pairs get no features and are left out of training. See
   DEVELOPMENT.md, "Snapshot-pure backfill" and "Each new Overture release".
3. **Split.** `LabelStore.load_all()` joins labels and features. Training holds out 20% of the
   human labels by segment component (seed 42, `namespaced-segment-component-group-shuffle`)
   and fits a reporting model on the rest; its holdout metrics go into the artifact.
   A plain `crosswalk train` first leaves the current holdout (`evaluation/holdout.py`: the
   test tiles since 2026-12-12, about a fifth of every dataset's map tiles) out of steps 1
   to 4; `--ship` doesn't, so the shipped models split every label but the reserved datasets
   (`RESERVED_HOLDOUT_DATASETS` includes Christchurch). Neither development nor shipping
   uses those rows.
4. **Refit.** `--refit-full` (implied by `--ship`) then refits on all rows and fits the
   calibrator on out-of-fold scores over all rows. `--ship` writes the result into
   `src/crosswalk/_model/` (the engine model: `engine/crosswalk_engine/_model/`) and refuses
   a tree with tracked changes.

Training refuses stale features: label features or OSM-drift examples whose `feature_version`
differs from `FEATURE_VERSION`.

## Link picking

`settings.link_assignment` chooses how scored pairs become links
(`MATCHER_LINK_ASSIGNMENT=grouping|interval`). Grouping is the default; interval assignment is
the planned replacement, to be compared with grouping and a learned resolver before the
default changes (roadmap 3.2, 3.3).

### Grouping (default)

`matching/optimizer.py::optimize_matches_with_grouping` builds M:N groups and picks edges
within them. It is a set of heuristics, not a global solver:

1. **Connected components**: Build bipartite connected components over candidate pairs above `min_confidence` (`find_match_components`)
2. **Classification**: Classify each component as 1:1, 1:N, N:1, or M:N by counting distinct refs/targets (`_classify_and_resolve_component`)
3. **Corridor-aware contiguity**: Within 1:N/N:1/M:N components and post-greedy expansion, cluster endpoint-adjacent segments only when they are collinear continuations or share a normalized name; disconnected chains remain separate groups
4. **Guarded alignment rescue**: Rejoin complementary same-name fragments when their alignment intervals tile one shared segment with only a short gap/overlap and either their endpoints snap directly or a real short connector segment explains the split; ambiguous transitive attachments are rejected
5. **Canonical greedy assignment**: Assign unclaimed candidates by confidence, name agreement, measured alignment coverage, and stable IDs/indices (`optimize_matches_greedy`), so exact calibrated-score ties are input-order invariant
6. **Post-hoc expansion and recomposition**: Expand surviving anchors with corridor-compatible candidates above the glue floor, then recompose connected assignments without duplicating selected pairs; low-confidence/decomposed additions remain REVIEW
7. **Symmetric coverage-conflict demotion**: When two targets claim overlapping portions of one reference, or two references claim overlapping portions of one target (overlap > `MAX_ALIGNMENT_OVERLAP_M` = 5 m), demote the lower-ranked assignment to REVIEW (`_validate_assignment_coverage`)

Two prunes follow:

- **Glue prune** (grouping only). Edges with confidence below the glue floor never join two
  components; they stay only where both ends already landed in one component through stronger
  edges. The floor is the calibrated image of raw 0.5 under the active model's calibrator,
  derived at load time (`runner.py::_effective_glue_min_confidence`): **0.505** for the
  bundled model since the 2026-12-10 refit (it was 0.571 before). #267 validated the prune at raw 0.5, so on calibrated scores the equivalent
  point is that image, not 0.5. `optimizer_glue_min_confidence` overrides it; an uncalibrated
  model uses `optimizer_glue_min_confidence_raw` (0.5).
- **Confidence-drop prune** (`apply_confidence_drop_prune`, after the optimizer). Drops a
  selected M:N, 1:N or N:1 group edge below a per-dataset floor. It never touches 1:1 matches
  and keeps each group's best edge. It applies only to datasets in the
  `resolver_prune_overrides` allowlist, while `resolver_prune_enabled` is on (default), when
  the run has a dataset name (raw `-r`/`-t` paths without one aren't pruned, #348) and the model is calibrated. Every
  run logs its decision. Pruned pairs are recorded in the sidecar (`pruned`, `n_pruned`).

The shipped allowlist, as validated under the stitch gate when it was set:

| Dataset | Threshold | filtered edge-F1 | group exact | gate |
|---------|-----------|------------------|-------------|------|
| us_boston_streets (117 labels) | prune OFF | 0.8671 | 0.5093 | PASS |
| us_boston_streets | **0.96** (allowlisted) | **0.8790** | **0.5833** | PASS |
| us_seattle_sidewalks (27 labels) | prune OFF | 0.8665 | 0.40 | unarmed |
| us_seattle_sidewalks | **0.90** (allowlisted) | **0.8913** | **0.50** | unarmed |

Those numbers describe the model of that time (and its calibration: the glue floor has moved from 0.571 to 0.505 since). With the OSM-drift examples, Boston's 0.96
drops more wrong links and some more right ones; 0.94 was tried and not adopted
([results](../research/osm_drift_examples_2026-12/README.md)). Seattle's floor hasn't been
rechecked. To add a dataset, tune its floor first (DEVELOPMENT.md, "Tuning a dataset's prune
floor").

Low-confidence additions, pruned or decomposed singletons, parallel siblings and coverage
conflicts stay in the output only as REVIEW rows with a reason flag.

### Interval assignment (`link_assignment = "interval"`)

`matching/interval_assignment.py` converts the pipeline's results into the engine's table and
calls `crosswalk_engine.links.pick_links_in_metres` with a floor of 0.5 (`MIN_CONFIDENCE`).
Each stretch of road gets its best segment; where segments compete, the set with the most
aligned metres times probability above the floor wins, solved exactly per connected group with
`scipy.optimize.milp`. A two-way centreline may link to both one-way carriageways of a
divided road, when each is at least 2 m to its side and the dataset gives one-way values
(without them, it never does). Several parallel roads may link to one segment. There is no glue or confidence-drop prune and
no REVIEW rows. The full rules are in the [engine README](../engine/README.md#picking-links).

### Short links

A *sliver* is a candidate that only touches another road in a junction. The rule (decided
2026-12-08, `config.py` `SLIVER_*`): a pair is a sliver when its overlap covers less than
**half** of each line (`SLIVER_SPAN_THRESHOLD` 0.50) **and** is shorter than **5 m** on each
(`SLIVER_ABS_OVERLAP_M`). When both lines are foot or cycle ways
(`SLIVER_FOOT_BIKE_CLASSES`) the fraction is a tenth (0.10), because on sidewalk labels 0.50
would lose about 21 right matches for 1 wrong one. An unknown class on either side gets 0.50;
a pair that can't be measured is never a sliver.

- **Grouping:** a sliver never joins two components, and is dropped unless both its ends
  already landed in one component through other edges (`find_match_components`).
- **Interval:** a sliver is never a link (`links.py`, rule 1). Two further rules there drop an
  overlap that exists only because both networks draw a junction a few metres apart (under
  10 m and under half of both lines), and a piece under 10 m when a longer link covers the
  same stretch of a segment.

Results: [`research/sliver_span_2026-12`](../research/sliver_span_2026-12/README.md).

## Thresholds and profiles

All in `config.py` (`MatcherSettings`, overridable with `MATCHER_<NAME>` environment
variables). With a calibrated model, every one applies to calibrated probability.

| Where | Setting | Default | What it does |
|---|---|---|---|
| Scoring | `scoring_match_threshold` | 0.5 | at or above: MATCH |
| Scoring | `scoring_review_threshold` | 0.1 | at or above: REVIEW; below: NO_MATCH |
| Grouping | `min_confidence` (runner argument) | 0.1 | candidates below it are ignored |
| Grouping | glue floor | 0.505 (derived) | see "Grouping" |
| Grouping, labelling UI | `optimizer_match_threshold` | 0.75 | a confident match inside the optimizer (alignment rescue, which additions stay MATCH); top of the labellers' review band |
| Grouping, labelling UI | `optimizer_review_threshold` | 0.5 | a group is MATCH when its average confidence reaches it, else REVIEW; bottom of the review band |
| Grouping | `resolver_prune_overrides` | Boston streets 0.96, Seattle sidewalks 0.90 | per-dataset confidence-drop prune |
| Interval | `interval_assignment.MIN_CONFIDENCE` | 0.5 | the engine's floor |
| Bridge | `bridge_min_confidence` | 0.5 | rows below it are left out of the bridge file |

**Stitch profiles** (`crosswalk stitch -p`, `config.STITCH_PROFILES`) only set
`bridge_min_confidence`:

| Profile | `bridge_min_confidence` | Stitch P | Stitch R | Stitch F1 |
|---|---|---|---|---|
| `recall` | none (every match and review row) | 0.82 | 0.98 | 0.89 |
| `balanced` (default) | 0.5 | 0.95 | 0.91 | 0.93 |
| `precision` | 0.7 | 0.99 | 0.90 | 0.94 |

The P/R/F1 columns come from a sweep on `us_boston_streets` (33 labelled stitch groups) in
February 2026 (#211), with an earlier model; they haven't been re-measured.

The consumer of a bridge file can always apply a stricter cut. Roadmap 1.6 plans to replace
these scattered thresholds with one calibrated `p` from the engine plus explicit consumer
policy, and phase 3 to remove the rest.

## Model Evaluation

`crosswalk eval` takes either `--scheme` (the grouped harness) or `--model`
(a trained model's own holdout). The old default segment-aware k-fold CV and
`--loo` (leave one dataset out per type group) were removed on 2026-12-10:
`--scheme seg` and `--scheme lodo` replace them.

```bash
# Grouped evaluation harness: the yardstick for feature and model changes
crosswalk eval --scheme loro                      # leave one region out (headline)
crosswalk eval --scheme lodo --feature-set spark --seeds 3
crosswalk eval --scheme seg -k 10                 # segment-component folds, custom k
crosswalk eval --scheme seg --freeze-manifest     # re-freeze eval/manifests/seg-k5.json

# Evaluate an existing model on its training-time holdout
crosswalk eval --model data/models/matcher_model_combined.joblib

# ...on specific dataset(s)
crosswalk eval --model data/models/matcher_model_combined.joblib -d us_boston_streets
```

The harness (`src/crosswalk/evaluation/`) scores out-of-fold predictions under a
grouping scheme: `seg` and `spatial` (5 folds over segment components, merged with
H3 res-6 cells for `spatial`), or leave one `dataset`, `city`, `country` or `region`
out, with geography from `evaluation/regions.toml`. It reports pooled metrics with
region-bootstrap 90% CIs, macro means by dataset and region, and each dataset's
trivial all-match F1 floor, and writes `summary.json`, per-group CSVs and an
`oof.parquet` under `benchmarks/harness/` (git-ignored). `seg` folds come from the frozen manifest
`eval/manifests/seg-k5.json` when present: new pairs inherit their component's fold
or hash to one, and a label that links components frozen in different folds fails
loudly, because the manifest then needs a new version. `--freeze-manifest` keeps
existing assignments, so adding labels keeps the version; it bumps on a moved or
removed pair or a conflict. Compare numbers only within one manifest version, and
check `labels_sha256` and `manifest_coverage` in `summary.json`. Use
`paired_cluster_bootstrap` for A/B deltas on the same OOF rows.

The harness scores human labels only. The `full` feature set trains on human labels only; the `spark` set also adds the automatic OSM rows to each training fold under `lodo`, `locity`, `locountry` and `loro` (not `seg` or `spatial`, whose folds span every region), as described under "The two models". The harness leaves out the
reserved datasets, and the current holdout unless `--include-holdout` is passed;
`summary.json` records `holdout_included`, the held-out datasets and the tile split. Since
2026-12-12 the current holdout is the test tiles (`evaluation/tile_split.py`): the pairs whose
target line lies in about a fifth of each dataset's zoom-14 map tiles. No whole dataset is
held out (`HOLDOUT_REGIONS` is empty): the v1.0 holdout (7 regions, 9 datasets,
`V1_READ_REGIONS`) was read once and rejoined development on 2026-12-11.
`eval --model` rebuilds the model's own split on the labels train() used (the split
fingerprint needs train()'s frame: every label for a shipped model, none of the current
holdout for a default `crosswalk train` model), then drops any holdout rows, so none is
scored. Each feature set is fitted with
its own model's parameters: `full` with `DEFAULT_XGB_PARAMS`, `spark` with
`SPARK_PORTABLE_XGB_PARAMS` over those defaults, as `export-spark-model` fits the shipped Spark
model (`scale_pos_weight` comes from each training fold's class balance). `summary.json`
records them (`xgb_params_name`, `xgb_params`). To score other parameters, call
`crosswalk.evaluation.harness.run_oof(..., params=...)` from Python.

Caveats: the region bootstrap has only 8 clusters, and North America holds about
half the pairs, so its CIs are coarse; the dataset bootstrap is tighter, but
same-city datasets aren't independent. `spatial` folds are unbalanced (the largest
component has ~770 pairs), and adjacent H3 cells have no buffer. Probabilities are
raw out-of-fold scores, so `logloss` and `ece` include the `scale_pos_weight` bias,
and per-dataset ECE on ~50-pair slices is biased upward.

**Why holdout/CV matters:**
- Evaluating on training data gives artificially inflated accuracy (~99%)
- Cross-validation gives realistic generalization metrics with variance estimates
- Segment-aware splitting prevents data leakage (the same segment ID—either gers_id or target_id—never appears in both train and test)
- Use consistent seed (default: 42) for comparable results across experiments

## Feature Categories

83 features across 17 categories. `config.py::FEATURE_COLUMNS` is the single source of truth.
The 34 the engine computes are listed in `engine/crosswalk_engine/contract.py` and, by
category, in [SPARK_MODEL_CARD.md](SPARK_MODEL_CARD.md).

| Category | Count | Features |
|----------|-------|----------|
| Geometric | 9 | hausdorff_distance_m, mean_hausdorff_distance_m, hausdorff_p95_m, buffer_iou_5m, buffer_iou_15m, heading_delta, collinear_gap_ratio, angle_histogram_similarity, edge_distance_rmse_m |
| Name Similarity | 10 | name_levenshtein, name_jaro_winkler, name_token_sort, name_soundex, name_metaphone, has_name_ref, has_name_target, name_is_generic, name_numeric_match, route_prefix_match |
| Class | 1 | class_similarity |
| Endpoint/Connectivity | 3 | min_endpoint_proximity_m, max_endpoint_proximity_m, shared_endpoint_count |
| Lateral Offset | 3 | lateral_offset_m, lateral_offset_iqr_m, lateral_offset_p95_m |
| Topology | 22 | from/to_degree_ref/target, from/to_degree_target_native, degree_match_score, degree_signature_similarity, is_dead_end_ref/target, is_dead_end_target_native, dead_end_match, is_intersection_ref/target, is_intersection_target_native, intersection_match, interior_junction_count_ref/target, interior_junction_count_delta, interior_connector_jaccard, interior_junction_position_sim, shared_anchor_count |
| Alignment Coverage | 5 | ref_coverage, target_coverage, min_coverage, coverage_ratio, max_coverage |
| Graphlet | 2 | graphlet_similarity, endpoint_degree_similarity |
| Clustering | 3 | clustering_coef_ref, clustering_coef_target, clustering_coef_delta |
| Sinuosity | 3 | sinuosity_ref, sinuosity_target, sinuosity_delta |
| Heading Consistency | 3 | heading_consistency_ref, heading_consistency_target, heading_consistency_delta |
| Vertex Density | 3 | vertex_density_ref, vertex_density_target, vertex_density_ratio |
| Length | 2 | min_length_m, aligned_length_m |
| Shape Complexity | 3 | shape_complexity_ref, shape_complexity_target, shape_complexity_delta |
| Parallel Sibling | 5 | has_parallel_sibling_ref, parallel_fraction_ref, offset_vs_half_corridor_ratio, offset_over_expected_halfwidth, likely_representation_mismatch |
| Crossing Angle | 4 | crossing_angle_min_ref, transverse_neighbor_fraction_ref, crossing_angle_min_target, transverse_neighbor_fraction_target |
| Intersection Overlap | 2 | post_node_continuation_m, endpoint_heading_divergence |

## Feature Computation Paths

Understanding the computation paths is critical for preventing training/inference skew.

### Single Source of Truth

```
crosswalk_engine/contract.py::FEATURE_NAMES (the 34 pair-local features, in model order)
         |
         +---> config.py::SPARK_PORTABLE_FEATURES (the same list)
         |
config.py::FEATURE_COLUMNS (83 features, built from FEATURE_CATEGORIES)
         |
         |---> compute.py::compute_pair_features()  <-- AUTHORITATIVE computation in the lab
         |           |                                  (pair-local parts call crosswalk_engine)
         |           |---> ml.py::_compute_single_feature() (inference)
         |           |
         |           +---> labeling UI (training data generation)
         |
         +---> src/crosswalk/labeling/feature_store.py (Parquet storage, keyed by gers_id + target_id)

crosswalk_engine/features.py::compute_features()  <-- the engine's batch path for the 34
```

### Computation Paths

**Path 1: ML Inference (scoring candidates)**
```
ml.py::score_candidates()
    |
    |---> Pre-compute endpoint features: compute_endpoint_features()
    |---> Pre-compute topology features: compute_all_topology()
    |---> Pre-compute graphlet features: precompute_graphlet_features()
    |---> Pre-compute alignments: compute_alignment_batch()
    |
    +---> Parallel workers call _compute_single_feature()
            |
            +---> compute_pair_features(..., endpoint_features=pre_computed, ...)
```

**Path 2: Labeling UI (training data generation)**
```
labeling UI
    |
    +---> compute_pair_features() directly
            |
            +---> FeatureStore.add(features=computed_features)
            +---> LabelStore.add(label metadata only)
```

**Path 3: Training (loading labels)**
```
ml.py::train()
    |
    +---> LabelStore.load_all()
            |
            +---> Joins human labels (CSV) with features (Parquet), drops parked pairs
    +---> labels/auto/osm_drift (83-feature model only)
```

### Pre-computation Table

The ML scorer pre-computes certain features **before** parallelization for efficiency:

| Feature Type | Pre-computed? | Why |
|--------------|---------------|-----|
| Endpoint proximity | Yes | Requires spatial index over all segments |
| Topology (degrees) | Yes | Requires Union-Find over full network |
| Graphlet features | Yes | Requires building road graph |
| Alignments | Yes | Expensive geometry operations |
| Geometric/semantic | No | Computed per-pair in workers |

**Critical invariant**: Pre-computed features must produce the same values as direct computation. This is tested in `tests/unit/test_ml_pipeline_consistency.py`.

### Missing Value Handling

There is **no imputation**. NaN feature values are passed through unchanged to XGBoost, which handles missing values natively (each tree split learns a default direction for missing values). The only sanitization is infinity capping: `ml.py::_cap_infinities` replaces `±inf` with `MAX_DISTANCE_METERS` because XGBoost handles NaN but not inf. This is applied consistently to training data, test data, and inference features (`_features_to_array` also fills missing dict keys with NaN, not 0).

**Risk**: Because NaN is a valid model input, a feature that is systematically NaN at inference but populated during training (or vice versa) fails silently — tree routing changes for those rows instead of raising an error. Guardrails: `train()` raises if labels are missing expected features, `crosswalk backfill` keeps stored features current, and `tests/unit/test_ml_pipeline_consistency.py` verifies NaN preservation and inf capping.

## Test Coverage for Consistency

| Test File | What It Catches |
|-----------|----------------|
| `test_label_store.py` | Features computed but not saved to labels |
| `test_feature_consistency.py` | Error defaults, naming conventions |
| `test_ml_pipeline_consistency.py` | Pre-computation vs direct computation, NaN preservation / inf capping, alignment-aware graphlet computation, label-store round-trip parity |
