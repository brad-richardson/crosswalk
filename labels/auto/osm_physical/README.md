# Automatic OSM examples for the engine model

Training rows of the engine (Spark-portable) model only. **No person labelled them.** They
come from the December 2026 physical-feature study
([`research/physical_osm_2026-12`](../../../research/physical_osm_2026-12/README.md), arm C
with masking, "Cm"): OSM ways of 17 areas (Overture release 2026-07-22.0, OSM planets
2026-07-06 and 2026-11-30), each paired with the Overture road segments near it.

| File | Rows | What |
|---|---|---|
| `data.parquet` | 42,515 | The study's pairs: `set` = `drift` (ways changed since the release, 3,461 match / 8,215 no match, verdicts by node lineage as in `labels/auto/osm_drift`) and `source_linked` (unchanged ways; match when the segment's Overture `sources` record the way over at least 80% of the aligned stretch, 9,244 / 21,595). 70 pairs in both sets are kept once, as drift pairs |
| `drift_examples.parquet` | 1,287 | The physical values of the committed OSM-drift examples (`labels/auto/osm_drift`), keyed by `target_id` and `gers_id`. `excluded` marks the 23 within 10 km of a canary case or 50 km of a holdout city: the engine model never trains on them |

Each row has the 34 engine features and the 4 physical deltas
(`crosswalk_engine.physical`: bridge, tunnel and level agreement over the aligned stretch,
the OSM way declaring bridge, tunnel and layer), the OSM tags and the segment's Overture
`road_flags` and `level_rules` they come from, and both lines (`ref_wkb`, `target_wkb`, in
the UTM zone `epsg`).

**Rules:**
- Training rows only. They never enter a holdout, a human label count or `labels/human`,
  and only `crosswalk export-spark-model` and `crosswalk eval --feature-set spark` read them
  (`crosswalk.labeling.osm_physical`). The native model doesn't.
- **Weight:** together they weigh as much as the human rows they are trained with, half for
  drift pairs (these and the committed examples), half for source-linked pairs.
- **Masking:** their physical values are hidden on half the rows (by a hash of the pair),
  so the model keeps a geometry-only rule for targets that declare no physical domain.
- In region folds (`eval --scheme loro`), a fold never trains on OSM rows of a region it
  scores.
- No area is within 50 km of a feature-study holdout city or 10 km of a canary case.
- After a `FEATURE_VERSION` bump, training refuses them until they are rebuilt:
  `research/physical_osm_2026-12/build_training_set.py` recomputes every feature with the
  engine from the study's pair tables (`run_all.sh` rebuilds those from the planets). The
  stored lines and rules are enough to recompute the 34 and the 4 directly.

**Reliability:** the verdicts are automatic. For drift pairs, the committed examples' blind
audit found about 1 lineage verdict in 30 doubtful. Source-linked matches agree with
Overture's bridge, tunnel and level values by construction: Overture copied them from these
ways.

Data © OpenStreetMap contributors, available under the
[Open Database License](https://opendatacommons.org/licenses/odbl/), and Overture Maps
Foundation.
