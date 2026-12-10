# Physical features for OSM targets, December 2026

**Question:** now that the matcher is to match OSM ways to Overture segments, should the engine get bridge, tunnel and layer agreement? The July experiment ([`physical_feature_experiment_2026-07-15.md`](../physical_feature_experiment_2026-07-15.md)) said no for city datasets: their physical fields are sparse, and `physical_comparable_count` acted as a dataset-identity proxy. OSM carries these tags on every way.

**Answer: yes for OSM targets, but not as a plain addition.** On OSM pairs the four alignment-aware deltas halve the engine's false matches and fix 9 of the 13 stacked-road critical cases. On city datasets that carry no physical fields the same model makes more false matches (178 vs 116), and where a city dataset does carry them, their mere presence changes its decisions (a proxy effect). A version that hides physical values on half the OSM training rows (Cm) keeps most of the OSM gain and loses the city penalty. Recommendation below.

**Shipped 2026-12-10** as arm Cm in the engine model (`labels/auto/osm_physical`, rebuilt by `build_training_set.py`; gate readout `ship_readout.py`, see `docs/SPARK_MODEL_CARD.md`).

All engine numbers are out of region: for each region, a model trained on everything outside it (city labels and OSM pairs) scores everything inside it. Mean of 3 seeds, raw probability at 0.5. Nothing here is a shipped model.

## Production today vs the engine

**P** is the production model (Feb 2026, 28 features, threshold 0.5), scored through its own feature code on the same pairs. "P" is the model alone; "P + prefilter" also applies production's own candidate join and prefilter, as it runs today. The engine arms (same parameters as the shipped engine model):

| Arm | Trained on | Features |
|---|---|---|
| A | city development labels (holdout excluded) | 34 |
| A2 | A + the committed OSM-drift examples | 34 |
| B | A + drift examples, new drift-style pairs, source-linked pairs | 34 |
| C | B | 34 + 4 physical deltas |
| C6 | B | 34 + 4 deltas + 2 positive-agreement fractions |
| Cm | B, with physical hidden on a random half of the OSM rows | 34 + 4 deltas |

OSM pairs are weighted so that their total weight equals the city labels' (r = 1); in B and C half of it goes to drift pairs and half to source-linked pairs.

**False matches first.** Counts of wrong matches (false-match rate among non-matches), then recall:

| | Relation-shaped (ref chains), 4,223 | Drift / ID-miss, 12,940 | Stacked negatives: drift + chains (33) / source-linked (316) | Critical cases (60 road cases) |
|---|---|---|---|---|
| P | 140 (4.6%), recall 0.999 | 282 (3.1%), 0.982 | 6 / 114 | 51 pass |
| P + prefilter | 12 (0.4%), **recall 0.261** | 139 (1.5%), **0.734** | 6 / 85 | n/a |
| A | 112 (3.7%), 0.999 | 330 (3.6%), 0.991 | 7 / 113 | 46 (as shipped) |
| A2 | 153 (5.0%), 1.000 | 324 (3.5%), 0.992 | 10 / 122 | 45 |
| B | 77 (2.5%), 1.000 | 263 (2.9%), 0.986 | 5 / 86 | 50 |
| **C** | **30 (1.0%), 1.000** | **129 (1.4%), 0.964** | **0 / 11** | **55** |
| C6 | 29 (1.0%), 1.000 | 129 (1.4%), 0.966 | 1 / 13 | 53 |
| Cm | 47 (1.5%), 1.000 | 166 (1.8%), 0.971 | 2 / 46 | 51 |

- **P vs the best engine arm (C):** on relation-shaped pairs 140 → 30 wrong matches at the same recall; on drift pairs 282 → 129 wrong matches, recall 0.982 → 0.964; on stacked negatives 6 → 0 (drift and chains, only 33 pairs) and 114 → 11 (source-linked, 316); critical cases 51 → 55 of 60. Production's prefilter buys its precision by dropping a quarter (drift) to three quarters (chains) of the true matches.
- **Without physical features the engine is about level with P** on OSM pairs (A: more wrong drift matches, fewer wrong chain matches). OSM training data alone (A2) doesn't help: the 1,264 drift examples are vehicle roads, few and mostly easy.
- **C's cost is recall on drift pairs**: 81 more missed matches than B, only 5 of them pairs with a physical conflict. Most drift matches are ways whose geometry moved since Overture's release.
- The critical cases are a readout only (never trained or tuned on). The 11 rail/water pair cases are decided by subtype, not the model, and pass for every arm.

### Critical cases

| Arm | Pass (of 60 road cases) | Known failures fixed | New failures |
|---|---|---|---|
| shipped engine model | 46 | | |
| A | 46 | none | none (Beijing hutong passes in 1 of 3 seeds) |
| A2 | 45 | none | `cycleway-budapest-embankment` |
| B | 50 | Bangkok, Cairo, Montréal, Santiago | none |
| C | 55 | + Cape Town, Shanghai Yan'an elevated, Casablanca, Barcelona, Beijing hutong cycleway | none |
| C6 | 53 | as C, without Barcelona and Beijing | none |
| Cm | 51 | Bangkok, Cairo, Shanghai, Montréal, Santiago | none |
| P | 51 | Bangkok, Cairo, Cape Town, Santiago, Beijing | none |

Still failing with C: the two Mexico City Periférico cases and Casablanca reversed (each passes in 1 of 3 seeds), Upper/Lower Wacker in both directions (the same road on two decks; both are layer-tagged but the two decks share a name and plan). The evaluator reproduces the branch's result for the shipped model exactly (57 of 71, the 14 listed failures).

### City development labels (leave-one-region-out)

| | Wrong matches (of 1,654 non-matches) | Missed (of 2,389) | F1 |
|---|---|---|---|
| P (probably in-sample, see caveats) | 127 | 255 | 0.918 |
| A | 301 | 272 | 0.881 |
| A2 | 305 | 246 | 0.886 |
| B | 219 | 330 | 0.882 |
| C | 264 | 249 | 0.893 |
| C6 | 262 | 244 | 0.895 |
| Cm | 220 | 317 | 0.885 |

Seed spread of city F1 is under 0.005 for every arm.

## Do the physical deltas act as a dataset proxy?

Yes, in two ways (`proxy_check.json`). City rows split by whether the dataset declares a physical domain; arm C scores them as they are and with physical values forced to NaN:

| City rows | B wrong / missed | C wrong / missed | C, physical forced NaN | Cm wrong / missed |
|---|---|---|---|---|
| With a physical value (831; Sydney, London, Utah, Hong Kong, Helsinki, Amsterdam) | 103 / 57 | 86 / 99 | 119 / 30 | 91 / 89 |
| Of which a nonzero delta (29) | 3 / 1 | 2 / 4 | 3 / 0 | 3 / 4 |
| Without (3,212) | 116 / 273 | **178** / 150 | same as C | 129 / 228 |

1. **Presence as a signal.** On the 831 city rows that carry physical values, almost all deltas are 0, yet C misses 99 matches against 30 with the same values hidden. Only 29 rows have a nonzero delta, so the change comes from "physical evidence is present", which in training mostly marks OSM pairs.
2. **Absence as a signal.** Where physical is missing, which in C's training means a city pair, C leans on geometry less strictly and makes 53% more wrong matches than B (178 vs 116). The physical features take over the job of rejecting stacked lookalikes, and nothing replaces them when they are missing.

Hiding physical values on half the OSM training rows (Cm) removes most of the second effect (129 wrong, B has 116) and keeps two thirds of C's OSM gain. It doesn't remove the first.

Importance (share of total gain, arm C): `vertical_nonzero_fraction_delta` 2.0%, the ninth feature; the other deltas are below 1%. Geometry dominates (`buffer_iou_15m` 30%, `heading_delta` 15%).

**OSM weight** (`results.json` `sensitivity`): C's gain on OSM pairs holds from r = 0.25 to 4 (drift wrong matches 159 / 129 / 112; chains 41 / 30 / 30). City F1 moves by under 0.004.

## Recommendation

1. **Add the four alignment-aware deltas to the engine for OSM targets**, not `physical_comparable_count` and not the positive-agreement fractions (C6 is no better than C). For the matching production runs today (relations and ID misses) this is the biggest single drop in wrong matches measured here, and the engine with it beats the production model on every OSM readout, critical cases included.
2. **Train them with masking (Cm or a stronger variant)** so a target without physical domains falls back to geometry, and gate them on declared provenance: OSM always declares bridge, tunnel and layer; a city dataset only through its YAML. Before shipping, rerun this with the mask share tuned on development data and with the per-dataset threshold work (roadmap 2.7), since C's probabilities on city data shift.
3. **Don't add the July features to the city path** on this evidence: city labels still have only 29 informative rows.
4. Graduating needs the usual path: features in `crosswalk_engine`, `FEATURE_VERSION` bump, label backfill (which needs the target-side physical rules in `worker_data`), drift examples rebuilt, reship (owner approval).

## Data

All pairs come from crosswalk's own candidate generation (`generate_candidates`, 50 m, then the pipeline's 5 m physical-overlap filter), the OSM way as target and Overture road segments as reference; features are the engine's (`crosswalk_engine.features.compute_features`). For the committed drift examples the engine features equal the stored ones on every row, as do the new drift pairs' against the pipeline's.

**Areas** (`areas.csv`, checked by `check_areas.py`): 17 boxes, 13 dense cores with elevated roads or tunnels (Osaka, Guangzhou, Taipei, Kuala Lumpur, Tehran, Hyderabad, Lagos, Buenos Aires, Brisbane, Phoenix, Minneapolis, Hamburg, Lyon), 2 suburbs (Kanata, Blagnac), 2 rural (Iowa, Bavaria). None is within 50 km of a holdout city or 10 km of a critical case; the nearest labelled dataset is 27 km away (Lyon, from the French hiking traces). 23 of the 1,287 committed drift examples are within the exclusion radii (Lisbon, Seoul, Houston-area critical cases) and are dropped.

| Set | Matches | Non-matches | Stacked non-matches (other physical conflicts) | Role |
|---|---|---|---|---|
| City development labels | 2,389 | 1,654 | | train + readout |
| Committed OSM-drift examples | 336 | 928 | 1 (18) | train (A2+) + drift readout |
| New drift-style pairs, 17 areas | 3,461 | 8,215 | 22 (332) | train (B+) + drift readout |
| Source-linked pairs, 17 areas | 9,279 | 21,630 | 316 (3,286) | train (B+) + secondary readout |
| Ref chains, 17 areas | 1,168 | 3,055 | 10 (547) | readout only |

*Stacked* means a non-match where the two lines lie one over the other in plan (aligned overlap at least 20 m and 20% of the shorter line, mean Hausdorff distance under 10 m) and their bridge, tunnel or vertical state differs over at least half of that overlap. A first, looser definition (any physical conflict over the aligned stretch) counted 4,532 pairs; 4,183 of them were not stacked: mostly consecutive pieces of a road meeting at a bridge end or a junction (median aligned overlap 7 m). They are still correct non-matches and are reported in `results.json` as `*_conflict_not_stacked_neg`; there C also has the fewest false matches (drift 3 vs P 19, source-linked 68 vs 542).

- **Drift-style pairs** (`drift_classify.py`, `drift_build_pairs.py`, `drift_pairs.py`): the OSM-drift method of [`osm_drift_examples_2026-12`](../osm_drift_examples_2026-12/README.md) run on these areas (ways changed between the 2026-07-06 and 2026-11-30 planets, against Overture 2026-07-22.0), with its labelling rules: node-lineage verdicts for splits, merges and geometry edits, "no match" for a new-id way whose segment's own source way still runs beside it. Every changed way, every labelled pair, vehicle roads only (as the examples). By kind: geometry edits 3,318 / 7,284, splits and merges 479 / 760, new-id non-matches 1,099.
- **Source-linked pairs** (`source_pairs.py`): unchanged ways. Match when the segment's geometry `sources` record the way at its current version over at least 80% of the aligned stretch (`between`); non-match when the segment's sources are other ways, all at their current version, with the segment within 1 m of them. Partial covers, stale versions and drifted geometry are dropped (3,493 segment-not-clean, 4 partial). 300 ways with bridge/tunnel/layer/covered tags and 300 others per area.
- **Ref chains** (relation-shaped): the planet highway extract carries no relations (0 relation rows), and cutting relations from a full planet file was not run. Stand-in: clean ways inside the box that share a `ref` (route number), merged into chains of at least 2 ways and 150 m, with per-member physical rules along the chain. Truth as for source-linked pairs, over the member ways. Road routes only; no bus, bike or hiking routes.
- **Physical representation**: OSM `bridge` / `tunnel` (any value but `no`) and `layer` (absent = 0) become whole-way rules; Overture `road_flags` / `level_rules` are gap-filled the crosswalk way (no flag = not set, no rule = level 0). Features are `compute_physical_pair_features` (the July code) clipped to the engine's alignment. City datasets get values only where their YAML declares the domain (the July experiment's sourcing, snapshot S1). On source-linked matches OSM and Overture agree exactly, as expected (next section).

## Range check: physical evidence is applied by range

Bridge, tunnel and level rules are compared over the aligned stretch only, never per whole segment:

- **Overture side:** `road_flags` / `level_rules` keep their `between` ranges (`parse_road_flags_lr` / `parse_level_rules_lr`, gaps filled as "no flag" / level 0; a rule without `between` covers the whole segment). `compute_physical_pair_features` clips them to the segment's aligned fractions (`_flag_fraction`, `_level_profile`) and measures the bridge share of that stretch.
- **OSM side:** `bridge` / `tunnel` / `layer` cover the whole way (OSM splits ways at bridges), clipped to the way's aligned fractions; in a ref chain each member way keeps its own range along the chain.
- Both sides' fractions come from the same engine alignment, so the comparison is over the same stretch.
- `test_ranges.py` checks it with a 250 m segment bridged over 18 m: a ground way overlapping only the ground part gives bridge and vertical deltas of 0; a bridge way over the bridge part agrees (deltas 0, positive match 1); a ground way over the bridge part conflicts (delta 1); and the same holds with real lines through the engine's alignment, in either direction. A whole-segment reading would have given 0.072, not 0.
- On the 9,279 source-linked matches OSM and Overture agree exactly in 9,269; the 10 others are tunnel values on partial ranges.
- Arm P has no physical input, so none of this applies to it.

## Caveats

- **The sources cycle.** Overture's `sources` and its bridge/tunnel/level values come from Overture's own conflation of OSM (and TomTom), not from crosswalk, which is why they may be used here. But it means positive pairs agree physically by construction: Overture copied the tags. That is also true of real OSM-to-Overture matching, but not of drifted ways whose tags changed since the release, and the drift readout has only 22 matches with a physical conflict. Releases used: Overture 2026-07-22.0, OSM planets 2026-07-06 and 2026-11-30.
- **P on city labels is probably in-sample.** The production model was trained in February 2026, likely on many of these labels. Its OSM numbers are out of sample.
- P's critical-case result uses its own probability through the same link picking as the engine; production doesn't pick links that way.
- Truth on drift pairs is automatic: the committed examples' blind audit found about 1 lineage verdict in 30 doubtful.
- The ref chains are a proxy for relations: same-ref chains are vehicle routes, longer and cleaner than bus or hiking relations.
- All OSM pairs are kept within regions for the folds, but several areas share a region with labelled cities (Brisbane / Sydney, Phoenix and Minneapolis / the US cities); OSM pairs of a held-out region are never trained on.
- Engine metrics use the raw probability at 0.5; the critical cases use each arm's isotonic calibration (5-fold segment-grouped over city rows), as the shipped model does.

## Files

| File | Contents |
|---|---|
| `areas.csv`, `check_areas.py` | The 17 areas and the exclusion check |
| `extract_overture.py`, `extract_osm_parquet.py` | Overture segments and OSM highways per area (the latter cuts whole ways from planet-wide OSM parquet, in place of `osmium extract`) |
| `drift_classify.py`, `drift_build_pairs.py`, `drift_pairs.py` | Drift-style pairs (copies of the drift-example scripts, adapted) |
| `drift_examples.py` | The committed drift examples with physical evidence and engine features |
| `source_pairs.py`, `merge_sets.py` | Source-linked pairs and ref chains |
| `city_frame.py` | City development labels with engine and physical features |
| `common.py`, `featurize.py` | Tag parsing, physical deltas, exclusions; engine features |
| `canary.py`, `build_canary.py` | Critical cases as a readout |
| `prod_inputs.py` | The pairs, for the production-model scorer (not in this repository) |
| `experiment.py`, `proxy_check.py`, `summarize.py` | Arms, readouts, proxy check |
| `test_ranges.py` | Physical evidence is compared by range (pytest) |
| `run_all.sh` | Order of the steps |
| `results.json`, `proxy_check.json` | Results |
