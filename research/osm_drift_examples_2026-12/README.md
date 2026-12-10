# OSM-drift training examples, December 2026

**Question:** does training on automatically labelled OSM changes stop the model matching new roads to the existing road beside them, without losing roads that were redrawn under a new id?

**Answer:** yes, at a small cost in confidence. The examples narrowly failed both rules written before their tests. They were adopted anyway, because a wrong match is much worse than a lost one (Brad, 2026-12-07).

**Cost: more missed matches on sidewalks** (6.0% → 8.3% of matches in unseen regions), with no fewer wrong ones. Every example is a vehicle road. Brad accepted this for now. See "Human labels by type".

**Boston's prune floor stays at 0.96.** 0.94 looked better on models that never saw Boston labels, but with the models that ship, 0.96 makes fewer wrong links. See "Shipped models" below.

The examples are in [`labels/auto/osm_drift`](../../labels/auto/osm_drift/README.md). All results are for the 83-feature model, and for vehicle roads unless stated.

## Unseen countries

Two country folds, 20 seeds. Each half is scored by models whose examples came from the other half. CIs resample areas.

| | Human labels only | + 1,287 examples |
|---|---|---|
| New ways wrongly matched to the segment beside them | 146 of 2,016 (7.2%) | 103 (5.1%), −2.1 pp [−2.8, −1.6] |
| Same, tertiary and above (477) | 11.5% | 8.8% |
| Error on splits and merges (5,355) | 1.7% | −0.3 pp [−0.5, −0.1] |
| Error on geometry edits (11,520) | 1.6% | −0.2 pp [−0.3, −0.1] |
| Redrawn roads found | 138 of 139 | 137 |
| Logloss on redrawn roads | 0.038 | +0.023 [0.013, 0.039] |

- **Fails its rule:** the logloss rise on redrawn roads had to stay at or below 0.02.
- A higher cutoff on the old model doesn't give the same result. At 0.7 it makes 108 wrong matches and finds 135 redrawn roads.
- Human labels, leave-one-region-out, road datasets: AUC +0.0002 [−0.003, 0.003], logloss 0.000 [−0.009, 0.010].
- Adding the audited pairs to training as well made no real difference.
- Redrawn roads were judged blind, by eye, by one auditor (Claude, not a person). 25 of 216 were unclear and are left out.

## Human labels by type

Leave-one-region-out on the feature study's development labels, cutoff 0.5, mean of 20 seeds, without examples from the held-out country. Added after review, with no rule written beforehand.

| Human labels, unseen regions | Missed matches | Wrong matches |
|---|---|---|
| Roads (2,872 pairs, 1,681 matches) | 124.5 → 137.6 | 205.9 → 201.3 |
| Sidewalks and footpaths (957 pairs, 563 matches) | **34.0 → 47.0** | 47.0 → 46.4 |
| Trails (138 pairs, 107 matches) | 6.5 → 9.0 | 6.9 → 4.9 |
| Boston bike network (83 pairs, 38 matches) | 0.8 → 1.3 | 12.2 → 11.9 |

- **Sidewalks:** +13.6 missed per 1,000 pairs [5.7, 23.3], worse with all 20 seeds. More than half of it is Philadelphia. Only 5 regions, so the CI is rough.
- **Roads:** +4.5 missed per 1,000 pairs [−0.6, 11.9] and −1.6 wrong [−6.4, 1.4]; neither is clear.
- The clear gain is on OSM changes, not on these human-labelled local datasets.
- Seattle sidewalks' prune floor (0.90) hasn't been rechecked, because Seattle is in the unread holdout. It may now drop more correct links.

## Stitched output, models that never saw the city

12 vehicle-road cities, 204 stitching labels, 5 seeds. No labels from the city's region and no examples from its country. "Wrong links" are output links on curated targets that the label doesn't contain.

| | Human labels only | + examples, Boston at 0.96 | + examples, Boston at 0.94 |
|---|---|---|---|
| Wrong links per run | 117 | 82 | 102 |
| Curated links found | 85.6% | 81.8% | 85.2% |
| Change in edge F1 | | −0.010 [−0.020, −0.001] | −0.000 [−0.008, 0.007] |
| Human `no_match` pairs in the output | 12.9% | 13.0% | 13.0% |

- **Fails its rule at 0.96:** F1 fell by 0.0104 with a CI that excludes 0; the limit was 0.01. Nearly all of it is Boston.
- **0.94 was picked after seeing these results,** on the same labels.
- Outside Boston, 30 of 100 human `no_match` pairs reach the output with either training set. The examples don't help there.

## Shipped models

Old and new bundled model. Both trained on the human labels of these cities, so the city numbers are in-sample.

| | Old | New |
|---|---|---|
| New ways wrongly matched, ways not in the examples (1,122) | 82 | 47 |
| Error on splits and merges (3,526) | 71 | 57 |
| Error on geometry edits (7,698) | 143 | 107 |
| Redrawn roads missed (146) | 2 | 3 |
| Human holdout, reporting model (1,012): production F1 | 0.924 | 0.919 |
| 12 cities: wrong links | 117 | 89 |
| 12 cities: curated links found | 88.9% | 87.7% |
| 12 cities: human match pairs found (500) | 89.6% | 87.6% |
| 12 cities: edge F1, change | | +0.002 [−0.010, 0.013] |

- The OSM rows use the same 60 areas as the examples, so the unseen-country table is the fairer estimate.
- The drop in wrong links is all in Boston (106 → 78). The other 11 cities have 11 before and after.
- Tunis gets worse (edge F1 0.903 → 0.833, 16 labels). Hong Kong, Singapore and Fort Collins get better.
- More targets stay unmatched in all 12 cities, by at most 1.4 points.

**Boston's floor**, retrained with 5 seeds per recipe (seed 42 is the bundled model):

| Boston | Old at 0.96 | New at 0.94 | New at 0.96 |
|---|---|---|---|
| Wrong links, mean | 105 | 98 | 79 |
| Wrong links, range over seeds | 90–118 | 82–116 | 74–83 |
| Wrong links, bundled model | 106 | 108 | 78 |
| Curated links found | 85.3% | 85.0% | 82.9% |
| Human match pairs found | 89.7% | 90.3% | 86.6% |
| Edge F1, change | | +0.003 [−0.003, 0.009] | +0.001 [−0.008, 0.011] |

With wrong matches first, 0.96 is the better setting for the shipped model, so it stays (Brad, 2026-12-07). Both settings clear the stitch gate's floors (F1 0.83, exact 0.50).

## Files

| File | Contents |
|---|---|
| `areas.csv` | The 60 half-degree areas (`x`, `y` = south-west corner): 5 from each of 12 world zones, in places with many changes, over 100 km from the feature study's holdout cities |
| `classify.py` | Finds and classifies the changed ways in one area |
| `build_pairs.py` | Samples changed ways, builds candidates and features with crosswalk's own code, and derives truth |
| `select_examples.py` | Draws the training examples |
| `audit_verdicts.csv` | All 444 blind verdicts. Clear new-id verdicts are kept out of the examples |

**To rebuild the examples** (for example after a `FEATURE_VERSION` bump), put three files per area in `$DRIFT_DATA`:
- `<area>_old.osm.pbf` and `<area>_new.osm.pbf`: highways from planet-260706 and planet-261130, clipped to the area;
- `<area>_segment.parquet`: Overture 2026-07-22.0 road segments for the area.

Then, from the repo root (needs `osmium` and `duckdb`):

```bash
export DRIFT_DATA=... DRIFT_OUT=...
for a in $(tail -n +2 research/osm_drift_examples_2026-12/areas.csv | cut -d, -f1); do
  uv run python research/osm_drift_examples_2026-12/classify.py $a
  uv run python research/osm_drift_examples_2026-12/build_pairs.py $a 8
done
uv run python research/osm_drift_examples_2026-12/select_examples.py labels/auto/osm_drift/data.parquet
```

To keep the committed examples and only recompute their features (after a `FEATURE_VERSION` bump), run `refresh_features.py labels/auto/osm_drift/data.parquet` instead of `select_examples.py`.

Planet files and Overture releases go offline after a while, so keep the extracts. The evaluation scripts aren't in the repo: they read local snapshots and planet extracts.
