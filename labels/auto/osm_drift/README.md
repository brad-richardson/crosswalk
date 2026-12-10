# Automatic OSM-drift examples

1,287 pairs of an OSM way that changed between July and November 2026 and a segment of Overture release 2026-07-22.0. **No person labelled them.** The verdict comes from OSM history and Overture's `sources`. The OSM ways are all vehicle roads, from 60 half-degree areas in 40 countries. In 110 pairs the Overture segment is a path, track or footway.

| `kind` | Match | No match | Where the verdict comes from |
|---|---|---|---|
| `new_id_nonmatch` | 0 | 567 | The way has a new id, and the segment's own source way still runs beside it (`source_still_beside` ≥ 0.9). So the new way is a different road. |
| `split_merge` | 178 | 182 | Node lineage: did the way's retained nodes lie on the segment before the change? |
| `geometry_edit` | 161 | 199 | Node lineage, as above |

**Reliability:** in a blind audit by eye (by Claude, not a person), the `new_id_nonmatch` rule agreed on 40 of 40 pairs, and lineage on 28 of 29. So a few lineage verdicts are probably wrong; `no_match` on way 868491009 and on way 1541389414 look doubtful.

**Rules:**
- Training rows only. They never enter a holdout, a human label count or `labels/human`.
- `crosswalk train` uses them by default (`--no-osm-examples` leaves them out). `export-spark-model` uses them too since 2026-12-10, with their physical values from [`../osm_physical`](../osm_physical/README.md) and without the 23 within 10 km of a canary case.
- `crosswalk backfill` can't recompute them. After a `FEATURE_VERSION` bump or a new feature, training stops until they are rebuilt with the scripts in [`research/osm_drift_examples_2026-12`](../../../research/osm_drift_examples_2026-12/README.md), which also has the test results.
- No area is within 100 km of a feature-study holdout city.

Geometries (`ref_wkb`, `target_wkb`) are in the UTM zone given by `epsg`. Data © OpenStreetMap contributors, available under the [Open Database License](https://opendatacommons.org/licenses/odbl/), and Overture Maps Foundation.
