# Christchurch: the held-out region for link-level tests (2026-12-13)

Brad chose Christchurch, New Zealand, on 2026-12-13 as the region where every link of about
100 roads will be labelled by hand, blind and whole road by whole road, to compare the two
link pickers (the engine's `pick_links` and the lab's grouping optimizer) on data that set no
threshold and that no model trained on. It is also the test region for the research lane on
centreline versus split-carriageway representation.

Why here:

- **An unseen country.** No labelled dataset is in New Zealand, and no automatic OSM training
  row lies within 0.1° (8–11 km) of its bbox (the two NZ drift areas are near Rotorua and Gore;
  `tests/unit/test_christchurch_reserved.py` checks it).
- **Single centrelines where Overture splits.** The council draws a divided arterial as one
  line. Overture draws over half of them as two carriageways (below).

The dataset is `nz_christchurch_streets` (`datasets/nz_christchurch_streets.yaml`). It is in
`RESERVED_HOLDOUT_DATASETS`, so it is out of every development, evaluation, shipping and
candidate-picking path; [DEVELOPMENT.md](../../docs/DEVELOPMENT.md) has the mechanism. No
labels, features or model scores exist for it. The labelling design is still to come.

## Snapshot

[`snapshot.json`](snapshot.json) pins it: one fetch on 2026-12-13 of all 12,440 lines
(sha256 of the sorted raw GeoJSON), conformed through the repo's ArcGIS path to 12,356 lines
in service (2,771.8 km), plus the Overture 2026-11-18.0 reference (snapshot S1's release) and
blocking-only candidate pairs. The files live under the gitignored `data/`. Brad approved
publishing the city file under CC BY 4.0 on 2026-12-13 (`datasets/licenses.toml`), and it was
uploaded the same day to the bucket's `targets/` prefix
(`targets/dataset=nz_christchurch_streets/snapshot=2026-12-13/`), byte-identical to the pinned
conformed file. Its ID bridge stays held (`quality_hold`, `scope: bridges`).

- `snapshot.py raw <dir>` pages the FeatureServer once; `snapshot.py conform <dir> <out>`
  runs `crosswalk.fetch.target.fetch_dataset` on the saved features.
- `overture_local.py <release dir> <out>` runs the reference fetch's own code on a local copy
  of the release, with the same bbox filter.
- `candidates.py <target> <segments> <out>` runs `generate_candidates` (50 m): 245,563 pairs,
  12,354 of 12,356 lines with at least one. No features, no scores.
- `coverage.py <raw> <segments> <out>` gives [`coverage.json`](coverage.json).

## Overture coverage (2026-11-18.0, no labels)

81,830 road segments in the buffered bbox. Of the council's in-service length, 95.7% lies
within 10 m of an Overture vehicle-class segment and 96.3% within 20 m; 96.9% of lines are at
least 80% covered at 20 m. By hierarchy (lines at least 80% covered within 20 m): Major
Arterial 99.5%, Minor Arterial 100%, Collector 99.6%, Local Road 96.0%, Private 95.6%,
Central City distributors 100%. Pedestrian malls (12 lines) are 8%, as Overture draws them
as footways and pedestrian areas. 165 lines have no vehicle segment within 20 m.

**Split carriageways.** For council lines of 50 m or more, the length of parallel Overture
vehicle segments (heading within 20°) within 20 m, relative to the council line's length,
has a median of 1.91 on Major Arterials and 0.99–1.0 on every other vehicle class. 55.6% of
Major Arterial lines have a ratio of 1.7 or more, against 1–8% elsewhere. Within 10 m only
96.6% of Major Arterial lines are mostly covered, against 99.5% within 20 m: the two
carriageways sit either side of the council's centreline.

## Quirks

- The layer has no z-levels in use: `FromZElevation` and `ToZElevation` are 0 on every line.
- `OneWay` is set on 146 lines (71 FT, 75 TF). The item says one-way streets are drawn in the
  direction of traffic, so TF lines may be ones drawn against it; check before relying on
  direction.
- One line is a MultiLineString (`StreetCentreLineID` 4176, Waterloo Road, two disjoint parts
  of 137 m and 294 m, measured in EPSG:32759). Loading keeps the 294 m part and drops the
  137 m one. **For labelling:** the target has no line for the 137 m part, so Overture
  segments along it have no match in the snapshot; label them as such, not as a miss.
- 84 lines are not in service (69 proposed, 9 paper roads, 5 non-existent, 1 archived). The
  dataset keeps only `ServiceStatus: In Service` with `fetch.include`, an allow-list, so a
  status the council adds later is dropped too. (The ArcGIS fetch passes no where clause.)
- `RoadNameID` (in `source_tags`; 4,831 roads, up to 60 lines each) is the council's id for
  a named road. It is a better whole-road grouping key than `FullRoadName`: 39 names cover
  more than one road. The target schema has no road-id field, so it stays in `source_tags`.
- Lines run in the direction of street numbering, low to high.
