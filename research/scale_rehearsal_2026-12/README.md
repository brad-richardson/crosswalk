# Scale rehearsal on the platform runtime, December 2026

**Question:** how does the engine behave at scale on the platform's own stack (Python 3.11,
Spark 3.5, Sedona 1.7.2, the engine shipped as a zip, numba's disk cache off), and what would
the planet cost? Item 3 of the roadmap's transfer-ready gate.

**Answer:** it works, and the planet is affordable: about 0.55 ms of core time a candidate pair
(80% of it scoring), linear in the pairs, with memory set by the densest 5 km tile and not by
the area. The Netherlands (2.7 million roads, 51 million pairs) ran on three local cores in
2.6 hours with no unscored row and 99.98% of roads linked. Two bugs failed the job before
this rehearsal and are fixed, each with a test: link picking ran the driver out of memory at
12 million pairs (Spark's size estimate squared through the grouping loop's checkpoints), and
a road with a NaN coordinate crashed the pair search. The planet estimate is 2.6–5.3 billion
pairs, roughly 800–2,500 vCPU-hours (central 1,300), and 4.5–13 TB of shuffle in the link
stage, which is the part to plan for.

The runbook built from this is [`docs/RUNBOOK.md`](../../docs/RUNBOOK.md).

## Setup

- **Code:** main at `4b1a2519` (after #544, the batched alignment; #546's refit, model
  `03cdf6261b0e`), engine 0.2.0, feature version `2026-12-10.2`, with the two fixes below.
  The small stage was rerun on `3a51c3d6` (#548: engine 0.3.0, model `fc219b16a704`, feature
  version `2026-12-10.3`) to check the new output. A first pass on `85b72550`
  (before #544 and #546) is kept below as a timing comparison only: its model differs.
- **Runtime:** Python 3.11.15, pyspark 3.5.10 in local mode, OpenJDK 17, Sedona 1.7.2 jars
  (`sedona-spark-shaded-3.5_2.12:1.7.2`, `geotools-wrapper:1.7.2-28.5`) and
  `apache-sedona==1.7.2`, xgboost 3.2.0, numba 0.68.1, pandas 3.1.2, pyarrow 26.0.1 (crosswalk's
  `uv.lock` versions for 3.11). The engine was zipped from `engine/` and shipped with
  `addPyFile`; it was not installed in the environment. `CROSSWALK_ENGINE_NUMBA_CACHE` unset.
- **Machine:** one shared 8-thread x86_64 box (Intel Core Ultra 7 265K), 62 GB RAM, with other
  jobs running (load 5–8 throughout). Spark `local[4]` (`local[3]` for the country), driver
  memory 8–14 GB, all at `nice 10`. Times are wall clock on a busy machine; the per-pair task
  times are the steadier number.
- **Data:** Overture 2026-07-22.0 transportation segments (every subtype; the engine drops
  rail and water itself), and OSM highway ways from the planet of 2026-07-06, the closest
  OSM to that Overture release (the other available planet is 2026-11-30). The 60 drift-study
  areas (`research/osm_drift_examples_2026-12/areas.csv`) are half-degree boxes; their OSM
  clips keep whole ways.
- **Roads:** every OSM way with a `highway` value a road can have (as the drift study), with
  its name, class and subclass mapped to Overture's vocabulary, `oneway` turned into
  `forward`/`backward`, and `bridge`, `tunnel`, `layer` with all three domains declared.
  Segments: names, class, subclass, subtype, `road_flags`, `level_rules`, and `oneway` where
  an unconditional access rule denies one heading.
- **Parameters:** `radius_m` 50 (crosswalk's default candidate radius), floor 0.5, tiles
  5 km, halo 250 m, about 50,000 pairs per scoring partition, Arrow batches of 10,000 rows.
  Link picking was given the scored pairs only (no network or junction tables).

## Results

Engine 0.2.0 after #544, model `03cdf6261b0e`, unless marked. Task time is Spark's summed
task time (core-seconds); wall time is on a busy machine.

### Small: one area (`ch_460n_0075e`), two identical runs

| | Pairs | Scores | Links |
|---|---|---|---|
| Rows in → out | 33,978 roads, 29,358 segments → 371,331 | 371,331 → 371,331 (0 unscored) | 371,331 → 371,331 |
| Wall, run 1 / run 2 | 17.6 / 12.7 s | 68.5 / 66.5 s | 24.4 / 20.1 s |
| Task time | – | 257 s (0.69 ms a pair) | 53 / 47 s |
| Shuffle written | 0.001 GB | 0.25 GB | 1.34 GB |
| Peak memory | JVM up to 5.0 GB, largest Python worker 0.68 GB, all processes 7.6 GB | | |

- **Checks:** the two runs are identical row for row (pairs, scores, links, groups);
  `pick_links_by_tile` equals one `pick_links` call on all 371,331 rows (`drop_reason` and
  `group`); Spark scores equal pandas `score_pairs` on a 5,000-pair sample.
- **Links:** 36,003; groups 25,872; 33,975 of 33,978 roads linked.
- **Engine 0.3.0** (model `fc219b16a704`, feature version `2026-12-10.3`), rerun for the
  output schema: identical across two runs, tiled equals one call. `physical_conflict` is
  the last score column. Drops: `below_floor` 332,499, `physical_conflict` 2,288 (13 of them
  scoring 0.5 or more), `conflict` 518, `sliver` 14, `sidewalk` 9; links 36,003.
- **Repartitioned by road** before scoring: scores 134 MB on disk instead of 230 MB, same
  rows. **Radius 25 m:** 244,240 pairs (34% fewer), exactly the same links and groups.
- **Before #544** (main at `85b72550`, a different model, timing comparison only): scoring
  task time 345–356 s against 257 s, so #544 made scoring about 1.35 times faster.

### Medium: 10 drift areas (`local[4]`, 10 GB driver, random partitions)

| | Pairs | Scores | Links |
|---|---|---|---|
| Rows in → out | 678,218 roads, 798,635 segments (785,693 road) → 12,195,592 | → 12,195,592 (0 unscored) | → 12,195,592 |
| Wall | 55 s | 1,455 s | 331 s |
| Task time | 146 s (0.012 ms a pair) | 5,793 s (0.475 ms) | 1,234 s (0.101 ms) |
| Peak JVM / largest Python worker | 3.7 GB / – | 11.3 / 0.57 GB | 8.9 / 1.57 GB |
| Shuffle written | 0.33 GB | 4.8 GB | 28.8 GB |
| Spill (memory / disk) | – | 10.3 / 5.8 GB | – |

Links 889,217; groups 564,582; 678,202 roads linked; 24 grouping rounds (273 Spark jobs).
Drops: `below_floor` 11,293,919, `conflict` 11,830, `sidewalk` 381, `sliver` 242,
`short_piece` 3. 91.9% of pairs score under 0.05; 901,673 score 0.5 or more. On disk: pairs
622 MB, scores 4.0 GB, links 2.1 GB. The first attempt of the link stage failed (bug 1
below); these numbers are the rerun with the fix.

| Area | Roads | Road segments | Pairs | Pairs a road | Links | Links a road | Scoring ≥ 0.5 | `conflict` |
|---|---|---|---|---|---|---|---|---|
| `cn_290n_0885e` | 1,158 | 1,975 | 11,475 | 9.9 | 2,232 | 1.93 | 2,252 | 20 |
| `kz_500n_0800e` | 6,718 | 11,281 | 91,587 | 13.6 | 11,583 | 1.72 | 11,641 | 58 |
| `dz_350n_0010w` | 10,259 | 23,511 | 208,038 | 20.3 | 23,728 | 2.31 | 23,833 | 89 |
| `mx_315n_1070w` | 21,685 | 33,853 | 380,921 | 17.6 | 36,256 | 1.67 | 36,513 | 254 |
| `it_425n_0130e` | 18,519 | 20,050 | 162,531 | 8.8 | 22,202 | 1.2 | 22,365 | 153 |
| `us_415n_0745w` | 40,005 | 45,151 | 390,774 | 9.8 | 47,959 | 1.2 | 48,161 | 199 |
| `sn_145n_0175w` | 63,344 | 143,452 | 1,570,755 | 24.8 | 148,173 | 2.34 | 148,632 | 376 |
| `at_485n_0150e` | 57,132 | 51,970 | 540,962 | 9.5 | 61,030 | 1.07 | 61,254 | 213 |
| `kr_375n_1265e` | 131,006 | 154,253 | 2,413,750 | 18.4 | 176,807 | 1.35 | 179,471 | 2,526 |
| `de_510n_0065e` | 328,392 | 300,197 | 6,424,799 | 19.6 | 359,247 | 1.09 | 367,551 | 7,942 |

### Large: the Netherlands (`local[3]`, 14 GB driver, partitioned by road)

The country's land area from Overture's divisions (`division_area`, country `NL`, class
`land`). OSM: `osmium extract -p` with it (`-s complete_ways`) from the 2026-07-06 highway
planet, then the ways meeting it. Overture: segments meeting it buffered by 0.01°. Ran on engine 0.2.0 without the NaN fix (the data has no NaN road).

| | Pairs | Scores | Links |
|---|---|---|---|
| Rows in → out | 2,734,185 roads, 2,667,758 segments (2,649,010 road) → 51,466,850 | → 51,466,850 (0 unscored) | → 51,466,850 |
| Wall | 291 s | 7,556 s | 1,428 s |
| Task time | 604 s (0.012 ms a pair) | 22,619 s (0.440 ms) | 4,146 s (0.081 ms) |
| Peak JVM / largest Python worker | 9.7 GB / – | 14.0 / 0.58 GB | 15.9 / 2.27 GB |
| Shuffle written | 1.2 GB | 10.4 GB | 89.4 GB |
| Spill (memory / disk) | – | – | 9.7 / 3.5 GB |

Links 3,134,326; groups 2,159,666; 2,733,703 of 2,734,185 roads and 2,560,795 segments
linked; 15 grouping rounds (183 Spark jobs). Drops: `below_floor` 48,221,299, `conflict`
102,840, `sidewalk` 7,469, `sliver` 903, `short_piece` 11, `shifted_junction` 2. 92.7% of
pairs score under 0.05, 6.1% at 0.95 or more; 3,245,551 score 0.5 or more. On disk: pairs
2.4 GB, scores 9.1 GB, links 9.1 GB. The whole run took 2.6 hours on three cores.

### Where scoring time goes

`profile_scoring.py`, one worker, 0.446 ms a pair: `pair_features` is 98% of it. After
#544 the alignment is about 11%; the rest is spread over per-pair shapely calls (the overlap
features' intersections, the buffer IoU, `create_subline`, edge RMSE, offsets). No single
call is worth a project now.

### Failure modes

`failure_modes.py` puts bad rows next to good ones, in pandas and through the whole Spark
pipeline; the results are the table in the runbook's section 7. Same results on 0.2.0 with
the fixes and on 0.3.0; rerun on 0.3.0 after the review's infinite-coordinate fix, where
the only changes are that road (now not paired) and a null-geometry segment, newly run
through Spark (not paired).

## Findings

Fixed here, each with a test:

1. **Link picking ran the driver out of memory** (`OutOfMemoryError` in
   `SizeInBytesOnlyStatsPlanVisitor`, medium stage). Since Spark 3.4 a checkpoint keeps the
   size estimate of the plan it came from; the grouping loop joins its checkpoints with
   themselves, an inner join multiplies the estimates, so the estimate squared every round
   until the BigInteger arithmetic filled the heap. `_keep` now rebuilds each checkpoint as a
   new DataFrame without it. Test: `test_kept_frames_do_not_carry_a_growing_size_estimate`.
2. **A road with a NaN coordinate failed the job** in `find_nearby_pairs` (Sedona built an
   unclosed search box), and one with an infinite coordinate was paired with every segment
   in its latitude band (found in review). Both are now left unpaired. Test:
   `test_a_road_with_a_coordinate_that_is_not_finite_is_not_paired`.

Found, not fixed:

3. **The link stage's shuffle** is 1.7–2.4 KB a pair, eight times the scoring stage's: the
   tiles carry both geometries of every pair, 93% of them below the floor, and each grouping
   round shuffles again. Not broken down further. At planet scale it is 4.5–13 TB, the largest
   cost to plan for; dropping the geometries of pairs far below the floor before the tile
   shuffle is the obvious thing to try, if the link rules allow it.
4. **Grouping rounds** run one after another (15–24 here), each a full shuffle and a
   checkpoint. Their number follows the longest chain of linked lines.
5. **Coordinates in metres aren't checked on Spark**: `score_pairs` refuses them, but on
   Spark such a line finds no candidate and silently has no row.
6. **Truncated WKB fails the job** in Sedona's `ST_GeomFromWKB`, before the engine sees it.
7. **`find_nearby_pairs` leaves skewed partitions**; repartitioning by road before scoring
   fixes it and makes the scores 40% smaller on disk.
8. **JVM work costs about 0.4 of a core a slot** (Arrow conversion, shuffle, GC): `local[4]`
   kept about 5.5 cores busy.
9. **The radius is the main cost lever**: 25 m kept every link of the small area with 34%
   fewer pairs. One area only.

## Files

| File | What |
|---|---|
| `prepare_inputs.py` | OSM ways (from a .osm.pbf) and Overture segments (from the release, by box and optional polygon) to the two input tables |
| `rehearse.py` | The three Spark stages with their measurements: wall time, rows, peak memory (JVM and Python workers, sampled with psutil), shuffle, spill and task time (Spark's REST API), the probability distribution and link counts |
| `check_small.py` | Two runs identical; tiled link picking equals one `pick_links` call; Spark scores equal pandas `score_pairs` |
| `check_parity.py` | The parity fixtures against a shipped engine copy, on the driver and in a Spark task. Moved to `engine/scripts/check_parity.py` on 2026-12-13 |
| `failure_modes.py` | Bad input through pandas and Spark |
| `profile_scoring.py` | Where one worker's scoring time goes |
