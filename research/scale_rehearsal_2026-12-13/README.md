# The Netherlands again, on the two-step link stage (December 13, 2026)

**Question:** what does the link stage cost at country scale now that #573 makes tiled link
picking equal to one `pick_links` call by construction (rules 0 to 3 per tile, then rules 4
to 6 per connected component of candidates)? And do Spark's tiled links really equal one
call on real data? This reruns the Netherlands of the
[first rehearsal](../scale_rehearsal_2026-12/README.md) as [`docs/RUNBOOK.md`](../../docs/RUNBOOK.md)
says, from main at `59c2fd54`.

**Answer:**

- **Parity holds.** On 13 areas (9.0 million pairs, 17% of the country), Spark's tiled links
  equal one `pick_links` call on every row's `drop_reason` and `group`, with the fallback
  loop and with GraphFrames. The country's own output also equals one call on all 5.8
  million rows that the check can compare. GraphFrames and the fallback loop give identical
  output on all 51 million rows.
- **The link stage costs 4.6 times as much as it did.** On a quiet machine it took 19,300
  core-seconds against 4,146 before: 0.37 ms a pair, about as much as scoring (0.44 ms).
  Wall time was 6,900 s against 1,428 s. Half of it is deciding rules 4 to 6, which calls
  `decide_links` once per component; the country has 2.1 million components, most of them
  one or two candidates. Spark's task spends 4.8 ms on each. `decide_links` takes 1.5 ms on
  a component alone, and 0.05 ms a component when it decides them all in one call, with the
  same answers.
- **The shuffle grew 9–29%:** 97 GB with GraphFrames and 115 GB with the fallback loop,
  against 89 GB.
- **Nothing failed.** Peak memory is about the same as before: 15.5–17.0 GB of JVM, and
  2.9 GB for the largest Python worker (2.3 GB before). No limit was reached. The largest
  component held 148 candidates (the limit is 200,000), and the busiest line had 57 pairs
  above the floor (the limit is 1,000).
- **Planet:** roughly **1,200–3,600 vCPU-hours (central 1,900)**, up from 800–2,500 (central
  1,300). The link stage's shuffle is **4.9–14 TB with GraphFrames, 5.8–16 TB with the
  fallback loop**, up from 4.5–13 TB.

## Setup

- **Code:** main at `59c2fd54` (#573), engine 0.6.0, model `fc219b16a704`, feature version
  `2026-12-10.3`. The engine was zipped from `engine/` as section 2 of the runbook says and
  shipped with `addPyFile`. The parity fixtures pass on the driver and in a Spark task. Main
  then moved on. #583 lays the engine out as a package ("no behaviour change"), and #584
  (0.6.1) breaks rule 5's near ties by key order. The run stayed on `59c2fd54`, and main's
  `engine/scripts/check_parity.py` passes the same zip.
- **Runtime:** the first rehearsal's. Python 3.11.15, pyspark 3.5.10 in local mode, OpenJDK
  17, the lock's versions for 3.11 (pandas 3.1.2, pyarrow 26.0.1, numpy 2.4.6, xgboost 3.2.0,
  numba 0.68.1), numba's disk cache off. The link stage ran on both Sedonas:
  - **1.7.2** jars and `apache-sedona==1.7.2`, without `graphframes-py`: the platform's
    runtime, where `pick_links_by_tile` falls back to its own loop (twice, below);
  - **1.9.1** jars and the lock's `apache-sedona==1.9.1` and `graphframes-py==0.11.0`: the
    runbook's section 3, with GraphFrames.
- **Machine and Spark:** the same shared 8-core box, with the same settings as the
  first rehearsal: `local[3]`, 14 GB driver, nice 10, pairs repartitioned by road, 64 shuffle
  partitions. All processes were pinned to six cores. Other sessions' jobs ran too. The
  load average was 4–8 while scoring and 8–12 during the first link run. So the link stage
  was rerun later, at a load of 3–6. Its output was identical, and its task time 20% lower.
  The tables use the quiet run.
- **Data:** the first rehearsal's input tables, unchanged (same `prepare_inputs.py`).
  Overture 2026-07-22.0 and OSM of 2026-07-06, the Netherlands' land area; radius 50 m,
  floor 0.5, tiles 5 km, halo 250 m. It found the same 51,466,850 pairs.
- **Event logs** were kept for the link-stage runs after the first (Spark's `spark.eventLog.enabled`, from a
  `spark-defaults.conf`, so `rehearse.py` is unchanged). The breakdowns below are summed
  from them.

## The Netherlands against the first rehearsal

Task time is Spark's summed executor run time, in core-seconds. Shuffle is bytes written,
in GiB as Spark's REST API gives them.

| | First rehearsal (0.2.0) | This one (0.6.0), fallback loop | This one, GraphFrames |
|---|---|---|---|
| Sedona | 1.7.2 | 1.7.2 | 1.9.1 |
| **Pairs:** wall / task time | 291 / 604 s | 279 / 597 s | (same stage) |
| Pairs: shuffle, peak JVM | 1.2 GB, 9.7 GB | 1.2 GB, 10.1 GB | |
| **Scores:** wall / task time | 7,556 / 22,619 s | 7,509 / 22,463 s | (same stage) |
| Scores: shuffle, peak JVM / Python worker, spill | 10.4 GB, 14.0 / 0.58 GB, none | 10.4 GB, 12.4 / 0.63 GB, none | |
| **Links:** wall / task time | 1,428 / 4,146 s | **6,928 / 19,286 s** | **6,805 / 18,973 s** |
| Links: task time a pair | 0.081 ms | 0.375 ms | 0.369 ms |
| Links: shuffle written | 89.4 GB | **115.3 GB** | **97.0 GB** |
| Links: peak JVM / largest Python worker / all processes | 15.9 / 2.27 / 21.2 GB | 15.5 / 2.91 / 21.5 GB | 16.7 / 2.90 / 23.2 GB |
| Links: spill (memory / disk) | 9.7 / 3.5 GB | 10.1 / 3.6 GB | 10.1 / 3.6 GB |
| Links: Spark jobs / tasks | 183 / 7,577 | 233 / 14,529 | 104 / 22,461 |
| Failures | none | none | none |
| Whole run, wall | 2.6 h | 4.1 h | 4.0 h |

The first fallback link run, on the busy machine, took 8,540 s wall and 23,981 s of task
time, with the same shuffle (115.3 GB), the same peak memory (17.0 GB of JVM, 2.88 GB for
the largest Python worker) and the same output.

**Output** (model `fc219b16a704`, not the first rehearsal's `03cdf6261b0e`): 0 unscored
rows; 3,249,524 pairs score 0.5 or more; 3,134,339 links in 2,160,215 groups; 2,733,690 of
2,734,185 roads linked. Drops: `below_floor` 48,107,159, `physical_conflict` 111,481 (new
in 0.3.0), `conflict` 104,963, `sidewalk` 7,937, `sliver` 960, `short_piece` 9,
`shifted_junction` 2. Candidates (rows rules 0 to 3 keep): 3,239,311, in 2,105,769
components. The largest component holds 148 candidates and 99% hold 8 or fewer. On disk:
pairs 2.4 GB, scores 9.1 GB, links 7.2 GB.

### Where the link stage's time goes

Fallback run on the quiet machine, from its event log (GraphFrames' is within 5% on each
line):

| Step | Task time | Shuffle written |
|---|---|---|
| Rules 4 to 6, one `applyInPandas` group per component (one stage, **6 tasks**) | 10,037 s (52%) | – |
| Rules 0 to 3, one task per tile | 2,569 s (13%) | – |
| Packing the tiles: pairs, inferred segments and their placements | 1,939 s (10%) | 34.2 GB |
| Four early stages over the scored pairs (105 tasks each, before the tiles) | 1,240 s | 32.7 GB |
| Everything else: the line check, components, numbering, joins, writing | 3,500 s | 48 GB |

- **Deciding a component costs about 4.8 ms**, almost all of it fixed cost per call: the
  stage's 10,037 s spread over 2,105,769 components. Each group also pays Spark's Arrow
  conversion and the group's label. `profile_decide.py` measures `decide_links` alone on one
  area (`random_1`, 15,309 components): 1.5 ms a component decided alone, as the Spark task
  calls it, against 0.7 s for all of them in one call (0.05 ms a component), with identical
  answers. (The first timing, with each group's label computed as the task does, at a load
  of 13, was 3.0 ms.) `decide_links` already takes any set of whole components (its docstring). So
  one call per task over many components, instead of one per component, would take this
  stage from about half of the link stage's cost to almost nothing. That is an engine
  change, not made here.
- **That stage ran as 6 tasks.** Its input is small: 305 MB of ids and measurements, no
  geometry. Adaptive execution merged the 64 shuffle partitions into 6. With
  `spark.sql.adaptive.coalescePartitions.parallelismFirst` on (Spark 3.5's default), it
  aims for one partition per core, but never larger than the 64 MB advisory size; here that
  meant 3 cores and 305 MB, so partitions of 64 MB. In the GraphFrames run those 6 tasks
  took 1,650–1,940 s each; in the quiet loop run, the stage's task time was 10,037 s in all.
  On a cluster the same rule gives about one partition per core. But it can only merge
  partitions, never split them, so the stage never has more tasks than the shuffle had
  partitions (`spark.sql.shuffle.partitions`, or `spark.sql.adaptive.coalescePartitions.initialPartitionNum`
  if set). At the runbook's 64, the planet's would be 64 tasks of about three hours each.
- **Screening** costs about 45% more than the old tiles did (63 s against 44 s in the Den
  Haag A/B below). Each tile now also gets the segments near it as a network table
  (`inferred_segments`).
- **The extra shuffle isn't broken down.** The first rehearsal kept no event log, and on the
  Den Haag cut the two engines shuffle the same. GraphFrames shuffles 18 GB less than the
  fallback loop on the same candidates.

### A/B on one area: the first rehearsal's engine against this one

To separate the engine from the machine, the Den Haag cut (1,539,039 scored pairs, below)
went through both engines' link stage, back to back, at the same load, on Sedona 1.7.2:

| | 0.2.0 (first rehearsal's zip) | 0.6.0 |
|---|---|---|
| Wall / task time | 52 / 117 s | 155 / 405 s |
| Shuffle written | 1.85 GB | 1.81 GB |
| Largest Python worker | 1.58 GB | 1.90 GB |
| Rules 0 to 3 (tiles) | 44 s | 63 s |
| Rules 4 to 6 (components) | – | 257 s |

3.5 times the task time here, against 4.6 times on the country, with the same cause. The
cut's shuffle didn't grow; the country's did.

## Parity: Spark's tiles against one `pick_links` call

One call over the whole country doesn't fit in this machine's memory: it would take about
80 GB, scaling from 3.5 GB for Amsterdam's 2.2 million pairs. So the check runs on areas cut
from the country's scored pairs (`check_tiled.py`, `areas.csv`), two ways.

**Which areas, and why that many.** The equality holds by construction, and #573 checked it
on six cities and thousands of random areas. A difference at this scale would come from
something those didn't have. So the sample is aimed at:
- the UTM zone edge at 6°E, which crosses the country (`apeldoorn_6e`);
- the densest areas, where tiles are full and components are largest (`den_haag`,
  `amsterdam`, `rotterdam`, `utrecht`);
- the country's largest component (`largest_component`, Zeeland);
- the clipped border (`maastricht_border`), the far east (`enschede_far_east`) and the
  countryside (`friesland_rural`);
- four boxes around road midpoints drawn at random (seed 20261213), for what wasn't
  thought of.

Every area is 0.1–0.2° across, so it holds several 5 km tile edges. Together they hold 9.0
million pairs (17% of the country) and 453,788 links, which is a large part of the country
for a check that must find no difference at all. One call took 109 s over all 13; Spark's
tiles took 2,387 core-seconds.

1. **Same input.** Each area's cut went through Spark's `pick_links_by_tile` (fallback
   loop, `local[3]`) and through one `pick_links` call. **0 of 9,005,268 rows differ** in
   `drop_reason` or `group`. On GraphFrames (Sedona 1.9.1), three of the areas (Den Haag,
   the zone edge and the largest component, 2,014,232 rows) also differ in 0 rows.
2. **The country's own output.** Each cut takes every pair whose road or segment comes
   within 2 km of a core box. A row is compared when both of its lines lie inside the core,
   so everything rules 0 to 3 read is in the cut:
   - rule 2 reaches 103 m;
   - every row of the row's ids is in the cut;
   - the classes are resolved over those rows.

   Its final reason and group are compared for every row that isn't a candidate, and for
   every candidate in a component whose rows all lie inside the core. That makes 5,814,310
   rows and 251,838 links, in 164,576 components. For the other 31,858 candidates inside
   the cores, only whether rules 0 to 3 kept them is compared. **0 rows differ.**

   As a negative control, the same comparison against the first rehearsal's country output
   flags every link of one area (`random_2`: 2,336 links, whose `group` hash changed in
   0.6.0) and 61 reasons that the new model changed (`negative_control` in
   `results.json`).

There is no difference to report, so no reproducer. `check_tiled.py` reproduces the check.

## Planet estimate

As in the runbook's section 8, cost is pairs times the cost of a pair. The planet holds
263.0 million OSM highway ways. The link stage adds 0.29 ms a pair to each column (0.375
against 0.081 on the Netherlands). The other stages are unchanged.

| | Low | Central | High |
|---|---|---|---|
| Candidate pairs | 2.6 billion | 3.9 billion | 5.3 billion |
| Task time per pair | 0.82 ms (was 0.53) | 0.85 ms (0.56) | 0.88 ms (0.59) |
| Task time | 590 core-hours | 920 | 1,300 |
| With JVM work (×1.4 a slot) | 830 | 1,290 | 1,810 |
| Cloud vCPU-hours (×1.5–2) | **1,200–1,700** | **1,900–2,600** | **2,700–3,600** |
| Link-stage shuffle, GraphFrames (×1.09) | 4.9 TB | 8.6 TB | 13.7 TB |
| Link-stage shuffle, fallback loop (×1.29) | 5.8 TB | 10.2 TB | 16.3 TB |

- **vCPU-hours:** about 1,200–3,600, central 1,900 (was 800–2,500, central 1,300). The
  link stage is now about 45% of the cost, not 15%. With components decided many to a
  call, it would cost about 0.18 ms a pair, and the central estimate would be about 1,500.
- **Shuffle:** the first rehearsal's 1.7–2.4 KB a pair, scaled by the Netherlands' growth.
  The ten areas weren't rerun, so the whole range assumes they grew as the country did.
  These are central estimates, with a risk upward. The growth rises with the area's size:
  - shuffle: +0% on the Den Haag cut, +9–29% on the country;
  - link-stage cost: +0.19 ms a pair on the cut, +0.29 ms on the country.

  A planet run's chains of linked lines are longer, so the loop's rounds may rise from 15
  to 20–30, and each round shuffles again.
- **Wall time:** the components stage runs at most `spark.sql.shuffle.partitions` tasks,
  and at the planet's size each holds a large share of 2.1 million × 75 components. Raise
  the partitions with the cluster (runbook, section 3), or the stage sets the wall time.

## Runbook corrections found by following it

Made in [`docs/RUNBOOK.md`](../../docs/RUNBOOK.md) in this PR:

1. **`uv export` no longer gives the platform's Sedona.** Section 1 says the table is the
   lock's 3.11 versions, as `uv export ... --extra spark` lists them. The lock now has
   `apache-sedona==1.9.1` and `graphframes-py==0.11.0`. For the platform's 1.7.2 runtime,
   replace the first and leave out the second.
2. **The 0.6.0 limits and GraphFrames were "not rehearsed at scale".** Both now are (the
   header and section 3).
3. **Section 3:** the component sizes, memory per slot, and the shuffle-partition advice for
   the components stage.
4. **Sections 5 and 8:** the link stage's numbers and the planet estimate.

Noticed, not changed: `docs/HANDOFF.md` lists the platform runtime as "pyarrow below 26"
and says "the scale rehearsal ran on it". Both rehearsals ran the lock's pyarrow 26.0.1
with numpy 2.4.6, so pyarrow 25 wasn't rehearsed.

## Files

| File | What |
|---|---|
| `results.json` | Every stage's measurements (wall, task time, shuffle, spill, memory), the outputs' counts, the parity results by area and the decide profile |
| `areas.csv` | The 13 parity areas: core box and margin |
| `check_tiled.py` | Cuts the areas, runs one `pick_links` call on each, and compares them with Spark's tiles on the same cut and with the country's output |
| `profile_decide.py` | What deciding one component costs, against deciding many in one call |

The three stages ran through `../scale_rehearsal_2026-12/rehearse.py`, unchanged, one stage
per process (`--stages`). Each Spark area run was `rehearse.py --stages links --out
<area folder>` on the cut `check_tiled.py cut` wrote there.
