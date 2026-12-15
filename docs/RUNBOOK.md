# Running the engine in production: a runbook

How to run `crosswalk_engine` on Spark over OSM ways and Overture segments: packaging, Spark
settings, the three stages, the numbers to expect, how to check the output, what bad input
does, and what the planet should cost. All of it comes from the December 2026 scale
rehearsal on the platform's runtime (Python 3.11, Spark 3.5, Sedona 1.7.2), as closely as one
machine allows. The timing tables and the scripts are in
[`research/scale_rehearsal_2026-12/`](../research/scale_rehearsal_2026-12/README.md). The
engine's own reference is [`engine/README.md`](../engine/README.md); read its "Things to
know" lists once.

The engine is 0.7.1 with model `2adb6e1650cc` and feature version `2026-12-10.3`.
Use the timings in sections 5 and 8 with their engine versions.

- **0.2.0** supplied the first rehearsal's timings after #544 batched alignment. That run
  used model `03cdf6261b0e` and feature version `2026-12-10.2`.
- **0.3.0** added the `physical_conflict` column. Its small-stage rerun checked output
  with the v1.0 model. **0.4.0** widened `group` to 16 hex digits and **0.5.0** added
  GraphFrames for Sedona 1.9, with the grouping loop for earlier jars.
- **0.6.0** changed the group hash, tightened input checks and split picking into two
  steps. Rules 0 to 3 screen by tile. Rules 4 to 6 decide across whole components.
  [The Netherlands rerun](../research/scale_rehearsal_2026-12-13/README.md) used the
  v1.0 model `fc219b16a704` with Sedona 1.7.2 and 1.9.1. Tiled results matched a single call on
  every area checked. The link stage cost 4.6 times as much as on 0.2.0.
- **0.6.1** changed how rule 5 breaks near ties. **0.7.0** added rule 3b for sidewalk
  inventories. **0.7.1** batches whole components. On the Den Haag subset, batching
  cut the link stage from 123 s to 54 s wall time (326 to 125 core-seconds) with
  Sedona 1.7.2. The country-scale estimate still uses the 0.6.0 run.

**Default limits.** Spark refuses a road or segment with more than 1,000 distinct pairs
at or above the floor before screening (`max_line_candidates`), a component of more than 200,000
candidates (`max_component_candidates`) or a `halo_m` below 103 m. Rule 5 fails the job
after 600 s on one set of conflicts (`milp_time_limit_s`). None of the limits fired on
the Netherlands rerun.

## 1. Environment

| | Rehearsed with | Notes |
|---|---|---|
| Python | 3.11.15 | The floor; CI's Spark job also runs 3.11 |
| Java | OpenJDK 17 | |
| Spark | pyspark 3.5.10 | Local mode in the rehearsal |
| Sedona | jars `org.apache.sedona:sedona-spark-shaded-3.5_2.12:1.7.2` and `org.datasyslab:geotools-wrapper:1.7.2-28.5`; Python package `apache-sedona==1.7.2` | Only `find_nearby_pairs` needs Sedona's functions. Sedona's jar also decides how `pick_links_by_tile` groups: 1.9's bundles GraphFrames 0.11, which it uses; with 1.7.2's it falls back to its own loop, on classic Spark only, with a warning (engine README, "Sedona and GraphFrames"). Use 1.9.1 for new jobs |
| XGBoost | 3.2.0 | At least the version that saved the model (3.2), same major: loading refuses an older XGBoost or another major |
| numba, llvmlite | 0.68.1, 0.50.0 | Disk cache off (the default) |
| numpy, pandas, pyarrow | 2.4.6, 3.1.2, 26.0.1 | |
| shapely, pyproj, scipy | 2.2.0, 3.7.2, 1.17.1 | |
| rapidfuzz, jellyfish | 3.14.7, 1.3.0 | |

These are crosswalk's `uv.lock` versions for Python 3.11 (`uv export --frozen --no-dev
--python 3.11 --extra spark` lists them); the engine's own floors are in
`engine/pyproject.toml`. Install them on the driver and on every executor. The engine itself
is shipped, not installed (next section). The lock has since moved to Sedona 1.9.1: `uv
export` now lists `apache-sedona==1.9.1` and `graphframes-py==0.11.0`. For the platform's
1.7.2 jars, install `apache-sedona==1.7.2` instead, without `graphframes-py` (its link
stage then uses the engine's own loop, section 3). For the 1.9.1 jars, keep both as the
lock has them.

## 2. Package and ship the engine

The engine is one folder, `engine/crosswalk_engine/`, and carries its model
(`_model/spark_model.json` and `_model/spark_manifest.json`, read with `importlib.resources`).
The rehearsal shipped the zip; the wheel was built but not installed on executors:

```bash
# A zip for addPyFile or --py-files. From a clean checkout of the release you ship:
(cd engine && python - <<'EOF'
import pathlib, zipfile
with zipfile.ZipFile("../crosswalk_engine.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(pathlib.Path("crosswalk_engine").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".nbi", ".nbc"):
            z.write(p, p.as_posix())
EOF
)

# Or a wheel, for a read-only install into the executors' environment:
uv build engine --wheel -o dist/      # dist/crosswalk_engine-0.7.1-py3-none-any.whl
```

```python
spark.sparkContext.addPyFile("crosswalk_engine.zip")   # or spark-submit --py-files
from crosswalk_engine.spark import find_nearby_pairs, score_nearby_pairs, pick_links_by_tile
```

- **Leave numba's disk cache off**: don't set `CROSSWALK_ENGINE_NUMBA_CACHE`. Each Python
  worker compiles the engine's functions once, about 3 s, and keeps them for later tasks
  while `spark.python.worker.reuse` stays true (the default). Nothing is written to disk, so a
  zip, a read-only install and a read-only home all work.
- **Check the copy** with the parity fixtures before the first run (section 6).

### numba on the workers

Every compiled function uses one decorator, `crosswalk_engine._jit.njit`, with numba's disk
cache off by default. Running from a read-only install, with a read-only home, and from a zip
shipped with `addPyFile` or `--py-files` was tested.

Without the cache, each Python process compiles the functions the first time it scores.
Measured on one core (x86_64, Python 3.14, numba 0.68):

| | Cache off | Disk cache, warm |
|---|---|---|
| Importing `crosswalk_engine.scoring` | 0.7 s | 0.7 s |
| First `score_pairs` call, 1 pair | 2.8 s | 0.09 s |
| Further compiling on the first larger batch | 0.3 s | 0.1 s |
| Steady state | 0.48 ms per pair | 0.48 ms per pair |

So the cost is about 3 s per Python worker process, not per task or batch: Spark reuses its
Python workers by default (`spark.python.worker.reuse`), so each executor's workers compile
once and keep the code for later tasks and jobs. With reuse turned off, every task pays it. No
single function dominates: the longest are `compute_heading_consistency_numba` (1.1 s with
`dedupe_coords_numba`, which it calls) and `_get_score_numba` (0.7 s).

- **Opting in:** set `CROSSWALK_ENGINE_NUMBA_CACHE=1` to cache compiled code on disk, for local
  development and CI (crosswalk's test suite does). numba writes to `NUMBA_CACHE_DIR`, else
  next to the code, else to the user's cache folder (`~/.cache/numba`); for a zip it ignores
  `NUMBA_CACHE_DIR`. Where it can write none of them, the engine warns and compiles in memory.
  The variable is read when the engine is imported, so on Spark set it on the executors
  (`spark.executorEnv.CROSSWALK_ENGINE_NUMBA_CACHE`), not only on the driver.
- **Caching changes no result:** features and scores are bit-identical with and without it.

## 3. Spark settings that worked

```python
from sedona.spark import SedonaContext

builder = (
    SedonaContext.builder()
    # Sedona 1.9.1, whose jar bundles GraphFrames 0.11 for pick_links_by_tile. The rehearsal
    # used 1.7.2 (sedona-spark-shaded-3.5_2.12:1.7.2, geotools-wrapper:1.7.2-28.5), with
    # which pick_links_by_tile falls back to its own grouping loop.
    .config("spark.jars.packages",
            "org.apache.sedona:sedona-spark-shaded-3.5_2.12:1.9.1,"
            "org.datasyslab:geotools-wrapper:1.9.1-33.5")
    .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
    .config("spark.kryo.registrator", "org.apache.sedona.core.serde.SedonaKryoRegistrator")
    .config("spark.sql.execution.arrow.maxRecordsPerBatch", "10000")   # Spark's default
    .config("spark.sql.shuffle.partitions", "64")    # the rehearsal's; scale with the cluster
)
spark = SedonaContext.create(builder.getOrCreate())
spark.sparkContext.setCheckpointDir("<durable path>/checkpoints")
```

- **Use an engine with the rehearsal's fix** (this repository's main after it, or a later
  release). Before it, `pick_links_by_tile` ran the driver out of heap in query planning once
  its cross-tile grouping needed about 20 rounds, at 12 million pairs (section 7).
- **Set a checkpoint directory.** `pick_links_by_tile` checkpoints its cross-tile components:
  reliably with a checkpoint directory (its `checkpoint_dir` argument, the context's, or
  `spark.checkpoint.dir`), otherwise on the executors' local disks, where a lost executor
  fails the job. In the rehearsal its own loop ran 24 rounds on the 10 areas (12 million
  pairs) and 15 on the Netherlands (51 million). Since engine 0.5.0 the grouping is
  GraphFrames' connected components with Sedona 1.9's jars, and that loop with 1.7's (table
  above). Since 0.6.0 the components join candidates (rows that rules 0 to 3 keep), not
  links: on Toronto's roads the largest held 2,367 of 70,772 candidates, and candidates were
  3 to 11% of the pairs on six cities. On the Netherlands (0.6.0, 2026-12-13) the 3.2
  million candidates (6.3% of the pairs) formed 2.1 million components. The largest held
  148 candidates. GraphFrames and the loop gave identical output on all 51 million rows;
  GraphFrames took 2% less task time and shuffled 97 GB against the loop's 115 GB.
- **Repartition the pairs before scoring**, to about 50,000 pairs a partition, by road:
  `pairs.repartition(n, "id").sortWithinPartitions("id", "base_id")`. `find_nearby_pairs`
  leaves a few large partitions (the spatial join's), so cores sit idle without it. Keeping a
  road's rows together makes the scored table 40% smaller (its geometry repeats, and parquet
  compresses it), with the same scores and time.
- **Size executors by task slot.** Per slot: one core for the Python worker plus about 0.4
  of a core of JVM work (Arrow conversion, shuffle, GC); `local[4]` used about 5.5 cores.
  Memory per slot: 2.5–4.7 GB of JVM heap, and 3 GB for the Python worker (0.6 GB while
  scoring; up to 2.9 GB on 0.6.0, 2.3 GB on 0.2.0, while picking the links of a dense 5 km
  tile, and the densest tiles decide it). The ten areas ran with 2.5 GB of heap a slot (10 GB, 4 slots): the
  scoring stage's repartition spilled (10 GB in memory, 6 GB to disk) and finished. The
  Netherlands ran with 4.7 GB a slot (14 GB, 3 slots) and its link stage still spilled
  (9.7 GB in memory, 3.5 GB to disk; 10.1 and 3.6 GB on 0.6.0); 2.5 GB a slot wasn't tried
  there.
- **Give the link stage at least as many shuffle partitions as cores.** Engine 0.7.1
  explicitly repartitions by component label using `spark.sql.shuffle.partitions` and
  sorts each partition. Each task decides batches of whole components. Adaptive execution
  can stay on. In the 0.6.0 Netherlands run it merged the older per-component stage into
  six tasks, each taking about 30 minutes. The Den Haag comparison above shows the
  effect of batching.
- **Keep `spark.python.worker.reuse` true** (the default), so each worker compiles once.

## 4. The three stages

Start with the Sedona session from section 3. Set `ROADS` and `SEGMENTS` to input
Parquet paths with unique IDs and WKB LineStrings in longitude, latitude order. Set
`PAIRS`, `SCORED` and `LINKS` to three new output paths. The example decodes WKB into
Sedona geometry. Both inputs need only `id` and `geometry` if the segments are all roads.

Split lines crossing the antimeridian in both tables before pairing. Give each piece a
unique ID and retain the mapping to the original line for downstream joins. The search
does not pair lines on opposite sides of the antimeridian. It can include candidates
farther than `radius_m`, especially at high latitudes.

Supply the following attributes where available.

- **roads** (OSM ways): `id` (the engine casts it to a string), `geometry`, and optionally
  `names` (a string), `class` and `subclass` in Overture's vocabulary (`highway=primary_link`
  is class `primary`, subclass `link`; `highway=road` is `unknown`), `oneway` (`"forward"`,
  `"backward"` or null, relative to the way's direction: convert OSM's `yes` and `-1`
  first), and the tags `bridge`, `tunnel` and `layer` as they are, with
  `physical_domains = "bridge,tunnel,layer"`. OSM ways declare all three domains; leave
  `physical_domains` empty for any other source.
- **segments** (Overture transportation): `id`, `geometry`, `names` (the struct as it is),
  `class`, `subclass`, `subtype` (pass rail and water too: the engine drops them),
  `road_flags`, `level_rules`, and optionally `oneway`.

```python
from importlib.resources import files
from pyspark.sql import functions as F
from crosswalk_engine.spark import find_nearby_pairs, pick_links_by_tile, score_nearby_pairs

def lines(path):
    return spark.read.parquet(path).withColumn("geometry", F.expr("ST_GeomFromWKB(geometry)"))

# 1. Find candidate pairs. The search may include segments beyond radius_m.
#    Also refuses a repeated id in either table (one Spark job over each).
pairs = find_nearby_pairs(lines(ROADS), lines(SEGMENTS), radius_m=50.0)
pairs.write.parquet(PAIRS)

# 2. Scores, one pandas batch at a time on the workers.
pairs = spark.read.parquet(PAIRS)
n, slots = pairs.count(), spark.sparkContext.defaultParallelism
pairs = pairs.repartition(max(4 * slots, -(-n // 50_000)), "id").sortWithinPartitions("id", "base_id")
model = files("crosswalk_engine") / "_model"
optional = ("class", "base_class", "oneway", "base_oneway")
keep = ["geometry", "base_geometry"] + [c for c in optional if c in pairs.columns]
scored = score_nearby_pairs(
    pairs,
    (model / "spark_model.json").read_text(),
    (model / "spark_manifest.json").read_text(),
    pass_through=keep,
)
scored.write.parquet(SCORED)

# 3. Screen every scored pair by tile, then decide competing links across tiles.
decisions = pick_links_by_tile(
    spark.read.parquet(SCORED), network_kind="roads", min_probability=0.5, keep_dropped=True
)
decisions.write.parquet(LINKS)
decisions = spark.read.parquet(LINKS)
links = decisions.where(F.col("drop_reason").isNull())
```

`LINKS` holds the audit table, including rejected pairs. Use the filtered `links` for
attribute joins. For a physical sidewalk inventory set `network_kind="sidewalks"` and
supply the segment class so rule 3b can identify streets. An unknown class can pass.

Keep an absent `oneway` column absent. Adding it with nulls declares two-way travel
for rule 4 and can allow a second carriageway link. Normalize implicit one-ways too,
including roundabouts. [The engine README](../engine/README.md#picking-links) describes
the direction conventions.

Write each stage out before the next. They have very different shapes (a spatial join, a
CPU-bound Python map, many small shuffles), and a failure then costs one stage.
`research/scale_rehearsal_2026-12/rehearse.py` is this, with the measurements;
`prepare_inputs.py` builds the two input tables from an OSM extract and an Overture release.

**Don't threshold `probability` alone.** Score rows carry `physical_conflict` (since engine 0.3.0):
the road declares bridge, tunnel or layer, and the two lines disagree on it over more than
half of their overlap (a viaduct over a street, a passage under a sidewalk). Such a pair can
score high. `pick_links` never links it by default (rule 0, `drop_reason =
"physical_conflict"`; `allow_physical_conflict=True` opts out). If you apply your own cutoff
to the scores, apply the flag too, and keep the column when you pass the scores on.

**The floor is policy.** The rehearsal used 0.5. The probability is one global calibration,
so set your floor from your own labelled sample (engine README, "The model").

**The radius is the main cost lever.** Cost is per pair, and nearly every pair is far from a
match (about 92% score under 0.05). On the Swiss area, 25 m instead of 50 m gave 34% fewer
pairs and exactly the same links and groups. That is one area: check it on yours before
relying on it.

## 5. Expected numbers

Measured on one shared 8-thread machine (Intel Core Ultra 7 265K) in Spark local mode, on
Overture 2026-07-22.0 and the OSM planet of 2026-07-06, radius 50 m, floor 0.5. *Task time*
is Spark's summed task time: the core-seconds a cluster pays, steadier than the wall clock
of a busy machine.

| | Small: one area | Medium: 10 areas | Large: the Netherlands |
|---|---|---|---|
| OSM roads | 33,978 | 678,218 | 2,734,185 |
| Overture segments (road) | 29,358 (28,432) | 798,635 (785,693) | 2,667,758 (2,649,010) |
| Candidate pairs | 371,331 | 12,195,592 | 51,466,850 |
| Pairs per road | 10.9 | 18.0 (8.8–24.8 by area) | 18.8 |
| Spark | `local[4]`, 8 GB driver | `local[4]`, 10 GB | `local[3]`, 14 GB |
| Engine | 0.2.0 | 0.2.0 | 0.2.0 (0.6.0 below) |
| Pairs: wall / task time | 13–18 s / – | 55 s / 146 s | 291 s / 604 s |
| Scores: wall / task time | 67–69 s / 257 s | 1,455 s / 5,793 s | 7,556 s / 22,619 s |
| Links: wall / task time | 20–24 s / 47–53 s | 331 s / 1,234 s | 1,428 s / 4,146 s |
| Peak JVM / largest Python worker | 5.0 / 0.7 GB | 11.3 / 1.6 GB | 15.9 / 2.3 GB |
| Shuffle written: scores / links | 0.25 / 1.3 GB | 4.8 / 28.8 GB | 10.4 / 89.4 GB |
| Unscored rows | 0 | 0 | 0 |
| Pairs scoring ≥ 0.5 | – | 901,673 (7.4%) | 3,245,551 (6.3%) |
| Links | 36,003 | 889,217 | 3,134,326 |
| Roads with a link | 33,975 (99.99%) | 678,202 (99.998%) | 2,733,703 (99.98%) |
| Groups | 25,872 | 564,582 | 2,159,666 |
| `conflict` drops | 518 (0.14%) | 11,830 (0.10%) | 102,840 (0.20%) |

**The Netherlands on 0.6.0** (2026-12-13, main at `59c2fd54`, the same inputs and settings,
[`research/scale_rehearsal_2026-12-13/`](../research/scale_rehearsal_2026-12-13/README.md)): pairs 279 s wall, 597 s task time; scores 7,509 s and
22,463 s; links 6,928 s and 19,286 s on Sedona 1.7.2's loop, 6,805 s and 18,973 s with
GraphFrames (Sedona 1.9.1). Link-stage shuffle 115 GB (loop) or 97 GB (GraphFrames); peak
JVM 15.5–17.0 GB, largest Python worker 2.9 GB, spill 10.1 GB in memory and 3.6 GB to
disk. 3,134,339 links, 2,160,215 groups, 2,733,690 roads linked, 0 unscored rows,
`conflict` 104,963 and `physical_conflict` 111,481 drops. No failure.

Per million pairs, in task time on the medium and large stages: **12 s to find them, 440–480 s to score them, 80–100 s to
pick the links** on 0.2.0, about 0.55 ms a pair in all (the small stage's fixed costs, such as each worker's 3 s of
compiling, make it 0.9 ms). **On 0.6.0, picking the links takes about 370 s per million
pairs** (the Netherlands), so about 0.82 ms a pair in all. Half of the link stage is deciding
rules 4 to 6 one component at a time, about 4.8 ms a component, mostly the cost of each
call. Scoring is 53% of the cost on 0.6.0 (80% on 0.2.0) and scales
linearly; nearly all of it is the per-pair geometry features (`pair_features`, 98% of a
worker's time when profiled). The probability is bimodal: about 92% of pairs score under 0.05,
about 6% over 0.95. Output on disk, per pair: 50 B of pairs, 180 B of scores (repartitioned
by road; 330 B without), 180 B of links with `keep_dropped`.

The small and medium stages were rerun on engine 0.2.0 after #544; the Netherlands ran
0.2.0 too. #544's batched alignment cut scoring by a quarter (task time 257 s against
345–356 s before it, on the small area). Engine 0.3.0 wasn't timed separately; it adds the
`physical_conflict` drop: on the small area 2,288 pairs (0.6%), 13 of them scoring 0.5
or more.

## 6. Checking the output

**Versions on every row.** Every scored and link row carries `engine_version`,
`model_version` and `feature_version`, unscored rows too. One run has exactly one
combination; a second means two engine copies on the cluster:

```python
decisions.select("engine_version", "model_version", "feature_version").distinct().show()
# 0.7.1 | 2adb6e1650cc | 2026-12-10.3   (this release)
```

**Parity fixtures.** `engine/examples/scored_pairs.json` (258 made-up pairs with the expected
probability, raw score, overlap, `physical_conflict` and versions) and
`engine/examples/picked_links.json` (three areas with the links `pick_links` picks). Check the
copy you deploy, on the driver and inside a Spark task:

```bash
PYTHONPATH=crosswalk_engine.zip python engine/scripts/check_parity.py \
    engine/examples --spark --engine-zip crosswalk_engine.zip
# driver: scored_pairs: OK
# driver: picked_links: OK
# worker: scored_pairs: OK
# 258 pairs
```

It needs only the engine and its dependencies, not crosswalk's test suite: run it in CI on
the artifact you deploy, and after any dependency upgrade. A difference beyond 1e-6 means a
different engine, model or dependency.

The script is in the engine folder (`scripts/`), so a copy of the folder carries it. It
imports only `crosswalk_engine`, numpy, pandas and shapely, plus pyspark with `--spark`, and
the engine's tests run it (`engine/tests/test_parity_script.py`). It takes the `examples/` folder as its argument and reads nothing
else. In local mode the Spark task shares the driver's environment; pass `--master` to check
a cluster's executors.

**Sanity checks on a run** (expected values in section 5):

- scored rows equal pair rows. With `keep_dropped=True`, compare the row count of
  `decisions` to the scored count before filtering to `links`. They should match.
- unscored rows (`probability` null) are near zero on real data, and each has a cause from
  section 7;
- nearly every road with a candidate has a link (Overture is built from OSM);
- in `decisions`, `drop_reason` is mostly `below_floor`; `physical_conflict` was 0.6% of rows on the one
  area run on 0.3.0, and `conflict` 0.1–0.2%;
- the same inputs give the same output, row for row (checked on two runs: pairs, scores,
  links, groups and components);
- on an area small enough for one call, `pick_links_by_tile` equals `links.pick_links`
  (checked: the `drop_reason` and `group` of all 371,331 rows of the small stage).
  `check_small.py` runs both checks, and compares a sample of Spark scores with pandas
  `score_pairs` (identical). On engine 0.6.0 the check was repeated on 13 areas cut from the
  Netherlands (9.0 million pairs): Spark's tiles equal one call on every row. The country's
  own output equals one call on the 5.8 million rows that lie wholly inside those areas'
  cores. `research/scale_rehearsal_2026-12-13/check_tiled.py` makes both comparisons on
  cuts of a large run's output.

## 7. Failure modes

Bad rows were put next to good ones, in pandas (`score_pairs`, `pick_links`) and through the
whole Spark pipeline (`failure_modes.py`). Each gives an error naming the problem, an unscored row,
or no pair; none links silently. Two still fail the whole Spark job: truncated WKB (in
Sedona, before the engine) and a line too long to project (under "Other limits"). A road
with a NaN coordinate failed it too, before the rehearsal's fix.

| Bad input | `score_pairs` / `pick_links` | Spark pipeline |
|---|---|---|
| Null geometry, empty line | unscored row / `unusable` | not paired (no row) |
| NaN coordinate, all-NaN line | unscored row / `no_probability` (`unusable` if given a probability) | road: not paired (it failed the job; fixed). Segment with one NaN: unscored row, `no_probability`; all-NaN: not paired |
| Infinite coordinate, zero-length line | unscored row / `no_probability` | road with an infinite coordinate: not paired (it paired across its latitude band; fixed). Segment: unscored row, `no_probability`. Zero-length: unscored row, `no_probability` |
| Multi-part line, point, polygon | unscored row / `unusable` | unscored row, `unusable` |
| Self-crossing line | scored (a valid line) | scored |
| Truncated WKB | unscored row / `unusable` | `ST_GeomFromWKB` fails the job with a JTS `ParseException`, before the engine sees it: validate WKB where you build the geometry column |
| Coordinates in metres, latitude over 90 | `ValueError: coordinates must be longitude and latitude in degrees` | **not checked**: the line finds no candidate, so it has no row. Check both tables' CRS first |
| WKT text | `ValueError: geometry must hold WKB bytes or hex` | can't happen (Sedona geometry in) |
| An id with two lines | `ValueError: pairs give the id ... two different lines` | `ValueError: roads give the id ... to more than one row`, from `find_nearby_pairs` |
| Rail, water or other non-road segment | unscored row / `unusable` | not paired |

Unscored rows keep their ids and all three versions. The rehearsal fixed two job failures, one from
size and one from bad input, and a cost problem:

- **Link picking ran the driver out of memory** (`java.lang.OutOfMemoryError: Java heap
  space` in Spark's `SizeInBytesOnlyStatsPlanVisitor`, at 12 million pairs). Spark gives a
  checkpoint the size estimate of the plan it came from, and an inner join multiplies its
  sides' estimates, so through the grouping loop's self-joins the estimate squared every
  round. Each checkpoint was then rebuilt without it. Since engine 0.5.0 GraphFrames runs
  the grouping with Sedona 1.9; the loop, with that fix, is the fallback for 1.7.
- **A road with a NaN coordinate failed the whole job** ("Points of LinearRing do not form a
  closed linestring", building its search box). It is now left unpaired, like a road without
  a geometry.
- **A road with an infinite coordinate** got a search box spanning the globe east to west,
  and was paired with every segment in its latitude band (each pair unscored). It is now
  left unpaired too.

Other limits:

- **A line reaching more than 1,000 km east or west of its pair's UTM zone** (the zone of
  the pair's road's first point) can't be measured for link picking: the task raises "road
  (or segment) ... reaches ... km east or west of the central meridian of UTM zone ...",
  which fails the job. The widest Overture road segments of 2026-07-22.0 (540–600 km across,
  in Antarctica and Australia) passed. OSM ways can be longer than segments: split any way
  over 1,000 km before the run.
- **A long road widens its tile's task**, which must hold every pair of every road near it.
  The slowest link-picking tasks are where memory runs out first.

## 8. Planet estimate

The planet is 263.0 million OSM highway ways (2026-07-06) and 346.6 million Overture road
segments (2026-07-22.0, plus 2.0 million rail and 29,000 water). Cost is per pair, so the
estimate is pairs per road times the cost of a pair:

| | Low | Central | High |
|---|---|---|---|
| Pairs per road | 10 | 15 | 20 |
| Candidate pairs | 2.6 billion | 3.9 billion | 5.3 billion |
| Task time per pair | 0.82 ms | 0.85 ms | 0.88 ms |
| Task time | 590 core-hours | 920 core-hours | 1,300 core-hours |
| With JVM work (×1.4 a slot) | 830 | 1,290 | 1,810 core-hours |
| Shuffle written, link stage (GraphFrames) | 4.9 TB | 8.6 TB | 13.7 TB |
| Shuffle written, link stage (Sedona 1.7's loop) | 5.8 TB | 10.2 TB | 16.3 TB |
| Shuffle written, scoring | 0.5 TB | 1.2 TB | 2.1 TB |
| Output: pairs + scores + links | 1.1 TB | 1.6 TB | 2.2 TB |

- **Pairs per road** ranged from 8.8 to 24.8 over the ten areas, 18.8 on the Netherlands
  and 9.8 in the rural eastern US (one of the ten). Dense areas hold most of the world's roads, so the central
  value could be closer to 18 than 15; the range covers both.
- **Per-pair time** is from cores of a fast desktop CPU. Cloud vCPUs are often hyperthreads
  and can be 1.5–2 times slower a pair, so budget **roughly 1,200–3,600 vCPU-hours** and
  expect about 1,900 (engine 0.6.0; on 0.2.0 it was 800–2,500, central 1,300). The
  per-pair time is 0.2.0's for finding and scoring, and adds the Netherlands' 0.29 ms of
  extra link-stage time on 0.6.0 to each column. On 500 vCPUs that is 2.5–7 hours of
  computing. The link stage's grouping rounds and its components stage (section 3) run one
  after another and add to the wall time. The estimate predates the batching change in
  0.7.1. Its speedup on Den Haag has yet to be measured at country scale.
- **The link stage's shuffle is the planet's real constraint**, not its CPU: 1.7–2.4 KB of
  shuffle a pair on 0.2.0 (the tiles carry every pair's two geometries, and each grouping
  round shuffles again), against 0.2–0.4 KB while scoring. On 0.6.0 the Netherlands'
  shuffle grew 9% with GraphFrames and 29% with Sedona 1.7's loop. The table scales the
  whole range by those factors; the ten areas weren't rerun. Read them as central
  estimates with a risk upward. The growth rises with size: on a 1.5-million-pair cut of
  the Netherlands the shuffle didn't grow and the link stage cost 0.19 ms a pair more,
  against 0.29 ms on the country. A planet run's longer chains may take the loop from 15
  rounds to 20–30, each one more shuffle. Give the executors local disk
  for it, and expect spill: the Netherlands spilled 9.7 GB in memory and 3.5 GB to disk on
  3 slots (10.1 and 3.6 GB on 0.6.0).
- **Grouping rounds** were 15–24 here; a planet run has longer chains of linked lines (long
  motorways cross many tiles), so expect 20–30.
- **Memory** does not grow with the area: it is per task. Plan 4–5 GB of heap and 3 GB
  of Python memory a slot: that covered the densest 5 km tiles seen (the Rhine-Ruhr, the
  Netherlands) with some spill. A denser city may need more, and fails in the link stage
  first.
- **Not covered:** the cluster's own overhead (scheduling, object storage reads and writes,
  executor loss), reading the inputs from the release, and the planet's extreme areas
  (Tokyo, Jakarta, Lagos). Run one dense metropolitan area before the planet.
- **The radius is the lever** (section 4): 25 m gave 34% fewer pairs and the same links on
  one area. Checked on more areas, it would take a third off everything above.
