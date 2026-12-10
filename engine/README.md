# crosswalk_engine

Decides whether a road is the same as an Overture segment, and where the two overlap, and
then which pairs to link.

Each score depends only on the two roads in the pair. There is no road network, spatial
index or file access, so pairs can be split across Spark workers in any way. Scoring a pair
takes about 1 ms on one core.

```python
import json
from pathlib import Path

from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

model = MatchModel.load(
    Path("spark_model.json").read_bytes(), json.loads(Path("spark_manifest.json").read_text())
)
score_pairs(pairs, model)  # pairs is a pandas table with one row per pair
```

| id | base_id | probability | start | end | base_start | base_end | is_reversed |
|---|---|---|---|---|---|---|---|
| road-1 | segment-7 | 0.98 | 0.0 | 1.0 | 0.0 | 0.5 | true |

`scoring.py` describes every input and output column. For Spark, `spark.find_nearby_pairs`
and `spark.score_nearby_pairs` do the same from a table of roads and one of segments.
`find_nearby_pairs` pairs every segment within the radius of a road, and some up to about
twice as far, but a long diagonal road isn't paired with everything in its bounding box. `links.pick_links` then
picks which pairs become links (below).

Things to know:

- **Geometry is WKB in longitude and latitude**, as bytes or hex. WKT text or shapely
  objects raise an error. Each pair is projected to metres in the segment's UTM zone. The
  functions below `score_pairs` expect metres.
- **Segments must be roads.** The model knows Overture road segments only, and a tram line or
  ferry ramp can line up with a street exactly. Pass the segment's Overture subtype
  (`base_subtype` in pairs, `subtype` in a table of segments) and every segment whose subtype
  is given and isn't `road` is dropped: it is never scored (its row comes back empty), paired
  or linked. Without the column, pass road segments only.
- **Names** can be plain strings or Overture `names` structs. With structs, the most alike
  pair of names is compared.
- **Pairs that can't be compared** (a missing, broken, empty, zero-length or multi-part line)
  keep their row, with every value missing. Coordinates that aren't in degrees raise an error.
- **Results can differ slightly between machines.** Where an overlap ends is sometimes a close
  call, and rounding in the last digit can tip it. About 3% of real pairs change by more than
  0.001 in probability, and 1 in 1,000 cross 0.5.
- **Bridges, tunnels and levels** are optional inputs (below). Without them the scores are
  what they would be for a road with no physical tags at all.
- **The model must match the code.** Loading fails if the model expects other features, was
  trained on another feature version, or was saved by a newer XGBoost.

## Bridges, tunnels and levels

A road on a bridge and the street under it line up in plan. Four features compare them over
the stretch where the two lines overlap: `bridge_fraction_delta`, `tunnel_fraction_delta`,
`vertical_nonzero_fraction_delta` and `vertical_sign_delta` (the share of the aligned stretch
where one side is on a bridge, in a tunnel, off level 0, or on the other side of level 0, and
the other isn't). The inputs, all optional:

| Column | Side | What |
|---|---|---|
| `base_road_flags`, `base_level_rules` | segment | Overture's `road_flags` and `level_rules` as they are, with their `between` ranges. Earlier rules win where ranges overlap; a stretch no rule covers has no flag and level 0 |
| `bridge`, `tunnel`, `layer` | road | Tags that hold for the whole road: `bridge`/`tunnel` any value but `no`, `layer` an integer (OSM's tags, for example) |
| `physical_domains` | road | Which of `bridge`, `tunnel`, `layer` the road's source records, as a list or a comma-separated string |

**A feature is computed only where the road declares its domain.** `physical_domains` says
the source records that domain, so a missing tag means "not a bridge". Without the
declaration a missing tag means "unknown", and the feature stays missing: a city's road
table that never records bridges must not look like ground level everywhere. `layer`
declares the two level features. Without Overture's columns too, all four are missing.

**Declare domains for OSM ways only** (decided 2026-12-10). The model learned the four
features from OSM pairs. Given to city road tables that do record bridges or levels, they
cost recall through their mere presence: with values for Helsinki, Utah and Sydney, missed
matches there rose from 44 to 85, and 40 of the 43 newly missed pairs had all four deltas at
exactly 0. Without them, across the cities, the model made 241 wrong matches and missed 303
(F1 0.8862), against 219 and 315 with them. So leave `physical_domains` empty for any road
that isn't an OSM way, even where its source records the domain.

Things to know:

- **Ranges are clipped to the alignment.** A segment whose bridge covers 116–134 m of 250 m
  is on a bridge only where the road overlaps that part. The road's tags cover the whole
  road; a road whose tags change along its length should be split first.
- **Relations aren't supported.** A target that is a chain of members, each with its own
  tags, can't be described by one set of whole-road tags.
- **Values are missing** where the two lines have no aligned stretch.
- In Spark, give the road table `bridge`, `tunnel`, `layer` and `physical_domains` columns
  and the segment table `road_flags` and `level_rules`; `find_nearby_pairs` carries them
  along. Struct values may arrive as dicts or as Spark `Row`s.

## Picking links

Scoring judges each pair on its own. `pick_links` decides which pairs become links, so that
each stretch of road gets its best segment:

```python
from crosswalk_engine.links import pick_links

links = pick_links(scored, min_probability=0.5)  # the chosen rows, with their group
```

`scored` is the scoring table with `score_pairs`'s columns filled in, and optionally
`oneway` and `base_oneway`: `"forward"` or `"backward"` where a line is one-way along the
overlap, anything else where it runs both ways. Without an `oneway` column a road isn't known
to run both ways, so it never links to two carriageways (rule 4). OSM's raw `yes` or `-1`
mean both ways here: convert them first. In Spark, give either table an `oneway` column and
`find_nearby_pairs` carries it along (as `oneway` and `base_oneway`).
Links that share a line form a group: `group` is its id (a hash of its ids, stable across
runs) and `component` numbers the groups of the call, which tells them apart even if two
hashes collide. The rules, in plain words:

1. Each pair counts once, if its probability reaches the floor and it isn't a sliver
   (a road end that only touches another road in a junction).
2. An overlap that exists only because the two networks draw the same junction a few
   metres apart isn't a link.
3. A street that has a road segment doesn't also get the sidewalk beside it.
4. Each stretch of a road gets one segment, except that a two-way centreline may link to
   both one-way carriageways of a divided road, when each is at least 2 m to its side. A
   road drawn on one carriageway is a few decimetres off it, which says nothing about its
   side. Several parallel roads may link to one segment.
5. Where segments compete, the set with the most aligned metres times probability (above the
   floor) wins, solved exactly.
6. A piece under 10 m gives way to a longer link on the same stretch of a segment.

Things to know:

- **The floor is your policy.** Crosswalk uses 0.5 with its 83-feature model. The
  engine model's probabilities aren't on the same scale, so set the floor from your own
  labels.
- **It needs every candidate of an area at once**, because the rules compare pairs that share
  a line or a junction. In Spark, group the scored pairs by area or tile and run it with
  `applyInPandas`, not per pair. Links near a tile's edge can differ from a run over the whole
  area.
- **One projection per call.** The lines are projected to the UTM zone of the area's middle,
  because the junction rules compare ends of different lines. UTM stretches lengths away from
  its central meridian (0.27% at 500 km, 1.2% at 1,000 km), so an area reaching more than
  1,000 km east or west of it is refused: split it into tiles.
- **Pass whole networks if you can.** Junctions are found among the lines in the table, so
  pass every candidate, not only the likely ones. A street with no candidate is missing from
  the junctions; mostly that means rule 2 drops fewer shifted junctions and keeps more
  doubtful links. `pick_links(scored, roads=..., segments=...)` takes every line of each
  network (`id`, `geometry` as WKB, optional `class`; without it, the pairs' classes) and
  projects them with the pairs. With lines already in metres, `pick_links_in_metres` takes
  the networks directly.
- **One line per id.** `pick_links` refuses an id that comes with two different lines (a way
  split into pieces that keep its id, say), within the pairs, within a network or between
  the two, because the overlap fractions would refer to either. It also refuses networks
  that hold none of the pairs' ids, which is what ids of another type look like:
  `find_nearby_pairs` casts ids to strings, so a network with integer ids never matches.

| Module | What it does |
|---|---|
| `scoring` | The entry point: a table of pairs in, probabilities and overlaps out |
| `links` | Picks links among scored pairs of one area |
| `spark` | Optional: finds nearby pairs with Sedona, and scores them on the workers |
| `model` | Loads the model and calibrates its scores |
| `projection` | Longitude and latitude to metres, per pair or per area |
| `features` | Aligned pairs to a feature matrix |
| `contract` | The feature names in model order (34 pair-local and 4 physical), the feature version, and the segment subtype it takes |
| `physical` | The bridge, tunnel and level features |
| `alignment` | Finds the overlap between two lines |
| `geometry`, `names`, `road_classes` | The features themselves |
| `kernels` | Compiled helpers |

## Copying it elsewhere

Copy `crosswalk_engine/`, the two model files from `src/crosswalk/_model/`
(`spark_model.json` and `spark_manifest.json`), and the two files in `examples/`.

The examples are 261 made-up pairs with the expected output, features and raw score. They
cover reversed, partial, curved and very short roads, the far north, the antimeridian,
unusable input, and bridge and level inputs with and without each declared domain. `tests/engine/test_examples.py` shows how to check against them.

numba caches the compiled functions next to the code or, failing that, in the user's cache
folder. Where neither can be written (a read-only install on a worker whose home is
read-only too), importing the engine fails with `cannot cache function ...: no locator
available`. Set `NUMBA_CACHE_DIR` to a writable folder, such as one under `/tmp`.

`examples/picked_links.json` has three made-up areas (mid-latitude, far north, across the
antimeridian) of scored pairs with the links `pick_links` picks, checked by
`tests/engine/test_link_examples.py`.

## For whoever inherits this

**What `probability` is.** The model's raw score passed through one isotonic map (the
`calibration` knots in `spark_manifest.json`), fitted on out-of-fold scores of all human
labels. `score_pairs` always applies it; the manifest's `calibration.applied: false` only
says the booster's own output is uncalibrated. It is one global map. The 2026-12-06 ablation
found that a global isotonic map barely helps when whole datasets are held out
(leave-one-dataset-out), and that the best per-city thresholds ranged from 0.05 to 0.92
(`docs/ROADMAP.md`, evidence). Treat any cutoff as yours to set from your
own labels (roadmap 2.7 plans a per-city threshold from about 50 labelled pairs).

**What the model was trained on** (since 2026-12-10). 4,985 human-labelled pairs from 34
datasets (road, sidewalk, cycleway and trail layers from 6 continents) against Overture
segments, plus 43,779 automatic OSM pairs from 17 areas that weigh as much as the human rows
together: crosswalk's 1,264 OSM-drift examples and 42,515 pairs of the December 2026
physical-feature study (`labels/auto/osm_physical`). The OSM rows declare bridge, tunnel and
layer; their physical values are hidden on half of them, so the model also learns to judge
a pair without them. Human (city) rows have no physical values. The calibration map is fitted on human rows only. No OSM row within 10 km
of a canary case or 50 km of a holdout city is trained on. Feature version `2026-12-10.1`,
features computed from the pinned snapshot S1 (Overture release 2026-11-18.0). Details:
`docs/SPARK_MODEL_CARD.md`.

**How to retrain** (from a crosswalk checkout; reshipping needs the repo owner's approval):

1. Only after a feature change: recompute the label features. The committed
   `labels/features/` are already at the current `FEATURE_VERSION`, so a retrain on the same
   labels can skip this. Recomputing needs the snapshot's data in `data/snapshots/S1`, which
   isn't in git, and `data fetch` can't rebuild it: it always fetches the latest Overture
   release, and S1 is 2026-11-18.0. `scripts/fetch_snapshot.py S1` downloads it from the
   public bucket (`docs/DEVELOPMENT.md`, "Where snapshots are kept"), but 3 city files are
   withheld for licence reasons and the snapshot isn't usable until they're put back. Without
   them, move the labels to a new snapshot instead
   (`docs/DEVELOPMENT.md`, "Each new Overture release": `snapshot build`, `snapshot migrate`,
   `backfill --snapshot`).
2. `crosswalk export-spark-model --ship`: refits on all labels and the OSM rows, writes `spark_model.json` and
   `spark_manifest.json` into `src/crosswalk/_model/`, and regenerates the model card's
   metrics. It refuses a tree with tracked changes.
3. `uv run python scripts/build_engine_examples.py`, so `examples/scored_pairs.json` matches
   the new model. `scripts/build_engine_link_examples.py` doesn't read the model; rerun it
   after a change to `links.py`.

**Versions.**

| | Requirement | Where |
|---|---|---|
| Python | 3.11 or newer; CI runs the Spark tests on 3.11 | `pyproject.toml` |
| Spark | 3.5 (`pyspark>=3.5,<4` here, `<3.6` in crosswalk) | `spark` extra |
| XGBoost | `>=3.2,<4` here; crosswalk caps it at `<3.3` to match the platform's 3.2 | `pyproject.toml` |
| Sedona | `>=1.9` here; crosswalk allows 1.7–1.9 and CI tests 1.9.0 | `spark` extra |

Overture's transportation jobs run Sedona 1.7.2. `crosswalk_engine.spark` has not been tested
with it.

**What loading checks.** `MatchModel.load` refuses a model whose feature names differ from
`contract.MODEL_FEATURE_NAMES`, whose manifest `feature_version` differs from
`contract.FEATURE_VERSION`, or that was saved by a newer XGBoost (or another major version).

## Rules for changes

- Import only within this package (with relative imports) and from the dependencies in
  `pyproject.toml`, never from `crosswalk`. The folder must work when copied elsewhere.
- After changing a compiled function in `kernels.py` or `alignment.py`, delete crosswalk's
  numba cache (`find src engine -name '*.nb[ic]' -delete`). Compiled code in `src` that calls
  it isn't rebuilt by itself.
- Crosswalk trains on these same functions. A change to any feature value needs a
  `FEATURE_VERSION` bump (crosswalk's and `contract.FEATURE_VERSION`, kept equal by a test)
  and a retrained model.
- After a feature change or a new Spark model, run `scripts/build_engine_examples.py`.
- Crosswalk's canary cases (`tests/critical/`) fail on any change in the engine's answers.
  Accept a change in `known_failures.toml`, as their README says. Never tune the engine on
  them.
- After changing a rule in `links.py`, run `scripts/build_engine_link_examples.py`. The
  lab's interval assignment calls `links.py` too, and needs no retrain.
