# Using crosswalk's links: what they promise

For anyone who builds on crosswalk's output: carrying speed limits, city attributes or other
data onto Overture segments, or the reverse. It says which table is the output, what one link
promises and what it doesn't, and how accurate links are. The column-by-column reference is in
[`engine/README.md`](../engine/README.md) and the docstrings of `crosswalk_engine.scoring` and
`crosswalk_engine.links`.

## The links are `pick_links` output

The links are the rows that `crosswalk_engine.links.pick_links` (or
`spark.pick_links_by_tile`, which gives the same rows over a large area) returns. Since
engine 0.6.0 the rules that compare candidates run over every tile's candidates together, a
tile gets every road and segment within its halo, classes are resolved over all pairs, and
each pair is measured in its road's UTM zone, the same in every call. The same rows rest
on conditions, not a proof; where one fails, rows can differ:

- `halo_m` must be at least twice the radius pairs were found within (not checked);
- a line's edges must lie within 2,000 km of the central meridian of the zones measuring
  it, for its placement box to hold them as projected;
- a junction must depend only on lines within 0.6 m of it, as the engine finds them.

Rows of one pair tied on probability and on everything rule 1 reads give the same links in
both, but which of them is kept follows the input order. On six cities no row differed
(engine README, "Large areas, by tile"). With
`keep_dropped=True` the output has every candidate; the links are the rows whose `drop_reason`
is missing.

**Raw pair scores are not links.** `score_pairs` judges each pair on its own. Thresholding its
`probability` gives a table that can:

- link one stretch of a road to two segments;
- keep slivers, where a road end only touches another road at a junction;
- keep overlaps that exist only because the two networks draw a junction a few metres apart;
- link a sidewalk as well as the street beside it, or a footway in place of a street;
- link stacked ways (a bridge over the road it crosses), unless you also drop rows whose
  `physical_conflict` is true.

`pick_links` applies those rules (engine README, "Picking links"). If you can't run it, say so
to your own consumers: your table is pair scores, not links.

## Three output shapes

Crosswalk writes links in three shapes. They describe the same idea with different column
names, and the lab's with a different model:

| | Engine links (`pick_links`) | Lab bridge table (`crosswalk stitch`, published bridges) | `engine_stitch` (evaluation only) |
|---|---|---|---|
| Model | The 38-feature engine model (v1.0) | The lab's 83-feature model | The 38-feature engine model |
| Link picking | `pick_links` | The lab's grouping optimizer (by default) | `pick_links` |
| Your road's id | `id` | `local_id` | `target_id` |
| Overture segment id | `base_id` | `gers_id` | `ref_id` |
| Score | `probability` | `confidence` | `confidence` (= `probability`) |
| Overlap on your road | `start`, `end` | `local_start_frac`, `local_end_frac` | only in `groups.json` |
| Overlap on the segment | `base_start`, `base_end` | `gers_start_frac`, `gers_end_frac` | only in `groups.json` |
| Direction | `is_reversed` | none | none |
| Group | `group`, `component` | in the `*_groups.json` sidecar | in `groups.json` |
| Versions | `engine_version`, `model_version`, `feature_version` on every row | `pipeline_version` on every row (crosswalk's version and the model's hash; `0.1.0` in older bridges), and the release's `manifest.json` | none |

- The **engine links** are what a platform pipeline gets, and what this page describes.
- The **lab bridge table** is what `crosswalk stitch` writes and what the published bridge
  tables are ([join-city-data.md](examples/join-city-data.md) has its schema). Its
  `confidence` comes from another model and isn't on the same scale as `probability`.
- **`engine_stitch`** (`src/crosswalk/evaluation/engine_stitch.py`) converts engine links into
  the lab's shape so the stitch gate can score them. It isn't a product.

## What one link promises

- **The same physical way over the stated stretch.** The road from `start` to `end` and the
  segment from `base_start` to `base_end` (fractions of each line's length, each in its own
  direction) are the same traveled way. Outside that stretch the link says nothing.
- **Links are many to many.** A road can link to several segments, each over its own stretch.
  Several parallel roads may link to one segment (engine README, rule 4).
- **A two-way centreline can link to both carriageways** of a divided road, when each
  carriageway is at least 2 m to its side and the one-way columns say so. So one road can give
  two segments its attributes, and one segment can receive attributes from two roads. Decide
  how to combine them (take one, average, keep both) for your use.
- **`is_reversed` matters for directional attributes.** When it's true the two lines run in
  opposite directions, and `start` lies beside `base_end`. Flip one-way direction, per-direction
  speed limits and side-of-street values before copying them.
- **One row per pair.** `pick_links` keeps at most one row for each (`id`, `base_id`).
- **A foot or cycle way isn't a street's link where the street has its road** (rule 3b,
  since engine 0.7.0). You declare what your network holds with `network_kind`, and the
  promise depends on it:
  - `roads` (the default) or `mixed`: a street (or a line of unknown class) never links to
    an Overture sidewalk or crossing (`subclass` `sidewalk`, `crosswalk` or
    `cycle_crossing`, whatever the segment's class), nor to a foot or cycle way where an Overture road runs alongside the
    street over at least half its stretch (within 8 m, parallel). Where Overture has only the
    footway, or its road ends and a footway carries the street on in line, the link can
    stand;
  - `sidewalks`: a line of a sidewalk inventory never links to a street, only to foot and
    cycle ways and segments of unknown class;
  - `routes`: no such rule; the model and the other rules decide. The labelling rule is that
    a route line matches what it is drawn on (the road where it is drawn on the road, even
    with a footway alongside), but the engine doesn't enforce it: where the footway scores
    higher than the road, a route line can still link to the footway.

  Declare the kind per dataset: the engine can't tell from the lines. Before 0.7.0 none of
  this held, so a sidewalk inventory could link to the streets beside it.

[`AMBIGUOUS_CASES.md`](AMBIGUOUS_CASES.md) ("The answer depends on the use") says which unclear
cases to leave unlinked for which use.

## What a link doesn't promise

- **No stacked-way guard for city targets.** `pick_links` drops stacked ways only where the
  road declares bridge, tunnel and layer, which today means OSM ways. A city road can still link
  to a segment on a bridge above it or in a tunnel below it
  ([MATCHING_DECISIONS.md](MATCHING_DECISIONS.md), decision 7).
- **No relations.** A target that is a chain of members, each with its own tags, can't be
  described by one set of whole-road tags. Pass ways, not relations.
- **No multi-part lines.** A MultiLineString can't be compared: its row comes back with every
  value missing, and it is never linked. Merge or split it first.
- **Only road segments.** A segment whose `subtype` is given and isn't `road` (rail, water) is
  never scored or linked.
- **No per-city calibration.** `probability` goes through one global calibration map.

## 0.5 is the operating point

`pick_links` defaults to `min_probability=0.5`. Every published number for the engine model was
measured at 0.5, but on two scales:

- **Calibrated `probability` at 0.5,** what `pick_links` uses: the v1.0 test-set read, the stitch
  gate and the scale rehearsal's counts.
- **The raw score at 0.5:** the cross-region (LORO) numbers and the OSM readouts. The model card
  gives its holdout F1 both ways.

On the model the v1.0 read used, calibrated 0.5 sits close to raw 0.5
([`V1_HOLDOUT_REGISTRATION.md`](V1_HOLDOUT_REGISTRATION.md), section 3).

The best per-city thresholds ranged from 0.05 to 0.92 in the 2026-12-06 ablation
([roadmap](ROADMAP.md)), which ran before the 38-feature model. So another floor may suit your
area, but nothing published says how links behave at it. Set it from your own labels if you
change it.

Lowering the floor won't recover short overlaps at junctions, split points and road ends. The
model was trained to score them low ([MATCHING_DECISIONS.md](MATCHING_DECISIONS.md), decisions 2
and 3).

## How accurate links are

**Every published accuracy number is per pair, not per link.** The model card's F1, the
cross-region (LORO) numbers and the v1.0 read all score candidate pairs at 0.5 without
`pick_links`. The one link-level number is the stitch gate on Boston streets (edge-F1 0.9057,
`src/crosswalk/evaluation/stitch_gate.toml`), and Boston is a training city. No held-out number
describes the links you receive.

**Per region, from the v1.0 read.** The read scored 918 labelled pairs in 7 regions that no
development model trained on, with a twin of the shipped model trained without them
([`V1_HOLDOUT_REGISTRATION.md`](V1_HOLDOUT_REGISTRATION.md);
[result](../research/v1_gate_2026-12/holdout_read_result.json)). The shipped model has since
trained on these regions. Worst precision first:

| Region | Datasets | Pairs | Predicted matches | Wrong matches | Precision | Recall |
|---|---|---|---|---|---|---|
| Geneva | `ch_geneva_hiking_routes`, `ch_geneva_pedestrian_network` | 89 | 41 | 8 | 0.805 | 0.635 |
| Berlin | `de_berlin_roads` | 118 | 66 | 9 | 0.864 | 0.679 |
| Seattle | `us_seattle_sidewalks` | 193 | 77 | 10 | 0.870 | 0.827 |
| Bogotá | `co_bogota_roads`, `co_bogota_bike_network` | 147 | 67 | 4 | 0.940 | 0.543 |
| Nairobi | `ke_nairobi_roads` | 37 | 26 | 1 | 0.962 | 0.833 |
| Tokyo | `jp_tokyo_emergency_roads` | 161 | 132 | 5 | 0.962 | 0.927 |
| Frisco | `us_frisco_trails` | 173 | 91 | 1 | 0.989 | 0.968 |
| **Macro mean** | | 918 | 500 | 38 | **0.913** (90% lower bound 0.882) | 0.773 |

- Precision is the share of predicted matches that are right; recall is the share of labelled
  matches found.
- The holdout was labelled in January and February 2026, before the December rule on short
  overlaps (MI-3). Most of the low recall, Bogotá's especially, is short overlaps that the
  model now scores low on purpose. Outside them, recall is 0.876 and precision 0.910
  ([MATCHING_DECISIONS.md](MATCHING_DECISIONS.md), "The v1.0 read in this light").
- Geneva's hiking and pedestrian networks are the weakest: low precision and low recall, both
  with and without the short overlaps.
- Seven regions are few, and each has 37 to 193 pairs. Treat a region's number as a rough
  guide, not a promise for your area.

## Key on (`id`, `base_id`), never on `group`

`group` identifies a group of links within one run: 16 hex digits (64 bits) of a SHA-256 hash
of the ids of every road and segment in the group. The hashed text is
`crosswalk_engine.links.group_key`: each id prefixed by its length, so an id may hold any
character and two different groups never hash the same text (engine README, "Picking
links"). It isn't a key:

- **It changes with membership.** Whenever a road or segment joins or leaves the group, every
  link in it gets a new `group`. A link added or dropped between roads and segments already in
  the group leaves it unchanged.
- **It isn't stable across engine versions.** Engine 0.4.0 widened it from 8 to 16 digits,
  and 0.6.0 changed the hashed text from ids joined by `|` (where `{"a|b"}` and `{"a", "b"}`
  gave one group id) to length-prefixed ids. Every `group` changed both times, and a later
  engine may change it again.
- **Collisions are rare, not impossible.** At 64 bits, a billion groups expect fewer than 0.03
  pairs sharing an id; at country scale (2.2 million groups in the Netherlands rehearsal,
  [RUNBOOK.md](RUNBOOK.md)) the chance is about one in eight million. `component` tells the
  groups of one call apart even then.

The lab's grouping optimizer (`crosswalk stitch`) keeps its 8-digit group ids, hashed the old
way, because its stored stitching labels are keyed by them. `engine_stitch` computes the same
8-digit id for each engine group, from the group's segments and roads, to match those labels.

Store and join links on (`id`, `base_id`).

## Links between versions

- **The same inputs and model give the same links.** Results can still differ slightly
  between machines: about 1 pair in 1,000 crosses 0.5 because of rounding at the end of an
  overlap (engine README).
- **A new model or feature version can change any link.** Every row records `engine_version`,
  `model_version` and `feature_version`; compare them before mixing tables. The engine has no
  tool that reports link churn between versions, and none has been measured. v1.0 is frozen,
  so until a new model ships the model doesn't change.
- **The lab bridge tables** have `crosswalk factory delta`, which reports per-`local_id`
  changes between two releases of a dataset ([FACTORY.md](FACTORY.md)).
- **The overlap fractions belong to the geometry they were computed on.** If Overture changes
  a segment's line and keeps its id, old fractions point at the wrong stretch. See the
  release-skew warning in [join-city-data.md](examples/join-city-data.md).
