# crosswalk_engine

Decides whether a road is the same as an Overture segment, and where the two overlap, and
then which pairs to link.

Each score depends only on the two roads in the pair. There is no road network, spatial
index or file access, so pairs can be split across Spark workers in any way. Scoring a pair
takes about 1 ms on one core.

```python
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

model = MatchModel.load_bundled()  # the model in crosswalk_engine/_model/
score_pairs(pairs, model)  # pairs is a pandas table with one row per pair
```

| id | base_id | probability | start | end | base_start | base_end | is_reversed | physical_conflict |
|---|---|---|---|---|---|---|---|---|
| road-1 | segment-7 | 0.98 | 0.0 | 1.0 | 0.0 | 0.5 | true | false |

Each row also carries `raw_score`, `engine_version`, `model_version` and `feature_version`
(below), then any columns you name in `pass_through`.

**Don't threshold `probability` alone.** `physical_conflict` marks stacked ways (a bridge
or tunnel over a road it crosses, from the inputs' bridge, tunnel and layer); such a pair can
score high, and `pick_links` never links it by default. Keep the column when you pass the
scores on: without it `pick_links` can't apply that rule, and if you set your own cutoff,
apply the flag too.

`scoring.py` describes every input and output column. For Spark, `spark.find_nearby_pairs`
and `spark.score_nearby_pairs` do the same from a table of roads and one of segments.
Split lines crossing the antimeridian in both tables and give each piece a unique id.
`find_nearby_pairs` searches within the given radius on the same side of the antimeridian.
It can also include farther pairs, especially at high latitudes. `links.pick_links` then
picks which pairs become links (below), and `spark.pick_links_by_tile` does that over any
area on Spark's workers. What one link promises a consumer, and how accurate links are per
region: [`docs/CONSUMER_CONTRACT.md`](../docs/CONSUMER_CONTRACT.md).
Taking the engine over to run it elsewhere: start at
[`docs/HANDOFF.md`](../docs/HANDOFF.md), which points to the runbook, the model card, the
retraining guide and the known limits.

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
  pair of names is compared. `names.common` may be a map, a list of (language, name) pairs or
  a list of `key`/`value` structs; anything else raises an error.
- **Pairs that can't be compared** (a missing, broken, empty, zero-length or multi-part line)
  keep their row, with every value missing but the ids and versions, in `score_pairs` and
  `score_nearby_pairs` alike. `find_nearby_pairs` never pairs a road or segment without a
  geometry, or a road with a NaN or infinite coordinate, so it gets no row there. Coordinates that
  aren't in degrees raise an error in `score_pairs` and `pick_links`; `find_nearby_pairs`
  doesn't check them, so a line in metres among lines in degrees just finds no candidates.
  What each kind of bad row does is listed in `docs/RUNBOOK.md` ("Failure modes").
- **Each id names one line.** `score_pairs` refuses an id that comes with two different lines.
  Its output keeps the input's index; Spark's has only (`id`, `base_id`) to join on, so
  `find_nearby_pairs` refuses a repeated id in either table when it is called, which runs a
  Spark job over both tables (`check_ids=False` skips the check).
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
| `base_road_flags`, `base_level_rules` | segment | Overture's `road_flags` and `level_rules` as they are, with their `between` ranges. Where flag rules overlap the stretch has all their flags; where level rules overlap the earlier one wins; a stretch no rule covers has no flag and level 0 |
| `base_bridge`, `base_tunnel`, `base_layer` | segment | Instead of Overture's rules, for networks without them: tags for the whole segment, read like the road's. Lower fidelity (below) |
| `bridge`, `tunnel`, `layer` | road | Tags that hold for the whole road, read as Overture reads OSM's: `bridge` any value but `no`; `tunnel` only `yes` or `building_passage` (a `culvert` carries water under the road); `layer` one number, anything else (`-1;0`) level 0 |
| `physical_domains` | road | Which of `bridge`, `tunnel`, `layer` the road's source records, as a list or a comma-separated string |

**A feature is computed only where the road declares its domain.** `physical_domains` says
the source records that domain, so a missing tag means "not a bridge". Without the
declaration a missing tag means "unknown", and the feature stays missing: a city's road
table that never records bridges must not look like ground level everywhere. `layer`
declares the two level features. Without Overture's columns too, all four are missing.

**Declare domains for OSM ways only.** The model learned the four features from OSM pairs.
Given to city road tables that do record bridges or levels, they cost recall through their
mere presence (`docs/SPARK_MODEL_CARD.md`, "Why OSM only"). So leave `physical_domains` empty
for any road that isn't an OSM way, even where its source records the domain.

**Stacked ways: `physical_conflict`.** Where the road declares a domain and the
two lines disagree on it over more than half the aligned stretch
(`contract.PHYSICAL_CONFLICT_SHARE`): one on a bridge, in a tunnel or off level 0 and the
other not, or the two on opposite sides of level 0, `score_pairs` sets `physical_conflict`.
A viaduct over a street or a subway passage under a sidewalk is a different way however well
the lines coincide, and the model alone lets too many through: it learns the four features on
OSM rows with half the values hidden, and leans on overlap. The flag doesn't change
`probability` (the engine emits one probability; what to do with it is policy): `pick_links`
never links a conflicted pair unless you pass `allow_physical_conflict=True`, and says
`physical_conflict` with `keep_dropped`. If you threshold `probability` yourself, apply the
flag too. Missing values never conflict, so roads that declare nothing are unaffected.

Things to know:

- **Ranges are clipped to the alignment.** A segment whose bridge covers 116–134 m of 250 m
  is on a bridge only where the road overlaps that part. The road's tags cover the whole
  road; a road whose tags change along its length should be split first.
- **Relations aren't supported.** A target that is a chain of members, each with its own
  tags, can't be described by one set of whole-road tags.
- **Values are missing** where the two lines have no aligned stretch.
- In Spark, give the road table `bridge`, `tunnel`, `layer` and `physical_domains` columns
  and the segment table `road_flags` and `level_rules` (or `bridge`, `tunnel` and `layer`);
  `find_nearby_pairs` carries them along. Struct values may arrive as dicts or as Spark
  `Row`s.

**Segments without Overture's rules.** A network that records a bridge, tunnel or layer per
segment, not per stretch of it, can give `base_bridge`, `base_tunnel` and `base_layer`
instead of `base_road_flags` and `base_level_rules`. Each is turned into the Overture rule
that covers the whole segment (`physical.whole_segment_road_flags` and
`whole_segment_level_rules`), so the features are exactly those of that rule: `base_bridge
= "yes"` gives what `base_road_flags = [{"values": ["is_bridge"]}]` gives. It is **lower
fidelity**: a bridge on part of a long segment makes all of it a bridge, so the street that
runs on from the bridge disagrees with a ground-level road. Split segments where a bridge or
tunnel starts if you can. Either of `base_bridge` and `base_tunnel` stands for the whole of
`base_road_flags` (the other missing means "not one"), and giving a domain both ways is an
error. The model was trained on Overture's rules only.

## Picking links

Scoring judges each pair on its own. `pick_links` decides which pairs become links, so that
each stretch of road gets its best segment:

```python
from crosswalk_engine.links import pick_links

links = pick_links(scored, min_probability=0.5)  # the chosen rows, with their group
```

`scored` is the scoring table with `score_pairs`'s columns filled in, and optionally
`oneway` and `base_oneway`: `"forward"` or `"backward"` where a line is one-way along the
overlap, anything else where it runs both ways (a missing value too, pandas' `NA`
included). Without an `oneway` column a road isn't known to run both ways, so it never links
to two carriageways (rule 4); with the column, a missing value means both ways, which lets
rule 4 link a road to two carriageways. So fill in one-ways that the data only implies
(motorways, roundabouts) before picking. OSM's raw `yes` or `-1`
mean both ways here: convert them first. In Spark, give either table an `oneway` column and
`find_nearby_pairs` carries it along (as `oneway` and `base_oneway`).
Links that share a line form a group. `group` identifies the group: 16 hex digits of a
SHA-256 hash of its segment and road ids. The hash is of `links.group_key`: the group's
distinct segment ids as text, sorted, each written as its length in characters, a colon and
the id, then a `/`, then its road ids the same way (`1:a1:b/1:t` for segments `a` and `b`
and road `t`), so no two groups' keys are the same. Spark computes the same key. Engine
0.6.0 brought this key; before it, ids were joined with `|`, so `{"a|b"}` and `{"a", "b"}`
gave one `group`. The same roads and segments give the same `group` in every run, and it
changes whenever a road or segment joins or leaves the group. A link that joins or leaves
between roads and segments already in the group leaves it unchanged. It isn't a key: join
links on (`id`, `base_id`). `component` numbers the groups of the call, which tells
them apart even if two hashes collide. The rules, in plain words:

0. Stacked ways are never linked: a pair whose `physical_conflict` is true (a viaduct over a
   street, a passage under a sidewalk) is dropped whatever its probability. Pass
   `allow_physical_conflict=True` to link them like any other pair.
1. Each pair counts once, if its probability reaches the floor and it isn't a sliver
   (a road end that only touches another road in a junction). A pair given in several rows
   counts in its most likely row. Rows tied on probability are ordered by `start`, `end`,
   `base_start` and `base_end` (smallest first, missing last), then direction of travel, so
   the choice doesn't depend on the rows' order, which Spark doesn't keep. Rows equal in
   all of these give the same links, but which of them is kept, with its other columns
   and its index, still follows the input order.
2. An overlap that exists only because the two networks draw the same junction a few
   metres apart isn't a link.
3. A street that has a road segment doesn't also get the sidewalk beside it.

   Rule 3b: in a network you declare as a sidewalk inventory (`network_kind="sidewalks"`,
   since engine 0.7.0; below, "Say what your network holds"), a line never links to a
   road segment: one whose class is known and isn't a foot or cycle way's. Other kinds
   drop nothing here.
4. Each stretch of a road gets one segment, except that a two-way centreline may link to
   both one-way carriageways of a divided road, when each is at least 2 m to its side. A
   road drawn on one carriageway is a few decimetres off it, which says nothing about its
   side. Several parallel roads may link to one segment.
5. Where segments compete, the set with the most aligned metres times probability (above the
   floor) wins, solved exactly. Sets within 5 millionths of the best
   (`contract.RULE_5_TIE_TOLERANCE`) are tied, and the one holding the first candidate by
   segment id, then road id, as text, wins (then the next, and so on). Two segments drawn
   differently, each along the whole of a road, at one probability, are such a tie: their
   weights differ by about 1e-7 from rounding in the ellipsoid lengths alone, which picked
   the winner before engine 0.6.1, and could pick another on another machine.
6. A piece under 10 m gives way to a longer link on the same stretch of a segment.

Things to know:

- **Stacked ways are policy too.** The model's `probability` doesn't change for them; the
  conflict is a separate column, and rule 0 is the default use of it (below, "Bridges,
  tunnels and levels").
- **Say what your network holds.** `network_kind` is `roads` (the default), `sidewalks`
  (a sidewalk inventory: physical sidewalk and crossing lines), `routes` (walking or cycling
  routes and lanes, which may be drawn on a street) or `mixed` (streets and paths, told
  apart by class) (`contract.NETWORK_KINDS`; anything else is a `ValueError`). The engine
  can't tell from the lines: city files map classes unreliably. Only `sidewalks` changes
  the links today: rule 3b drops a sidewalk line's street candidates with a reason of their
  own, so `keep_dropped=True` still shows the street beside each sidewalk
  (`sidewalk_network`), and since no line of the network is a street, rule 3 doesn't
  apply there either. It reads classes alone, which tiles resolve over all pairs, so the
  pandas tiles, Spark and one call give the same rows. Before 0.7.0 a sidewalk inventory's
  line could link to the street beside it.
- **The floor is your policy.** The default is a calibrated `probability` of 0.5, where the
  v1.0 test-set read, the stitch gate and the scale rehearsal were measured; the cross-region
  numbers use the raw score at 0.5. The 83-feature model's probabilities aren't on the same
  scale, so its thresholds don't carry over. To use another floor, set it from your own labels.
- **It needs every candidate of an area at once**, because the rules compare pairs that share
  a line or a junction. For a large area, pick links by tile (below), not per pair.
- **Each pair is measured in its road's UTM zone.** Rules 2 and 4 work on the lines' shapes,
  in metres, so each pair is measured with every line projected to the zone of its road's
  first point. Scoring uses the segment's first point (`projection.line_utm_zones`).
  A zone holds its western edge: a road starting at exactly 6 degrees east is in zone 32,
  and 180 and -180 are both zone 1. Norway's and Svalbard's exceptions aren't made. The
  projection depends on the pair alone, so any call that has the lines around a pair, one
  over a whole area or a tile's, measures it alike, and one call may span many zones.
  UTM stretches lengths away from its central meridian (0.27% at 500 km, 1.2% at
  1,000 km), so a pair whose road or segment reaches more than 1,000 km east or west of its
  zone's central meridian is refused, with the line's id and distance. Only pairs that may
  be links are measured: at or above the floor, with lines that can be read. A zone gets
  only the lines and junctions within 103 m (`links.RULE_2_REACH_M`) of the boxes of the
  lines measured in it, as a tile does: a zone draws a line 180 degrees from its central
  meridian in the wrong place, and one that crosses the equator there runs 40,000 km
  across it. Since 0.6.0 the picker compares positions across tiles by multiplying
  each fraction by the line's WGS84 geodesic length. This gives the same distance in
  every tile. It approximates distance along the ellipsoid because projection scale
  can vary along the line.
- **Cut both lines in the scoring projection.** `score_pairs` measures the four overlap
  fractions on lines projected into the UTM zone of the **segment's** first point.
  Use `projection.project_pairs_to_metres(segments, roads)` on the original lines,
  interpolate on each projected line with its own fractions, then convert the results
  back to longitude and latitude. Applying the fractions directly to lines in degrees
  can move an endpoint substantially on a bend. Link picking preserves the fractions.
- **A broken line is never linked.** A road or segment with a NaN or infinite coordinate
  can't be measured. Its pairs read `no_probability` if they have no probability, as
  `score_pairs` gives them, and `unusable` if they have one. They don't stop the call.
- **A line without an id still makes junctions.** A road or segment whose id is missing
  (None or NaN), in the pairs or in a network table, names no pair: its own pairs are
  `unusable`, never links. Its ends still count in rule 2's junctions, like any other
  line's, with its own row's class (a footway without an id makes no junction). Copies of
  one such line count once, with the first of their classes in alphabetical order. That
  rule is arbitrary (footway beats primary, but residential beats service); it only has to
  be the same everywhere, whatever the rows' order. The tiles place it by its geometry, as a network table's row: one
  call and every tile see it alike, in pandas and Spark. Before #573, one call kept only
  the first line without an id of each network, whatever its shape.
- **One class per id.** A road or segment whose class is given in some rows and missing in
  others takes the given one, whatever the rows' order, a row without a line included; two
  different classes for one id (after trimming and lower-casing) are a `ValueError`, like
  two different lines.
- **Rule 5 has a time limit.** Its integer programs stop after `milp_time_limit_s` (600 s
  by default) on one set of conflicting candidates, together, and the call raises a
  `RuntimeError` naming the set's size and one of its roads, rather than return a choice
  that may not be the best. Pass None for no limit. One program finds the best total; then
  each candidate left out of it that comes earlier, in key order, than every candidate in
  it that it conflicts with, and that could still reach the best total, takes one more,
  unless swapping it in keeps the set among the best. 1,000 candidates on one stretch of a
  road took 12 s, tied or not (one program); a made-up chain of 2,000 candidates, each
  stretch's loser ahead of its winner, took 999 programs and 5 s, and 4,000 took 15 s.
  The tolerance is of the whole set's best total, so a long set of conflicts gives each of
  its choices a wider window in metres.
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
  `spark.pick_links_by_tile` checks the types before any work: where the scored ids are
  strings it makes a network's ids strings the same way, it widens narrower integers, and
  it refuses any other difference, wider integers included.
- **Your columns come along.** Every input column, of any type, is copied to the output as
  it is, and the input's index is kept.

### Junctions you already know

Rule 2 needs the points where three or more streets meet, and `pick_links` finds them among
the lines it is given, which is why it wants whole networks. A pipeline that already has
the networks' topology can pass the junctions instead: `pick_links(scored,
road_junctions=..., segment_junctions=...)`, each a table with a `geometry` column of points
(WKB, longitude and latitude). A junction is a line end where at least three street arms
meet: a street ending within 0.6 m is one arm, one passing through is two, and foot and
cycle ways, `service` and `track` aren't streets (`links.find_junctions` computes them from
lines in metres). For Overture, that is a connector where three or more road segments of
those classes end or pass. Given the junctions `pick_links` would find, the links are the
same (`tests/test_link_inputs.py`). Junctions more than 1 km outside the lines' area
are ignored, so one table for a wider area will do. One side can be given and the other
found.

### Why a candidate isn't a link

`pick_links(..., keep_dropped=True)` returns every input row, in input order, with
`drop_reason`: missing for a link, otherwise one of `links.DROP_REASONS`, in the order the
rules apply: `unusable` (a line missing or unreadable, a segment that isn't a road, or an id
missing or not in its network), `no_probability`, `physical_conflict` (stacked ways, rule 0), `below_floor`, `repeated_pair` (another row of the
same pair is more likely), `sliver`, `shifted_junction`, `sidewalk` (rule 3),
`sidewalk_network` (rule 3b), `conflict`
(another link won this stretch of the road, rules 4 and 5) and `short_piece` (rule 6). The
carriageway exception of rule 4 only ever lets a second link stand, so a candidate on the
other carriageway that still loses says `conflict`. Dropped rows have no `group` or
`component` (`component` becomes a nullable integer). It costs nothing extra: the reasons
are what the rules compute anyway. Without the flag the output is as before.

### Large areas, by tile

`tiles.pick_links_by_tile` (one process) and `spark.pick_links_by_tile` (one Spark task per
tile) give what one `pick_links` call over the whole area would, without holding it all at
once or projecting a continent to one UTM zone. They pick in two steps. Rules 0 to 3 read one
pair, or one road's pairs, with the lines and junctions around them: those run per tile
(`links.screen_links`). Rules 4 to 6 compare candidates that share a road or a segment, and
need no lines: those run over the candidates of every tile (`links.decide_links`).

- **Each road is owned by the tile of its midpoint.** Tiles are at least `tile_m` on each
  side (5 km by default), in rows of latitude cut into equal columns (`tiles.assign_tiles`
  is the pure function: each line's tile and every tile it comes near;
  `tiles.assign_pair_tiles` says which calls each pair goes to).
- **A tile's call covers its reach**: the box around the roads it owns and all their
  candidate segments, widened by `halo_m` (250 m by default). It gets every pair of every
  road that touches the reach, and every network line and junction in it, so it sees its
  roads' neighbours, their candidates and junctions, even at the far end of a road that
  runs well into the next tile. Without a `segments` table, the pairs' segments are that
  table (`tiles.inferred_segments`), so a tile also gets a segment whose only pairs are
  with roads elsewhere. Each network row's class is resolved over every pair (or the whole
  table) before the rows go to the tiles (`tiles.with_classes`), so a tile knows a
  segment's class even when only a pair in another tile gives it, and two classes for one
  id are refused even when the rows giving them never meet. A tile keeps the rows of the
  roads it owns, so each input row comes out once.
- **Rule 2 looks no farther than the halo.** It counts two drawings of a junction only up
  to `JUNCTION_GAP_MAX_M` (100 m) apart, so every junction it reads lies within
  `links.RULE_2_REACH_M` (103 m) of a candidate's lines, and a junction there depends only
  on lines within 0.6 m of it. A halo of at least that gives a tile every such line;
  `halo_m` below it is a `ValueError`. Rule 2 reads a line as straight edges between its
  projected vertices, which can bow out of the line's box in degrees: a 2.4 degree edge at
  60 degrees north passes 607 m north of it in UTM zone 31. So a line is placed by its box
  widened by `tiles.chord_pad_m`, a bound on that bow (its docstring derives it; for an edge
  under 500 m it is a few centimetres).
- **Rules 4 to 6 run per connected component of candidates.** Candidates join roads to
  segments. A road's choice (rules 4 and 5) can hang on a segment's (rule 6), which hangs on
  another road's, and so on, past any halo: the external review found a link that a tile
  kept because a road 1 km away, outside its call, made a piece short. A candidate in one
  component never affects one in another, so deciding each component apart gives one call's
  answers, and so does deciding any set of whole components together.
  `tiles.pick_links_by_tile` decides all candidates at once; in Spark GraphFrames finds the
  components, and each is decided in one task, given only what rules 4 to 6 read. Since
  0.7.1 a task decides many components, sorted by component, at least 10,000 candidates to
  a `decide_links` call (its last call may hold fewer); before, it made one call per component, which cost about 5 ms a
  component and half the link stage's time on the Netherlands (2.1 million components). On
  the rehearsal's Den Haag cut (1.5 million pairs, 45,835 components) that stage went from
  4.7 ms a component to 0.14 ms, and the link stage from 123 s to 54 s wall, with the same
  output, bit for bit. The components are spread over `spark.sql.shuffle.partitions` tasks
  (a number of partitions given to the shuffle, which adaptive execution doesn't merge;
  before, it merged the stage's small input into 6 tasks on the Netherlands, on 3 cores).
  Rule 6 makes a call repeat rule 5 until no more short pieces drop, over every component
  in the call, so a slow set of conflicts (above: minutes for thousands on one stretch) is
  solved again as often as any component beside it needs; the answers don't change, and
  the time limit applies to each solve.
  Components are small: on six cities the largest held 2,367 candidates (Toronto's roads, of
  70,772) and took 0.3 s and 13 MB in a worker; 99 in 100 held 21 or fewer, and no road or
  segment had more than 66. Nothing bounds them, so `spark.pick_links_by_tile` refuses a
  road or segment with more than 1,000 distinct pairs at or above the floor
  (`max_line_candidates`) before any tile screens them, since rules 3 and 4 compare a
  line's candidates pair by pair, and a component of more than 200,000 candidates
  (`max_component_candidates`) before any task holds it; pass larger limits, or None, for
  workers that can hold more. Made-up worst cases: a corridor of 500,000 candidates took
  8 s and 600 MB; 1,000 candidates on one stretch of one road took 12 s, and 3,000 took 7
  minutes and 3.6 GB (rule 5's integer program, measured before 0.6.1, which solves it
  to a zero gap, not HiGHS' default 1e-4). Rule 2's junction search over lines
  stacked on one another asks for at most a million (line end, line) answers at a time
  (`links.JUNCTION_HITS_PER_BATCH`): 10,000 stacked streets give 200 million, which cost
  time, not memory.
- **Integer ids stay exact.** Every time Spark hands rows to pandas and back (scoring, the
  tiles' boxes, the classes, screening and deciding; `spark.py` lists them), each 64-bit
  integer goes as text, at the top of a column or inside an array, a map's values or a
  struct, so ids past 2^53 (9007199254740993, say) come back as they went in. Arrow gives
  pandas a 64-bit integer column with a missing value as floats, which round such ids.
  Map keys cross as they are: Spark can't cast them back from text, and a key is never
  missing. A column keeps its metadata. It may come back more nullable: a 64-bit field,
  and every field, element and map value inside a column that holds one, is nullable in
  the output, whatever the input said (Spark 3.5 won't cast text into a non-nullable
  nested integer). The values are the same.
- **Groups lie within a component**, so they come out as in one call, a group that crosses
  a tile edge included. `component` numbers the groups over the whole run.
- **Pass every candidate pair, not only those above the floor.** Junctions are found among the
  pairs' lines; with only the likely pairs, rule 2 sees fewer of them and keeps links it
  should drop (13 more and 3 fewer in Boston). Network tables and junction tables can be
  given too: a row goes to every tile whose reach it touches, and a network row also to
  every tile whose pairs name it.

How close it comes: the same links, reasons and groups as one call's. Each pair is measured
in its road's zone from the same lines, junctions and classes as in one call, and rules 4
to 6 use the same candidates and multiply each fraction by the same geodesic length.
That rests on these conditions, which the tests check but which aren't proofs:

- every line within 103 m of a candidate's lines is in its tile and in its zone, in one
  call and in a tile alike: the halo covers rule 2's reach, and `tiles.chord_pad_m` covers
  a projected edge's bow under its assumption (an edge within 2,000 km of its zone's
  central meridian; near the poles the pad needs none);
- a junction depends only on lines within 0.6 m of it, and the nearest junction to a line's
  end only on junctions within rule 2's reach;
- projecting a line to a zone gives the same coordinates in every call, as pyproj does for
  each point;
- `halo_m` is at least twice the distance within which pairs were found (`radius_m` of
  `find_nearby_pairs`; not checked): another road on one of a tile's segments can lie
  beside it, outside the boxes of the tile's own roads and segments, and rules 0 to 3b need
  it.

Rows of one pair tied on probability and on everything rule 1 reads give the same links,
but which row is kept follows the input order, in a tile as in one call. On six cities
(Helena, Boston's streets and sidewalks, Berlin, Toronto and São Paulo: 6.3 million
candidate pairs, 415,264 links) every row's reason and group was the same as one call's,
with tiles of 5 km and of 1 km; the reviews' cases are made up, and rare. The tests check equality on the examples
(with tiles of 200 m), on a grid of streets across tile edges, on a long road whose far end
is in the next tile and on each of the reviews' cases, row for row. A seeded test
(`tests/test_differential.py`, 120 seeds in CI, three of them also through Spark)
builds random areas and asks one call and `tiles.pick_links_by_tile` for the same rows or
the same error: street clusters and rule 2's junction cases (the junction that decides
lies just outside the pairs' boxes, or on a segment whose only pair is in another tile),
across zones, the antimeridian and the poles, with network and junction tables, huge and
missing ids, lines without ids, NaN coordinates, partial and clashing classes, rail and
physical conflicts. It checks only the areas it makes. To show it has some power, it
plants faults in the tiles (a 20 m halo, a 90 m halo, half the halo, no class
resolution, no own class for lines without ids, no inferred segments, lines without ids
left out) and checks that some of its seeds, or a made-up case, catch each one. Random
areas rarely put a deciding junction near the halo's bound, so a made-up case does: three
roads meeting 95 m beyond a tile's boxes (`helpers.junction_at_the_reach_pairs`). The
tiles run one call's input checks over the whole area first, so a faulty input raises
one call's error. Spark checks classes on the driver and lines in its tasks: where
an input has several faults, its error may name another one. Each tile is one task, held in one Python worker: at 500
candidate pairs per km of road (dense sidewalk networks), a 5 km tile with 1,000 km of
lines holds half a million pairs, a few seconds of link picking at 100,000 or more pairs a
second. A very long road widens its owner's reach, and so its task. Size the workers for the densest tile. In Spark, give
`score_nearby_pairs` `pass_through=["geometry", "base_geometry", ...]` so the scored table
has the lines the tiles need.

## Carrying your own columns

`score_pairs(pairs, model, pass_through=["source_row", ...])` and
`spark.score_nearby_pairs(..., pass_through=[...])` copy the named input columns to the
output after the others, as they are (in Spark with their Spark types). A name that is
missing, or that the output already uses, is an error. `pick_links` and `pick_links_by_tile`
carry every input column without being asked.

## What each row records

Every score row (so every link row picked from it) has:

| Column | What |
|---|---|
| `probability` | The calibrated probability |
| `raw_score` | The model's score before calibration |
| `engine_version` | `crosswalk_engine.__version__`, raised with any change to what the engine returns or takes |
| `model_version` | `MatchModel.version`: the first 12 hex digits of a SHA-256 of the model file and its manifest (canonical JSON, without `model_sha256`), so the same model always has the same name |
| `feature_version` | `contract.FEATURE_VERSION`, which the model must match to load |
| `physical_conflict` | Stacked ways: the road declares a domain and the two lines disagree on bridge, tunnel or level over more than half of the overlap. Missing for unscored rows, false where the road declares nothing |

On an unscored row only the three versions are filled in, with the ids and any
`pass_through` columns; `probability`, `raw_score`, `physical_conflict`, the overlap
fractions and `is_reversed` are missing. In Spark these columns are part of `SCORE_SCHEMA`.

## The model inside the package

The model ships as package data in `crosswalk_engine/_model/` (`spark_model.json` and
`spark_manifest.json`), read with `importlib.resources`, so the folder, a wheel or a zip on a
Spark path carries it. `MatchModel.load_bundled()` loads it, with the same checks as
`MatchModel.load(model_json, manifest)`, which still takes any model you read yourself:
the model file's digest, the features, the feature version, the XGBoost version and the
calibration (below, "What loading checks"). `crosswalk.spark`'s
`spark_model_json()` and `spark_manifest()` read the same files. It is the canonical copy:
`crosswalk export-spark-model --ship` writes it there.

| Module | What it does |
|---|---|
| `scoring` | The entry point: a table of pairs in, probabilities and overlaps out |
| `links` | Picks links among scored pairs of one area |
| `tiles` | Picks links over a large area one tile at a time, and assigns lines to tiles |
| `spark` | Optional: finds nearby pairs with Sedona, scores them and picks links by tile on the workers |
| `model` | Loads the model (the bundled one, or any other) and calibrates its scores |
| `projection` | Longitude and latitude to metres, per pair or per area |
| `features` | Aligned pairs to a feature matrix |
| `contract` | The feature names in model order (34 pair-local and 4 physical), the feature version, and the segment subtype it takes |
| `physical` | The bridge, tunnel and level features |
| `alignment` | Finds the overlap between two lines |
| `geometry`, `names`, `road_classes` | The features themselves |
| `kernels` | Compiled helpers |
| `_jit` | The numba decorator they all use (disk cache off unless asked for) |

## Copying it elsewhere

Copy this whole folder. It holds everything the engine needs and nothing of the rest of
crosswalk:

| | |
|---|---|
| `crosswalk_engine/` | The package, with the model in `_model/` |
| `examples/` | The parity fixtures (below) |
| `tests/` | The engine's tests; they need only this folder and its dependencies |
| `scripts/check_parity.py` | Checks a deployed copy against the examples, on the driver and in a Spark task (`docs/RUNBOOK.md`, section 6) |
| `pyproject.toml`, `LICENSE`, `.python-version` | The package's metadata, the repository's MIT licence, and the Python version its tests run on |

The examples are 260 made-up pairs with the expected output, features and raw score. They
cover reversed, partial, curved and very short roads, the far north, the antimeridian,
unusable input, and bridge and level inputs with and without each declared domain. `tests/test_examples.py` shows how to check against them.

Run the tests from the folder with `pytest`, after `uv sync` (which installs the `dev`
group: the Spark stack, XGBoost's CPU build and pytest) or after installing the package with
an XGBoost extra and pytest. Their helpers are in `tests/helpers.py` and a golden file in
`tests/fixtures/`. The Spark tests among them (`-m spark`) also need the `spark` extra and a
JDK; without them they skip. `tests/test_parity_script.py` runs `scripts/check_parity.py`.
Tests that compare the engine with crosswalk's own code stay in crosswalk, in
`tests/unit/test_engine_lab_parity.py`.

### Copying it into matchers

The folder is laid out as a package of
[OvertureMaps/matchers](https://github.com/OvertureMaps/matchers): matchers' CI takes any
`packages/<name>/` with a `pyproject.toml` and a `tests/` folder, installs it with
`uv sync --locked` (Python from `.python-version`), runs `uv run pytest`, builds it and checks
its metadata. To port it, copy the folder to `packages/crosswalk_engine/`, then:

1. In `pyproject.toml`, replace the `[tool.ruff.lint]` sections, which copy matchers' shared
   configuration, with `[tool.ruff]` `extend = "../../pyproject.toml"`. The code and tests
   pass matchers' ruff 0.17.6 with it (`ruff check` and `ruff format --check`).
2. Give the ported files matchers' standard header. Crosswalk adds no per-file copyright
   lines.
3. Run `uv lock` in the package folder and commit the `uv.lock`. Next to matchers' own lock,
   it adds numba (and llvmlite), jellyfish and pyproj, which the engine needs,
   graphframes-py, which its `spark` extra and the tests need, and NVIDIA's NCCL, which the
   full-build `xgboost` extra brings on Linux. Leave that extra out of the copy to keep NCCL
   out of the lock; `xgboost-cpu` doesn't need it.
4. Choose how to release it. The version here is `__version__` in
   `crosswalk_engine/__init__.py`, read by hatchling; every output row carries it as
   `engine_version`. matchers' packages take theirs from git tags (setuptools_scm and
   semantic-release), which this folder doesn't set up.

Install it in a job with the CPU build of XGBoost, as matchers locks it:
`crosswalk-engine[xgboost-cpu]`, plus `[spark]` where the job doesn't provide pyspark,
Sedona and graphframes-py.

### Deploying on Spark workers

**numba's disk cache is off by default**, so the engine needs no writable folder: it runs from a
read-only install, with a read-only home, and from a zip shipped with `addPyFile` or
`--py-files`. Every compiled function uses one decorator, `crosswalk_engine._jit.njit`. Each
Python process compiles the functions the first time it scores, about 3 s, and Spark's worker
reuse keeps them for later tasks. `CROSSWALK_ENGINE_NUMBA_CACHE=1` caches compiled code on
disk instead; it is read when the engine is imported, so on Spark set it on the executors.
Caching changes no result. Timings and details: `docs/RUNBOOK.md`, section 2.

`examples/picked_links.json` has three made-up areas (mid-latitude, far north, across the
antimeridian) of scored pairs with the links `pick_links` picks, checked by
`tests/test_link_examples.py`.

## The model

**What `probability` is.** The model's raw score passed through one isotonic map (the
`calibration` knots in `spark_manifest.json`), fitted on out-of-fold scores of all human
labels. `score_pairs` always applies it; the manifest's `calibration.applied: false` only
says the booster's own output is uncalibrated. It is one global map, and the best cutoff
differs by city (`docs/SPARK_MODEL_CARD.md`, "Known Limitations"), so treat any cutoff as
yours to set from your own labels. A per-city threshold from about 50 labelled pairs is planned
(`docs/ROADMAP.md`, item 2.7).

**What it was trained on.** 4,975 human-labelled pairs from 34 datasets and 43,779 automatic
OSM pairs, at feature version `2026-12-10.3`. Those labels include Tokyo's and Mumbai's,
which were removed from the repo on 2026-12-12 for licence reasons, so it can't be retrained
exactly from the repo; v1.1 retrains without them. Its training data, metrics and limits are in
`docs/SPARK_MODEL_CARD.md`; how to retrain it and judge the result is in
`docs/RETRAINING.md`.

## Install and versions

`pip install "./engine[xgboost]"` from a crosswalk checkout installs it as `crosswalk-engine`,
which isn't published; the `crosswalk-py` wheel includes the package too. Or copy the folder
(above).

The model needs XGBoost, which comes as two distributions of the same `xgboost` module, so
it is an extra: choose one, never both. `xgboost` is the full build (with GPU support);
`xgboost-cpu` is the CPU-only build that matchers locks, and takes the full build on macOS,
which has no CPU-only wheels. Without either, every module still imports (the engine imports
XGBoost only when it loads a model), but `MatchModel.load` and `load_bundled`, which
scoring needs, raise an ImportError naming both extras. Don't install `crosswalk-engine[xgboost-cpu]`
beside `crosswalk-py`: crosswalk-py requires the full `xgboost` build, so the environment
would get both builds, each writing the same module. The `spark` extra adds pyspark (with
PyArrow), Sedona and graphframes-py.

| | Requirement | Where |
|---|---|---|
| Python | 3.11 or newer; CI runs the Spark tests on 3.11 (with numpy 2 and pandas 3 from `uv.lock`, and with numpy 1.26 and pandas 2.3) and on 3.13 | `pyproject.toml` |
| Spark | 3.5 and 4.1 (`pyspark>=3.5,<4.2` here, `<3.6` in crosswalk) | `spark` extra |
| XGBoost | `>=3.2,<4` here, as `xgboost` or `xgboost-cpu`; crosswalk caps it at `<3.3` to match the platform's 3.2 | `xgboost` or `xgboost-cpu` extra |
| Sedona | `>=1.7` here, `<1.10` in crosswalk; CI tests 1.9.0 and 1.9.1 (Spark 3.5) and 1.9.1 (Spark 4.1); the grouping fallback is tested by forcing it on 1.9's jars | `spark` extra |
| GraphFrames | graphframes-py `>=0.11,<0.12`, and GraphFrames 0.11 on the JVM (in Sedona 1.9's jar); without them `pick_links_by_tile` falls back to its own loop | `spark` extra |

**Spark versions.** CI's `engine-compat` job runs the engine's tests on Spark 3.5 (Python 3.11,
numpy 1.26, pandas 2.3, Sedona 1.9.1's `3.5_2.12` jars) and on Spark 4.1 (Python 3.13, numpy
2.3, pandas 2.3, Sedona 1.9.1's `4.1_2.13` jars), with the same tests and the same links on the
examples. Spark 4.2 and 4.3 aren't tested yet: Sedona hasn't released jars for them (1.9.1 has
none, and its Python package caps pyspark below 4.2). The engine names no Maven coordinates;
pick the Sedona jars for your Spark and Scala versions (`tests/helpers.py` shows both).

**Sedona and GraphFrames.** `crosswalk_engine.spark` calls eight Sedona SQL functions, all in
`find_nearby_pairs`: `ST_XMin`, `ST_XMax`, `ST_YMin`, `ST_YMax`, `ST_MakeEnvelope`,
`ST_Intersects`, `ST_Distance` and `ST_AsBinary` (and `pick_links_by_tile` uses `ST_AsBinary`
for network tables given as Sedona geometry). Sedona 1.7 has every one of them with the same
meaning. `pick_links_by_tile` finds the connected components of candidates over all tiles in
one of two ways, with the same links, groups, ids and numbers:

| Sedona jars | Components | Runs on |
|---|---|---|
| 1.9 or later | GraphFrames 0.11's connected components, through graphframes-py's public API. Sedona 1.9.0 and 1.9.1's shaded jars bundle GraphFrames 0.11.0 (`graphframes-spark3_2.12` for Spark 3.5, `graphframes-spark4_2.13` for 4.1) | classic PySpark and Spark Connect (4.0 or later); the only way with Spark Connect |
| 1.7 or 1.8 | The engine's own loop (`_spark_fallback.py`), with a warning saying why | classic PySpark only |

Sedona 1.7 and 1.8's jars bundle an older GraphFrames without the `two_phase` algorithm (1.8.1's
is 0.10), and 1.7's also its Python module, which Spark puts ahead of graphframes-py.
`pick_links_by_tile` checks before any work: whether graphframes-py imports and has 0.11's
`connectedComponents`, and with classic PySpark whether the JVM has `two_phase`'s class,
`org.graphframes.lib.TwoPhase`. Otherwise it falls back. Sedona 1.7.2, 1.8.0 and 1.8.1's real
jars were each checked to fall back. The
fallback is there for the platform's jobs on Sedona 1.7, and goes away once they move to
Sedona 1.9 (expected in one step with Glue 6). `find_nearby_pairs` and `score_nearby_pairs`
don't use GraphFrames. `CROSSWALK_SEDONA_PACKAGES` in `tests/helpers.py` selects the
jars the Spark tests use.

**Checkpoints.** Rebuilding the groups checkpoints its steps. Pass `checkpoint_dir` (a path
every executor can reach, such as S3 or DBFS), or set the Spark context's checkpoint directory
or the session's `spark.checkpoint.dir`, for reliable checkpoints; with classic PySpark the
directory found is made the context's, where GraphFrames and `DataFrame.checkpoint` look.
Without any, they are local to the executors and a lost executor fails the job; the engine logs
a warning saying so.

**Running on Databricks.** Nothing here has been tested on Databricks. Spark Connect was
checked by hand once during review (2026-12-12), on a local Spark 4.1.1 Connect server with
and without the GraphFrames plugin; it isn't run in CI. This is what the code needs.

- Install the `spark` extra's packages and the Sedona 1.9 jars as cluster libraries, as
  Sedona's Databricks guide describes. The GraphFrames classes come with Sedona's shaded jar.
- The GraphFrames path uses only public PySpark and graphframes-py APIs, no RDDs, and the
  `SparkContext` only to read and set the checkpoint directory when there is one.
- Serverless and shared-access clusters run Spark Connect. There, graphframes-py talks to
  GraphFrames' Spark Connect server plugin (`graphframes-connect`), which the cluster must load,
  and the server must run Spark 4.0 or later: Spark Connect can't checkpoint before 4.0, and
  `pick_links_by_tile` refuses an older one. A Spark Connect session can't change
  `spark.checkpoint.dir`: set it on the cluster and leave `checkpoint_dir` out (or pass the
  same directory), or let the checkpoints be local. A different `checkpoint_dir` is refused
  before any work, and a server without the GraphFrames plugin fails with an error naming it.

**What loading checks.** `MatchModel.load` refuses:

- a model file other than the one its manifest was written for. The manifest's
  `model_sha256` is the SHA-256 of the model file's bytes (`model.model_digest`), which
  `crosswalk export-spark-model` writes. A manifest without it is refused too, since engine
  0.6.0: add `model_digest(model_json)` to it. Without the check, any booster of 38
  features would load and score with another model's calibration and name;
- a model whose feature names differ from `contract.MODEL_FEATURE_NAMES`, or whose manifest
  `feature_version` differs from `contract.FEATURE_VERSION`;
- a model saved by a newer XGBoost (or another major version);
- calibration knots that aren't a monotone map into [0, 1]: `x_thresholds` and
  `y_thresholds` must be lists of one length, of finite numbers, the first increasing, the
  second never decreasing and between 0 and 1. `np.interp` checks none of this.

`model_version` hashes the manifest without `model_sha256`, which only repeats the model
file, so the shipped model's name didn't change when the field was added.

## Rules for changes

- Import only within this package (with relative imports) and from the dependencies in
  `pyproject.toml`, never from `crosswalk`. The folder must work when copied elsewhere.
- Compile with `crosswalk_engine._jit.njit`, never numba's own decorator or `cache=True`.
- After changing a compiled function in `kernels.py` or `alignment.py`, delete crosswalk's
  numba cache (`find src engine -name '*.nb[ic]' -delete`). Compiled code in `src` that calls
  it isn't rebuilt by itself.
- Crosswalk trains on these same functions. A change to any feature value needs a
  `FEATURE_VERSION` bump (crosswalk's and `contract.FEATURE_VERSION`, kept equal by a test)
  and a retrained model.
- After a feature change or a new Spark model, run crosswalk's `scripts/build_engine_examples.py`.
- Crosswalk's canary cases (`tests/critical/`) fail on any change in the engine's answers.
  Accept a change in `known_failures.toml`, as their README says. Never tune the engine on
  them.
- After changing a rule in `links.py`, run crosswalk's `scripts/build_engine_link_examples.py`. The
  lab's interval assignment calls `links.py` too, and needs no retrain.
- To change when stacked ways conflict, change `contract.PHYSICAL_CONFLICT_SHARE` and rebuild
  the examples.
- Raise `__version__` in `crosswalk_engine/__init__.py` with any change to what the engine
  returns or takes; `engine/pyproject.toml` reads it from there.
