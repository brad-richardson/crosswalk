# Canary cases

71 hand-picked situations, in real OSM and Overture geometry, that show when the engine's
behaviour changes: an OSM way against an Overture segment where the geometry rarely changes
and the answer isn't in doubt. The repo owner checked every expected answer on 2026-12-10.

They are canaries, not a floor. Each case's state today is recorded: the engine gets it right,
or it is a known failure. CI fails when any case changes state, in either direction, so every
change is seen and accepted on purpose.

`test_critical_cases.py` runs them with the shipped engine model (`engine/crosswalk_engine/_model/`), in
the normal test job: no network, no `data/`, no training, under a minute or two.

## Rules

- **Any change of state fails CI.** A case that starts failing, or a known failure that
  starts passing (below).
- **Never used for training or tuning.** Not for a model, a threshold, a feature choice or
  link-picking constants. Keep it out of `labels/`, label stores, holdouts and split
  manifests. Its value is that nothing was fitted to it.
- **Accepting a change of state doesn't need the owner:** update the case's line in
  `known_failures.toml` (add, update or remove it, with a one-line reason) in a reviewed PR.
- **The answers belong to the repo owner.** Changing a case's expected answer, or adding or
  removing cases, needs the owner's confirmation.
- **The geometry is stored** and never refetched, so a new OSM or Overture release can't move
  a case.

## The cases

`cases/` has one file per category:

| File | Cases | What |
|---|---|---|
| `01_bridge_over_road` | 11 | Elevated roads above streets, and bridges against their own segment |
| `02_tunnel_under_street` | 5 | Streets above tunnels |
| `03_frontage_road` | 4 | Frontage roads beside motorways |
| `04_sidewalk_cycleway` | 8 | Separate sidewalks and cycle tracks beside streets |
| `05_rail_in_street` | 9 | Trams, a cable car, a funicular and rail in or under streets |
| `06_dual_carriageway` | 6 | Scenes: each carriageway gets its own segment |
| `07_interchange_roundabout` | 7 | Scenes: roundabouts and motorway interchanges |
| `08_same_name_other_road` | 5 | Different roads with the same or nearly the same name |
| `09_riverside_water` | 5 | Embankments, ferry routes and a scene by a river |
| `10_hard_geography` | 7 | The antimeridian, Antarctica, the far north, a UTM-zone edge |
| `11_sanity` | 4 | Long straight roads and hairpins against their own segment |

Each case has an `id`, a `kind`, the `place`, `why` it matters, a point (`lon`, `lat`), the
`expected` answer, and its lines: `osm` ways (id, version, the tags the test reads, and the
bridge, tunnel and layer tags) and `overture` segments (id, version, subtype, class,
subclass, names, one-way direction, bridge and tunnel flags, level rules). Geometry is WKB
(hex) in longitude and latitude.

- **Pair cases** (57): one way and one segment. `expected.verdict` is `match` or `no_match`.
  A pair matches when `pick_links` would link it by default: `score_pairs` gives it a
  probability of at least `pick_links`' default floor (0.5), and doesn't flag it
  `physical_conflict` (stacked ways, which `pick_links` never links by default). A `match`
  must also overlap at least 80% of `expected.stretch`, the part of the segment that
  Overture cut from that way. A flagged pair also has `test_stacked_pair_score`, which
  checks its probability alone (below). Each pair case also has a `context` (below)
  and a second canary, `test_pair_in_context`.
- **Scene cases** (14): a small area. Every way is paired with every segment within 30 m,
  the pairs are scored, and `pick_links` picks links with both whole networks. For each focus
  way in `expected`, every `must` segment must be linked to it and no `must_not` segment.
  The scenes are cut down to the lines that matter: the focus ways, every segment within
  30 m of them, the other ways that score 0.5 or more with the segments the focus ways score
  0.5 or more with, and every line that meets an end of one of these. The links picked for
  the focus ways are the same as with the whole area (up to 400 m across).

Expected answers were drafted from Overture's `sources` (which OSM way a segment was cut
from) and from geometry and flags (bridge, tunnel, layer, travel mode), then checked by the
owner. A pair's `no_match` always has a clear reason: a level difference, another mode (rail,
ferry), at least 6 m between the lines, or only an end touch.

## Context of a pair case

A pair case's context is the network around it: every Overture road segment and every OSM
highway way within 100 m of the case's way, other than the case's own two lines, from the
same releases. It is stored in `context/` (one gzipped JSON file per file of cases, keyed by
case id: about 5 MB as plain JSON, 1.3 MB gzipped) and the test attaches it to its case as
`case["context"]`: `radius_m`, `osm_extract` and `overture_release` (its provenance), then
`osm` and `overture` lines with the same fields as the case's own lines. Lines are stored
whole, not clipped. Overture connectors aren't stored: the engine finds junctions from line
ends. Context is additive: the cases' files, ids, lines and expected answers are unchanged,
and `test_pair` still scores the pair alone.

`test_pair_in_context` picks links in the context: every way is paired with every segment
within 30 m, as in a scene, plus the case's own pair, and `pick_links` gets every line. A
`match` holds when the case's segment is linked to its way over at least 80% of
`expected.stretch`, as in `test_pair`; a `no_match` holds when it isn't linked. It is its own
canary, recorded in the `[in_context]` table of `known_failures.toml`. `pick_links` never
links a pair below the floor, so it can only change state for a `match` or for a pair that
scores 0.5 or more (the stacked roads below). The case's way has all its candidates. Other
lines, and the case's segment where it reaches beyond the context, have only those within it,
so their competition there is partial. Other network signals (whether a segment is on the
way's path through the network, for example) can use the same context.

To rebuild the context (it reads the whole OSM planet file once; `osmium` must be installed):

```bash
OSMIUM_POOL_THREADS=3 uv run python scripts/build_canary_context.py \
    --overture-segments '<overture>/2026-11-18.0/theme=transportation/type=segment/*.parquet' \
    --osm-pbf <planet-2026-11-30>.osm.pbf --work-dir <scratch dir>
```

It only reads the cases, refuses to write unless it reproduces each case's own way and
segment from the data it is given, and writes the same bytes from the same data. It also
prints, for each `no_match` between roads, whether the context holds the way's own segment
and the segment's own way (from Overture's `sources`), which shows a case whose meaning may
have changed, and any OSM way a context segment was cut from that the OSM file didn't give.
On 2026-12-10 every `no_match` context held both. The source ways it couldn't find were
deleted from OSM before 2026-11-30 or are more than 3 km from the case's way (checked).

## Rail and water segments

The engine takes road segments only (`crosswalk_engine.contract.ROAD_SUBTYPE`). Where the
segment's Overture `subtype` is given, rail and water segments are dropped wherever segments
enter: `score_pairs` (`base_subtype`), `pick_links` (`base_subtype`, or `subtype` in
`segments`) and `spark.find_nearby_pairs` (`subtype`). The 11 pair cases against a rail or
water segment (9 in `05_rail_in_street`, 2 ferry cases in `09_riverside_water`) check that
no road is ever scored against or linked to them. Five `must_not` segments in scenes are rail
or water too. The owner's view: road, rail and ferry datasets don't get mixed in practice;
these cases keep it that way. The 11 checks in `test_never_links_a_road_to_rail_or_water` test
an engine rule, not canary state: a failure there is a bug, and `known_failures.toml` can't
accept it.

## Known failures

`known_failures.toml` records the cases the engine gets wrong today (pairs in context in its
`[in_context]` table), each with a one-line
reason. It is recorded state, with no expectation that these get fixed. They run as
`xfail(strict=True)`, so a known failure that starts passing fails CI just as a new failure
does. Every canary failure message says how to accept the change: add, update or remove the case's
line, with a one-line reason, in a reviewed PR.

`test_pair` has none today. Until engine 0.3.0 it had 5, all stacked roads: the Autopista
Urbana Norte deck above the Anillo Periférico in Mexico City and Upper and Lower Wacker Drive
in Chicago, each in both directions, and the Tunnel des Almohades below its boulevard in
Casablanca. The model still scores them as the same road (0.54 to 0.69 with the
FEATURE_VERSION 2026-12-10.3 refit): it compares bridge, tunnel and level over the aligned
stretch since FEATURE_VERSION 2026-12-10.1 (#535), and the four physical features fixed 9 of
the 14 cases that failed before, the Beijing same-name cycle track among them (roadmap,
decisions log). Since engine 0.3.0 `score_pairs` also flags such a pair `physical_conflict`
(one line off the ground or on the other side of the ground over more than half of the
aligned stretch, where the other isn't), and `pick_links` never links a flagged pair unless
asked to (`allow_physical_conflict=True`). `test_pair` judges a pair as `pick_links` would,
so all 5 pass. 15 pair cases are flagged, all `no_match`, so `test_pair` judges those 15
by the flag and no longer by their probability. To keep the model measured on stacked roads,
`test_stacked_pair_score` checks each flagged pair's probability alone, as `test_pair` did
before, and records its state in the `[stacked_score]` table: the 5 above score 0.54 to 0.69
and are recorded there, and the other 10 score below the floor. A refit that moves one of them
across the floor changes state there. Whether a pair is flagged depends on its lines and tags,
not on the model. The owner's note: bridges and direct overlaps are a weak case, especially for
local data that may have no layering at all; these canaries are the yardstick for that
work. The probability is left as it is; the guard is policy (roadmap 1.6).

`test_pair_in_context` and the scenes pass the flag to `pick_links` too. In context it changes
nothing: each stacked way's own segment won there before. The `[in_context]` table is empty.

## Adding a case

1. Pick a situation whose answer doesn't depend on judgment, away from the label datasets'
   cities and the evaluation holdouts. (One case, the Seoul overpass, is in a city listed in
   `src/crosswalk/evaluation/regions.toml`; it had no labels when the set was made.)
2. Store the OSM way and Overture segment(s) as the existing cases do, with ids and versions,
   from a dated OSM extract and a named Overture release (record both if they differ from
   the file's `osm_extract` and `overture_release`). For a scene, keep the lines that matter
   and check that cutting the area down doesn't change the links picked.
3. Write `why` in one sentence.
4. Ask the repo owner to confirm the expected answer before it lands. If the engine gets it
   wrong today, record it in `known_failures.toml` in the same PR.

## Data and licences

OSM data © OpenStreetMap contributors, available under the Open Database License (ODbL),
from an extract of 2026-11-30. Overture Maps data from release 2026-11-18.0, used under
Overture's ODbL and CDLA terms (the transportation theme is ODbL; see
<https://docs.overturemaps.org/attribution/>).
