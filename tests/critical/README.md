# Critical cases

71 hand-picked situations, in real OSM and Overture geometry, that the engine must always get
right: an OSM way against an Overture segment where the geometry rarely changes and the answer
isn't in doubt. The repo owner checked every expected answer on 2026-12-10.

`test_critical_cases.py` runs them with the shipped engine model (`src/crosswalk/_model/`), in
the normal test job: no network, no `data/`, no training, a few seconds.

## Rules

- **Must pass.** A case that fails is a bug in the engine, unless it is listed in
  `known_failures.toml` (below).
- **Never used for training or tuning.** Not for a model, a threshold, a feature choice or
  link-picking constants. Keep it out of `labels/`, label stores, holdouts and split
  manifests. Its value is that nothing was fitted to it.
- **The answers belong to the repo owner.** Changing an expected answer, removing a case or
  adding one needs the owner's confirmation.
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
  A pair matches when `score_pairs` gives it a probability of at least `pick_links`' default
  floor (0.5). A `match` must also overlap at least 80% of `expected.stretch`, the part of
  the segment that Overture cut from that way.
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

## Rail and water segments

The engine takes road segments only (`crosswalk_engine.contract.ROAD_SUBTYPE`). Where the
segment's Overture `subtype` is given, rail and water segments are dropped wherever segments
enter: `score_pairs` (`base_subtype`), `pick_links` (`base_subtype`, or `subtype` in
`segments`) and `spark.find_nearby_pairs` (`subtype`). The 11 pair cases against a rail or
water segment (9 in `05_rail_in_street`, 2 ferry cases in `09_riverside_water`) check that
no road is ever scored against or linked to them. Five `must_not` segments in scenes are rail
or water too. The owner's view: road, rail and ferry datasets don't get mixed in practice;
these cases keep it that way.

## Known failures

`known_failures.toml` lists the cases that fail today, each with a one-line reason. They run
as `xfail(strict=True)`: when a change makes one pass, the test fails until its line is
removed, so a fix is always recorded. Removing a line because its case now passes is fine in
a reviewed PR (three of them score 0.53 today, so a refit can flip them); adding one needs
the owner.

Today's 14 are:

- **Stacked roads (13):** elevated roads above streets, streets above tunnels, and Upper and
  Lower Wacker Drive. The engine has no bridge, tunnel, layer or level input, so roads that
  line up in plan score as the same road. The owner's note: bridges and direct overlaps are a
  weak case, especially for local data that may have no layering at all, so they will stay
  hard; but they are worth trying.
- **A same-name cycle track (1):** in Beijing, a cycle track beside the street carries the
  street's name, and the class difference isn't enough to keep it below 0.5.

In context, `pick_links` already keeps most of these pairs out, because each way's own
segment wins; the pair tests check the score alone.

## Adding a case

1. Pick a situation whose answer doesn't depend on judgment, away from the label datasets'
   cities and the evaluation holdouts. (One case, the Seoul overpass, is in a city listed in
   `src/crosswalk/evaluation/regions.toml`; it had no labels when the set was made.)
2. Store the OSM way and Overture segment(s) as the existing cases do, with ids and versions,
   from a dated OSM extract and a named Overture release (record both if they differ from
   the file's `osm_extract` and `overture_release`). For a scene, keep the lines that matter
   and check that cutting the area down doesn't change the links picked.
3. Write `why` in one sentence.
4. Ask the repo owner to confirm the expected answer before it lands. Don't add a case that
   fails without also adding it to `known_failures.toml`, and only with the owner's consent.

## Data and licences

OSM data © OpenStreetMap contributors, available under the Open Database License (ODbL),
from an extract of 2026-11-30. Overture Maps data from release 2026-11-18.0, used under
Overture's ODbL and CDLA terms (the transportation theme is ODbL; see
<https://docs.overturemaps.org/attribution/>).
