# Hard and ambiguous matches

Some pairs of road lines have no single right answer. It depends on how the two networks are drawn and what the links are for. This page lists those cases, what we do now and why, and where the answer has changed.

It comes from Brad's reviews of road pairs in December 2026. It isn't a set of rules: [MATCHING_MERGING_RULES.md](MATCHING_MERGING_RULES.md) decides, and this page explains the cases where applying it is hard.

**When it's unclear, leave it unlinked.** Brad's priority is that a wrong match is much worse than a missed one.

## The answer depends on the use

The default suits linking data to stable Overture IDs. Other uses may want something else. These are suggestions, not measured results.

| Use | What goes wrong | For unclear pairs |
|---|---|---|
| Linking data to Overture IDs | A wrong link puts data on the wrong road | Leave unlinked |
| Copying street-level facts, such as names | Little: the next block is usually the same street | Linking is mostly harmless |
| Copying block-level facts, such as traffic counts or addresses | The next block gets this block's data | Leave unlinked |
| Finding roads that Overture lacks | An unlinked piece looks like a missing road | Link, or ignore short pieces inside junctions |

**One definition, different filters.** Labels and the model answer one question: is this the same physical road? Uses that need something else should filter the links afterwards, not get their own labels or model. New distance limits belong in the step that picks links, where they're easy to undo, not in the labels.

The plan is to tag unclear links with a reason, such as "next block" or "short piece in a junction", so each use can decide. Named profiles would be sets of those filters, built once a second real use needs them. See the [roadmap](ROADMAP.md).

## The cases

![One example of each case](screenshots/hard_cases.png)

*Map data: © OpenStreetMap contributors (ODbL) via the Overture Maps Foundation. City lines: Sydney (panels 1, 3, 8), Road Segment data © State of New South Wales (Spatial Services) / Transport for NSW, CC BY 4.0; Missoula (2), Montana State Library, public domain; Singapore (4, 6), LTA DataMall, Singapore Open Data Licence 1.0; Boston (5), City of Boston, PDDL 1.0; Hong Kong (7), Transport Department of the HKSAR Government via DATA.GOV.HK; São Paulo (9, 10), GeoSampa © Prefeitura do Município de São Paulo, CC BY-SA 4.0. Panel 9 was redrawn on 2026-12-12 from São Paulo.*

"Grouping" is the default way to pick links. "Interval" is the newer one, off by default (`MATCHER_LINK_ASSIGNMENT=interval`).

### 1. The next block
Both lines are on the same street, but they are neighbouring blocks. They overlap only because the two networks draw the junction a few metres apart.

- **Why it's hard:** name, class and direction all agree, and the lines do touch. It looks like a match until you ask whether the two *pieces* cover the same stretch.
- **Now:** labels say no match when each line has another line in the other network that carries it on past the overlap; under 10 m and under half of both lines only raises the question (MI-3, rewritten 2026-12-10 after the wide audit). The exception is a one-way carriageway leg at the end of a single line that runs between the two carriageways, where the leg has no city line of its own: a match (MI-3(d), 2026-12-13; case 7). Interval still drops these by the numbers; grouping only under 5 m.
- **Example:** Gascoigne Road, Sydney, 7 m.

### 2. A larger shift
The same situation, but the junctions are more than 10 m apart.

- **Why it's hard:** nothing about the situation changes at 10 m. The limit comes from three roads where Brad kept overlaps of 12–16 m.
- **Now:** match.
- **Example:** George Elmer Drive, Missoula, 16 m.

### 3. A junction drawn differently
One network has a single junction where the other has several, or a fork where the other has a triangle.

- **Why it's hard:** it's more than a shift, so sliding one network doesn't line them up. No piece on one side has a true equivalent on the other.
- **Now:** decided one by one. The ones we looked at stay match, without much confidence.
- **Example:** South Parade, Sydney.

### 4. A short piece between two carriageways
Overture draws a divided road as two lines, with a short piece of the cross street between them. The city draws one line, so its junction falls in the middle of that piece.

- **Why it's hard:** the city has no equivalent piece. Each of the two city blocks covers about half of it, so a few centimetres can decide which side of the 50% limit a block falls on.
- **Now:** labels match the piece to the block that carries its clearly larger share, and to neither when the shares are near-even (MI-3). Interval drops a block that covers less than half of the piece and under 10 m, so where no other city line runs along the piece it can end up with no link. Grouping drops these only under 5 m.
- **Example:** Choa Chu Kang Avenue 3, Singapore, 43% of a 13 m piece.

### 5. A city piece across a junction
The reverse of case 4: the city has a short piece inside the junction, and two Overture blocks meet in the middle of it.

- **Why it's hard:** it belongs to both blocks or to neither.
- **Now:** no rule. Brad picked both blocks and marked the answer unsure.
- **Example:** Massachusetts Avenue, Boston, a 12 m piece.

### 6. A fork
The two networks split a road at different points, so one branch runs along the shared part of the other network for a while.

- **Why it's hard:** along that stretch the lines really are close and parallel, but the branch is a different road.
- **Now:** interval links the two examples, and Brad questioned both links. Extending the junction rule to 15 or 20 m where another city line covers the stretch didn't fix either example, and at 20 m it dropped links that looked right.
- **Examples:** Phillips Avenue, Singapore, 13 m; a track named Arthurs, Sydney, 15 m.

### 7. A short centreline inside a junction
The city draws two carriageways that merge into one short line at each junction. Overture keeps them apart.

- **Why it's hard:** one centreline may match both carriageways (MI-2), but these pieces are only a few metres long and lie between them.
- **Now:** interval drops links under 10 m when a longer city line covers the same stretch. Brad also questioned these links, so dropping them fits.
- **Labels (2026-12-10):** MI-2 now says that where one network draws a single line and the other two carriageways, the single line matches both, including the short pieces inside a junction. Whether to link such a piece is still the link step's call.
- **Labels (2026-12-13, Brad):** a one-way carriageway leg that overlaps only the end of the single line at a junction is a match too (MI-3(d)), whatever the shares, instead of a shift overlap: it is the leg's best available match. It holds only where the single line runs between the two carriageways and the leg's own stretch has no city line of its own between them. Where it has one, that line is the leg's match, and an end overlap with the next block's line stays a shift overlap; so does a single line against a single line. Four labels changed to match in #580. Rules 1 and 2 can still drop such links.
- **Examples:** To Kwa Wan Road and Oi Shun Road, Hong Kong.

### 8. A roundabout
One network draws a full circle or spokes to its centre. The other draws a different shape, or stops at the edge.

- **Why it's hard:** the lines cross and run side by side without being the same piece.
- **Labels (2026-12-13, Brad):** five rules.
  1. A ring piece where the other network draws only a node, or a line through, has no counterpart: no match (MI-3(e)).
  2. A spoke, a line from the ring's rim to its centre where the other network draws the ring without one, matches no ring piece, and no approach unless it is the approach's own line carried on (MI-3(e)).
  3. A stub matches every piece of a cul-de-sac loop when it enters the loop (it ends inside it or runs through its neck), and none when it stops at the neck. A loop is a compact face of at most 200 m round hanging from one node; a loop street round a block is an ordinary street (MI-2). A turning circle at the end of a divided road, whose only arms are the road's two carriageways, is a loop too, and a service driveway that dead-ends off a loop is not an arm (Brad, 2026-12-15).
  4. Two rings cut at different points: no rule change yet. Pairs overlapping a quarter to a half of the shorter arc are labelled both ways; 20 drawn pairs from that band go to Brad first.
  5. A ring drawn smaller or larger is the same ring, matched arc to arc by angle, wherever in the junction's width it is drawn (MI-2).

  No existing label was changed.
- **Link picking** has no dedicated identity test for rings or turning loops. Spokes with an overlap under 5 m that covers less than half of both lines are still dropped as slivers. The proposed ring guard, loop rule and tags for unlinked pieces were parked before link evaluation. The detector they needed distinguished rings, loops and block faces in 86 of 100 audited shapes, below the target of 95 ([roadmap](ROADMAP.md#decisions-log), 2026-12-15).
- **Examples:** Blamey Street, Sydney, which interval links with a confidence of only 0.52, and a piece inside the Queen Street roundabout, Sydney, which it doesn't link. Brad questioned both links.

### 9. Two city lines along one Overture road
They can be two carriageways or the same road drawn twice, and the city data often doesn't say.

- **Why it's hard:** for two carriageways both links are right. For a duplicate, one would be enough.
- **Now:** both link in interval. Grouping may keep only one.
- **Example:** Avenida da Liberdade, São Paulo, where the two city lines are nearly identical.

### 10. A street or a footway
The city calls it a residential street because there are houses. OpenStreetMap calls it a footway because it is narrow and unpaved.

- **Why it's hard:** it's the same way on the ground, but the classes say otherwise. In most places a footway beside a street is a separate sidewalk.
- **Now:** match when the footway is the only candidate. When a road runs along the same stretch, interval doesn't link the street to the footway. Brad advised not to give this case too much weight.
- **Example:** an unnamed street in São Paulo.

### 11. Stacked roads (not in the picture)
A flyover runs above a street, so on a flat map the two lines lie side by side or on top of each other.

- **Why it's hard:** it looks like one road, and two names can look like an old and a new name for the same street. The level or bridge information that tells them apart isn't visible in a plain drawing, and the city data may not have it.
- **Now:** different roads, so no match (MI-1). When reviewing, check the level, the bridge flag and whether both networks have both roads.
- **Example:** Chatham Road North and the East Kowloon Corridor above it, Hong Kong. Overture has the corridor as a bridge on level 2. The city has both roads too, but puts them on the same level.

### 12. A single centreline the whole way (not in the picture)
The city draws one centreline down the middle of a divided road, through its junctions, and Overture draws the two carriageways. This is the main case for city networks that draw their arterials as single lines, and the one Christchurch's held-out data tests; case 7 is the variant where the city's carriageways merge into a short piece at each junction.

- **Why it's hard:** along the middle, MI-2 says the centreline matches both carriageways. At each junction the centreline is split, and a carriageway leg can overlap the end of the next centreline piece by a few metres.
- **Labels (2026-12-13, Brad):** a leg that overlaps only the end of a centreline piece matches it when the leg has no centreline piece of its own between the carriageways (MI-3(d)); a leg that does have one is a next-block shift, no match (MI-3(a)). A leg straddling the node between two pieces is decided by its larger share (MI-3(c)).
- **Now:** rule 4 allows a two-way centreline to link to both carriageways when the direction and offset tests pass. Rules 1 and 2 can still drop short junction-end links.
- **Related cases:** see the [four junction-leg corrections](../labels/corrections/2026-12-13_junction_leg.csv).

### Short overlaps between footpaths
Brad kept two overlaps under 5 m as matches, both between footpaths. One reason was that "there's nothing else here it would possibly match to". Making that a general rule for roads didn't work: it mostly kept roundabout spokes and pieces between carriageways. Instead, pairs of foot or cycle ways have a lower coverage limit. See [the study](../research/sliver_span_2026-12/README.md).

## Where the answer changed

| Date | Question | Before | After |
|---|---|---|---|
| 2026-12-07 | 67 road pairs labelled `match` with under 5 m of overlap and 10–50% coverage | All match | 59 no match, 6 unsure, 2 match |
| 2026-12-08 | How much coverage saves a link under 5 m | 10%, then 20% was considered | 50%, or 10% between foot and cycle ways |
| 2026-12-08 | How far apart the same junction may be (case 1) | 20 m | 10 m |
| 2026-12-08 | Two city lines along one road (case 9) | Link only the better one | Link both |
| 2026-12-09 | 31 short pieces labelled `match`, mostly inside junctions (cases 1, 3 and 4) | All match | 26 no match at first look and 3 after a closer one; 2 stay match (labels pending a later audit, except those the 2026-12-10 wide batch decided) |
| 2026-12-10 | 94 human pair labels an LLM audit of 264 flagged as likely wrong, mostly where the model disagreed with the label; MI-1 to MI-4 clarified the same day | 86 match, 8 no match | 81 match → no match, 6 no match → match, 7 confirmed |
| 2026-12-10 | 85 pairs a wide, rule-driven LLM audit put in a batch, approved by rule: 81 shift overlaps at a junction, split point or road end (MI-3), 4 crosswalk–sidewalk corners (MI-1) | All match | All no match |
| 2026-12-10 | What answers the shift question (cases 1 and 4) | Under 10 m and under half of both lines | The counterpart and larger-share tests (MI-3); the numbers only raise the question |
| 2026-12-10 | 112 more pairs from the wide audit, decided by Brad one by one or by the counterpart test | 109 match, 3 no match | 87 match → no match, 9 match → unsure, 1 no match → match, 13 confirmed, 2 already no match from the batch |
| 2026-12-13 | A one-way carriageway leg that overlaps only the end of a single city line between the two carriageways, at a junction (case 7; MI-2 against MI-3(a)) | No match (shift overlap, MI-3(a)) | Match, whatever the shares, unless the leg's own stretch has a city line between the carriageways (then a next-block shift, no match) (MI-3(d)). Four labels changed in #580 |
| 2026-12-13 | Next-block audit (#585) | 60 matches | 59 no match and 1 unsure. See the [correction ledger](../labels/corrections/2026-12-13_nextblock.csv). |
| 2026-12-13 | Rings and cul-de-sac loops (case 8): a ring piece against a node or a line through; a spoke; which pieces of a loop a stub matches; a ring drawn smaller or larger | No rule (spokes under 5 m dropped as slivers) | Ring piece and spoke: no match (MI-3(e)). Stub entering a loop: every piece; stopping at the neck: none. Smaller or larger ring: same ring, arc to arc (MI-2). Rings cut at different points: no change until 20 pairs are labelled. Labels not changed |
| 2026-12-15 | A turning circle at the end of a divided road, with a stub reaching its centre (case 8) | Ring: the stub enters the ring, so no match (MI-3(e)) | A loop, since it is a road end: the stub matches every piece (MI-2). A service driveway that dead-ends off a loop is not an arm. Labels not changed |

Most changes went from match to no match. The original labels followed a rule that any shared stretch is a match, however short. The 2026-12-10 audit's changes are in `labels/corrections/2026-12-10_audit.csv` (confirmations in `2026-12-10_audit_confirmed.csv`), applied and retrained on the same day. Of the 2026-12-07 review's 59 no matches, 52 were applied on 2026-12-10 through `labels/corrections/2026-12-07_short_overlap.csv`; the other 7 were already corrected by the audit (`2026-12-07_short_overlap_confirmed.csv`). Of the 140 labels the same-junction rule picked on 2026-12-08 and 2026-12-09 (draft #507, not merged), 60 were decided in the wide audit's batch (`labels/corrections/2026-12-10_wide_batch.csv`); 36 more were decided with the wide audit's other pairs (`labels/corrections/2026-12-10_wide_individual.csv`, confirmations in `2026-12-10_wide_individual_confirmed.csv`); the other 44 keep their labels until a later audit, listed in `labels/corrections/pending/short_overlap_rule_2026-12-08.csv`.

## Using this page

- **Labelling:** apply the rules first. If a pair is still one of these cases and the rules don't settle it, use `unsure`.
- **Evaluating:** a disagreement on these cases isn't clearly an error. Report them separately where they could change a conclusion.
- **Changing a rule:** check it against these cases, but don't tune it to them. There are few, and they were picked because they're hard.
- **Adding a case:** say what it looks like, why it's hard, what we do now, and give an example.

## Pairs to report separately

`match` is the current label. The others have no label: Massachusetts Avenue was picked in a separate review of whole roads, and "linked" or "not linked" is what interval does with one test model.

| Road | Case | Dataset | Overture ID | City ID | Now |
|---|---|---|---|---|---|
| Princes Highway | short overlap | `au_sydney_roads` | `d8df6e9f-4c78-4b33-8a4d-703d1846fc94` | `au_sydney_408437_88be0e36b5` | `match`, marked unsure |
| Rua Tietê | short overlap | `br_sao_paulo_roads` | `88547cf2-ea7e-4cdc-893d-f114af7358ec` | `sp_road_421_88a8107105` | `match`, marked unsure |
| Cycleway, no name | short overlap | `fi_helsinki_roads` | `40c40d03-9c4a-4425-8df0-4d996736b28b` | `hel_road_6a167c49-b036-4c43-91e2-702083e395b6:4_881126d2e3` | `match`, marked unsure |
| Van Nijenrodeweg | short overlap | `nl_amsterdam_roads` | `8bbbc4fc-e56d-4667-a374-d5d6f87636d9` | `ams_road_600761923.0_8819695045` | `match`, marked unsure |
| Telok Blangah Street 31 | short overlap | `sg_singapore_roads` | `5d6ae8f6-63aa-4dc2-a11c-a58b2b03e4bb` | `sg_road_c1fc02500f6a_886520d803` | `match`, marked unsure |
| Dundee Court | short overlap | `us_fort_collins_streets` | `adee8da8-799f-4e48-b223-07ee0f311a26` | `fc_street_5732_8826aa5325` | `match`, marked unsure |
| South Parade | 3 | `au_sydney_roads` | `da04ede6-db06-4244-80ae-f95812679853` | `au_sydney_2338391_88be0e26d1` | `match` |
| Massachusetts Avenue | 5 | `us_boston_streets` | `031ee08a-a821-4305-882b-e6f2ea5f5542` | `us_boston_streets_2080_882a306633` | picked, marked unsure |
| Massachusetts Avenue | 5 | `us_boston_streets` | `bedb964a-1c33-4760-9283-3e98a499ee74` | `us_boston_streets_2080_882a306633` | picked, marked unsure |
| Phillips Avenue | 6 | `sg_singapore_roads` | `47396995-9664-43df-aaee-5389648d0a9e` | `sg_road_7d1a8bfc8b44_8865263657` | linked, questioned by Brad |
| Arthurs (track) | 6 | `au_sydney_roads` | `a2e6d223-be47-4b3d-b23d-85c5113864c7` | `au_sydney_2508362_88be0e2ea9` | linked, questioned by Brad |
| Blamey Street | 8 | `au_sydney_roads` | `a2f61ab2-8669-4256-9bf6-6368d3f584c9` | `au_sydney_2341822_88be08c857` | linked, questioned by Brad |
| Queen Street roundabout | 8 | `au_sydney_roads` | `5a35b2bd-dfcc-4774-9421-9ee44de02279` | `au_sydney_2244872_88be08c925` | not linked, as Brad expects |
| Oi Shun Road | 7 | `hk_hongkong_roads` | `0af91fe0-0cf9-4f22-a886-7d06d4711e9a` | `hk_hongkong_63594_88411c86c9` | not linked, as Brad expects |
| To Kwa Wan Road | 7 | `hk_hongkong_roads` | `6bd4200d-c2f8-4abb-99e0-0c43620ef210` | `hk_hongkong_103568_88411c86b9` | not linked, as Brad expects |
| Chatham Road North | 11 | `hk_hongkong_roads` | `37a2e01a-a11a-470e-9aec-77f30ed63a6b` | `hk_hongkong_104620_88411c8695` | not linked, different roads |
