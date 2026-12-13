# E6: virtual centrelines (2026-12-13)

## Status: parked (2026-12-13)

**Outcome: E2 is validated on precision.**
- Added links: 4 wrong of 367 across both checks (about 1.1%, 95% upper bound about 2.8%).
- All 4 come from the extended rule 4 exception for pairs owned by a run.
- 0 of the 286 links that came through the virtual line were wrong.
- For comparison, today's engine on labelled development links is about 1.9% wrong (5.8 wrong
  against 303 matches).

**The second check's "fail" is not why E6 is parked.** Its bar of 0 came from scaling 1 of 100
down to a pool of 67, which was too strict.

**Why parked: no simplification.**
- Rule 4's exception stays: E2 needs it, and it also makes 515 links where both networks draw two
  lines and 862 others.
- The gain is concentrated in Singapore and Tunis.
- The engine would take on a detector, fitting code and run-aware tiling, and the production
  value is unclear.

**To revisit,** for a consumer with centreline-only data: ship E2 *without* the extension. That
needs a fresh confirmation draw (Singapore and Tunis; the other cities' pools are exhausted) and
run-aware Spark tiling.

**Known bugs fixed along the way,** for anyone reusing segruns:
- Side colouring now runs through continuations (tag v5, `segruns.colour_sides`).
- Arms are compared on identical footprints: runs next to test tiles are left out of both.

The history below is kept as it was written.

**Earlier status: E2 passes its first check (2 of 300) but fails its second outside Singapore and Tunis (2 of 67, bar 0); every failure comes from the extended rule 4 exception. Arms B, B10 and D fail.** No engine PR: that is Brad's call. Arm B fails the precision check; arm D fails stopping rule 5; B10 fails its own check (10 of 300). After the first
checkpoint (below, from "Bar table so far"), a review of the chain detector's misses proposed a
second detector that pairs segments instead of chains. Brad approved building it, auditing it
as the first gate, and then running arms B, C, C0 and R. The audit passed on its third draw
after two revisions of the loop guard (the second approved by Brad). Arm B adds about 2,400
links a seed without moving labelled wrong links, but a blind check of 300 of its added links
finds 57 wrong (bar: 3): its expansion step links carriageway pieces that only touch the end of
a centred city line at a junction. Arm C loses 6 labelled matches and drops 57 of 60 drawn
second carriageways, so rule 4's exception stays. Arm D (a twin trained without the run-member
centre pairs) cuts like-for-like wrong matches by 5.2 at 0.5 but none at matched recall, and
loses 7.4 labelled matches a seed at link level. E6 is exploratory: its thresholds were set on
development data, and no held-aside region was used.

## Stage 2: the segment-pairing detector and the arms (2026-12-13)

### Stopping rules for this stage

| Rule | Result |
|---|---|
| 1. Audit: at least 108 of 110 right; unnamed closed runs kept only if their stratum is 90% right | **Pass** on draw 3 (110 of 110; unnamed 100%), after the loop guard's second revision |
| 2. Labelled wrong links don't rise at all, and no dataset's rises by 2 or more | B, C, C0 **pass** (5.8, as A, every dataset and seed). R **fails** (11.0; Fort Collins up 3 in a seed), as expected; run once for the record |
| 3. At most 2 of 60 drawn added links wrong | Passed on working verdicts (0 wrong, 2 unsure), but **overturned** by the blind 300-link check of arm B (57 wrong; bar at most 3 of 300). 12 of the 60 had under 5 m of along-overlap and were judged right then; MI-3(c), which overrides MI-2 for pieces inside a junction, makes most such pieces wrong |
| 4. Arm C loses at most 1 labelled match, and at most a third of 60 drawn lost links are true second carriageways | **Fails** on both: 6.0 matches lost a seed; 57 of 60 lost links are second carriageways |
| 5. Arm D: like-for-like wrong matches fall in at least 4 of 5 seeds and by 5 or more in the mean, with link-level matches held | **Fails**: −5.2 at 0.5 in 5 of 5 seeds, but −0.6 at matched recall, and labelled matches fall 303.0 → 295.6 a seed on arm B's linking |

Rule 4 failing means the exception stays as a fallback and nothing is simplified. Arm C failed,
so no held-aside check was started (it would only follow a pass).

### The detector (`segruns.py`)

- **Pairs on segments.** Each eligible segment (one-way over its length, a street class, not
  `link`) is sampled at 2.5 m cell centres. A sample pairs with its nearest opposing segment:
  antiparallel within 20°, 4–30 m apart, on the dataset's driving side, no third street line
  between, the next candidate at least 0.5 m farther, and the partner pairing back (mutual).
  Paired samples join into a run along a segment, across a continuation at a node, across up
  to 10 m unpaired, and to the partner's sample opposite; the partner may change.
- **No steadiness test over the whole run.**
- **Closure:** within 60 m of the paired stretch, one side arrives at a node the other leaves.
- **Acceptance:** no name conflict over half the run, and 30 m or more with agreeing names or
  closure, or under 30 m with closure. Names alone never accept a short stretch.
- **Wedge legs:** within 60 m of such a split or merge node, legs pair at up to 45° and down to
  0.5 m apart, if their names don't conflict.
- **Roundabout guard:** segments on a small round face of one-way lines never pair.
- **Loop guard, first revision (`v3`):** segments on a face up to 600 m round, bounded only by
  one-way lines that other lines join at one node at most, never pair (dead-end turning loops).
- **Loop guard, second revision (`v4`, the default):** also a face joined at exactly two nodes
  when the longer side between them is a detour (at least 1.4 times the straight distance and
  1.4 times the shorter side), the two sides circulate (one goes from the first node to the
  second, the other back), and the detour names no street the shorter side lacks. That is the
  drop-off loop beside a lane's one-way end (Benoi Lane, Soon Lee Street). Lenses, divided
  bends, a one-way service road beside a carriageway, and a city block of one-way streets
  beside a divided road (London Wall) are kept.
- Unit tests on made-up geometry: `test_segruns.py` (23 tests).

Development tiles, 11 cities:

| Detector | Accepted runs | km | Exception pairs owned | By metres | Labelled matches outside |
|---|---|---|---|---|---|
| Chains (stage 1) | 1,897 | 833 | 65.8% | 80.1% | 10 |
| Segment pairing, as first audited (`v2`) | 3,116 | 946 | 92.0% | 95.2% | 1 |
| With the loop guard (`v3`) | 3,089 | 945 | 91.9% | 95.1% | 1 |
| With its second revision (`v4`) | 3,085 | 944 | 91.9% | 95.1% | 1 |

The second revision removes 4 runs (0.13 km), all in Singapore; all are teardrop drop-off
loops at a lane's end (drawn: `vc.py audit2_removed`). A first version of it, with no
circulation or name test, removed 47 runs, among them plain lenses and London Wall; those
drawings led to the two extra tests before draw 3 was looked at. The one labelled match outside
is a 5 m leg in Singapore. Unnamed runs accepted on closure: 206 (`v4`), 116 in Tunis.

### The audit (`audit2.py`, `audit2_verdicts.csv`)

110 accepted development-tile runs a draw, strata exclusive in this order, uniform within each
(frames holding a test-tile road or segment skipped):

| Stratum | Rule | Draw 1 (`v2`) | Draw 2 (`v3`) | Draw 3 (`v4`) |
|---|---|---|---|---|
| U | unnamed, closed | 19 / 20 | 20 / 20 | 20 / 20 |
| T | T-junction triangle: named, under 60 m, wedge-heavy, closed at one end, the other end at two nodes 5–60 m apart on a street | 10 / 10 | 10 / 10 | 10 / 10 |
| W | wedge-heavy (over half paired at more than 20°) | 17 / 20 | 17 / 20 | 20 / 20 |
| S1 | under 10 m, closed, named | 15 / 15 | 15 / 15 | 15 / 15 |
| S2 | 10–30 m, closed, named | 20 / 20 | 20 / 20 | 20 / 20 |
| L | 30 m or more, unsteady gap | 14 / 15 | 15 / 15 | 15 / 15 |
| X | 30 m or more, the rest | 10 / 10 | 10 / 10 | 10 / 10 |
| **All** | | **105** (3 wrong, 2 unsure) | **107** (2 wrong, 1 unsure) | **110** |

A run is right when it is two carriageways of one road over at least 90% of its length; a
T-junction triangle is right when its legs are one road's two one-way legs, open at 45° or
less (Brad). Verdicts are working judgements, **not labels**. Seeds: 20261213, 20261214,
20261215.

- **Draw 1 failed** (105): dead-end turning loops (3 of the 5 misses), two winding one-way
  roads in Hong Kong, and a leg running off elsewhere.
- **Draw 2 failed** (107): two Singapore drop-off loops joined at two nodes (Benoi Lane, Soon
  Lee Street), and an unsure Boston junction (North Street into Norton Street) where the
  carriageways cross. Its verdict stands unchanged; that run is still accepted under `v4`.
- **Draw 3 passed** (110). Low-confidence calls are noted in the CSV: Nieuwezijds Voorburgwal's
  two sides across the tram tracks (6 m at a 29.7 m gap); Rua Rui Barbosa splitting into its
  northbound leg and a connector from the viaduct; Commonwealth Avenue running on as Brighton
  Avenue, with 93 m of one side (under 4%) on the outer service road at Packard's Corner.
- **How "45°" was measured.** In all three draws, a triangle's opening is the angle between its
  legs at the split, as the detector measures it (heading over about 10 m). Measured instead as
  the island's apex angle (the chords from the split to each leg's far end), 9 of draw 3's
  triangles open wider than 45° (up to 115°), and so do 3 in draw 1 and 5 in draw 2. One Hong
  Kong run (43° at the split, 115° by chords) was drawn in all three draws and judged right each
  time. Under the chord reading every draw fails. **Brad should confirm the reading.**

### Virtual centrelines, fits and linking (`virtual.py`, `vscore.py`, `entity.py`)

As in the design note (sections 2–4): a line through the midpoints of each accepted run, cut
into pieces about a segment long; city lines within 50 m scored by #574's leave-one-region-out
models (no retrain, no new feature); a fit needs probability 0.8 or more plus the score-free
centre, length, no-rival and names gates, off test tiles; fits are added to #574's pairs, their
members' rows absorbed, `pick_links` run with the real segments' junctions, unchosen fits
restored for a second pass, and chosen fits expanded to their members (`via_virtual`).
Nothing in `engine/` changes: rule 4 or rule 2 is swapped at run time.

13,623 pieces (1,731 km, test tiles included); 139,497 candidate rows; 2,569 fits a seed. Of
the rows scoring 0.8 or more (14,906), the centre gate rejects 9,556, no-rival 6,483, length
1,623 and names 883. Boston has only 54 fits: the city mostly draws both carriageways.

### The arms (mean of seeds 42–46, against arm A run on the same main)

| Arm | Wrong links (of 421) | Competing | Matches (of 332) | Links, development roads | Added | Lost | Via virtual |
|---|---|---|---|---|---|---|---|
| A | 5.8 | 12.2 | 303.0 | 133,100 | | | |
| B: fits, absorb, expand | 5.8 | 22.2 | 304.0 | 135,388 | 2,387 | 99 | 5,623 |
| C: B, rule 4's exception only inside runs, with the centre-fit test | 5.8 | 17.6 | 297.0 | 134,186 | 2,474 | 1,388 | 5,621 |
| C0: B, no exception | 5.8 | 17.6 | 297.0 | 134,118 | 2,461 | 1,443 | 5,628 |
| R: B, rule 2 off | 11.0 | 22.2 | 307.0 | 136,590 | 3,599 | 109 | 5,623 |

- **B** gains one labelled match (Singapore row 3707, every seed) and moves no labelled wrong
  link. Its 10 extra competing links a seed are all virtual links in Tunis, on curated roads
  that link one carriageway (second carriageways, which the labels can't judge).
- **C and C0** lose 6.0 labelled matches a seed net, the same rows in both (Sydney 1.0,
  Singapore 1.8, Boston 0.2, Fort Collins 3.0). The centre-fit test passes few roads, and roads that pass get a fit anyway,
  so C hardly differs from C0.
- **R** adds 5.2 wrong links a seed (Fort Collins, Boston, Hong Kong): rule 2 stays.
- No dataset's wrong links rose by any amount in B, C or C0, in any seed.

**Arm A's tie order on current main** (competing 12.2, #574's cache 11.2): 26 rows a seed
differ, and only 2 of them a seed (Helsinki, Singapore) are among any arm's changed rows.
Against #574's cache, every arm's wrong links and matches read the same and its competing
links read exactly 1.0 higher. No comparison or verdict changes.

### The drawn changes (`changes.py`, `change_verdicts.csv`)

60 added and 60 lost links of arm C, seed 42, development tiles, dealt round the cities.

| | Verdicts |
|---|---|
| Added (56 via virtual, 4 re-chosen) | 58 right, 0 wrong, 2 unsure (both re-chosen by C's rule 4) |
| Lost (36 run members, 24 outside runs) | 57 true second carriageways or lens, splitter and triangle legs; 1 wrong link rightly lost (a Hong Kong bypass tunnel's line on the surface road); 2 unsure junction pieces |

Arm B's added links are C's virtual links, so the added sample also speaks for B.

### Arm B precision check: 300 added links (`bcheck.py`, `bcheck_verdicts.csv`)

300 of arm B's added links in seed 42, development tiles only, drawn with seed 20261216 and none
of the 60 drawn before: at least 15 a city where the pool allows, the rest by largest remainder
in proportion to the links added. Each was drawn in the house style (context and zoom panels;
the city line dark blue, the Overture segment red, no arm, route, score, other links or V lines)
and judged blind against the canonical rubric (MI-2, MI-3 (a)–(d)): Sonnet first, Opus again on
every no_match or unsure, Fable a final pass on what was left.

| City | Drawn | Wrong | Unsure |
|---|---|---|---|
| Singapore | 110 | 9 | 1 |
| Tunis | 48 | 4 | 1 |
| Sydney | 21 | 3 | 0 |
| Hong Kong | 20 | 13 | 0 |
| Amsterdam | 18 | 7 | 0 |
| Helsinki | 18 | 2 | 0 |
| Fort Collins | 16 | 6 | 0 |
| London | 15 | 8 | 0 |
| São Paulo | 13 | 2 | 1 |
| Boston | 12 | 3 | 0 |
| Missoula | 9 | 0 | 0 |
| **All** | **300** | **57** | **3** |

**Bar: at most 3 of 300 wrong. Fails.** Wrong rate 19.0%; 95% upper bound 23.9% (Clopper–Pearson,
two-sided). Escalation: Sonnet 167 match, 93 no_match, 40 unsure; Opus turned 67 of the 133
into matches; Fable turned 6 of the remaining 66 into matches and left 57 wrong and 3 unsure.

- **Causes of the 57:** 37 are short pieces straddling a city node with the larger share on the
  next city line, or near-even shares (MI-3(c)); 15 are end overlaps where the segment has its
  own city line further on (MI-3(a)); 3 pair with the other carriageway where both networks
  draw two lines; 2 are a slip lane and a footway (MI-4). 55 came through expansion (via
  virtual), 2 were re-chosen.
- **Why:** expansion links a member when 3 m of its mapped span lies inside the fitted stretch.
  A carriageway piece that crosses the node at the end of a centred city line clears 3 m
  easily. The wrong links' along-overlap with the city line has median 4.1 m (right: 39.5 m).
  In this sample a 10 m floor would keep 4 of the wrong links and drop 34 right ones. The
  sample can't be used to set a floor; a new rule would need a fresh draw.
- **Redrawn frames:** frames are capped at 400 and 700 m, so on a long city line the plain
  frame missed a short segment. 30 of the 300 cut the overlap (2 didn't show the segment at
  all). They were redrawn on the overlap (`bcheck_redraw`; `bcheck.frames` keeps the plain
  frame wherever it already shows the overlap) and judged again from the start; their first
  verdicts were discarded.

### Arm D: a twin without the run-member centre pairs (`armd.py`)

**Tag** (design sections 4 and 6): a label row whose segment is a member of an accepted run
(tag v4; legs and tapers included), whose city line passes the centre gate against a virtual
piece of that segment, and whose offset is 2–10 m. Runs are detected on each labelled dataset's
raw network cropped to 600 m around its labelled segments. No model score is used.

| Step | Matches | No-matches |
|---|---|---|
| Label rows | 2,031 | 1,730 |
| Segment and road found | 1,987 | 1,710 |
| Segment a run member | 250 | 189 |
| City line passes the centre gate | 132 | 44 |
| Offset 2–10 m: tagged | **128** | **19** |

**Pair level** (E5's harness and seeds; LORO out-of-fold; "like-for-like" leaves out D's tag):

| | Wrong at 0.5 | By seed | Missed | Wrong at matched recall |
|---|---|---|---|---|
| Base | 182.4 | 181, 180, 180, 183, 188 | 272.4 | 181.6 |
| Twin (128 tagged matches out) | **177.2** | 175, 177, 175, 180, 179 | 281.2 | 181.0 |
| Twin, all 147 tagged out | 179.8 | | 282.0 | |

**Link level** (arm B's linking with the twin's calibrated scores on the real and virtual rows;
mean of seeds 42–46, against arm A on the same main):

| Arm | Wrong links | Competing | Matches | Links |
|---|---|---|---|---|
| A | 5.8 | 12.2 | 303.0 | |
| B | 5.8 | 22.2 | 304.0 | 165,063 |
| **D** | 5.2 | 22.0 | **295.6** (296, 297, 296, 296, 293) | 163,227 |

On #574's linking alone the twin gives 5.2 wrong and 294.6 matches. Matches fall in Sydney,
Singapore, Fort Collins, Boston, Helsinki, Hong Kong, Tunis and Amsterdam.

**Against E5** (184.4 → 183.2 on E5's like-for-like rows): on the same rows D's twin gives 178.2
at 0.5 but 185.6 at matched recall (base 183.6, E5's twin 184.6). D's tag removes more matches
(128 against 109; 74 in both) and they are scored lower (mean −0.12), so the 0.5 cut moves
further down the score curve: a threshold shift bought with misses (+8.8 like-for-like, +18.4 on
the tagged matches), as E5's random-drop controls predicted. **Why D's tagging differs:** E5
needs a sibling pair from #576's detector and a city line lying between the segment and its
sibling at the segment's midpoint; D needs run membership from the segment-pairing detector
and the stricter centre gate along the fitted stretch. The 54 matches only D tags are all
pairs E5's detector didn't find (legs, tapers and runs its sibling test misses); 34 of the 35
only E5 tags are run members whose city line isn't centred (drawn nearer one carriageway). D
also tags 19 no-matches against E5's 14.

### Arm B10: expansion only with 10 m (the last B round; rule committed in 3d2aba07 before any run)

B10 is arm B with one change: a member is expanded only with 10 m of its mapped span inside the
fitted stretch, or with B's 3 m or half-the-member rule where it is the whole of its run side.
Run on main at e26421b8 (engine 0.6.1), arm A rerun there, mean of seeds 42–46:

| Arm | Wrong links | Competing | Matches | Added | Lost |
|---|---|---|---|---|---|
| A | 5.8 | 11.2 | 303.0 | | |
| B | 5.8 | 21.2 | 304.0 | 2,387.2 | 98.8 |
| B10 | 5.8 | 21.2 | 302.0 | 1,824.8 | 438.8 |

- B10 keeps 76.4% of B's added links and adds none of its own; the added segments' length
  falls from 294.2 to 270.4 km a seed. It loses 2 labelled matches (Singapore rows 12246 and
  7913) and 340 more of arm A's links than B: rows absorbed at 3 m but no longer expanded.
- **Precision check** (`b10_draw`, seed 20261217, fixed frames, none of the 360 drawn before;
  Boston and Missoula had no links left to draw): **10 wrong, 0 unsure of 300. Fails** (bar 3;
  rate 3.3%, 95% upper bound 6.0%). Sonnet 243 match, Opus turned 45 of 57 back, Fable 2 of 12.
  Wrong: 4 end touches where the member's own alignment has nothing in the fitted stretch but
  its padded mapped span passes 10 m (London, two in Hong Kong, Singapore); 2 connectors
  re-chosen once their neighbours were absorbed (Fort Collins, Sydney); 2 roads where both
  networks draw two lines (Sydney, Tunis); 2 pieces straddling a city node (Helsinki,
  Singapore). Verdicts in `b10check_verdicts.csv`.

### Arm E2: virtual fits through rules 0–6 (registered before any run or draw)

From the review folder's AUDIT.md, sections 3–5. That audit read the old 360 judged cases, so
the rule is fitted to them, and only E2's fresh draw counts as evidence. The rule, exactly as
registered (`entity.E2_*`, `entity.run_e2`):

1. No virtual row, no absorb, no second pass, no expansion. A fit (gates passed, p ≥ 0.8) gives
   its probability to its members' own rows (the larger of the two), and `pick_links` runs on
   the real rows alone, so rules 0–6 apply to every link.
2. A member row gets the fit's probability only when its own alignment on the road (no padding,
   nothing from the other side) lies in the fitted stretch for at least 20 m or 80% of the
   member (`E2_MIN_M`, `E2_MIN_SHARE`, the length gate's own numbers).
3. The member's own name must not clash with the road's (the fit gate's name test, per member).
4. Rule 4's carriageway exception also covers two segments facing in one accepted run, for a
   road whose fit on that run passes the gates (as arm C).
5. Runs, pieces, scores and gates use detector tag v5: v4 with sides coloured through
   continuations as well as facing pairs (`segruns.colour_sides`). v4 is reproduced exactly.

Measured against arm A on main e26421b8 (engine 0.6.1), seeds 42–46, on identical footprints:
roads with a candidate on a run next to a test tile are left out of both arms. The check draws
300 added and 60 lost links uniformly (seed 20261218), none of the 360 or B10's 300; unsure counts
as wrong. Bar: at most 3 of 300 added wrong, at most 6 of 60 lost right. One draw.

**E2 results** (mean of seeds 42–46; labels on the shared footprint):

| Arm | Wrong links | Competing | Matches | Added | Lost |
|---|---|---|---|---|---|
| A | 5.8 | 11.2 | 303.0 | | |
| E2 | 5.8 | 18.2 | 303.0 | 1,486.6 | 16.8 |

- Labelled wrong links and matches are identical to arm A in every seed; no labelled row moves.
  Over whole cities (footprint not applied) matches are 304.0. About 4,363 member rows a seed
  take a fit's probability; 4,572 are refused as short overlaps and 10 by the member name check.
- **Check** (`e2_draw`, seed 20261218): 300 added links, uniform, none of the 660 drawn before;
  Singapore 215, Tunis 69, Sydney 10. Blind Sonnet → Opus → Fable on what stayed doubtful (55, then
  19). **2 counted wrong of 300: 1 no_match, 1 unsure. Passes** (bar 3; 95% upper bound 2.4%).
  Both are pieces of about 7 m straddling a city node (MI-3(c)), linked by rules 0–6 once the
  extended rule 4 exception freed them (route `rechosen`); neither is a two-line road. Every one of
  the 272 links that came through a donation was judged right.
- **Lost links:** only 18 exist at seed 42 on the footprint after earlier draws, so all were
  judged, not 60. 15 were right to lose (crossings, U-turn and slip links, node straddles); 3
  were right links (2 Fort Collins carriageways in a run, 1 Singapore link-tagged carriageway).
  That is 17%, above the audit's 10% ratio, on 3 links a seed.
- Verdicts in `e2check_verdicts.csv`; cases in `e2check_cases.csv`.

### E2's second check (registered before its draw)

E2 unchanged (bdb3a53b). The first draw was 95% Singapore and Tunis, so this one looks at the
other cities (`bcheck.draw_e2b`, `e2b_draw`):

- **Population:** E2's added links over seeds 42–46 (a row counts once), on development roads in
  the shared footprint, outside Singapore and Tunis, less every link drawn before (the first 60,
  B's 300, B10's 300 and E2's 318; `e2bcheck_population.csv` after the draw).
- **Draw:** 100 links, seed 20261219, stratified by city in proportion to its share of the
  population, at least 5 a city where the pool allows (`_quota_n`). If the pool holds 100 or
  fewer, all of it is judged. A link whose frame holds a test tile is skipped for the city's next.
- **Judging:** fixed frames, blind Sonnet → Opus on every no_match or unsure → Fable on what stays
  doubtful; unsure counts as wrong. (Every case is an added link, so there are no lost-link match
  calls to send up.)
- **Bar:** at most 1 wrong of 100; for a smaller pool, 1% of it rounded down (`e2b_bar`). One draw.
- **Diagnosis only** (`e2_diag`, seed 42): rule 4's extended exception switched off with E2's
  probabilities, and switched on with arm A's, to see whether it freed E2's two failures.

**Second check result: fails, 2 counted wrong of 67** (bar 0). The pool outside Singapore and
Tunis held only 94 links, so all were drawn; 27 had a test tile in frame and were skipped as
registered (Sydney 18, Amsterdam 6, Helsinki 2, Fort Collins 1). Judged: Sydney 32, Helsinki 24,
Amsterdam 4, Boston 3, and one each in Hong Kong, London, Fort Collins and Missoula. Sonnet
passed 46, Opus 17 of 21, Fable 2 of 4. 95% upper bound 10.4%.

- FC012 (Sydney, no_match): a 7 m piece straddling a city node, near-even (MI-3(c)).
- FC043 (Amsterdam, unsure): a curved connector or junction leg beside a 9 m city piece.
- Both are `rechosen` links that arm A drops under rule 4.

**Diagnosis (no rule change).** All four of E2's failures over both draws (EC177, EC309, FC012,
FC043) are freed by the extended rule 4 exception. With it off they stay in conflict; with
arm A's probabilities and it on, EC177 and EC309 link. At seed 42 the extension accounts for
193 of E2's 1,507 added links, the donations for 1,278. None of the 286 donated links judged
over both draws was wrong.

**Census for arm C0** (`entity.census_c0`, seed 42, development roads): rule 4's exception
makes 2,655 links (removing it also adds 87):

| City | (a) single vs two | (c) both two | (d) other |
|---|---|---|---|
| Sydney | 159 | 67 | 167 |
| São Paulo | 24 | 33 | 20 |
| Helsinki | 87 | 40 | 227 |
| London | 58 | 30 | 55 |
| Hong Kong | 34 | 67 | 35 |
| Amsterdam | 56 | 122 | 167 |
| Singapore | 664 | 123 | 52 |
| Tunis | 6 | 0 | 2 |
| Boston | 24 | 20 | 49 |
| Fort Collins | 141 | 12 | 59 |
| Missoula | 25 | 1 | 29 |
| All | 1,278 | 515 | 862 |

(b), city carriageways against one Overture line, can't be made by the exception: rule 4
compares only candidates on one city line. segruns can't run on city lines as written: it pairs
only opposite one-way lines, and 9 cities carry no one-way data (Boston only "both"; Fort
Collins 152 one-way lines). C0 was not run, because the second check failed. Under E2, with no
virtual rows, removing the exception would make a road's two carriageway rows conflict whether or
not a fit donates, so C0-on-E2 would have no path for (a).

### What Brad needs to decide

1. The reading of "open at 45° or less" (at the split, as used, or the island's chords).
2. Arm B can't ship as it stands: about one added link in five is wrong (95% upper bound
   24%), nearly all junction pieces reached through expansion. Whether to try a stricter
   expansion rule (judged on a fresh draw), or to stop E6 here.
3. Rule 4's exception stays, and arm D doesn't earn the "better matches generally" claim:
   E5's verdict on the confusion hypothesis stands with the fuller tag.

### Deviations

- Main moved under this branch (the engine became a matchers package; #573 decides rules 4–6
  in key order; #579 and #580 flipped junction-leg labels). Arm A, run again on the merged
  engine: wrong links 5.8 and matches 303.0 as before; competing links 12.2 (was 11.2); 130
  drop reasons differ from #574's cache across the 55 city-seed runs. Passing the real
  segments' junctions changes no drop reason. Every arm is compared with this arm A.
- The audit drew 110 runs and no run ends.
- The T-junction stratum is defined by geometry, so it also holds roundabout approach legs.
- The change sample is 60 lost links, not the design note's 40, as the brief asked; it is drawn
  from arm C only.
- Span disagreements, V drop reasons per rule and the "both, one, neither" table (design note
  section 6) weren't reported.
- The B check has fewer than 15 cases for Missoula (9), Boston (12) and São Paulo (13): they
  add only 14, 18 and 19 development links in seed 42, less the earlier draw and cases whose
  frame holds a test tile. Their shortfall went to the largest pools.
- Arm D's twin is trained on the labels #574's models were trained on (before #580's four
  flips), as E5's check requires; `armd_tag`, `armd_pairs` and `armd_links` run from a checkout
  at those labels. Arm D's link measure uses main's labels, as arms A and B do.
- Arm D's runs come from each dataset's raw network cropped to 600 m around the labelled
  segments, not the 11 cities' full networks.

### Running it

    V=research/virtual_centreline_2026-12/vc.py
    nice -n 10 uv run python $V segruns                       # runs per city
    nice -n 10 uv run python $V segcensus                     # coverage of today's exception links
    nice -n 10 uv run python $V audit2_removed --seed 20261215  # runs the second revision removes
    nice -n 10 uv run --extra dev python $V audit2_draw --seed 20261215
    uv run python $V audit2_report
    nice -n 10 uv run python $V virtual                       # pieces, scores, gates (about 1 min)
    nice -n 10 uv run python $V arms                          # B, C, C0, R x 5 seeds (about 20 min, 2 workers)
    nice -n 10 uv run --extra dev python $V change_draw       # 60 added, 60 lost (arm C, seed 42)
    uv run python $V change_report
    nice -n 10 uv run --extra dev python $V bcheck_draw       # 300 added links of arm B (seed 42)
    nice -n 10 uv run --extra dev python $V bcheck_redraw BC051 ...   # cases whose frame cut the overlap
    uv run python $V bcheck_report                            # verdicts against 3 of 300
    # arm D, from a checkout at #574's labels (DATA: a checkout's data/)
    nice -n 10 uv run python $V armd_tag --data-dir DATA
    nice -n 10 uv run python $V armd_pairs                    # about 2 min, 2 workers
    nice -n 10 uv run python $V armd_links
    # then from this checkout
    nice -n 10 uv run python $V armd_arms                     # arm D x 5 seeds

## Stage 1 (the first checkpoint)

Steps 1 and 2 only: arm A reproduced, the chain detector built, the census of today's
exception links, and the audit of 110 runs and 40 ends.

Research only, approved by Brad. Nothing here changes `engine/`, `labels/`, a model,
`FEATURE_VERSION`, the LORO pin or CI. Everything runs on the setup of the picker re-evaluation
(PR #574, `research/picker_reeval_2026-12`) and reuses the split-carriageway modules (PR #576,
`research/split_carriageways_2026-12`), imported by path. Counts are on development-tile roads
only, mean of seeds 42–46, unless a seed is named.

## The idea

Where Overture draws a divided road as two one-way carriageways and the city draws one
centreline, build a virtual centreline between the two carriageways, score the city line
against it with today's model, and link a fitting city line to both carriageways as one entity.
If that works, rule 4's geometric carriageway exception (two links of one road don't compete
when their segments look like the two sides of a divided road) could be replaced by membership
of a detected carriageway pair (arm C). Brad's bar: labelled wrong links don't rise and no
dataset's rise by 2 or more; and the change simplifies the model or process, or improves matches
generally. Divided-road recall alone doesn't pass.

## Bar table so far

| Arm | Wrong links (of 421) | Worst dataset | Simpler? | Matches (of 332) | Verdict |
|---|---|---|---|---|---|
| A: #574's engine run | 5.8 (221 m) | | | 303.0 | Reproduced exactly |
| B, C, C0, D, R | not run (steps 3–6) | | | | |

## Stopping rules reached

- **Rule 1 (audit): passes.** 109 of 110 runs right, 1 unsure, 0 wrong; every city 9 of 10 or
  better; every gap-band and kind stratum 96% or more.
- **Rule 2 (census): fires.** Runs own 65.8% of today's exception links by count (80.1% by
  metres) against the 85% line, and 10 labelled matches on them fall outside against the limit
  of 2. Under the rule, arms C and C0 run once for the record and aren't developed.
- **Rule 6 (time):** this is the checkpoint report.

## Step 1: arm A

`vc.py reproduce` runs `pick_links` on #574's cached candidates and scores, as #574 did.

| | Wrong links | Wrong m | Competing | Competing m | Matches | Links |
|---|---|---|---|---|---|---|
| #574 | 5.8 | 221 | 11.2 | 1,537 | 303.0 | 162,775 |
| Arm A | 5.8 | 221 | 11.2 | 1,537 | 303.0 | 162,775 |

- Every drop reason equals #574's, in every city and seed.
- Passing the real segments' junctions (`links.find_junctions` on the Overture segments) as
  `segment_junctions` changes no drop reason anywhere. Arm B can pass them so that virtual lines
  add no junction arms.

## Step 2: chains and runs

`chains.py`. Overture only; the city network is never read.

**Chains.** Eligible segments: a street class (`motorway` to `residential`, `living_street`,
`unclassified`), not subclass `link`, one-way over the whole length. Ends within 0.6 m share a
node. Segment e continues into f where f leaves the node e arrives at, the heading changes by
30° or less, class ranks differ by at most one and the names don't conflict; e and f must be each
other's best continuation. A chain is a maximal path of continuations.

**Runs.** Each chain is sampled every 5 m (both ends included). A sample is paired with another
chain when its foot on that chain is inside it, the two travel opposite ways (within 20°), the
gap is 4–30 m, the other chain is on the dataset's driving side, and no third street line
crosses the connector (10–90% of it) within 30° of parallel. A sample keeps only its nearest
partner, and none if the two nearest are within 0.5 m of each other. A run is a stretch of
consecutive paired samples with one partner, 30 m or longer, whose gap IQR is at most 35% of its
median. It extends through a taper (every sample between the run's edge and a node the two
chains share under 4 m apart) to that node; such a run is *closed*. Accepted: both named and the
names agree (token sort 0.85 or more on the normalised names, numbers not different), or closed
without a name conflict. Each pair is found from both chains; a run needs a run of the partner
back over the stretch it maps to (mutual), and is kept once.

**Driving side.** Each dataset's majority side among candidate samples, never a country table.
Every city has a clear majority (lowest Boston, 94.8%; all over the 90% refusal line) and every
majority matches the country's traffic rule.

Runs on development tiles (a run with any member segment in a test tile, or a test-tile city
line within 60 m, is left out):

| City | Chains | Runs | Accepted | km | Named | Closed only | Closed | 4–8 m | 8–15 m | 15–30 m |
|---|---|---|---|---|---|---|---|---|---|---|
| Sydney | 1,737 | 273 | 223 | 103.5 | 221 | 2 | 44 | 54 | 137 | 32 |
| São Paulo | 2,053 | 176 | 122 | 41.6 | 122 | 0 | 10 | 12 | 59 | 51 |
| Helsinki | 871 | 145 | 128 | 54.2 | 128 | 0 | 58 | 33 | 88 | 7 |
| London | 558 | 47 | 35 | 3.7 | 35 | 0 | 5 | 14 | 21 | 0 |
| Hong Kong | 1,575 | 185 | 139 | 49.1 | 138 | 1 | 11 | 18 | 98 | 23 |
| Amsterdam | 2,540 | 321 | 259 | 62.3 | 259 | 0 | 83 | 109 | 99 | 51 |
| Singapore | 2,243 | 588 | 496 | 294.0 | 495 | 1 | 41 | 176 | 233 | 87 |
| Tunis | 853 | 164 | 76 | 52.6 | 66 | 10 | 14 | 21 | 40 | 15 |
| Boston | 5,403 | 414 | 321 | 137.0 | 321 | 0 | 69 | 34 | 245 | 42 |
| Fort Collins | 462 | 96 | 81 | 32.7 | 80 | 1 | 12 | 3 | 57 | 21 |
| Missoula | 258 | 20 | 17 | 2.6 | 14 | 3 | 5 | 5 | 11 | 1 |
| **All** | 18,553 | 2,429 | **1,897** | **833.4** | 1,879 | 18 | 352 | 479 | 1,088 | 330 |

Refused runs: gap unsteady 216, name conflict 169, unnamed and not closed 113 (77 of them
Tunis, where 42% of pairs are unnamed), not mutual 34. The detector takes 48 s for the 11 cities.

## Step 2: census of today's exception links

Today's exception links are #576's E0 pairs that arm A links on both sides: one city road, two
one-way Overture segments over a shared stretch of it, rule 4's exception holding (from #574's
`carriageways.parquet`, candidates some seed scores 0.1 or more). A pair is *owned* when its two
segments face each other inside one accepted run over 3 m or more, or over half the shorter
segment (the expansion rule of the design note).

| City | Pairs | Owned | Share | km | Owned km | Share of km |
|---|---|---|---|---|---|---|
| Sydney | 410.6 | 228.0 | 56% | 24.4 | 16.7 | 68% |
| São Paulo | 80.6 | 49.6 | 62% | 5.1 | 3.0 | 60% |
| Helsinki | 368.6 | 200.6 | 54% | 14.4 | 11.0 | 77% |
| London | 153.0 | 80.0 | 52% | 4.8 | 3.1 | 64% |
| Hong Kong | 135.4 | 57.4 | 42% | 5.2 | 2.6 | 49% |
| Amsterdam | 351.4 | 196.0 | 56% | 19.5 | 14.5 | 74% |
| Singapore | 959.0 | 763.0 | 80% | 97.7 | 83.2 | 85% |
| Tunis | 6.6 | 5.0 | 76% | 0.4 | 0.3 | 85% |
| Boston | 94.2 | 59.0 | 63% | 5.0 | 3.9 | 78% |
| Fort Collins | 245.0 | 203.2 | 83% | 23.6 | 22.1 | 93% |
| Missoula | 61.6 | 43.6 | 71% | 3.6 | 2.9 | 80% |
| **All** | **2,866** | **1,885** | **65.8%** | 203.8 | 163.3 | **80.1%** |

Seed range of the share: 65.2–66.4% by count, 79.8–80.5% by metres.

**Labelled matches on exception links:** 19.8 a seed; 10 fall outside every run in every seed
(Sydney 2, Singapore 3, Boston 2, Fort Collins 3). No labelled no-match is on an exception link.

**Where the 969 unowned pairs are** (seed 42):

| Why | Pairs | Shared stretch under 20 m |
|---|---|---|
| No run between the two chains | 509 | 247 |
| A run, refused (mostly unsteady gap, name conflict, unnamed and open) | 192 | 50 |
| A segment not eligible (two-way, `link`, class) | 127 | 53 |
| An accepted run, but the two segments don't face each other over the minimum | 90 | 58 |
| Both segments on one chain (a chain that turns round a median end) | 51 | 13 |

- **The pairs with no run sit on short chains**: median chain length 35 m, gap 7 m. These are
  short divided stretches at junctions (splitter islands and flares), which the 30 m run minimum
  leaves out by design; they aren't junction legs of long runs.
- **Of the 10 labelled matches outside:** 4 are on short chains with no run (Boston, Fort
  Collins), 2 on a 2 km Sydney run refused as unsteady (the IQR is read over the whole run, so
  one wide stretch refuses it all), 2 on a Singapore chain that continues round the end of a
  median onto the other carriageway (a chain isn't paired with itself), 1 on a Fort Collins run
  refused as unnamed and open, and 1 is a 6 m Singapore leg.

## Step 2: audit

`sample.py` draws 10 accepted development-tile runs a city (110), dealt round six strata (gap
band 4–8, 8–15, 15–30 m by named or closed only) with seed 20261213, and one end of each of 40
of them. Each run is drawn with every line within 60 m (Overture grey, city light blue, the two
chains blue and orange with travel arrows); the 37 runs over 300 m also get three 180 m detail
panels. The verdicts in `audit_verdicts.csv` are my working judgements, **not labels**: a run is
right when it is two carriageways of one road over at least 90% of its length; an end is right
when it lies within 10 m of where the road really splits or merges.

| Stratum | Drawn | Right | Unsure | Wrong |
|---|---|---|---|---|
| 4–8 m | 47 | 47 | | |
| 8–15 m | 37 | 37 | | |
| 15–30 m | 26 | 25 | 1 | |
| Named | 99 | 98 | 1 | |
| Closed only | 11 | 11 | | |
| **All** | **110** | **109** | **1** | **0** |

Every city 10 of 10 except Amsterdam (9 right, 1 unsure). Only 18 closed-only runs are accepted
in all, so that stratum has 11 draws, not the 30 or so an even split would give.

- **Unsure, for escalation:** R055, Amsterdam's Spiegelgracht: the two one-way streets either
  side of a canal, 26 m apart. A canal, not a median; the run tests can't tell them apart.
- **Low confidence, judged right:** R047 (Hong Kong's Lockhart Road, drawn by Overture as two
  one-way lines 8 m apart with nothing between) and R061 (Singapore, one side unnamed, the
  divided end of Blackmore Drive at the Bukit Timah slip roads).
- **Ends: 25 of 40 right.** All 9 closed ends are right. Of the 31 open ends 16 are right; the
  other 15 stop where the divided road carries on (a chain ends at a name or class change or a
  fork, or the gap leaves 4–30 m). These runs are too short, not wrong.
- Refused runs, drawn for comparison, are mostly true pairs too (a Sydney run refused as
  unsteady, unnamed Tunis runs); the name test did refuse a real non-pair (Hong Kong's Chai Wan
  Road against Wing Tai Road).

**A bug found in the first draw.** The first version let a taper run on while the gap merely
narrowed (not under 4 m), so one 285 m Sydney run claimed 2.1 km and closure. The taper now
needs every sample under 4 m, as the design says. Chains, census and audit were rerun, and the
audit redrawn with the same seed; no verdict from the first draw was kept. The census moved from
66.5% to 65.8% by count, and labelled matches outside from 9 to 10.

## What contradicts the design note's probe

- The note expected chains to raise the detector's coverage from 56% to about 90%, mostly by
  taking in junction legs under 20 m. Chains reach 65.8%. The misses aren't legs of long runs:
  most are short divided stretches on short chains (median 35 m), below the 30 m run minimum.
- Labelled matches outside: the probe found 7 outside the segment-level detector; 10 are outside
  the accepted runs (2 on a long run refused as unsteady, which the probe's segment pairs didn't
  test over a long run, and 1 on a run refused as unnamed and open).

## Deviations from the brief

- #576's branch is `research/split-carriageways-2026-12` (hyphens). This branch started from its
  final head; #576 has since merged to main, and main is merged in.
- Choices where the note is silent: headings at a node read over the first or last 10 m of a
  segment; a sample's nearest partner must be 0.5 m nearer than the next; a run needs a mirror
  run from its partner (mutual); a member pair needs 3 m of facing or half the shorter segment
  (the note's expansion rule); handedness is read over candidate samples. A run near a test tile
  (a member in one, or a test-tile city line within 60 m) is left out of every count and draw.
- "Ends at a fork" is read as the mutual-best rule: a chain carries on along the best
  continuation if that continuation's best predecessor is the same segment.
- The cached segments have no `subtype` column; every segment is taken as a road.
- The 37 runs over 300 m got detail panels; one 60 m frame can't show a long run.

## Open questions for Brad

1. **Go or no-go.** Rule 2 fires, so arm C (pair membership instead of rule 4's exception) is
   only run once for the record. Arm B (virtual centrelines, rule 4 untouched) is recall-only
   by construction, as E2 was. *Recommendation:* park E6 unless divided-road recall matters to
   a consumer; if it does, run B and C once for the record and stop.
2. **Run minimum and steadiness.** Most misses are short divided stretches under the 30 m run
   minimum, and long runs are refused whole when the gap varies. Lowering the minimum or reading
   the IQR in windows would raise coverage but invites splitter islands and junction flares.
   *Recommendation:* don't change thresholds after the census; if E6 goes on, pre-register a
   windowed steadiness test as a separate variant.
3. **R055 (canal sides).** *Recommendation:* treat as wrong; it doesn't change rule 1.

## Files

- `vc.py`: the command line, one subcommand per step.
- `chains.py`: chains, runs, the member map and the census.
- `sample.py`: the audit draw, drawings and tally.
- `audit_verdicts.csv`: working verdicts on the 110 runs and 40 ends (**not labels**).
- `segruns.py`, `segcensus.py`, `audit2.py`, `test_segruns.py`: stage 2's detector, census,
  audit and tests; `audit2_verdicts.csv`: both stage 2 draws (**not labels**).
- Outputs go to `out/` (gitignored).

## Running it

From the repository root, after #574's script has filled its `out/` (set
`SPLIT_CW_REEVAL_OUT` to another checkout's `out/` to read that instead):

```bash
V=research/virtual_centreline_2026-12/vc.py
nice -n 10 uv run python $V reproduce                 # step 1: arm A, junctions check
nice -n 10 uv run python $V chains                    # step 2: chains and runs (under a minute)
nice -n 10 uv run python $V census                    # step 2: the census
nice -n 10 uv run --extra dev python $V audit_draw    # step 2: 110 runs, 40 ends (matplotlib)
uv run python $V audit_report                         # stopping rule 1 on audit_verdicts.csv

# stage 2: the segment-pairing detector
nice -n 10 uv run python $V segruns                   # runs per city (about 20 s)
nice -n 10 uv run python $V segcensus                 # census against today's exception links
nice -n 10 uv run --extra dev python $V audit2_draw --seed 20261214
uv run python $V audit2_report                        # both draws against the bar
uv run pytest research/virtual_centreline_2026-12/test_segruns.py
```
