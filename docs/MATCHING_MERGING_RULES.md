# Matching & Merging Rules — Canonical Ruleset

Defines the two-stage pipeline for road network conflation: **stitch** (pair matching + graph-level resolution + M:N optimization) and **merge** (network integration). The README has a concise summary; this document is the full reference. For pairs where the answer is unclear or depends on the use, see [AMBIGUOUS_CASES.md](AMBIGUOUS_CASES.md).

### Pipeline Contract

- **Pair Matching** answers: "Are these the same physical traveled way?"
- **Graph-Level Resolution** answers: "Which of these matches can coexist in a consistent network mapping?"
- **Merging** answers: "How do we modify the base network given accepted matches?"

<!-- BEGIN VERSIONED_MATCHING_CONTRACT -->

### Labeling Contract

The pipeline has two distinct labeling surfaces and they must not silently
substitute for one another:

- A **pair label** records pure physical identity and network role. It does
  not enforce graph consistency. It is not recall-biased: a wrong match is much
  worse than a lost one, so a pair whose identity is in doubt is labeled
  unsure, not match.
- A **pair-semantics stitching label** records the exact final edge set for an
  optimizer group. It starts from pair identity, then applies graph-level
  coexistence and conflict rules. It is not an approximate “best-looking
  option” and it is not obtained by maximizing the number or summed confidence
  of selected edges.
- A **set-semantics stitching label** records group membership only. It does not
  assert which individual candidate pairs are correct and must not be trained
  or scored as pair truth. Agent option picks and explicit human option
  ratifications produce pair semantics; non-empty manual pill-based human
  review (including de-anchored review) deliberately produces set semantics.
  A human-confirmed empty pill selection remains the unambiguous pair-semantics
  reject-all encoding.

For an enumerated stitching menu, an option is correct only when it contains
**all and only** the accepted edges in the displayed candidate universe. If
every edge is a no-match, no offered option is exact, or the evidence cannot
support an exact set, the agent selects `NONE` and explains which condition
applies. Because `NONE` intentionally covers these different conditions, it
always requires human confirmation before it can become a durable label.

The automated graph-resolution stage described in Section 2 remains planned,
but its rules are already normative for human and agent stitching labels used
to evaluate or train that stage. Graph resolution may demote or reject a
pair-identity match because it conflicts with a better-supported mapping; it
must not turn different physical features or network roles into a match.

### Versioned Agent Rubrics

The following compact blocks are the prompt-ready form of this canonical
document. Their stable rule IDs link compact instructions to the expanded
sections below; the expanded sections explain the rules but do not define a
second policy. The blocks are copied into the installed package because
repository docs are not guaranteed to ship with it. CI compares the copies
exactly, and both pair-labeling and stitching-labeling workflows import those
shared copies.

CI also hashes this entire marked matching contract, including Sections 1 and
2, after normalizing the embedded version text. The hash suffix is part of the
rubric version. Any edit inside the contract therefore requires an intentional
version update and review of the prompt-ready blocks, even when the edit is in
expanded prose rather than a copied block. This detects textual drift; review
is still responsible for judging whether two English statements agree.

<!-- BEGIN MATCH_IDENTITY_RUBRIC -->
CANONICAL MATCH-IDENTITY RUBRIC (version 2026-12-15+ccada4528ea9)
Apply these rules to each candidate pair before considering group-level conflicts:
MI-1. Identity and role: a match requires the aligned portions to represent the same physical traveled way with the same network role. ALONG matches ALONG on the same facility; ACROSS matches only the same dedicated transverse crossing; TURN/CONNECTOR matches only the same facility or hierarchy transition. A regular turn through an ordinary intersection remains ALONG, as does a through facility that merely passes over or under another facility. Judge the role over the aligned stretch, not over the whole line: one line may be a sidewalk for part of its length and a crosswalk for the rest. A crosswalk and a sidewalk that meet at a corner share only the corner and do not match. A crosswalk or sidewalk tag alone does not make the roles differ: when the two lines coincide over most of the shorter one, the tag is a class difference (MI-2). Treat role compatibility as the default identity gate; document any real-world exception explicitly in this canonical contract rather than inferring one from geometry alone.
MI-2. Representation differences: segmentation points, segment lengths, names, and class tags may differ. One abstract centerline may match each constituent split carriageway as M:N, but the physically separate opposite carriageways do not match each other. Do not force a 1:1 mapping. To tell the two cases apart, look at every line each network draws for the road across the aligned stretch, not at the pair alone. If one network draws a single line and the other draws two one-way carriageways, the single line stands for the whole road and matches both carriageways, wherever in the road's width it is drawn, including the short pieces inside a junction and, where the leg has no single line of its own, a carriageway leg that overlaps only the end of the single line at a junction (MI-3(d)). If both networks draw two lines, each line matches only its nearer counterpart. A link, slip road or service road beside the road is not one of its carriageways (MI-1, MI-4). The same holds for a single stub that stands for a loop drawn around the island of a cul-de-sac: a loop is a compact face of at most 200 m round that hangs from one node (a loop street round a block is an ordinary street). An arm is a road line that leaves a ring or loop and leads on into the rest of the network: a ring has two or more arms, a loop one. Whether a service road that leads on only to other service roads (car-park access, say) is an arm is not decided: label such a pair unsure (PL-3). A turning circle at the end of a divided road, whose only arms are that road's two carriageways, is a loop too, since it is a road end; a service driveway that dead-ends off a loop is not an arm. A stub that enters the loop, ending inside it or running through its neck (where the loop meets its arm), matches every piece of the loop, whatever the overlap's length (instead of MI-3(a) and (b)); a stub that stops at the neck matches none of them, and the loop has no counterpart. Likewise a ring (a roundabout, or a traffic circle on a straight road) that the other network draws smaller or larger is the same ring: its pieces match arc to arc by angle, wherever in the junction's width each ring is drawn.
MI-3. Intersections and short overlaps: length alone never decides identity. A short same-direction, same-role subline on the same traveled way is a match and may become a junction anchor. A mere endpoint touch, perpendicular crossing, or different-role overlap is not a match. An overlap at a junction, split point or road end that is under 10 m and under half of both lines raises the shift question; the numbers only raise it, and the counterpart test answers it. (a) If each line has another line in the other network that carries it on past the overlap, so that consecutive pieces each have their own match, it is a shift overlap and not a match. (b) If one line has no other counterpart, the pair is a match only when the roles agree, the two lines are in the same place (not drawn offset or on the other side of a carriageway) and the overlap is the largest share that line has with any line of the other network; an only counterpart that is offset or on the other side is not a match. (c) Instead of (a) and (b), and of MI-2 for pieces inside a junction, a short piece that straddles the other network's single node matches the line that carries its clearly larger share, and neither line when the shares are near-even. (d) Where (c) doesn't apply, and instead of (a) and (b): one network draws a road as its own two carriageways, a median apart, one-way with opposite travel (not frontage or service roads, slip lanes or a couplet of separate streets; MI-2, MI-4), and the other draws a single line between them and no line along either carriageway. A carriageway leg that overlaps only the end of that single line at a junction then matches it, whatever the shares, if their names agree where both are named and the leg has no line of its own: no other single line of that network runs between the carriageways beside at least half the leg's length and at least 10 m of it. Then the single line stands for the whole road (MI-2), so it is not drawn offset in the sense of (b), and it is the leg's best available match. Where the leg already has such a line, that line is its match and an end overlap with the next line is an ordinary shift overlap (a); a leg that straddles the node between two such lines has a line of its own and is decided by (c). A shift overlap between like-for-like lines, such as a single line against a single line, stays (a). (e) Whatever the overlap's length, and instead of (a) to (c) and MI-2 (a ring's two sides are not a divided road's carriageways): a ring piece does not match a line that only enters or crosses the ring: where the other network draws the junction as a node or a line through it, the ring's pieces have no counterpart, and (c) does not give one its larger share. A spoke (a line from a ring's rim to its centre, where the other network draws the ring without one) matches no ring piece, and no approach road either unless the spoke is that road's own line carried on.
MI-4. Parallel features: laterally separate carriageways, frontage/service roads, sidewalks, separated cycle tracks, and other neighboring facilities are not matches merely because they are parallel or share a name. A painted, sharrow, or flexpost-separated bike lane on the same pavement matches the road rather than a separately mapped cycleway; a raised or curbed cycle track is a separate feature and matches the corresponding cycleway rather than the road. When one network draws both the roadway and a separate cycleway, footway or sidewalk line on or beside it, a road line in the other network matches the roadway line only: the separate line is not a match for it, whatever the pavement and however close to the roadway it is drawn. The same-pavement reading below is for a bike-lane or route line, and for a network that draws no separate roadway line. A route line (a walking, hiking or cycling route, or a lane designation) matches what it is drawn on: drawn on the roadway it matches the road, even where the other network also draws a footway or path alongside, and it matches that footway only where it is drawn on the footway. A line of a sidewalk inventory (a network of physical sidewalk and crossing lines) is a sidewalk, never a street: it does not match a road line, however close to the roadway it is drawn. When the identity decision between such a bike or pedestrian facility and a roadway candidate hinges on whether it is same-pavement or physically separated, apply the structural and access evidence first: if naming continuity, endpoint topology, or a clean coverage partition (aligned fractions tiling either side to ~1.0) supports the match, or, where access data is present, it affirms shared use — motor vehicles allowed on the aligned roadway while the coincident facility is a cycle lane, signed route, or itinerary overlay rather than separately-built infrastructure — accept it. A route or lane designation that follows a road is the road, and the mere absence of separation attributes, offset metrics, or imagery does not defeat this; shared-pavement facilities are the common case, so with no affirmative sign of separation the same-pavement reading stands. Where access data is present, it describes mode and role (who may use the way), not geometry — use it to decide which representation a coincident facility belongs to, never as standalone proof of physical separation. Treat identity as unresolved (unsure per PL-3 at the pair level, or insufficient-evidence NONE per SA-5 at the stitch level) only when there is a positive indication that the facility may be physically separate — a visible lateral offset from the roadway centerline, a conflicting layer/bridge/tunnel stack over the aligned span, tagged (not class-default) access marking the facility as a distinct-mode way while the roadway carries motor traffic, a competing role-compatible representation of the same corridor such as a separately mapped path or footway that also matches, or a segment too short or fragmentary for the structural tests to apply — and that indication is not itself resolved by the rest of the evidence.
MI-5. Evidence, not verdicts: geometry, direction, topology, names, classes, model scores, overlap lengths, and SLIVER/BORDERLINE tags are evidence. No single tag, score, name, class mismatch, or overlap threshold overrides physical identity and network role. Small offsets from GPS or digitization are acceptable when the paths represent the same way.
MI-6. Replacement test: if replacing one aligned subline with the other would change movement intent (for example ALONG becomes ACROSS or a mainline becomes a ramp), the pair is not a match.
<!-- END MATCH_IDENTITY_RUBRIC -->

<!-- BEGIN PAIR_LABEL_RUBRIC -->
PAIR-LABEL OUTPUT CONTRACT (version 2026-12-15+ccada4528ea9)
PL-1. match: the pair satisfies the canonical match-identity rubric.
PL-2. no_match: the pair represents different physical features or roles, or has no plausible aligned subline after ordinary data noise.
PL-3. unsure: the available evidence cannot determine physical identity or network role reliably. Use uncertainty instead of guessing.
PL-4. Pair labels record identity, not the final link: label a same-role identity edge a match even when it is short or another candidate also matches (both subject to MI-3), and leave keeping or dropping it to graph-level resolution and link picking. Pair labeling is not recall-biased: a wrong match is much worse than a lost one, so when identity itself is in doubt, label the pair unsure rather than match.
<!-- END PAIR_LABEL_RUBRIC -->

<!-- BEGIN STITCH_ASSIGNMENT_RUBRIC -->
STITCH-ASSIGNMENT OUTPUT CONTRACT (version 2026-12-15+ccada4528ea9)
SA-1. Judge identity first: apply the canonical match-identity rubric independently to every displayed candidate edge. Graph resolution may decide which identity-compatible edges coexist; it must not redefine different features or roles as matches.
SA-2. Preserve legitimate M:N structure: keep all mutually consistent identity edges created by different segmentation or centerline/carriageway representation. Do not prefer a smaller set merely because it is simpler.
SA-3. Resolve actual conflicts only after role-incompatible and different-feature candidates are removed. Among the remaining mutually exclusive identity matches, consider neighborhood support, corridor continuity, and aligned coverage together. No single signal is a universal ordering: longer overlap must not by itself override stronger structural evidence, and a supported short same-way edge may remain as a junction anchor. When the evidence does not establish an exact final set, choose NONE for human review.
SA-4. Exact option semantics: choose an option only when it contains all and only the final accepted edges in the displayed candidate universe. Do not choose the closest option, trade a false positive against a false negative, maximize edge count, or defer to total/mean confidence.
SA-5. NONE semantics: choose NONE when every displayed edge is a no-match, when no offered option exactly represents the final accepted edge set, or when the evidence is insufficient to determine an exact set. State which reason applies so human review can distinguish them.
SA-6. Option metadata is non-normative: optimizer status, option order, edge count, and aggregate confidence are context only and never make an option correct.
<!-- END STITCH_ASSIGNMENT_RUBRIC -->

---

## Section 1: Pair Matching Rules (Pure Identity)

Pair matching determines whether two segments represent the same physical traveled way. A short same-role overlap of the same way is a match, unless MI-3 decides it otherwise as an overlap at a junction, split point or road end; graph-level resolution (Section 2) and link picking decide whether to keep it. Pair matching is **not** recall-biased: a wrong match is much worse than a lost one, so a pair whose identity is in doubt is labeled unsure, not match. Pair matching does **not** enforce graph consistency.

### Core Principle

**A match requires that the sublines represent the same network role, not just overlapping geometry.**

Two segments that overlap spatially are not necessarily a match. They must represent the same physical traveled way — the same road in the real world — even if the datasets differ in segmentation, naming, or classification.

### Definitions

#### Match (MI-1, PL-1)

The aligned overlapping portions of the GERS segment and the local segment represent the same physical traveled way with the same network role. Segmentation points, names, and classification may differ.

#### No Match (MI-1, PL-2)

The aligned portions are not the same physical traveled way with the same
network role. For example, they are different physical features (sidewalk vs
road), different roles (crosswalk vs mainline), or have no plausible aligned
subline after ordinary GPS/digitization noise. Another candidate being better
does not by itself make this pair a no-match, except where MI-3 decides an
overlap at a junction, split point or road end by shares; pair identity is
otherwise judged independently.

#### Unsure — Workflow State (PL-3)

`unsure` means the available evidence cannot determine identity or role
reliably. It routes the pair to review; it is not a third physical truth class
and must not be used as a binary classifier training label.

#### New (Conceptual)

"New" is a property of a **segment**, not a pair — it emerges from aggregation. If a local segment receives `no_match` against every candidate, then that segment is "new" (no plausible correspondence exists in Overture). Pair truth is binary (`match` or `no_match`), while the labeling workflow may temporarily output `unsure` to request review; "new" is never a pair-level label. The distinction matters for downstream "add to Overture" logic, not for the ML classifier.

### Network Roles (MI-1)

Every segment in a transportation network serves one of three roles. Match compatibility is constrained by role. Roles are a conceptual tool for labeling and reasoning — they may be inferred implicitly from geometry, topology, and tags rather than stored explicitly.

#### ALONG — Longitudinal / Corridor Movement

Movement along a facility. The most common role. This includes short intersection-internal slices that some datasets produce to represent continuity inside a junction — these are treated as ALONG segments.

Examples: road mainline, bike lane along a road, sidewalk along a street, rail track segment, canal segment, intersection-internal centerline slices.

**Match rule:** Matches with other ALONG segments representing the same facility. Parallel but laterally separated segments (e.g., opposite carriageways, frontage roads, parallel service roads) are not matches unless they represent the same traveled way.

#### ACROSS — Crossing / Transverse Movement

Movement across another facility.

Examples: crosswalk, bike crossing, pedestrian refuge crossing, or another
dedicated transverse connector. A through road or rail line that merely passes
over, under, or across another facility remains ALONG its own corridor.

**Match rule:** Never matches with ALONG. Never matches with TURN. Only matches with other ACROSS segments at the same crossing.

#### TURN / CONNECTOR — Hierarchy or Facility Transition

Movement that transitions between network levels or facility types — not a simple turn at an intersection (which is still ALONG).

Examples: highway off-ramps, slip roads, bike turn pockets at facility transitions, sidewalk curb ramps, rail switches. A regular left turn at a signalized intersection is still ALONG.

**Match rule:** Matches only with same role and same intent (e.g., an off-ramp matches another off-ramp, not a through-lane).

#### Role Compatibility Matrix

| | ALONG | ACROSS | TURN |
|---|:---:|:---:|:---:|
| **ALONG** | Yes | Never | Never |
| **ACROSS** | Never | Yes | Never |
| **TURN** | Never | Never | Same intent |

### Edge Cases (MI-2 through MI-5)

| Scenario | Result | Why |
|----------|--------|-----|
| Different segmentation points | Match | Same road, split differently |
| Split carriageways vs single centerline | M:N Match | Carriageway modeling and segmentation may differ between datasets |
| One network draws one line for the road, the other draws two carriageways | M:N Match, both carriageways | The single line stands for the whole road, wherever in its width it is drawn (MI-2) |
| Both networks draw two carriageways | Match the nearer line only | The farther line is the opposite carriageway (MI-2) |
| Road vs parallel sidewalk | No Match | Different physical features |
| Road vs a separately drawn cycleway or footway, where that network also draws the roadway | No Match | The roadway line is the road's counterpart, even if the other line is drawn on the carriageway (MI-4) |
| Route line (walking, hiking or cycling route, lane designation) drawn on the roadway, with a footway or path drawn alongside in the other network | Match (to the road) | A route matches what it is drawn on; the footway only where the route is drawn on it (MI-4) |
| Sidewalk-inventory line vs a road line beside or under it | No Match | A sidewalk inventory's lines are sidewalks, never streets (MI-4) |
| Same road, different names | Match | Names are a signal, not a requirement |
| Opposite carriageways of divided road | No Match | Different physical traveled ways, even if part of the same road |
| Road vs crosswalk at intersection | No Match | Different roles: ALONG vs ACROSS |
| Crosswalk meets sidewalk at a corner | No Match | They share only the corner: ACROSS vs ALONG (MI-1) |
| Crosswalk-tagged line lying on a sidewalk-tagged line for most of its length | Match | Same way; the tags are a class difference (MI-1, MI-2) |
| Short overlap at intersection | Match, except the next three rows | Same traveled way; graph-level resolution evaluates consistency |
| Overlap at a junction, split point or road end where each line has another counterpart that carries it on past the overlap | No Match (MI-3) | Shift overlap: consecutive pieces each have their own match. Under 10 m and under half of both lines only raises the question |
| Such an overlap where one line has no other counterpart | Match only if the roles agree, the lines are in the same place and the overlap is that line's largest share with the other network (MI-3) | An only counterpart drawn offset or on the other side of a carriageway is still No Match |
| Short piece straddling the other network's single node | Match the line carrying its clearly larger share; No Match for both when the shares are near-even (MI-3) | A wrong match costs more than a missed one |
| Short piece more than half covered by the other line | Match, if it is the same way | Not a shift question (MI-3), unless the piece straddles a single node (row above) |
| One-way carriageway leg overlapping only the end of a single line that runs between the road's own two carriageways (a median apart; the other network draws no line along either), at a junction, where names agree and the leg's own stretch has no single line of its own | Match, whatever the shares (MI-3(d)) | The single line stands for both carriageways (MI-2), so it is the leg's best available match and isn't "drawn offset" for MI-3(b). Not frontage or service roads, slip lanes or a couplet of separate streets (MI-4) |
| Next-block shift: such a leg whose own stretch already has a single line between the carriageways, overlapping the end of the next line | No Match (MI-3(a)) | The leg's own line is its best available match; the end overlap with the next line is an ordinary shift. A leg straddling the node between two such lines is decided by its larger share (MI-3(c)) |
| Short colinear overlap near node | Match, except a shift overlap (MI-3, rows above) | Same traveled way for that subsegment; graph-level resolution resolves |
| Ring piece (roundabout, or traffic circle on a straight road) vs a line that only enters or crosses the ring, where the other network draws a node or a line through | No Match (MI-3(e)) | The ring has no counterpart there. A ring piece lies between two arms, so swapping it for a through line changes the movement (MI-6); not decided by the larger share of MI-3(c) |
| Spoke (a line from a ring's rim to its centre, where the other network draws the ring without one) vs a ring piece, or vs an approach road | No Match (MI-3(e)) | A different path. Against the approach it matches only when the spoke is that road's own line carried on |
| Ring vs the same ring drawn smaller or larger in the other network | Match, arc to arc by angle (MI-2) | The same ring, wherever in the junction's width it is drawn |
| Stub that enters a cul-de-sac loop (ends inside it or runs through its neck) vs each piece of the loop | Match, every piece (MI-2) | The stub stands for the loop. A loop is a compact face of at most 200 m round hanging from one node; a loop street round a block is an ordinary street |
| Stub that stops at the loop's neck vs the loop's pieces | No Match (MI-2) | The loop has no counterpart |
| Stub reaching the centre of a turning circle at the end of a divided road (its only arms are the road's two carriageways) vs each piece of the circle | Match, every piece (MI-2) | The circle is a loop: it is a road end. Service driveways that dead-end off it are not arms (Brad, 2026-12-15) |
| Two rings cut at different points: an arc overlapping a quarter to a half of the shorter arc | Not decided; the roundabout precedent (Match) and MI-3(a) (No Match) both apply. Label unsure (PL-3) until the pairs are labelled | 20 drawn pairs from this band are to be labelled before any rule moves (2026-12-13) |
| Road mainline vs slip road/ramp | No Match | Different roles: ALONG vs TURN |
| Bike lane on same pavement as road | Match (to road) | Same physical surface, ALONG + ALONG |
| Separated cycle track (raised/curbed) | No Match (to road) | Different physical feature |

### Intersection Rules

#### Never Match on Overlap Alone (Different Roles)

Geometric overlap at an intersection is not sufficient when roles differ. Many different features (crosswalks, turn lanes, through-lanes, bike crossings) converge at intersections and overlap spatially without being the same feature. A crosswalk overlapping a road at an intersection is still No Match.

#### Same-Role Overlaps Near Intersections

If any subsegment represents the same physical traveled way, it is a match regardless of length, except as MI-3 decides overlaps at a junction, split point or road end. Otherwise, length alone is not a disqualifier in pair matching; short overlaps are resolved at the graph level. Small gaps from GPS noise, digitization offset, or simplification do not disqualify.

For same-role overlaps near intersection nodes:
1. If the segments share a subsegment along the same direction, they are a match, unless MI-3 decides it otherwise as an overlap at a junction, split point or road end
2. Graph-level resolution decides whether to keep, demote, or reject based on neighborhood context

#### Shift Overlaps (MI-3)

An overlap at a junction, split point or road end that is under 10 m and under half of both lines raises the question; the numbers don't answer it. Look at every line each network draws around the overlap:

1. **Each line is carried on by another line** in the other network past the overlap, so consecutive pieces each have their own match: shift overlap, No Match.
2. **One line has no other counterpart:** Match only when the roles agree, the two lines are in the same place (not drawn offset or on the other side of a carriageway) and the overlap is the largest share that line has with any line of the other network.
3. **The only counterpart is offset or on the other side:** still No Match.
4. **A piece straddles the other network's single node:** instead of 1 and 2, it matches the line carrying its clearly larger share. When the shares are near-even, neither: a wrong match costs more than a missed one. It takes precedence over 5.
5. **A carriageway leg at the end of a single line** (Brad, 2026-12-13): where 4 doesn't apply, and instead of 1 and 2. One network draws the road as its own two carriageways, a median apart, one-way with opposite travel, and the other draws a single line between them and no line along either carriageway. A leg of either carriageway that overlaps only the end of that single line at a junction is a Match, whatever the shares, if the names agree where both are named and the leg's own stretch has no line of that network between the carriageways. The single line is then the best available match for the leg, and the one a labeller would choose: it stands for both carriageways (MI-2), so it isn't "drawn offset" for 2. The road's own carriageways only: not frontage or service roads, slip lanes, or a couplet of separate streets (MI-2, MI-4). Where the leg's own stretch already has a line between the carriageways, that line is the leg's best available match, and an end overlap with the next line is an ordinary shift: No Match under 1. A leg straddling the node between two such lines has a line of its own, so 4 decides it. A shift between like-for-like lines (a single line against a single line) stays No Match under 1.
6. **A ring against a line that only enters it** (Brad, 2026-12-13): a ring piece (a roundabout, or a traffic circle on a straight road) does not match a line that only enters or crosses the ring. Where the other network draws the junction as a node or a line through it, the ring's pieces have no counterpart, and 4 does not give a ring piece its larger share. A spoke, a line from the ring's rim to its centre where the other network draws the ring without one, matches no ring piece, and no approach road unless it is that road's own line carried on.

Precedents from the 2026-12-10 wide label audit (label ids in `labels/corrections/2026-12-10_wide_individual*.csv`):

| Case | Result | Label ids |
|------|--------|-----------|
| Junction slice whose only counterpart is the other line | Match | `ea211b12f1f1`, `c4dd983e4f57` |
| Two pieces of the same roundabout ring, same role | Match | `8422e1aefa56`, `aff93736f794` |
| Digitisation split on the same traversal | Match | `3828c32f304b` |
| Only counterpart, but drawn offset or on the other side | No Match | `f381c358f33a`, `c9055c2ccb26` |
| Another line carries more of it | No Match | `d725962d92fd`, `2412d6266414` |
| Crosswalk against sidewalk at a junction: roles differ (MI-1) | No Match | — |

### Pair Matching Scope (PL-4)

The ML classifier operates as a pair-level identity matcher:

- Primarily 1:1 correspondences (with M:N for split carriageways / different segmentation)
- Not recall-biased: a same-role overlap of the same way is a match however short (except as MI-3 decides overlaps at a junction, split point or road end), but a pair whose identity is in doubt is unsure, not match; graph-level resolution resolves conflicts
- Pair matching does not enforce graph consistency
- The model is trained on binary match/no_match labels — the role concept guides labeling decisions, not the classifier features directly

### Heuristic: The Replacement Test (MI-6)

A helpful mental model: if replacing one aligned subline with the other would change the intent of the network (e.g., through movement becomes a turn, along becomes across), it is not a match.

---

## Section 2: Graph-Level Resolution (Planned)

> **Status: Planned** — Not yet implemented in code. This stage runs within the stitch pipeline after pair scoring and before M:N optimization.

### 2.1 Purpose

Graph-level resolution resolves pairwise matches into a coherent network mapping. It may promote, demote, or reject matches based on graph context. The goal is to enforce topological consistency across the match set without losing identity signal from pair matching.

### 2.2 Junction Zones

A **junction zone** is defined as:
- A segment endpoint within R meters of a degree≠2 node, OR
- A segment with length < L_short near such a node

In junction zones:
- Short overlaps are provisional anchors (not automatically rejected)
- Multiple candidates may temporarily exist
- Final acceptance requires neighborhood consistency (Section 2.4)
- Junction anchors preserve topological continuity but do not automatically authorize attribute transfer

### 2.3 Resolution Status

Graph-level resolution assigns each match a status reflecting its graph-level outcome:

| Status | Description |
|------|-------------|
| **STRONG_EDGE** | High-confidence corridor match with neighbor agreement |
| **JUNCTION_ANCHOR** | Short overlap near intersection, preserved for topology continuity |
| **PARALLEL_COMPANION** | Alternate-representation correspondence, such as one abstract centerline to a constituent split carriageway. Sibling/opposite carriageways do not match each other. |
| **AMBIGUOUS** | Competing candidates, needs resolution |

### 2.4 Neighborhood Consistency

A match survives graph-level resolution if:
- It is supported by at least one adjacent segment whose accepted match shares a node or corridor with the candidate reference segment, OR
- It is the only geometrically plausible mapping within a defined corridor

Matches without neighborhood support are demoted to AMBIGUOUS and may be rejected if competing candidates exist.

### 2.5 Conflict Resolution (SA-3)

Role compatibility is the default hard identity gate, not a tie-break. Any
real-world exception belongs in the canonical match-identity rules rather than
being inferred from longer overlap or another geometric signal. After removing
role-incompatible or different-feature candidates and preserving legitimate
M:N structure, weigh the following evidence together for genuinely competing
identity matches:

- Neighborhood support
- Corridor continuity versus an isolated clip
- Aligned coverage and overlap length

There is no universal lexicographic order among these signals. Longer overlap
must not by itself override stronger structural evidence, while a supported
short same-way edge may remain as a junction anchor. If the evidence does not
establish an exact final set, leave the conflict AMBIGUOUS and route it to human
review rather than forcing a winner.

Cap max matches per segment except for defined M:N split cases (e.g., dual carriageway).

### 2.6 Output

Graph-level resolution produces:
- **Final accepted matches** with upgraded/downgraded confidence
- **Unmatched segments** classified as:
  - Likely covered (match exists nearby but didn't meet threshold)
  - Likely net new (no plausible correspondence in reference)
  - Ambiguous (insufficient evidence either way)

<!-- END VERSIONED_MATCHING_CONTRACT -->

---

## Section 3: Merging Rules (Network Integration)

> **Status: Planned** — Not yet implemented as a formal stage. Defines the target architecture for integrating accepted matches into the base network.

### 3.1 Geometry Policy

For each accepted match, determine how to handle geometry:
- **Replace**: Use reference geometry (default for STRONG_EDGE matches)
- **Average**: Blend reference and target geometry (for moderate confidence)
- **Keep**: Retain target geometry as-is (when reference geometry is lower quality)

### 3.2 Attribute Transfer

Transfer attributes from target to reference based on:
- Confidence threshold for each attribute type
- Priority rules when multiple targets match the same reference
- Schema mapping between source and target attribute schemas

### 3.3 Net-New Gating

Unmatched target segments are candidates for addition to the reference network. Gating criteria:
- Must pass screening (not water, not building, not landcover)
- Must pass minimum length and connectivity checks
- **Key rule**: Unmatched segments inside junction zones require explicit absence confirmation before being classified as net new — they must pass additional absence checks to confirm the reference network genuinely lacks this feature

### 3.4 Provenance

All merge operations record:
- Source match confidence
- Match type (1:1, M:N, net new)
- Original source dataset and segment ID
