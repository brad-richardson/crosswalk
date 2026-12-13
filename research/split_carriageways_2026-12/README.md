# Split carriageways and centrelines in link picking (2026-12-13)

**Status: parked.** The lane is recall-only; nothing proceeds unless Brad decides divided-road
recall is worth the labelled sample (section 6).

Research only, approved by Brad as an exception to the parked phase 3. Nothing here changes
`engine/`, a model, a label, `FEATURE_VERSION` or the LORO pin. The question is Brad's: one
network draws a centreline where the other draws two carriageways, and that seems to confuse the
model. Split carriageways are the test case.

Everything runs on the setup of the picker re-evaluation (PR #574,
`research/picker_reeval_2026-12`): its 11 development cities and their 50 m candidates, its
leave-one-region-out models (5 seeds, calibrated like the shipped engine model) and its engine
picks. Nothing #574 computed is recomputed. Counts are the mean of the 5 seeds unless a seed is
named. Unlabelled counts are on **development-tile roads only**; the label measures are #574's
own (development-tile labels).

## Pass bar (Brad, 2026-12-13)

Always: no more wrong links than baseline, and no dataset up by 2 or more. Also at least one of:
it simplifies the model or the process, or it improves matches on all roads. Recall on divided
roads is a plus, not a requirement. "Wrong links" are #574's labelled no-matches linked; its
"competing links" (links on a curated road that overlap a curated link) are reported beside them.

| Experiment | Wrong links (of 421 no-matches) | Worst dataset | Simpler? | Matches (of 332) | Verdict |
|---|---|---|---|---|---|
| Baseline (engine, floor 0.5) | 5.8 (221 m) | | | 303.0 | |
| E3a: rule 4 read along an offset profile | 6.8 (250 m) | Amsterdam +1; competing +5.2 in Boston | No (more geometry) | 305.0 | **Fails** (one wrong link more) |
| E3b: slip-lane refusal | 5.8 (221 m) | none up | No (one more test) | 302.0 | **Fails** the second part (adds a rule, one match fewer); the slip-lane benefit can't be judged without labels |
| E3a + E3b | 6.8 (250 m) | Amsterdam +1; Boston competing +3.2 | No | 304.0 | **Fails** |
| E2: offset copies, twin test | 5.8 (221 m) | no label measure up; competing links +12 Tunis, +5 Boston (mostly second carriageways the curated groups lack) | No (copy scoring and a twin test added) | 306.4 | **Passes the first part on labels, fails the second**: the match gain is divided-road recall (all Singapore), and it adds machinery. Its competing links can't be judged without new labels |
| E2, loose twin | 5.8 (221 m) | as E2 | No | 306.4 | As E2 (the loose twin changes 2 links a seed) |
| **E5: LORO twin without the 109 tagged MI-2 matches** (section 9) | **5.0 (167 m)** | none up (Amsterdam −1) | No | 299.4 (−3.6) | **Bar:** wrong links pass; simplification fails (no rule or feature goes, and matches fall). **Hypothesis** (separate verdict, section 9): not supported for the detectable MI-2 pairs |
| Sibling detector (approach 1) | not linked yet | | | | **Can't be judged** without new labels; precision 29 of 30 with one-way data (all 11 cities sampled), 0 of 18 on the pairs only geometry finds |

The labels can't judge most of this: every variant changes hundreds of unlabelled links a seed
and only a handful of labelled ones (section 6 proposes a sample).

## 1. E0: how often one carriageway is missed

A sibling pair is #574's rule 4 test: one city road, two Overture segments over a shared
stretch of it, one-way in opposite directions, on opposite sides and each at least 2 m off at
the middle of the stretch. Metres are road metres of the shared stretch, counted once (1 m
steps, a stretch with both linked beats one linked beats neither). "Last 30 m" means within
30 m of an Overture join: a point where a one-way segment arrives and another leaves on a
bearing within 60° (a split or merge), no more than 20 m from the road.

Development-tile roads only, mean of 5 seeds:

| City | Pairs | Roads | Both linked | One linked | Neither | Both km | One linked, sibling below floor km | One linked, sibling linked to another city line km | One linked, a rule drops the sibling km | One-linked km in the last 30 m | Neither km |
|---|---|---|---|---|---|---|---|---|---|---|---|
| au_sydney_roads | 850 | 589 | 411 | 176 | 264 | 24.7 | 2.6 | 10.7 | 0.1 | 0.8 (6%) | 18.5 |
| br_sao_paulo_roads | 287 | 177 | 81 | 101 | 105 | 5.1 | 0.7 | 9.5 | 0.2 | 0.7 (6%) | 6.5 |
| fi_helsinki_roads | 554 | 454 | 369 | 99 | 87 | 14.7 | 0.5 | 4.7 | 0.0 | 0.4 (8%) | 11.2 |
| gb_london_roads | 257 | 160 | 153 | 77 | 27 | 4.9 | 0.9 | 0.1 | 0.0 | 0.3 (30%) | 0.4 |
| hk_hongkong_roads | 751 | 400 | 135 | 212 | 403 | 5.3 | 0.5 | 6.4 | 0.2 | 0.4 (6%) | 16.3 |
| nl_amsterdam_roads | 1271 | 826 | 351 | 271 | 649 | 19.8 | 2.1 | 12.6 | 1.3 | 0.8 (5%) | 56.9 |
| sg_singapore_roads | 2491 | 1130 | 959 | 961 | 571 | 98.2 | 79.9 | 0.7 | 0.9 | 2.2 (3%) | 43.8 |
| tn_tunis_ml_roads | 518 | 381 | 7 | 88 | 424 | 0.4 | 7.0 | 3.0 | 0.0 | 0.8 (8%) | 25.2 |
| us_boston_streets | 427 | 251 | 94 | 81 | 252 | 5.1 | 0.3 | 2.3 | 0.0 | 0.6 (24%) | 17.1 |
| us_fort_collins_streets | 343 | 210 | 245 | 60 | 38 | 23.8 | 2.8 | 0.0 | 0.2 | 0.4 (14%) | 1.1 |
| us_montana_missoula | 106 | 68 | 62 | 29 | 15 | 3.7 | 0.6 | 0.2 | 0.0 | 0.2 (25%) | 1.5 |
| **all** | 7,855 | 4,646 | 2,866 | 2,154 | 2,835 | 205.7 | **98.0** | 50.1 | 3.1 | 7.6 (5%) | 198.7 |

(All tiles: 10,022 pairs, #574's count.)

**This table is a lower bound.** Its pairs come from #574's `carriageways.parquet`, which tests
only candidates that some seed scores 0.1 or more. Run on every one-way candidate (`e0_all`,
seed 42, development tiles):

| | Pairs | One-linked km | sibling not linked elsewhere | sibling linked to another city line |
|---|---|---|---|---|
| Pairs scored >= 0.1 (the table above) | 7,855 | 154 | 104 | 51 |
| Every one-way candidate | 32,155 | 253 | 160 | 93 |
| Extra | 24,300 | 99 | 56 (44 of them Singapore) | 42 |

The extra 56 km are pairs where no seed scores one of the two 0.1 or more, so almost all are
siblings scored under 0.1; the near-threshold sample (section 2) says nothing about them. The extra 42 km are mostly right when the city draws both
carriageways (Hong Kong 12, Sydney 9, São Paulo 9, Helsinki 7).

- **The misses are the model, not the rules.** Of the 151 km where one carriageway is linked and
  its sibling isn't, the sibling scores below the floor on 98 km. By the sibling's score in seed
  42 (`e0_bands`): 31 km at 0.3–0.5, 48 km at 0.1–0.3 and 20 km under 0.1 (mean of seeds 25, 60
  and 14). On 50 km the sibling is linked
  to another city line, which is right when the city draws both carriageways (MI-2: each line
  matches its nearer counterpart). Rules drop the sibling on 3 km (rule 4/5 `conflict` 1.2 km,
  rule 3 `sidewalk` 1.4 km, rules 1, 2 and 6 under 0.5 km together).
- **Singapore is 80 of the 98 km.** Its city lines are long single centrelines along divided
  roads; the near-threshold sample (section 2) found every Singapore case a true sibling.
- **Middle, not ends.** 5% of the one-linked metres are in the last 30 m before a join, against
  15% of the both-linked metres. The misses sit along steady parallel stretches. The midpoint test
  doesn't see tapers at all, though: a pair whose middle is under 2 m off isn't in this table
  (E3 measures how many the profile would add).
- **Against the design note's threshold** (the design note is not in this repo) (go on if missed sibling metres exceed 1% of linked divided-road
  metres): 98 km of 562 km of linked carriageway metres is 17%, or 3% without Singapore. Far
  past the threshold, but most of it sits in one city.
- **Neither linked** (199 km): the road links neither carriageway. Not studied here; Amsterdam,
  Singapore and Tunis hold most of it.

## 2. The near-threshold siblings: how many are true matches

#574 counted 854 siblings a seed that score 0.3–0.5 while their sibling scores 0.5 or more (all
tiles). On development-tile roads, seed 42, there are 735. I drew 60 by rule, stratified by
whether the sibling is linked to another city line ("covered"), its offset (2–4, 4–8, 8 m or
more) and its position (more than half its stretch in the last 30 m, or not), spread across the
11 cities with a fixed seed. Never on test tiles. I looked at each one drawn with every line
within 60–90 m and judged it under MI-1 to MI-4 (`docs/MATCHING_MERGING_RULES.md`). These are my
working judgements for sizing, **not labels**; nothing was written to `labels/`. The sample
covers only siblings scoring 0.3–0.5: about a third of the 98 km below the floor in seed 42. The
0.1–0.3 and under-0.1 bands were never looked at.
`sample_verdicts.csv` lists them with their ids.

| Verdict | Cases | Weighted to the 735 |
|---|---|---|
| Match: the other carriageway of the city line's road | 26 | 241 (33%) |
| No match | 23 | 353 (48%) |
| Unsure | 11 | 141 (19%) |

**Estimate: a third to a half of the near-threshold siblings are true matches** (241–382 of 735;
scaled to #574's 854, about 280–440 a seed).

- **Covered siblings are never matches** (0 of 12): the city draws that carriageway itself.
- **The no-matches are mostly not carriageways at all:** another road beside it with a different
  name (8: a tunnel, an expressway, a cross street), a stacked flyover (3), the city drawing two
  lines (4), MI-3 shift overlaps a few metres long (4), a cycleway (2), a service lay-by and a
  ramp. 8 of the 23 have a different name from the city line.
- **The unsure ones are almost all short pieces in junctions** (9 of 11): a city line meeting
  two carriageway legs at a roundabout or junction. Read strictly, the rubric gives two answers
  in only 5 of the 9 (section 7); in the other 4 it says both carriageways match.
- **By city:** Singapore 7 of 7, Fort Collins 5 of 5, Tunis 4 of 4 matches; Hong Kong 0 of 6,
  Helsinki 0 of 5, Amsterdam 0 of 4.
- **Offset and position don't separate them.** Matches and no-matches spread over every offset
  band and both positions. Names and "covered" separate them better.

## 3. E3: linker rules for the ends (prototype)

`linking.py` swaps rule 4's conflict test (`links._find_conflicts`) for the duration of a
`pick_links` call; nothing in `engine/` is edited. Same scores, same networks, same floor as
#574's engine run. The baseline run reproduces #574's drop reasons exactly in every city and
seed.

- **E3a, offset profile:** the two segments' offsets are read at 11 points of their shared road
  stretch. They must be on opposite sides at 80% of the points off by 0.5 m or more, and each
  must be 2 m or more off at 60% of the points, or grow steadily from one end (a taper: rank
  correlation with position of 0.8 or more, reaching 2 m).
- **E3b, slip-lane refusal:** a pair loses the exception when a third one-way candidate above
  the floor, on the same road, competes with one of the two, lies on its side and travels its
  way.

| Variant | Wrong links | Wrong m | Competing | Competing m | Matches | Links | Added / removed vs base |
|---|---|---|---|---|---|---|---|
| base | 5.8 | 221 | 11.2 | 1,537 | 303.0 | 162,775 | |
| E3a profile | 6.8 | 250 | 16.4 | 1,648 | 305.0 | 163,282 | 720 / 213 |
| E3b slip | 5.8 | 221 | 11.2 | 1,537 | 302.0 | 162,674 | 36 / 137 |
| E3a + E3b | 6.8 | 250 | 14.4 | 1,633 | 304.0 | 163,162 | 719 / 332 |

Seed ranges don't overlap for E3a's competing links (base 10–12, E3a 16–17).

- **E3a fails.** One Amsterdam no-match is linked in every seed, and Boston gains 5.2 competing
  links. It adds about 720 links a seed and drops about 210. In a drawn sample of its changes it
  drops long true siblings where the city line hugs or crosses one carriageway (Toh Tuck Road
  137 m, Redhill Close 327 m, Singapore): the side test fails when the centreline is drawn over a
  carriageway, which MI-2 allows. The taper clause adds short pieces at junctions.
- **E3b is neutral on labels and can't be judged without new ones.** It refuses about 390
  exceptions a seed (10% of rule 4's), and removes about 137 links. In a drawn sample of 12
  changes (seed 42), of 6 removals 3 were right (a slip road against a flyover, a road against a
  tunnel, a city cycleway against the road), 2 removed a true carriageway and 1 was a 6 m piece;
  of the 6 links it adds back through rule 5, 1 looks right, 2 look wrong (a slip road against
  Argyle Street, Ang Mo Kio Street 53 against Street 81) and 3 are unclear (a road against its
  own flyover, a bus-only road). So the slip-lane case is real, but the refusal is a coin toss
  at this size.
- **Ends aren't where the misses are** (section 1), so a rule for the ends had little to fix.

## 4. E2: offset copies with a twin test (prototype)

For every candidate where the segment is one-way, the city road isn't, and the median offset
along the aligned stretch is between 2 m and the class maximum (twice the larger expected
half-width, at most 20 m), the city road is shifted sideways by that offset and the pair is
scored again with the same seed's model (the engine's own features; on unshifted lines the path
gives #574's stored features exactly). A copy counts only with a twin: another such candidate on
the same road and stretch, on the other side, travelling the other way, its own copy at 0.5 or
more, and the two offsets within 40% of each other. Accepted pairs take the larger of their
score and their copy's; `pick_links` then runs unchanged. The loose variant lets the twin pass
on its original score too.

Copies are scored on 33,000 candidates (all cities). The copy scores almost every one-way
neighbour as a match (median 0.99 in London): with the offset gone, parallel roads look alike,
as the design note warned. The twin test is the only guard. It accepts about 9,000 rows a seed and lifts
about 4,100 of them over the floor.

| Variant | Wrong links | Wrong m | Competing | Competing m | Matches | Curated found | Links | Added / removed |
|---|---|---|---|---|---|---|---|---|
| base | 5.8 | 221 | 11.2 | 1,537 | 303.0 | 926.6 | 162,775 | |
| E2 | 5.8 | 221 | 29.2 | 4,659 | 306.4 | 938.2 | 165,032 | 2,690 / 432 |
| E2 loose | 5.8 | 221 | 29.2 | 4,659 | 306.4 | 938.2 | 165,034 | 2,692 / 432 |

Seed ranges: matches 298–308 → 303–311, competing 10–12 → 28–30, wrong links 5–7 in both.

- **Labelled wrong links don't move** in any city or seed. **Matches rise by 3.4**, all in
  Singapore (18.6 → 22.0): long far carriageways. Curated links found rise by 11.6.
- **Competing links rise by 18** (Tunis +12, Boston +5, Sydney +1). #574's measure counts a link
  on a curated road that overlaps a curated link. The curated groups were built mostly from
  grouping output and usually hold one carriageway, so a correct second carriageway (MI-2)
  counts as competing. Of the 6 new competing links I drew (seed 42), 5 look like the road's
  other carriageway (Pacific Motorway, Sembawang Road, three in Tunis). One is wrong: Rutherford
  Avenue, Boston, linked to the 1.1 km Sullivan Square Underpass beside it. So the measure can't
  tell, and E2 does add real wrong links that only a road-level sample would count.
- **E2 copied only candidates scored 0.1 or more,** so 5 of the 17 labelled no-matches that sit in
  a rule-4 carriageway pair (`e2_exposure`) were never put to it. Untested, they can only hurt E2.
- **Simplification:** none found. The twin test repeats rule 4's geometry (opposite side,
  opposite travel, shared stretch) and adds a model call per candidate, so letting rule 4's
  exception go in favour of it would swap one rule for a costlier one. The only simplification
  in reach is the model's: if copies or a detector own the centreline cases, the model needn't
  learn to accept a 2–10 m offset (MI-2 pairs out of training). Section 9 tests that retrain
  (E5): it doesn't support it for the MI-2 pairs the detector can find.
- E2's gain is second carriageways, which matters only where links may be one-to-many; some
  consumers resolve links one-to-one.

## 5. Sibling detector (approach 1, prototype)

Overture alone: two street segments (not `link`, service, foot or cycle), class ranks at most
one apart, 4–40 m apart with a steady gap (IQR under 35% of the median), within 15° of
parallel over at least 20 m, wholly on one side of each other, names equal or similar (token
sort 0.85) when both are named, and no third parallel street between them at the middle. With
one-way data, both must be one-way and opposite, and a segment tagged two-way can't be one.
Without it, those last tests are dropped.

| City | Pairs (one-way used) | Pairs, geometry and names only | Extra without one-way |
|---|---|---|---|
| au_sydney_roads | 1,096 | 1,123 | 27 |
| br_sao_paulo_roads | 480 | 803 | 323 |
| fi_helsinki_roads | 589 | 591 | 2 |
| gb_london_roads | 87 | 103 | 16 |
| hk_hongkong_roads | 552 | 621 | 69 |
| nl_amsterdam_roads | 996 | 1,332 | 336 |
| sg_singapore_roads | 2,807 | 2,902 | 95 |
| tn_tunis_ml_roads | 841 | 5,246 | 4,405 |
| us_boston_streets | 1,701 | 1,782 | 81 |
| us_fort_collins_streets | 361 | 401 | 40 |
| us_montana_missoula | 86 | 88 | 2 |

- **Precision with one-way data: 29 of 30** drawn pairs are two carriageways of one road
  (Wilson 95% interval about 83–99%), drawn round-robin over all 11 cities. The first pass judged
  24 and left the six Boston, Fort Collins and Missoula pairs; all six are carriageway pairs. The one error is "Section L, 5th Street" against "4th
  Street": the name test should compare numbers (`names.compute_name_numeric_match`).
- **Without one-way data, the extra pairs are almost all wrong:** of 18 drawn, none is clearly
  two carriageways (parallel grid streets, a looped street, ramps and mainline/collector lines
  travelling the same way, a street on both sides of a strip, a main road and its service lane),
  3 unsure. The six added after review (Singapore, Tunis, Boston, Fort Collins, Missoula) are 5
  no, 1 unsure. Tunis alone adds
  4,405, mostly parallel unnamed residential streets. This is `find_parallel_sibling`'s old
  failure. Overture carries one-way flags on its carriageways almost everywhere here, so the
  detector doesn't need the city's one-way data; it needs Overture's.
- **Against the near-threshold sample:** the detector (either way) finds 15 of the 26 true
  siblings and 2 of the 23 no-matches (the city drawing two lines, and a flyover above the
  pair: right about Overture, wrong about the city line). It misses junction-mouth flares,
  loops and short legs (under 20 m, or a gap that isn't steady), the cases a taper or end
  rule would have to cover.
- Linking through a medial line (E4) wasn't built. Its bar is 98 of 100 in an audit first.

## 6. Proposed labelling sample (Brad decides; nothing created)

Road-level truth, picked by rule, never by model scores, development tiles of the 11 cities
only, Christchurch left alone. The unit is a city line and every Overture line within 25 m of
it: each Overture line marked match / no match / unsure, and the city line marked centreline,
one of two, or other.

| Stratum | Roads | Rule |
|---|---|---|
| Divided middles | 50 | a detected sibling pair (one-way used) with a two-way city line between them, by gap band 4–8 / 8–15 / 15–40 m, at most 6 per city |
| Joins and diverges | 30 | city lines within 30 m of an Overture join (section 1) that also have a detected pair |
| Junction pieces and splitters | 30 | city lines under 15 m between two opposite one-way legs at a node with 3 or more arms, or at a roundabout |
| Slip lanes and frontage roads | 30 | a two-way city line with two one-way Overture lines on one side travelling the same way within 10 m (the E3b case), or a one-way `link` segment within 10 m |
| City draws two (C2/O1) | 20 | two city lines on opposite sides of one two-way Overture segment, each 2 m or more off (#574's `split_city_geometry`) |
| Negatives | 20 | detector pairs found only without one-way data (parallel streets, loops) |

About 180 roads, drawn with a fixed seed. My guess is 2–3 hours of Brad's time with the
drawings this script makes. The 60 cases in section 2 could seed the junction-piece stratum
once the rubric question in section 7 is settled.

## 7. What needs Brad

- **The rubric conflict for junction pieces, narrower than it first looked.** MI-3 raises the
  shift question only when an overlap is under 10 m and under half of both lines. That holds in
  5 of the 9 unsure junction cases (3, 8, 11, 16, 24): in each, one Overture carriageway leg
  overlaps just the end of a single city line, by 4–6 m. There MI-2's junction clause ("including
  the short pieces inside a junction") says match, and MI-3(a) says no match, because other lines
  carry both on past the overlap. In the other 4 (10, 12, 20, 28) both carriageways cover 75–96%
  of a short city piece, MI-3 isn't raised, and MI-2 and MI-3(c) agree that both match. The
  questions for Brad: which rule wins for a leg overlapping the end of a single city line, and
  whether the 50% edge should decide it (in case 16 one leg overlaps 54% of its length, so isn't
  raised and matches, and the other 43%, so is raised and doesn't).
- **A city road with a one-way column that is empty reads as known two-way** (`engine_stitch`
  passes `oneway` whenever the network has `oneway_lr`, and missing values mean both ways). So
  rule 4's exception runs in all 11 cities, though the cities have almost no one-way data. The
  engine README says that without `oneway` a road "never links to two carriageways"; with an
  all-missing column it can. Worth a sentence in the contract either way.
- **Whether to go on** (section 8).

## 8. Recommendation

**Don't change the linker now.** Neither E3 nor E2 passes Brad's bar: E3's profile adds a wrong
link and drops long true siblings; the slip refusal is neutral on labels and a coin toss on the
links it changes; E2 holds labelled wrong links but its gain is divided-road recall in one city,
it adds machinery, and it brings at least some real wrong links that only new labels could
count.

What E0 shows is narrower than the design assumed: the miss is the **model scoring the far
carriageway under the floor along steady middles** (98 km where the sibling scores below the
floor, 80 of them in Singapore; more on candidates under 0.1, section 1), not the
ends, and not rule 4. A third to a half of the near-threshold siblings are true; the rest are
mostly other roads with other names, stacked roads and junction stubs.

E5 (section 9) then tested the model-confusion hypothesis directly; it isn't supported for the
detectable MI-2 pairs, so the lane is recall only and is **parked**. Nothing below proceeds
unless Brad decides divided-road recall is worth the labelled sample: 98 km where the sibling
scores below the floor (seed 42: 31 km at 0.3–0.5, 48 km at 0.1–0.3, 20 km under 0.1; the truth
sample covered only 0.3–0.5), 80 of them in Singapore. If he does:

1. **Settle the junction-piece rubric** (MI-2 vs MI-3, section 7). Cheap; it decides 5 of the 60
   sample cases, and it matters for labelling consistency either way.
2. **Label the road-level sample** (section 6, or its first 80 roads: divided middles and slip
   lanes) before any linker change is judged. Until then E2-style gains can't be told from
   E2-style errors.
3. If the detector is used later: add the numeric name test, and use Overture's one-way flags,
   never geometry alone.

## 9. E5: the twin without centreline-to-carriageway pairs

Approved after the first round, research only. Does the model's tolerance for a 2–10 m offset
come from the MI-2 pairs, and does it let parallel roads through? `e5.py` tags the pairs in code
(nothing written to `labels/`), trains a leave-one-region-out twin without them with the
harness's recipe (`harness._fit_fold`: the engine model's 38 features,
`SPARK_PORTABLE_XGB_PARAMS`, the automatic OSM rows, 8 regions, seeds 42–46), and repeats #574's
link-level run with calibrated twin models.

**Tagging.** A label row is a centreline-to-carriageway pair when its Overture segment is
one-way, is one of a sibling pair found by the section 5 detector with Overture's one-way flags
(run on each dataset's raw network, 150 m around its labelled segments), the city line lies
between the two siblings (the sibling is on the other side of it), and the pair's
`lateral_offset_m` is 2–10 m (the design note's offset bands; above 10 m there is 1 match).

| Step | Match | No match |
|---|---|---|
| Label rows (development tiles) | 2,031 | 1,730 |
| Segment and city line found in the raw networks (Sapporo's and Thrissur's 63 rows: their raw networks failed to load here, so they weren't checked) | 1,987 | 1,710 |
| Segment one-way | 459 | 445 |
| In a detected sibling pair | 154 | 110 |
| City line between the two | 127 | 43 |
| **Offset 2–10 m: tagged** | **109** | **14** |

Tagged matches by dataset: Singapore 30, Melbourne 24, Fort Collins 18, Salt Lake City 10,
Sydney 8, Toronto 5, Boston 4, Berlin 3, Hong Kong 2, and one each in five more. The design
note's upper bound was 174, so the tag covers at most two thirds of the MI-2 pairs: it is the
**detectable subset**. Against the near-threshold sample the detector found 15 of the 26 true
siblings (section 5), and the automatic OSM training rows were kept as they are. The tag also
runs in datasets the detector sample never covered (Melbourne, Toronto, Bogotá, Berlin, Salt
Lake City, Helena: 44 of the 109). A looser check needing no detector (`e5_loose`: a one-way,
opposite-travel road segment on the far side of the city line within 40 m) holds for 105 of the
109 tagged matches.

**Pair level** (raw out-of-fold scores at 0.5, as the CI floor reads them). The baseline
reproduces the floor's 187 wrong / 288 missed in seed 42. "twin" leaves the 109 tagged matches
out of training; "twin_all" also leaves out the 14 tagged no-matches.

| Subset | Variant | Wrong, mean (range) | Missed, mean (range) | Wrong by seed 42–46 |
|---|---|---|---|---|
| **Like-for-like** (3,638 rows) | base | **184.4** (182–190) | 277.6 (274–280) | 183, 182, 182, 185, 190 |
| | twin | **183.2** (181–185) | 279.8 (274–283) | 184, 183, 183, 185, 181 |
| | twin_all | 189.8 (185–195) | 280.0 (274–283) | 191, 195, 187, 191, 185 |
| Tagged (123 rows) | base | 3.4 (3–4) | 8.8 (8–9) | |
| | twin | 1.4 (1–2) | 17.2 (14–20) | |
| | twin_all | 2.0 (2–2) | 15.8 (14–17) | |
| All | base | 187.8 | 286.4 | |
| | twin | 184.6 | 297.0 | |

- **Like-for-like wrong matches don't fall.** The twin is one higher in three seeds, equal in one
  and nine lower in one (seed 46, where the baseline is at its highest). The mean moves by 1.2,
  inside the baseline's own seed range of 8. Taking out the 14 tagged no-matches as well makes it
  worse (+5.4).
- **By offset band** (like-for-like, mean of seeds; `e5_report` writes these to
  `out/e5/pairs_by_band.csv` and the counts below to `out/e5/band_counts.json`): wrong at 5–10 m 25.4 → 22.0, at 2–5 m
  97.6 → 98.2, under 2 m 58.6 → 62.0. The small fall at 5–10 m is paid back under 2 m. The mean
  score of the 560 like-for-like no-matches at 2–10 m moves by −0.004.
- **The class weight moves:** dropping 109 matches lifts `scale_pos_weight` from 1.380 to 1.421,
  which shifts every score, so 0.5 isn't the same operating point. Held at the full set's
  weight (`twin_fixed`), the twin has 177.4 wrong but 289.0 missed. At matched recall (its
  threshold moved until it misses as many of the matches it still trains on as the base does,
  and the base under the same rule as the reference, 183.6), the twin has 184.6 and `twin_fixed`
  186.2: no gain.
- **What the twin loses:** 8.4 of the 109 tagged matches (missed 8.8 → 17.2), mostly Singapore
  (4.8 → 8.4), Salt Lake City (1.0 → 3.6) and Fort Collins (0 → 1.6). Among the 14 tagged
  no-matches it makes 2 fewer wrong matches.

**Ceiling test** (`e5_controls`; mean of 5 seeds, random controls 3 draws each): is the offset
tolerance taught by MI-2 pairs, or by 2–10 m matches in general? Same harness, other rows out.

| Dropped from training | Wrong at 0.5 (base 184.4) | Missed, like-for-like (base 277.6) | Wrong at matched recall (base 183.6) |
|---|---|---|---|
| 109 tagged | 183.2 | 279.8 | 184.6 |
| 109 random two-way, 2–10 m | 176.2 | 298.1 | 190.7 |
| 164 untagged one-way, 2–10 m | 169.0 | 333.2 | 194.2 |
| 164 random two-way, 2–10 m | 171.2 | 311.7 | 188.3 |
| 273 random two-way, 2–10 m | 161.5 | 345.9 | 187.1 |
| All 273 one-way, 2–10 m | 149.6 | 358.4 | 181.2 |

Matched recall here counts the matches each variant still trains on. At 0.5, dropping 2–10 m
matches of any kind cuts wrong matches roughly in step with how many go, one-way or two-way,
tagged or not; the tagged 109 cut fewest. At matched recall none of them gains more than 2.4 on
the base: the cut is a threshold shift bought with misses, not less confusion. So the offset
tolerance is taught by 2–10 m matches in general, the model has no one-way feature to tell MI-2
pairs apart, and a fuller tagging can't change the verdict: even all 273 one-way 2–10 m matches
out gives 181.2 against 183.6. (This replaces the earlier working explanation with a
measurement.)

**Per dataset** (like-for-like, mean of seeds, base → twin): wrong matches move by at most 2.2
in any dataset (Boston streets −2.2, Berlin +1.2, Seattle sidewalks +1.2, Sydney +1.0, Amsterdam
−1.0, Melbourne −1.0), in both directions;
missed by at most 2.6 (Singapore +2.6, Berlin −2.4, Lolo +1.8). `out/e5/pairs_by_dataset.csv`
has all 33.

**Link level** (#574's setup, calibrated twin models for the 11 cities' regions, `pick_links`
unchanged):

| | Wrong links | Wrong m | Competing | Matches | Curated found | Links |
|---|---|---|---|---|---|---|
| base | 5.8 (5–7) | 221 | 11.2 (10–12) | 303.0 (298–308) | 926.6 | 162,775 |
| twin | 5.0 (5–5) | 167 | 11.0 (10–12) | 299.4 (297–302) | 921.6 | 161,274 |

By seed, wrong links 5, 5, 7, 6, 6 → 5, 5, 5, 5, 5; matches 301, 304, 308, 298, 304 → 297,
302, 297, 301, 300. The wrong-link drop is one labelled no-match in Amsterdam (linked in 4 of 5
base seeds, never by the twin), with Sydney +0.2. Matches fall in 4 seeds of 5 (Boston −1.2,
Singapore −0.6, Fort Collins −0.6). The twin's own calibration moves a few hundred to two
thousand pairs a city across the floor in each direction, so its 1,500 fewer links are mostly
recalibration, not the tagged pairs.

**The stopping rule, set before the run:** "If wrong matches on like-for-like pairs don't fall
meaningfully across seeds, say the confusion hypothesis isn't supported and the lane is recall
only. If they do fall, say by how much, and what a split step would have to recover."

**Verdicts.**

- **Hypothesis:** wrong matches on like-for-like pairs don't fall meaningfully or consistently
  across seeds (184.4 → 183.2; by seed +1, +1, +1, 0, −9), so **the confusion hypothesis isn't
  supported for the detectable MI-2 pairs**, and the ceiling test shows a fuller tagging
  wouldn't support it either: 2–10 m matches in general teach the offset tolerance, and at
  matched recall nothing dropped helps.
- **Brad's bar:** wrong links pass (5.8 → 5.0, no dataset up); simplification fails (the twin
  drops training rows but no rule or feature, and loses 3.6 matches).
- Under the stopping rule the lane is recall only (the far carriageway scoring under the floor,
  section 1).

## Files

- `split_cw.py`, `steps.py`, `common.py`, `linking.py`, `e5.py`, `review.py` (checks added after
  review): the steps below. Outputs go to `out/`
  (gitignored).
- `sample_verdicts.csv`: the 60 near-threshold cases with my working verdicts
  (`working_verdict`). These are working judgements for sizing, **not labels**.
- `sibling_verdicts.csv`: the 48 detector pairs I looked at, same caveat (`working_verdict`).

## Running it

From the repository root, after #574's script (`research/picker_reeval_2026-12/picker_reeval.py`)
has filled its `out/`. To read another checkout's run of it, set `SPLIT_CW_REEVAL_OUT` to that
`out/` folder.

```bash
S=research/split_carriageways_2026-12/split_cw.py
nice -n 10 uv run python $S prep               # candidates >= 0.1 with offset profiles, joins
nice -n 10 uv run python $S e0                 # section 1
nice -n 10 uv run python $S sample             # section 2: draws and renders the 60 cases
uv run python $S estimate                      # weights out/sample/verdicts.csv
nice -n 10 uv run python $S e3                 # section 3 (20 picks a city)
nice -n 10 uv run python $S diffs --variant slip   # draw a variant's changed links
nice -n 10 uv run python $S e2                 # section 4
nice -n 10 uv run python $S siblings           # section 5
uv run python $S sibling_sample
uv run python $S detector_vs_sample
nice -n 10 uv run python $S e5_tag --data-dir DATA   # section 9; DATA is a checkout's data/
nice -n 10 uv run python $S e5_pairs --workers 4     # 120 LORO fits, under a minute
nice -n 10 uv run python $S e5_links --workers 4     # 35 calibrated twins, then the picks
uv run python $S e5_report                           # pair tables, bands and counts again
nice -n 10 uv run python $S e0_all                   # section 1: every one-way candidate
uv run python $S e0_bands                            # section 1: below-floor km by score
nice -n 10 uv run python $S e5_controls --workers 4  # section 9: fixed weight, ceiling test
nice -n 10 uv run python $S e5_loose --data-dir DATA # section 9: the looser MI-2 check
nice -n 10 uv run python $S e2_exposure              # section 4: no-matches E2 never saw
```

Each step uses at most `--workers` processes (default 3), one thread each. On a shared 8-core
machine: prep and e0 under a minute, e3 about 6 minutes, e2 about 3 minutes, e5 about 5 minutes.

## Caveats

- **My verdicts are one reader's**, from line drawings without imagery. They size the problem;
  they aren't truth.
- **Labelled counts are tiny.** A change of one wrong link is one label. The unlabelled changes
  are hundreds a seed.
- **Not independent of #574's design:** the same cities, crops and candidates, and rules 1–6
  were tuned on them.
- **Joins are detected from Overture one-way flags.** A split drawn without flags isn't a join.
- **Metres are the city road's**, counted once per road; overlapping pairs on one road don't add.
