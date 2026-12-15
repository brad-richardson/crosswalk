# Matching decisions and their trade-offs

These decisions describe the v1.0 reference model from 2026-12-11 with `FEATURE_VERSION`
2026-12-10.3. Each entry explains the trade-off and gives examples of evidence that
could change the decision. Future maintainers may have other reasons to revisit it.

No labelling scheme for this problem is right for everyone. Labellers, data scientists, platform
engineers and downstream users each draw the lines in different places. These are the choices v1.0
made, so a later owner can change them on purpose rather than by accident.

They were reviewed in a working session on 2026-12-11 from four perspectives: Overture data
science, a platform engineer, a downstream user of GERS IDs, and a direct user of the matcher.
Figures marked "(session)" come from that session and have no artifact in the repo.
[`AMBIGUOUS_CASES.md`](AMBIGUOUS_CASES.md) has the hard cases one by one.

| # | Decision | Since | Buys | Costs |
|---|---|---|---|---|
| 1 | One definition: the same physical road | 2026-12-09 | One label set and one model for every use | Uses that want a different answer must filter links afterwards |
| 2 | A wrong match is much worse than a missed one | 2026-12-07 | Fewer wrong IDs and wrongly attached data | More unmatched pieces; held in link picking and, through MI-3, in the labels |
| 3 | Shift overlaps at junctions, split points and road ends are no match (MI-3) | Feb 2026 (#167), removed 9 days later (#202), restored Dec | No ID or data passed to the next block | The pair model learns "short, low-coverage overlap means no"; it can't see the neighbouring lines that decide the case |
| 4 | Short-link limit: under 5 m and under half of both lines is dropped (a tenth for foot and cycle ways) | 2026-12-07/08 | About half the wrong junction links in the output | About 1 pp of right links outside Boston |
| 5 | A doubtful pair is unsure and left out of training | 2026-12-09 | Doubt doesn't become a negative | Fewer training rows where they'd teach most |
| 6 | No label for "right segment, wrong stretch" | never decided | A simple label | Aligner mistakes become `no_match` labels |
| 7 | Stacked ways are never linked (OSM targets) | 2026-12-10 | No deck inheriting the street's ID | About 11 more missed drift matches; no guard for city targets |
| 8 | Never train or evaluate on the pipeline's own output | 2026-12-10 | No feedback loop | Fewer automatic labels |
| 9 | OSM-drift examples train at weight 1 | 2026-12-07 | Wrong drift matches fall | Measured on the 83-feature model: sidewalk misses in unseen regions, 34 → 47 of 563 |

## 1. One definition: the same physical road

Labels and the model answer one question: is this the same physical traveled way? Uses that need
something else, such as copying block-level data or finding missing roads, filter the links
afterwards. Per-use labelling profiles were considered and not built.

**Reopen when** a second real use needs links the first one must not have. Even then, add a
filter over link reasons, not a second label set.

## 2. Wrong matches cost more than missed ones

Brad, 2026-12-07: he prefers ID churn to incorrect matching. A wrong link is silent downstream:
data lands on the wrong road and nobody sees it. A missed link is visible, as churn or a gap.

The priority is held in two places:

- **Link picking.** `crosswalk_engine.links.pick_links` rules 0 to 6 (stacked ways, junction
  slivers, shifted junctions, foot or cycle ways beside a road, competing links, short pieces),
  each with a `drop_reason`. The lab's grouping optimizer has the sliver rule too.
- **The labels, through MI-3 (decision 3).** MI-3 is written as an identity rule: consecutive
  pieces each have their own match, and a near-even straddle is no match because a wrong match
  costs more. In effect it puts into the labels much of what link picking rules 1 and 2 drop.
  The December 2026 corrections (`labels/corrections/2026-12-*.csv`) moved 314 labels away from
  match. Of the 295 the loader still reads, 264 (90%) are overlaps under 10 m covering under half
  of both lines: the shape MI-3 questions and rules 1 and 2 mostly drop.

That overlap costs something:

- The model is trained to score these short overlaps low, so a caller can't recover them by
  changing a threshold.
- The labels depend on the aligner's stretch, which moves when features change.
- The holdout, labelled in January and February 2026, measures a different question
  (see "The v1.0 read in this light").

The alternative is identity-only labels, with the policy only in link picking. It was reviewed on
2026-12-11 and deferred. Consumers that use the pair scores without `pick_links` rely on the model
to keep these overlaps out. One example is a pipeline that keeps the best chain of segments per
source line, with a coverage floor on that line only and no shifted-junction rule.

**Reopen when** every consumer runs `pick_links`, or an equivalent, with the model. Then refit
three ways and judge them on output links with `pick_links` on, against canaries, OSM drift and
ref chains:

1. the zone as now;
2. the zone left out of training;
3. the zone as match.

The December corrections could get a reason first (`shift_overlap`, `sliver`, `identity`), so
the zone can be selected without re-reviewing it.

**What did the precision work.** On truth sets the relabelling didn't touch:

- OSM drift wrong matches stayed level (129 → 137 → 131 → 124 across #535 to #546).
- Source-linked wrong matches rose, 400 → 475, a rise #546 traces to stacked roads. The
  stacked-way guard (#548) then took them to 316.

So the short-link rule (#506) and the stacked-way guard did the measurable precision work, not
the correction rounds.

## 3. Shift overlaps (MI-3)

The canonical rules of 2026-02-10 (#167) said a colinear overlap under 10 m near a node, which then
diverges, is no match. #202 removed that nine days later and made pair labels recall-leaning:
borderline overlaps were labelled match, and the stitch step was to prune them. The holdout and
many development labels were made in January and February 2026, before the December rules.

December restored a form of the rule. #510 started it with an overlap caused only by a shifted
junction; on 2026-12-10 #546 replaced it with a counterpart test. Under 10 m and under half of both
lines only raises the question. The overlap is then decided like this:

- **Each line has another counterpart** that carries it on past the overlap: no match.
- **One line has no other counterpart:** match, if the roles agree, the lines are in the same
  place and the overlap is that line's largest share with the other network (MI-3(b); precedents
  `ea211b12f1f1`, `c4dd983e4f57`).
- **A one-way carriageway leg at the end of a single line** that runs between the two carriageways,
  at a junction: match, whatever the shares, when the leg's own stretch has no single line of its
  own (MI-3(d), Brad, 2026-12-13). The single line stands for both carriageways (MI-2), so it is the
  leg's best available match. Where the leg already has its own line, an end overlap with the next
  block's line is an ordinary shift: no match. Link picking's rule 2 still drops these links.

**Costs:**

- The counterpart test needs the neighbouring lines, and the pair model sees only the pair: 34
  pair-local features and 4 physical deltas.
- In development the zone now holds 38 matches against 1,323 no matches, so the model learns
  "short, low-coverage overlap means no".
- Link picking judges the same pairs by geometry. Rule 1 drops under 5 m and under half of both
  lines; rule 2 drops a junction drawn in two places where three or more streets meet. So an
  only-counterpart pair that MI-3(b) labels a match can still be dropped from the output.
  `pick_links(..., keep_dropped=True)` returns those rows with their reason.

**Where reviewers disagreed.** Three would keep the outcome but move the rule to link picking and a
label reason. The fourth (the downstream consumer) would keep the labels as they are while some
consumers score without `pick_links`.

## 4. Short-link limit

`pick_links` rule 1 drops a link under 5 m that covers under half of both lines. When both lines
are foot or cycle ways the limit is a tenth. It was a tenth for everything until #506 on 2026-12-07;
foot and cycle ways kept it from 2026-12-08.

- **The evidence.** The [study](../research/sliver_span_2026-12/README.md): in vehicle-road
  cities, human `no_match` pairs in the output fall from 42.4 to 22.6. Human matches found fall
  from 83.5% to 83.3%; outside Boston the fall is 1.1 pp.
- **The caveat.** That gain rests partly on Brad's re-review of the deciding pairs, which was not
  blind. On curated targets wrong links moved only 82.0 → 80.6 per run.
- **20% was considered.** (Session) It wouldn't have kept either of the two only-counterpart pairs
  Brad kept as match on 2026-12-11: one is 4.4 m at 12% and 16%, the other is 7.4 m, over the 5 m
  limit.

**Reopen with** a blind audit of about 150 output links, stratified by coverage band. Both limits
should become `pick_links` parameters.

## 5. Doubtful pairs are unsure

#520 (merged 2026-12-09) stopped calling pair labels recall-biased. A pair whose identity is in
doubt is labelled `unsure` and left out of training.

In practice the December rounds sent 305 labels to `no_match` and 9 to `unsure`. Pairs decided
under MI-3 became negatives, not unsure. If the policy moves out of the labels (decision 2), those
305 are the ones to revisit.

## 6. Right segment, wrong stretch

There is no label for "this is the right segment, but the aligner matched the wrong stretch of
it". The rubric judges the aligned overlap, so such a pair becomes `no_match`, and the model learns
"different road" from an aligner mistake.

(Session) On 2026-12-11 Brad marked two test-set pairs `unsure` for this reason and noted it on a
third. A reviewer estimated that about 5% of development matches have a stored stretch whose
coverage moved by more than 25 points since labelling. Part of that may be stored defaults; it is
unverified.

**Fix when labels are next touched:** a label reason `alignment_wrong`, kept out of training as a
negative and reused as aligner test cases.

## 7. Stacked ways are never linked

A pair whose bridge, tunnel or level values conflict is dropped by `pick_links` rule 0 whatever its
probability, unless `allow_physical_conflict=True`. The probability is left as it is and the
policy is a flag with an override. That is the pattern the reviewers recommend for decisions 2
and 3.

The guard acts only where the target declares bridge, tunnel and layer, which today means OSM
ways. City targets carry no physical inputs, so a city road can still link to a segment stacked
above or below it.

## 8. Never train or evaluate on the pipeline's own output

Automatic labels may use OSM history and the way a segment was cut from. They may not use GERS ID
continuity or decisions made by crosswalk or a pipeline it feeds. Overture owning the feedback
loop is accepted as the cost of a network-level matcher.

## 9. OSM-drift examples at weight 1

The automatic OSM-drift examples train at weight 1, not the lower weight first planned (roadmap
2.3). On the 83-feature lab model they narrowly failed both rules written before their test, and
sidewalk misses in unseen regions rose from 34 to 47 of 563 with no fewer wrong matches. Brad went
ahead under decision 2.

The v1.0 engine model also trained on them: 1,264 rows, with the physical study's pairs (#535).
Its sidewalk cost wasn't measured.

**Reopen with** a test at weight below 1 on sidewalks in unseen regions, with the engine model.

## The v1.0 read in this light

The read's verdict, CONDITIONAL, stands. The split below is a diagnostic run after the read on
the same frozen keys and twin ([`zone_split.py`](../research/v1_gate_2026-12/zone_split.py),
[result](../research/v1_gate_2026-12/zone_split_result.json)). It isn't a second read.

The zone is an aligned overlap under 10 m covering under half of both lines. That is the shape MI-3
questions; it has no junction test of its own.

| | Pairs | Precision (90% lower bound) | Recall | MCC |
|---|---|---|---|---|
| As read | 918 | 0.913 (0.882) | 0.773 | 0.584 |
| Outside the zone | 637 | 0.910 (0.877) | 0.876 | 0.522 |

- **The zone is most of the recall shortfall.** 281 holdout pairs are in it: 91 labelled match,
  of which the model calls 13 a match, and no wrong match. Bogotá has 46 of the 91, which is most
  of its recall gap (0.54 as read, 0.90 outside the zone).
- **MCC falls outside the zone,** because the zone's 190 no-matches are easy, correct rejections.
- **Geneva is a real weakness.** Recall is 0.63 as read and 0.65 outside the zone, with 8 of its 89
  pairs in the zone.
- **All 38 wrong matches are outside the zone.**

(Session) A blind relabel of 223 rule-selected holdout pairs under the December rules was a
sensitivity check only. Brad reviewed part of it and stopped when it reopened decisions 2, 3 and 6.
Nothing from it was applied to `labels/`.
