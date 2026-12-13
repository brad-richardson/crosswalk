# E6: virtual centrelines (2026-12-13)

**Status: step 2 checkpoint (go/no-go).** Steps 1 and 2 only: arm A reproduced, the chain
detector built, the census of today's exception links, and the audit of 110 runs and 40 ends.
Steps 3–6 (virtual geometry, scoring, linking, the drawn sample of changes, arm D) aren't
started: they wait on Brad.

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
```
