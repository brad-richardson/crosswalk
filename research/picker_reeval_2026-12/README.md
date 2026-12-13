# Link pickers re-compared on the 38-feature engine model (2026-12-13)

PR #511 compared the two ways of picking links from scored pairs on 12 development cities.
It used the old 83-feature model, 5 models that never saw each city's region, and one set
of scores for both pickers. This repeats that comparison with today's code and the engine
model's recipe: 38 features, the automatic OSM rows and `FEATURE_VERSION` 2026-12-10.3.
This time the script is committed: [`picker_reeval.py`](picker_reeval.py).

- **Engine:** `crosswalk_engine.links.pick_links`, interval assignment with rules 0–6
  (`engine/README.md`), floor 0.5.
- **Lab:** the grouping optimizer, the lab default (`settings.link_assignment="grouping"`),
  as `pipeline.runner.optimize_and_export` runs it: the glue prune, then the resolver prune
  where the allowlist names the dataset (Boston 0.96), then the bridge's filter. Links marked
  `review` stay in, as in the bridge. "Lab firm" keeps only its `match` links.

Nothing here changes either picker, a model or a label.

## Result

11 cities, 5 seeds (42–46), mean per seed. Both pickers get the same scores. Labels are
today's, on development tiles only.

| | Lab | Engine | Lab firm |
|---|---|---|---|
| **Human no-matches linked**, of 421 | 27.8 (26–30) | **5.8** (5–7) | 7.0 |
| Metres of those wrong links | 1,428 | **221** | 174 |
| **Wrong links competing with a curated one** | 40.6 (37–42) | **11.2** (10–12) | 7.6 |
| Metres of those | 6,751 | **1,537** | 1,290 |
| Human matches found, of 332 | 285.8 (283–288) | **303.0** (298–308) | 263.4 |
| Curated links found, of 1,062 | 888.8 | **926.6** | 840.2 |
| Links | 172,271 | 162,775 | 151,524 |

Brackets give the lowest and highest seed. The engine links fewer pairs than the lab. It
links a fifth as many labelled no-matches, and just over a quarter as many links that
compete with a curated one. It also finds more matches. On no-matches linked, competing
links and matches found, the engine is ahead in every seed (the seed ranges don't overlap).
The lab's firm links alone are about as clean (7.0 no-matches, 7.6 competing links), but
they find about 40 fewer matches than the engine.

For comparison, #511 and #512 on the 83-feature model (12 cities, Mumbai included):

| | Lab | Engine (#512) |
|---|---|---|
| Human matches found, of 500 | 403.8 | 425.2 |
| Human no-matches linked, of 240 | 22.6 | 8.6 |
| Wrong links competing with a curated one | 19.0 | 14.8 |

The direction is the same. The gap is larger now, chiefly on competing links. The counts of
500 and 240 aren't the same labels as 332 and 421 (section 5 explains why).

### Per city

Lab → engine, mean per seed.

| City | Matches | Found | No-matches | Linked | Wrong m | Competing | Links |
|---|---|---|---|---|---|---|---|
| au_sydney_roads | 17 | 12.2 → 12.4 | 21 | 4.4 → 1.8 | 81 → 19 | 3.4 → 1.0 | 28,176 → 27,309 |
| br_sao_paulo_roads | 1 | 1.0 → 1.0 | 4 | 0 → 0 | 0 → 0 | 0 → 0 | 17,312 → 16,970 |
| fi_helsinki_roads | 5 | 2.8 → 3.0 | 6 | 1.0 → 0 | 40 → 0 | 0 → 0 | 17,375 → 16,940 |
| gb_london_roads | 2 | 2.0 → 2.0 | 2 | 0 → 0 | 0 → 0 | 0 → 0 | 4,483 → 4,184 |
| hk_hongkong_roads | 11 | 10.0 → 10.0 | 24 | 6.8 → 2.0 | 227 → 43 | 7.2 → 0.6 | 14,794 → 9,663 |
| nl_amsterdam_roads | 25 | 20.4 → 22.4 | 38 | 7.4 → 1.0 | 545 → 54 | 1.4 → 0 | 30,393 → 27,044 |
| sg_singapore_roads | 25 | 16.6 → 18.6 | 17 | 1.0 → 0 | 5 → 0 | 4.0 → 5.0 | 12,823 → 12,368 |
| tn_tunis_ml_roads | 27 | 23.8 → 23.8 | 7 | 0 → 0 | 0 → 0 | 0.2 → 0.4 | 21,405 → 21,873 |
| us_boston_streets | 178 | 159.2 → 172.0 | 262 | 4.6 → 1.0 | 497 → 105 | 23.8 → 4.2 | 14,044 → 15,159 |
| us_fort_collins_streets | 41 | 37.8 → 37.8 | 40 | 2.6 → 0 | 34 → 0 | 0.4 → 0 | 7,266 → 7,110 |
| us_montana_missoula | 0 | – | 0 | – | – | 0.2 → 0 | 4,201 → 4,156 |

The engine has more competing links in Singapore (5.0 against 4.0) and Tunis (0.4 against
0.2). It has fewer or the same in every other city. Boston's prune at 0.96 no longer buys
the lab fewer wrong links: Boston's 23.8 competing links are more than half of the lab's
total. Missoula has only `unsure` labels on development tiles.

## 2. Fort Collins

The loss of #511 (53 → 45 matches) is gone. Both pickers find 37.8 of 41 matches. Per
seed, the lab links 1.2 matches that the engine drops (1.0 by rule 4/5, `conflict`; 0.2 by
rule 2, `shifted_junction`). The engine links 1.2 that the lab doesn't.

The loss went away with the labels. 11 Fort Collins match labels that are on these
candidates and on development tiles are now no-match. They were corrected in the 10 Dec
audits under MI-3, the rule #511's junction rule came from. Per seed, the engine leaves 4.8
of them below the floor and drops 4.0 as `sliver` and 2.2 as `shifted_junction` (rule 2).
The lab links 1.6 of them. So the rule that caused #511's loss was rule 2, and the labels
now agree with it.

## 3. Why the engine drops pairs above the floor

Pairs scoring at least 0.5, mean per seed over the 11 cities:

| Reason | Pairs | Match labels | No-match labels |
|---|---|---|---|
| linked | 162,775 | 303.0 | 5.8 |
| `conflict` (rules 4–5) | 10,440 | 9.4 | 17.8 |
| `sidewalk` (rule 3) | 7,964 | 0 | 18.0 |
| `shifted_junction` (rule 2) | 1,705 | 2.0 | 7.0 |
| `sliver` (rule 1) | 524 | 0 | 7.4 |
| `short_piece` (rule 6) | 356 | 0 | 0 |
| `physical_conflict`, `repeated_pair`, `unusable` | 0 | 0 | 0 |

Of the labelled pairs above the floor, the rules drop 50.2 no-matches and 11.4 matches per
seed. The other 17.6 matches that the engine misses score below 0.5. `sidewalk` is most
common in Hong Kong (4,744 a seed), where Overture draws footways beside most streets.
`physical_conflict` can't fire here: no city road declares a bridge, tunnel or layer domain,
as the engine README asks for non-OSM roads.

## 4. Carriageways

A carriageway pair is two candidate segments over a shared stretch of one road, one-way in
opposite directions along it, on opposite sides and each at least 2 m off it. This is rule
4's own test, run with the engine's helpers on every candidate that some seed scores at
least 0.1. Counts are mean per seed.

**One-way data.** The cities' roads carry almost none. Only Fort Collins has some (1.6% of
pairs); Boston marks every road `both`. Where the value is missing, the engine reads the
road as two-way, as `engine_stitch` passes it. So rule 4's exception rests on Overture's
one-way flags and on geometry alone.

**Roads linked to both carriageways (rule 4's exception).**

- The engine links both carriageways in 3,700 pairs, on 2,868 roads. The lab does so in
  3,413 pairs, on 2,517 roads.
- In Boston the lab links both on 16 roads, because of its prune; the engine does on 107.
- Labels cover few of these links. Among the engine's: 20.8 labelled match and none labelled
  no-match. Among the lab's: 12.8 match and 0.2 no-match.

**One carriageway above the floor, its sibling below.**

- 3,352 pairs, on 2,337 roads. In 3,104 of them both carriageways are within 15 m of the
  road.
- The sibling below the floor scores at least 0.3 in 854.
- The engine links the sibling above the floor in 2,397.
- Labels say almost nothing here. Of the siblings below the floor, 1.4 are labelled match,
  1.0 no-match and 3,350 have no label.

**Both above the floor, but the engine links only one.** 275 pairs. The rule that drops the
second carriageway:

| Rule | Pairs |
|---|---|
| `conflict` (another link wins that stretch) | 90 |
| `sidewalk` | 76 |
| `shifted_junction` | 48 |
| `short_piece` | 32 |
| `sliver` | 29 |

**The mirror case: split city lines, one Overture centreline.**

- With the travel test this finds 1 pair, because city one-way data is missing.
- Without the travel test, it counts two roads on opposite sides of one two-way segment,
  each at least 2 m off it: 1,940 candidate pairs.
- In these the engine links both city lines in 449 pairs (372 segments). Roads never
  compete, so this needs no exception. The lab links both in 604.
- 691 pairs have one road above the floor and one below.
- These are mostly unlabelled too.

The labels can't say whether these choices are right. Only a sample labelled for this
question could, for example the siblings below the floor that score 0.3 or more.

## 5. Labels since #511

Labels on these 11 cities' candidates, development tiles only:

| | Match | No-match |
|---|---|---|
| #511's counts (12 cities, its own candidates, before the test tiles) | 500 | 240 |
| Mumbai's share of them (removed from the repo) | 29 | 12 |
| #511-era labels (commit 89dfefcd) on this run's candidates | 376 | 377 |
| Today's labels on the same candidates | **332** | **421** |

- **Corrections:** 44 labels went from match to no-match, and none the other way. None
  were added or removed on these pairs. By city: Boston 15, Fort Collins 11, Singapore 5,
  Helsinki 4, Amsterdam 4, Sydney 3, Hong Kong 2.
- **Test tiles:** 483 of the 2,257 #511-era label rows in these cities (21%) are now on
  test tiles. They are left out (counted as rows; no verdict of theirs is read).
- **Candidates:** the 50 m engine pairing reaches more no-match pairs than #511's lab
  candidates did, mostly in Boston: 247 #511-era no-matches against 140 in #511. Those
  extra no-matches are pairs the lab scorer never offered. They raise the count of
  no-matches but rarely become links.

Since 10 Dec, labels have only moved from match to no-match. The engine links none of the 44
corrected pairs in any seed; the lab links 4.8 of them a seed. By engine reason,
per seed: below the floor 30.2, `sliver` 5.0, `shifted_junction` 6.2, `sidewalk` 0.8,
`conflict` 1.8.

## Method

- **Models** (`train`): for each region of the 11 cities and each seed, the model that
  `crosswalk eval --scheme loro --feature-set spark` fits when that region is left out
  (`harness._fit_fold`: human labels of the other regions on development tiles, OSM rows
  not from the region, weighted, `SPARK_PORTABLE_XGB_PARAMS`). Each region's seed-42 model
  matches `run_oof`'s to the last digit. The harness run behind it gives 187 wrong and 288
  missed of 3,761, the CI floor's pinned baseline (labels `60940ad2…`).
- **Calibration:** each model gets an isotonic map made the way the shipped engine model's
  is (5-fold OOF, grouped by segment and OSM group, fitted on human rows). So `probability`
  and the floor of 0.5 mean what they mean for the shipped model. Calibrated 0.5 sits at raw
  0.41–0.46, near the shipped model's 0.44. One difference: the class weight follows the
  harness (recomputed from each LORO fold's weighted rows, 1.25–1.48), where the shipped
  refit pins it at 1.33. The CI floor reads raw scores at 0.5, so its
  numbers are a little stricter than these.
- **Candidates** (`candidates`): #511's crops (each city's roads within 2 km of a road that
  a stitching label names, 300 m in Helsinki, Boston whole). Every Overture road segment
  within 50 m (`engine_stitch.find_pairs`, the stitch gate's setting). The features come
  from `crosswalk_engine.scoring.pair_features`. Scoring the stored columns gives exactly
  what `score_pairs` gives (checked on each city's first chunk with the bundled model).
- **Engine** (`pick`): `pick_links(..., min_probability=0.5, roads=, segments=,
  keep_dropped=True)` on the whole cropped networks, with `oneway`/`base_oneway` from
  `oneway_lr` over the overlap, as `engine_stitch.run_on_networks` does.
- **Adapter for the lab** (`lab_results`, `pick_lab`): each score row becomes one
  `MatchResult`:

  | `MatchResult` | From the engine's row |
  |---|---|
  | `ref_id`, `target_id` | `base_id`, `id` |
  | `confidence` | `probability`, rounded to float32 as the lab scorer stores it |
  | `decision` | `probability` against `scoring_match_threshold` (0.5) and `scoring_review_threshold` (0.1) |
  | `gers_start_frac`, `gers_end_frac` | `base_start`, `base_end` |
  | `local_start_frac`, `local_end_frac` | `start`, `end` (NaN becomes None) |
  | `ref_idx`, `target_idx` | the line's row in the projected networks |
  | `features` | the engine's values of the 9 features the optimizer and the prune read (`aligned_length_m`, `has_name_*`, `name_is_generic`, 5 name scores) |

  The float32 rounding matters: the glue threshold is a float32 isotonic plateau value
  that many edges hit exactly, so float64 confidences would fall just under it in some
  seeds and change the groups. Rows without a probability are left out. `physical_conflict` has no lab counterpart; it
  is never true here. Then, as `optimize_and_export`:
  - `optimize_matches_with_grouping` with min_confidence 0.1, and the glue prune at this
    model's calibrated image of raw 0.5 (0.51–0.63);
  - `apply_confidence_drop_prune` at the allowlist's value (Boston 0.96; no other city
    listed);
  - the bridge's filter: not `no_match`, confidence at least 0.5.
- **Measures** (`report`), with #511's definitions:
  - *matches found* and *no-matches linked*: human pair labels on the candidates;
  - *competing*: a link on a road that a pair stitching label curates, that isn't a curated
    link itself, and that overlaps a curated link on that road by more than
    min(5 m, 30% of its own stretch);
  - *metres*: the shorter of the link's two overlaps, in the area's UTM zone.

## Caveats

- **Not independent of the design.** The models never saw the city's region. But rules 2,
  3 and 6 and their limits were chosen in #511/#512 on these cities' labels and on Brad's
  24 roads. The 10 Dec audits that corrected the labels picked pairs by rules like MI-3,
  which rule 2 implements. So part of the engine's lead on today's labels comes from the
  same reasoning that wrote the rules. The test tiles weren't used.
- **Curated groups** were mostly built from grouping output, which favours the lab on
  *curated links found*. *Competing* only counts roads that a stitching label curates
  (1,062 curated links).
- **Calibrated scores.** Both pickers read the fold models' calibrated probability, as they
  would read the shipped model's. Raw scores weren't run.
- **Seeds:** 5 (42–46). The seed ranges are in the first table; the order of the two pickers
  is the same in every seed.
- **Label mapping:** #511 counted labels on the lab's own candidates, the 2-km crops and
  every tile, with Mumbai. This run counts the engine's 50 m candidates on development tiles,
  without Mumbai. So 500/240 and 332/421 are different sets (section 5). #511-era labels are
  read at commit 89dfefcd (#511's merge), the nearest commit to its run.
- **One-way data:** city roads carry almost none, so neither picker knows a city road is
  one-way. The carriageway counts are found by geometry and Overture's flags, and are
  mostly unlabelled.
- The lab adapter passes only the 9 features the optimizer reads, not the full 83.

## Running it

From the repository root, with a checkout's `data/` (raw networks) at `DATA`:

```bash
S=research/picker_reeval_2026-12/picker_reeval.py
nice -n 10 uv run python $S train --check           # 35 models, about 1 minute
nice -n 10 uv run python $S candidates --data-dir DATA --workers 5
nice -n 10 uv run python $S pick                     # scores, both pickers, carriageways
git archive 89dfefcd labels/human | tar -x -C research/picker_reeval_2026-12/out/old511
uv run python $S report --old-human-dir research/picker_reeval_2026-12/out/old511/labels/human
```

Outputs go to `out/` (gitignored). On a shared 8-core machine with other jobs running, the
whole run took about 20 minutes:

| Step | Time |
|---|---|
| Training, with the harness check | 1 minute |
| Candidates and features, 2.6 million pairs, 5 processes | 9 minutes |
| Scoring and both pickers, 5 seeds, 2 processes | 6 minutes |
| Report | 1 minute |

A seed's picking takes 1–11 s per city for each picker.
