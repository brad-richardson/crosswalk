# The test tiles: a release test set within every dataset (2026-12-12)

Brad decided on 2026-12-12 that the release test set is not a held-out region but a fixed
share of map tiles within every dataset, and that Sapporo joins development. A single region
was too narrow: Sapporo has municipal roads only, no road class and administrative route
names, and few labels. A random split of pairs leaks, because pairs share segments and
neighbourhoods. The split is `crosswalk.evaluation.tile_split`; how it is used is in
[DEVELOPMENT.md](../../docs/DEVELOPMENT.md), "Train and evaluate".

**Later the same day:** Tokyo and Mumbai were removed from the repo for licence reasons. The
split became `tiles-z14-v2`, the same draw without those two cities, and the development
baseline is now 187 / 288 / 0.8801 on 3,761 labels ([roadmap](../../docs/ROADMAP.md),
2026-12-12). The numbers and JSON files below are as measured before, with them.

## The split (`tiles-z14-v1`)

- **Point:** the midpoint of the pair's target line (the dataset's own line), as first stored
  in `labels/data`. Each line has one point, so all of its pairs are on one side. The
  Overture segment would put a long segment's pairs in one tile too, but the target line is
  the dataset's own unit and is the same for every pair labelled on it.
- **The point stays put.** Relabelling a pair on the labelling page rewrites its stored row
  with the line's geometry as the source has it then, and a source refresh may have moved
  it. So `DataStore.add` stores the line's first point (`split_anchor_lon`,
  `split_anchor_lat`) and carries it to every later row of the line; rows written before
  2026-12-12 have no such columns and use their own line's midpoint. Every committed line has
  one stored geometry today, so nothing moved.
- **Tile:** the Web Mercator tile at zoom 14 that holds the point: 2.4 km across at the
  equator, 1.8 km at 42° (Boston) and 1.2 km at 60° (Helsinki): a few blocks, within the
  1–3 km aimed for. Zoom 13 doubles that, which leaves fewer, lumpier tiles per dataset;
  zoom 15 halves it, which puts more test pairs right beside development ones.
- **Draw:** test when the first 8 bytes of `sha256("crosswalk-test-split-2026-12-12|<city>|z/x/y")`,
  as a fraction, are below 0.18. Fixed before any count was looked at, and never tuned.
- **Key: city, not dataset.** The brief proposed hashing (dataset, tile). Same-city datasets
  share Overture segments (`regions.toml` says so for the same reason). With the dataset as
  key, 108 of the 895 test pairs it draws share their map tile with another same-city
  dataset's development pairs (Boston's streets, sidewalks and bike network, for example);
  with the city as key, none of the 985 does (`keys.json`, `measure.py keys`). Six cities
  have two or more datasets. Every dataset still gets its own share of test tiles; for a
  city with one dataset the two keys are the same.
- **Pinned.** The split version covers the parameters above. The city comes from
  `regions.toml`, which it doesn't cover, so `tests/unit/tile_split_pin.json` pins the
  dataset-to-city map and every tile holding a stored line on 2026-12-12 (2,343 tiles, 427
  of them test tiles), and a test redraws them against two digests in `tile_split.py`. A
  city renamed, or a labelled dataset missing from `regions.toml`, fails that test.

The split reads only the dataset, ids and stored geometry. A verdict change moves no pair,
and neither does a relabel after a source refresh or a label added elsewhere
(`tests/unit/test_tile_split.py`).

## Size (`split_report.json`)

On the 5,073 human match / no-match labels that training can use (parked labels left out),
985 pairs (19.4%) are test pairs, in 398 of the 2,204 map tiles that hold such a label.
`measure.py counts` prints the same table, whose per-dataset tile counts add up to 421 of
2,306 because a tile with two datasets' labels counts once for each.

- **Straddling:** of 117 Overture segments labelled with two or more target lines in one
  dataset, 7 have pairs on both sides (8 of 140 across datasets). 8 test pairs share their
  segment with a development pair.
- **Too few to say anything** (under 20 test pairs): `au_melbourne_roads` 10,
  `br_sao_paulo_roads` 9, `ch_geneva_hiking_routes` 17, `ch_geneva_pedestrian_network` 3,
  `co_bogota_bike_network` 5, `co_bogota_roads` 11, `fi_helsinki_roads` 15,
  `in_thrissur_pmgsy_roads` 3, `jp_sapporo_roads` 6, `ke_nairobi_roads` 8,
  `sg_singapore_footpaths` 11, `us_austin_sidewalks` 9, `us_usfs_flathead` 12,
  `us_usfs_lolo` 18; `us_montana_missoula` has no usable label. Four test sets have one class
  only: `ke_kisumu_roads` (20 match), `co_bogota_bike_network`, `ch_geneva_pedestrian_network`
  and `in_thrissur_pmgsy_roads`.
- **Clustered datasets** get lumpy shares: `us_boston_bike_network` has 83 pairs in 4 tiles,
  one of them a test tile with 24 pairs; `us_boston_streets` has 165 of 601 (27%).
- **By region** (test pairs, match / no match): Africa 54 (45 / 9), East Asia 64 (34 / 30),
  Europe 137 (63 / 74), North America 590 (268 / 322), Oceania 47 (30 / 17), South America
  25 (15 / 10), South Asia 27 (16 / 11), Southeast Asia 41 (26 / 15).

Decided (Brad, 2026-12-12): test results are read pooled and by region, never by dataset.
Kisumu's 20 test pairs are all matches, so they can't show a wrong match. More blind labels
in the small datasets' test tiles (random order, no model score shown, which the audit rule
allows), and no-match pairs in Kisumu's, are optional future work. No labels were added
here.

## Pairs in test tiles that earlier audits touched

Before the split existed, model- and rule-picked audits reviewed labels. Their ledgers in
`labels/corrections/` put 54 reviewed pairs in test tiles: 52 changed (12 of the
2026-12-10 out-of-fold audit's 87, 15 of the wide batch's 85, 17 of the wide individual
pass's 97 and 8 of the short-overlap review's 52) and 2 confirmed. Those test labels were
chosen for review by a model or a rule, so the test set is not fully blind to the model. 5
of the 44 rule-picked pairs still pending in `labels/corrections/pending/` are in test
tiles.

Decided (Brad, 2026-12-12):

- The 54 stay in their test tiles, so development never trains on them, and no test read
  scores them. They are listed, with their ledger and the reason "selected for correction by
  model or rule", in `src/crosswalk/evaluation/unscored_test_pairs.csv`
  (`holdout.UNSCORED_TEST_PAIRS_PATH`); `eval --model --include-holdout`,
  `eval --scheme --include-holdout` and `measure.py test` leave them out. `--ship` trains on
  them like every label.
- The 5 pending pairs came off the pending list, which keeps 39. If Brad wants them
  reviewed later, that is by hand, without model scores.

## Measurements (run once, `measure.py`, seed 42, 2 threads, `nice -n 10`)

**Development baseline** (`loro.json`): `crosswalk eval --scheme loro --feature-set spark
--seed 42` on development labels, test tiles left out. 4,037 human labels from 35 datasets in
8 regions (Sapporo in), 43,776 OSM training rows (3 of the drift rows are in test tiles and
left out). Raw out-of-fold probability at 0.5: wrong / missed / F1 **210 / 262 / 0.8933**
(precision 0.904, recall 0.883, MCC 0.764). The baseline of 2026-12-11 was 247 / 287 / 0.9010
on 4,975 labels; the two don't compare: this one leaves out the 973 test-tile pairs and has
Sapporo's 40 labels in.

**One read of the test tiles** (`test.json`): the development twin (the
`export-spark-model --ship` recipe with `refit_full=True`, trained once on development labels
only, 4,037 human labels and the OSM rows) scored on all 973 test-tile pairs that pass the
training checks (497 match, 476 no match). Raw probability at 0.5: wrong / missed / F1
**41 / 19 / 0.9409** (precision 0.921, recall 0.962, MCC 0.877). By region, wrong / missed:
Africa 0 / 0 of 53, East Asia 9 / 0 of 59, Europe 9 / 5 of 134, North America 17 / 10 of 588,
Oceania 1 / 1 of 47, South America 2 / 1 of 25, South Asia 1 / 0 of 27, Southeast Asia 2 / 2
of 40.

**Without the 54 audited pairs** (`audited.json`, `measure.py audited`, the same scores): 50
of them are among the 973 scored; on the other 923, wrong / missed / F1 **37 / 18 / 0.9452**
(precision 0.928, recall 0.963). On the 50 alone: 4 wrong, 1 missed (5 matches). `test.json`
was run before the 54 were listed and includes them; the reference is the read without
them, as every test read now scores.

The read without them, 37 / 18 / 0.9452 on 923 pairs, is the reference for future
candidates: a model trained from now on, on development labels only, read once on the test
tiles, pooled and by region. **It is optimistic**, for three reasons:

- v1.0's features, XGBoost parameters, class weight and calibration were all chosen while
  these pairs were development data, and the twin reuses them.
- The December audits picked their lists by model or rule from every label, test tiles
  included. The 54 they reviewed there are left out of scoring, but the other test pairs
  passed the same screen unpicked, so the test verdicts are not fully blind to the model.
- It is in-region: the twin trained on the same cities' other tiles, and 93 of the 985 test
  pairs have a same-city development pair within 250 m.

So it reads higher than the out-of-region LORO baseline and doesn't compare with it; a
candidate tuned from now on should be read against it with that in mind. **The shipped v1.0 models trained on every current label but Sapporo**, test
tiles included, so their test-tile numbers are in-sample: the test tiles only judge models
trained from 2026-12-12 on. The bundled models were not refit or reshipped.

Decided (Brad, 2026-12-12): `--ship` keeps training on every label, the test tiles
included, as at v1.0; the release gate reads a development twin trained without them. Small
cities would otherwise lose a fifth of their few labels from the model that ships.

## Files

- `measure.py`: the measurements.
- `loro.json`, `test.json`: the development baseline and the test-tile read.
- `audited.json`: the test-tile read with and without the audited pairs.
- `keys.json`: the city key against the dataset key.
- `split_report.json`: test-set counts per dataset and region, and the straddle counts
  (sizes only: results are read pooled and by region).
