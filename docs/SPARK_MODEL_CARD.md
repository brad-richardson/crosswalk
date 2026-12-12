# Spark-Portable Engine Model (34 + 4 features)

## Purpose

Scores a candidate pair (a road and an Overture segment) as match or no match, from the two
lines, their names and classes, and (where given) their bridge, tunnel and level values. It is the model inside `crosswalk_engine`: load it
with `crosswalk_engine.model.MatchModel.load` and score with `crosswalk_engine.scoring.score_pairs`,
or with `crosswalk_engine.spark` on Spark workers (see [`engine/README.md`](../engine/README.md)).
`crosswalk stitch` doesn't use it: the lab's pipeline uses the 83-feature model.

Since 2026-12-10 it has 38 features: the 34 pair-local ones below and 4 physical deltas
(`bridge_fraction_delta`, `tunnel_fraction_delta`, `vertical_nonzero_fraction_delta`,
`vertical_sign_delta`, from `crosswalk_engine.physical`). The physical ones compare Overture's
`road_flags`/`level_rules` with the road's bridge/tunnel/layer tags over the aligned stretch,
and are given for OSM ways only (engine README, "Bridges, tunnels and levels"); elsewhere
they are missing and the model uses the other 34.

**Training data** (`spark_manifest.json`, `training_metadata.refit`): all 4,975 human labels
from 34 datasets (the feature-study holdout's 9 datasets included, after the reporting model
was measured; `jp_sapporo_roads` excluded, as it was reserved then. It joined development on
2026-12-12, and this model trained on what are now the test tiles: see "Limitations"), plus 43,779 automatic OSM rows: the 1,264 OSM-drift examples
(`labels/auto/osm_drift`, less 23 near canary cases) and 42,515 pairs of the December 2026
physical-feature study (`labels/auto/osm_physical`). The human labels include 161 from Tokyo
(`jp_tokyo_emergency_roads`) and 159 from Mumbai (`in_mumbai_streets`), whose labels and
features were removed from the repo on 2026-12-12 for licence reasons (see "Limitations").
Together the OSM rows weigh as much as
the human rows (half drift, half source-linked), and their physical values are hidden on
half of them ("Cm" in the [study](../research/physical_osm_2026-12/README.md)). Human (city)
rows have no physical values, even for datasets whose YAML maps bridge, tunnel or level
columns. The calibration map is fitted on human rows only. The "48754
labels" in the generated block counts the OSM rows; the holdout and CV numbers are on human
rows.

**Gates at the 2026-12-10 reship** (3 seeds, LORO, feature-study holdout excluded, raw scores
at 0.5; city rows are the 4,066 pairs every run scores):

| | Before (34 features, human only) | Alignment fixes only | Physical for city datasets too (not shipped) | This model (physical for OSM only) |
|---|---|---|---|---|
| City wrong matches / missed / F1 | 300 / 262 / 0.8849 | 316 / 261 / 0.8822 | 219 / 315 / 0.8875 | 241 / 303 / 0.8862 |
| OSM drift wrong / missed (production 282 wrong) | | | 171 / 106 | 129 / 159 |
| OSM ref-chain wrong (production 140) | | | 51 | 34 |
| OSM source-linked wrong (stacked negatives) | | | 592 (49) | 400 (28) |
| Canary pair cases failing | 14 | | 10 | 5 |

"Alignment fixes only" is the 34 features at feature version 2026-12-10.1, human labels only.
**Refit after the label audit (2026-12-10, same recipe):** 87 human labels changed (see the
roadmap), so the city rows have a different truth and aren't strictly comparable: city wrong /
missed / F1 205 / 221 / 0.9089. On the OSM sets, whose truth didn't change: drift 137 wrong /
156 missed, ref chains 37 wrong, source-linked 415 wrong (21 stacked negatives). Canary pair
cases failing: still the same 5 known failures. Six single-seed fits on each label set put the OSM rise
beyond seed noise but small: drift wrong 123–139 → 133–141 (missed 158–164 → 148–153), ref
chains 34–37 → 36–39, source-linked 390–409 → 413–432.
**Refit after 137 more corrections (2026-12-10, same recipe):** the 52 reviewed short-overlap
labels and the wide audit's 85-pair batch (see the roadmap) changed from match to no match, so
the city rows again have a different truth: city wrong / missed / F1 190 / 180 / 0.9167. On the
OSM sets: drift 131 wrong / 149 missed, ref chains 40 wrong, source-linked 444 wrong (25 stacked
negatives). Six single-seed fits on each label set (the 3-seed figures average probabilities, so
they can fall outside these ranges): drift wrong 133–141 → 126–130, ref chains
36–39 → 38–43, source-linked 413–432 → 441–464. Canary pair cases failing: 6, one new
(`tunnel-casablanca-almohades`, 0.508).
**Refit at FEATURE_VERSION 2026-12-10.2 (2026-12-10, same recipe and label files):** with the
engine fixes of the 2026-12-10 feature deep dive (a short segment on a long road is found,
numbers have no soundex code, cut slivers and point overlaps, overlapping flag rules). One
`no_match` pair's sliver overlap is now a point, so it compares whole lines and the 1 km check
drops it (4,985 → 4,984 human labels). The holdout split moved with it (3,981 reporting-model
labels, not 3,996), so the recorded holdout F1 (0.922 → 0.927) isn't a like-for-like gain. Five
single-seed fits on each, mean [range], against the refit above: city wrong 190.6 [187–194] →
187.0 [179–190], missed 187.8 → 190.8, F1 0.9146 → 0.9146; drift wrong 128.4 [126–130] → 130.0
[126–133]; ref chains 40.8 [38–43] → 41.0 [37–45]; source-linked 451 [441–462] → 457 [447–464].
Canary pair cases failing: 5; `tunnel-casablanca-almohades` passes again (0.35, its features
unchanged). A direction-symmetric alignment score, from the same deep dive, is left out: it
raised ref-chain wrong matches and city misses beyond seed noise.
**Refit at FEATURE_VERSION 2026-12-10.3 (2026-12-10, same recipe and label files), engine 0.3.0:**
the engine reads OSM `tunnel` and `layer` tags as Overture's OSM conversion does (`tunnel` only
`yes` or `building_passage`; `layer` only one plain number, else level 0). 6 of the 42,515
physical-study rows change a physical delta, and no human row or drift example changes. In the
same release `score_pairs` flags stacked ways `physical_conflict`, and `pick_links` never links
them by default; the probability is unchanged. Five single-seed fits each, a flagged pair counted
as no match, against the refit at #546: source-linked wrong 475.4 → 315.8 (stacked 156.4 → 0),
missed 15.0 → 14.6; drift wrong 124.4 → 114.0, missed 150.6 → 161.6 (OSM edited after the
release, where one side is now at grade); ref chains 40.0 → 36.6; city wrong 176.8 (unchanged),
missed 180.2 → 182.4. Canary pair cases failing: 0 (the 5 stacked ones still score 0.54 to 0.69
and are flagged; `test_stacked_pair_score` records those 5 scores).
**Why OSM only:** with physical values for the city datasets whose YAML maps bridge, tunnel or
level columns, missed matches in Helsinki, Utah and Sydney rose from 44 to 85. It wasn't
physical disagreement: 40 of the 43 newly missed matches had all four deltas at exactly 0,
and those matches lost 0.109 in probability on average from the values' presence alone (the
presence effect in the study's proxy check; in training the values mostly come with OSM
rows). Without them the model makes 22 more wrong city matches but misses 12 fewer, makes
fewer wrong matches on every OSM set (drift recall drops from 0.972 to 0.958), and passes
more canaries. The drift and chain numbers come from
`research/physical_osm_2026-12/ship_readout.py`; the chains use the study's per-member
values (at feature version 2026-12-06.1), which the engine's whole-road inputs can't express.
**Why stacked ways are a flag, not a probability** (engine 0.3.0, 2026-12-10): the label
corrections of 2026-12-10 made the model let more stacked pairs through (source-linked stacked
wrong matches 131.6 → 156.4 a seed in the OSM readout, while every other kind fell). So
`score_pairs` flags them `physical_conflict` and `pick_links` drops them by default, leaving
`probability` as it is. It costs some true matches where OSM was retagged after the Overture
release (a tunnel mapped since, say): about 11 OSM-drift matches a seed in that readout.
**Where the human labels come from:** road, sidewalk, cycleway and trail layers of 34
datasets on 6 continents, against Overture segments. The OSM rows come from 17 areas
(`labels/auto/osm_physical`), and no OSM row within 10 km of a canary case or 50 km of a
holdout city is trained on. Features are computed from the pinned snapshot S1 (Overture
release 2026-11-18.0).

## Model Details

- **Algorithm:** XGBoost binary classifier
<!-- BEGIN GENERATED METRICS (crosswalk export-spark-model --ship) -->
- **Trees:** 168, max_depth 9
- **Holdout match F1:** 0.919 raw / 0.916 production (seed-42 segment-grouped holdout, test_size 0.2)
- **CV F1 (match class):** 0.929 ± 0.007 (segment-grouped CV, training rows only)
- **Calibration (holdout ECE):** 0.0346 raw -> 0.0191 isotonic
- **Shipped model:** refit on all 48754 labels (4975 human, 0 agent); the holdout and CV numbers above come from the reporting model trained on 3972 of 4975 human labels
- **Datasets:** 36
- **Feature version:** 2026-12-10.3
- **Contract version:** 38f-f9c92f1bd9ee
- **Source commit:** 7d7fb46469116f3846f3e030ab1c363098dbe9de (exported 2026-12-10)
<!-- END GENERATED METRICS -->

**The source commit isn't on `main`.** The export ran on 7d7fb464, on the
`engine/physical-conflict` branch, which reached `main` squashed into one commit, 3a51c3d6
(#548). So 7d7fb464 resolves only while that branch exists. The three commits between the
export and the squash didn't change the model or a feature value on the training rows:
- the OSM `layer` reader now reads `+1` or `1e2` as level 0, as Overture does, but none of
  the 12 distinct `osm_layer` values in `labels/auto/osm_physical` reads differently;
- `physical_conflict` moved to the end of the score table, and `pick_links` refuses a
  `physical_conflict` column that isn't boolean;
- the examples, the canaries and the docs.

Measured separately (not regenerated by the export):

- **Cross-dataset performance:** measure it with the evaluation harness,
  `crosswalk eval --scheme lodo --feature-set spark` (or `--scheme loro`, the headline). The
  2026-12-06 ablation ([roadmap](ROADMAP.md), evidence) found these 34 features with their own
  parameters equal to the 83 on leave-one-dataset-out pooled F1 (0.9005 vs 0.9005), with AUC
  0.005 lower. The exception is Boston bike (0.77 vs 0.96), where a bike lane beside a road
  needs crossing context. `--feature-set spark` fits every fold with this model's parameters
  (`SPARK_PORTABLE_XGB_PARAMS`), as the export does, and scores raw (uncalibrated)
  probabilities at 0.5. Under the leave-one-out schemes (`loro`, `locountry`, `locity`,
  `lodo`) each fold trains on the human labels outside its test fold plus the automatic OSM
  rows outside the test fold's regions, as the shipped model trains on both
  (`crosswalk.evaluation.report` and `harness`). The k-fold schemes (`seg`, `spatial`) train
  on human labels only, because a k-fold test fold spans every region. To score other
  parameters, call
  `crosswalk.evaluation.harness.run_oof(..., params=...)` from Python. The 2026-08-07
  "LOO-by-type" numbers further down came from `crosswalk eval --loo`, which was removed on
  2026-12-10; they explain how the 34 were chosen, but they aren't comparable with the
  harness.
- **Predict throughput:** ~3.2M rows/sec single-node (see Inference Latency below)

## Why 34 Features (not 83)

The 83-feature model uses topology (22), graphlet (2), clustering (3) and more shape
features. The 34-feature subset was selected for Spark portability. The sections from here to
"Inference Latency" are the 2026-08 selection record; their "LOO F1" is the removed
`eval --loo` metric (33 folds, one per dataset):

**Included (34):** Computable from aligned geometry pairs alone, without graph topology or
spatial index queries. 45 of the 83 clear that bar; these 34 are the subset selected for
inclusion. Note what is *not* claimed: no tier in
[research/spark_feature_expansion_2026-08-07.md](../research/spark_feature_expansion_2026-08-07.md)
ablates a member of the original 28 — every tier is `base + additions` — so their individual
contributions have never been measured. The 6 name features added 2026-08-07 and the 11
exclusions below are backed by measurement; the original 28 inherit their membership from
the first feasibility cut.

| Category | Features | Count |
|----------|----------|-------|
| Hausdorff variants | hausdorff_distance_m, hausdorff_p95_m, mean_hausdorff_distance_m | 3 |
| Buffer IoU | buffer_iou_5m, buffer_iou_15m | 2 |
| Heading/Alignment | heading_delta, collinear_gap_ratio, edge_distance_rmse_m | 3 |
| Name similarity | name_levenshtein, name_jaro_winkler, name_token_sort, name_soundex, name_metaphone, has_name_ref, has_name_target, name_is_generic, name_numeric_match | 9 |
| Class | class_similarity | 1 |
| Lateral offset | lateral_offset_m, lateral_offset_iqr_m, lateral_offset_p95_m | 3 |
| Coverage | ref_coverage, target_coverage, min_coverage, coverage_ratio | 4 |
| Sinuosity | sinuosity_ref, sinuosity_target | 2 |
| Heading consistency | heading_consistency_target | 1 |
| Length | min_length_m, aligned_length_m | 2 |
| Shape complexity | shape_complexity_target | 1 |
| Parallel sibling | offset_over_expected_halfwidth | 1 |
| Intersection overlap | post_node_continuation_m, endpoint_heading_divergence | 2 |

**Excluded (49)**, for two different reasons. Read the split carefully — it is the
part of this card that is easiest to get wrong, and `config.py` got it wrong until
2026-08-07.

*Excluded because Spark cannot compute them (38).* These need network-wide
structure that does not exist per candidate row:

- **Topology (22):** Require Overture connector graph + synthetic connector computation for target side
- **Graphlet (2) + Clustering (3):** Require local graph neighborhood construction
- **Endpoint proximity (3):** Require spatial index of connectors (could be added later — best candidate for next improvement)
- **Crossing angle (4):** Require spatial index of neighboring segments
- **Parallel sibling (4 of 5):** Require spatial index for nearby same-name segments

*Excluded on measured value, not feasibility (11).* These need nothing but the two
aligned geometries and the two name structs — the Spark job already holds both. Proven
computable bit-for-bit from a bare pair in `tests/test_spark_feature_expansion.py`;
measured for F1 / size / latency in
[research/spark_feature_expansion_2026-08-07.md](../research/spark_feature_expansion_2026-08-07.md).

The **geometry block (10)** measures **−0.0034 LOO F1** for **16.24 µs/pair** as a tier,
so it is out on its own numbers, not on portability:

- **Additional shape/heading (5):** ref-side variants and deltas — low feature importance. Not individually ablated; the geometry block *as a whole* (all 10) measures −0.0034 LOO F1, and the solo deltas for these five span −0.0017 to +0.0004.
- **Vertex density (3):** Low discriminative power. Confirmed (`vertex_density_target` is the worst of all 17 at −0.0026).
- **Angle histogram (1):** Correlated with heading_delta + buffer_iou. Confirmed (−0.0001).
- **max_coverage (1):** `max(ref_coverage, target_coverage)` — derivable in SQL from columns the model already carries, and 4th by XGBoost gain in a 45-feature model. Still measures −0.0007: the splits do not transfer across datasets. A trap; see §3 of the research doc.

**`route_prefix_match` (1)** is out for a different reason again — it is **non-NaN on 1 of
5,532 labelled pairs (0.02%)**. It returns NaN unless *both* names canonicalize to a
recognized route designation (I-90, US-101, SR-520), which street and sidewalk layers do
not carry; XGBoost cannot split on a column missing in 5,531 of 5,532 rows. It is also the
only name feature needing a call of its own, so excluding it is precisely what makes the
name block cost **0.00 µs/pair**. Solo lift given up: +0.0002 (noise). Pinned by
`test_route_prefix_match_is_almost_always_nan`; revisit if the label base gains highway data.

Re-check as the label base grows. The geometry block losing is a 5,457-label result,
not a permanent one.

### The name block, added 2026-08-07

Six of the original 17 — `jaro_winkler`, `soundex`, `metaphone`, `has_name_ref`,
`has_name_target`, `name_is_generic` — **now ship**. This card previously excluded them as
"low marginal value given levenshtein + token_sort". Measured, the name block is worth
**+0.0035 LOO F1** at **0.00 µs/pair**: every one is a key in the `compute_name_similarity()`
dict that the exporter was already building and throwing away. A consumer already calling
that function just stops discarding six values. (+0.0033 is the *seven*-feature tier from
the research sweep, which includes `route_prefix_match` at 1.18 µs/pair; +0.0035 is the six
actually shipped, from the table below. Do not pair the seven-feature delta with the
six-feature cost.)

The 0.00 µs/pair holds **only if the consumer calls the engine**
(`crosswalk_engine.names`). A reimplementation pays for six more string operations, and
Spark SQL's built-in `soundex()` is not a drop-in: the engine applies it to a key content word
after normalization.

The largest single contributor is `has_name_target` (+0.0043 solo, 90% of the gap to the
full 83-feature model). Its three biggest wins — `ke_nairobi_roads` +0.093,
`tn_tunis_ml_roads` +0.050, `co_bogota_bike_network` +0.039 — are all target layers with
`name_coverage_ratio = 0.0`: the flag lets the model read "this name comparison is
uninformative" instead of treating a neutral-filled `name_levenshtein` as weak evidence.
That is the regime a Spark job scoring arbitrary layers spends most of its time in.
`ch_geneva_pedestrian_network` also has zero name coverage and *regressed* by 0.056, so
this is a strong pattern with a real counterexample, not a law.

The block was taken as a block rather than as `has_name_target` alone: the two score the same
within noise, and a lone indicator flag with none of its companion name context is the more
overfit selection, not the safer one. `route_prefix_match` is the one member left out, on the
fill-rate grounds described in the Excluded section above — dropping it is what takes the
block's marginal cost to zero.

### LOO before/after

Seeds 42, 1, 2, 3, 4; 33 folds; same harness as the research doc. Raw data:
[`research/results/spark_name_block_loo_2026-08-07.json`](../research/results/spark_name_block_loo_2026-08-07.json),
regenerate with `research/spark_name_block_loo.py`.

| Config | Features | Params | LOO F1 | Δ |
|---|---|---|---|---|
| Before | 28 | 28-tuned | 0.8740 ± 0.0010 | — |
| Feature change only | 34 | 28-tuned | 0.8775 ± 0.0008 | +0.0035 |
| **This model** | **34** | **34-tuned** | **0.8839 ± 0.0014** | **+0.0099** |

The ± is the spread of the five per-seed means — **seed noise only**. It does not cover
label-base or harness variation, and it does not cover the selection effect described under
"Why 300 trials" below.

**A single-seed reproduction will come in low.** At seed 42 alone — the repo's canonical
seed, what CI runs — the shipped config scores ≈0.8815, about 1.7σ under the five-seed mean.
Quote the mean; don't be surprised by 0.881 from one run.

Per type group, before → after (five-seed means): `road_poor` 0.8767 → 0.9042,
`road_good` 0.8803 → 0.8911, `other` 0.8499 → 0.8568, `sidewalk` 0.8700 → 0.8692. The
sidewalk figure is flat *on average* but not per seed — at seed 42 it is 0.8706 → 0.8645,
a −0.0061 regression. For reference the full 83-feature local model scores 0.8788.

The retune contributes **+0.0064** on top of the name block's **+0.0035**, for **+0.0099**
total — which puts the Spark model above the full 83-feature local model's 0.8788 on this
metric, by 0.0051.

Do not over-read that gap. The local model is not tuned for LOO and got no comparable 300-trial
search, so this compares a freshly-searched 34-feature model against a stale-tuned 83-feature
one — and per the selection-effect note below, 0.8839 is itself optimistic. It says the Spark
model is *competitive* on cross-dataset generalization, not better.

(An earlier version of this paragraph read "+0.0027 / +0.0030 / +0.0057 ... within ~0.001".
Those were the superseded **35**-feature numbers, left in place when the table above was
updated to 34. The arithmetic did not match its own table for several commits.)

## Performance Comparison

| Model | Features | Match F1 | Accuracy | Measured on |
|-------|----------|----------|----------|-------------|
| Spark formula (hand-tuned) | 6 | 0.859 | 80.9% | 2026-07-03 label base |
| Previous Spark model (28-feat) | 28 | 0.909 | 89.2% | 2026-07-03 label base |
| **28-feat, 2026-08-07 label base** | **28** | **0.920** | — | **2026-08-07 label base** |
| **34-feat, 2026-08-07 label base** | **34** | **0.924** | **90.8%** | **2026-08-07 label base** |
| Full matcher model | 78 | 0.930 | 91.7% | 2026-07-03 label base |

These rows predate the S1 snapshot features (FEATURE_VERSION 2026-12-06.1); the shipped
model's current numbers are in the generated block above.

**Read the "measured on" column before quoting a delta.** The honest like-for-like
comparison is the two bold rows: **0.920 → 0.924, about +0.004**. Comparing 0.909 to 0.924
and calling it +0.015 is wrong — most of that gap is the #473 re-key/backfill of the label
base, not this feature change. The 0.920 comes from
[`research/results/spark_feature_expansion_2026-08-07.json`](../research/results/spark_feature_expansion_2026-08-07.json)
(`t0_baseline_28`, raw holdout, 0.9194 ± 0.0018 over five seeds; 0.9201 at seed 42).

Two further cautions on attributing even that +0.004 to the retune:

* The same file's `t2_names_35` tier — the name block under the **old** hyperparameters —
  already scores 0.9237 raw at seed 42. On holdout, the retune adds ≈nothing; its
  contribution shows up on LOO, not here.
* The CV comparison quoted elsewhere in this card (0.9216 → 0.9270) has the same defect in
  reverse: 0.9216 is from the 2026-07-03 tuning run. The like-for-like committed 28-feature
  CV on the current label base is 0.9182 ± 0.0019.

**These rows are not all on the same footing — read the caveats before quoting the deltas.**

* For a comparison where the feature set is the *only* moving part, use the LOO table below
  (0.8740 → 0.8775 for the features alone) or the 5-seed tier table in
  [research/spark_feature_expansion_2026-08-07.md](../research/spark_feature_expansion_2026-08-07.md).
* The full-model row is the 78-feature model as it stood when this table was measured;
  the local model has since grown to 83 features, and the row has not been re-measured.
  The research doc's reference tier puts the current 83-feature model at 0.9268 holdout /
  0.8788 LOO.

All rows are honest seed-42 holdout metrics (hyperparameters tuned leakage-free, holdout
never seen during tuning). Earlier versions of this card quoted 0.932 for the 28-feature
model — that figure came from hyperparameters tuned with the holdout included, so it was
mildly optimistic. The 34-feature model captures ~99% of the full model's match F1 with
~41% of the features, and on the cross-dataset LOO metric it scores *above* the full
model (0.8839 vs 0.8788) — which says more about the full model not being tuned for LOO
than about the Spark model being better, and should not be over-read.

## Hyperparameters (Optuna-tuned)

```
n_estimators: 168
learning_rate: 0.023
max_depth: 9
min_child_weight: 1
subsample: 0.671
colsample_bytree: 0.802
gamma: 0.233
reg_alpha: 0.595
reg_lambda: 0.032
max_bin: 164
scale_pos_weight: 1.326  (pinned: config.ENGINE_SCALE_POS_WEIGHT, the weight #545's
                         shipped refit used; no longer recomputed from the label mix)
```

Retuned 2026-08-07 with `scripts/tune_model.py --feature-set spark` (**300** Optuna trials,
TPESampler seed=42) using the leakage-free protocol: the seed-42 holdout is discarded
before tuning and the objective is mean match F1 over an inner GroupKFold (segment-aware)
cross-validation on the training portion only, minus a size penalty of 0.00001 F1 per
tree above 100. Because inference speed is critical for the Spark deployment, the final
params come from **epsilon-compact selection**: among all trials within 0.003 raw CV F1
of the best, the one with the lowest traversal cost (`n_estimators * max_depth`) is
selected — here 168 trees x depth 9 (CV F1 0.9270) over the best-F1 trial's
216 x 10 (CV F1 0.9292). Source of truth: `SPARK_PORTABLE_XGB_PARAMS` in `config.py`.

The retune was **required** by the widening, not an optimization pass: the prior values
were fitted to 28 features on 2026-07-03. It landed on a point better and cheaper than
the old one on every axis — CV F1 0.9216 → 0.9270, traversal cost 2240 → 1512 — so the
name block was not paid for with accuracy or model complexity.

### Why 300 trials, and why CV F1 alone is not enough

The **100-trial** run of this identical search selected 353 x 7 (CV F1 0.9257, cost
2471), and that point was **worse than doing nothing**: LOO F1 0.8763 against 0.8777 for
simply reusing the old 28-feature hyperparameters on this feature set, and ~30% slower to
score. The rule's arithmetic was correct — 353 x 7 really was the cheapest eligible trial
in that run — but epsilon-compact optimizes *inner-CV F1*, a within-distribution metric,
and breaks ties on `n_estimators * max_depth`, a proxy that predicted +10% traversal cost
for a point that measured ~40% slower under load. A shallow-wide shape can therefore win
the rule while generalizing worse across datasets.

At 300 trials the search found a compact-and-general point, and the rule's own pick is also
the best of its eligible set on LOO:

Candidate scoring used **3 seeds (42, 1, 2)**, not the 5 used for the before/after table —
which is why "34 features + 28-tuned params" reads 0.8777 here and 0.8775 there, and the
shipped config 0.8837 here and 0.8839 there. Same configs, different seed sets. Raw data:
[`research/results/spark_retune_candidates_2026-08-07.json`](../research/results/spark_retune_candidates_2026-08-07.json).

| Candidate | LOO F1 | Shape | Cost |
|---|---|---|---|
| Old 28-tuned params (control) | 0.8777 ± 0.0010 | 224 × 10 | 2240 |
| **Selected (trial 139)** | **0.8837 ± 0.0018** | **168 × 9** | **1512** |
| 2nd cheapest eligible | 0.8811 ± 0.0014 | 157 × 10 | 1570 |
| 4th cheapest eligible | 0.8815 ± 0.0010 | 163 × 10 | 1630 |
| 3rd cheapest eligible | 0.8801 ± 0.0017 | 179 × 9 | 1611 |
| Best-CV-F1 trial | 0.8823 ± 0.0007 | 216 × 10 | 2160 |

**Retune at ≥300 trials and sanity-check the selected point across datasets before shipping it**
(today: `crosswalk.evaluation.harness.run_oof` under `lodo` with the candidate's `params`;
`--loo` no longer exists, and the CLI harness doesn't take parameters).
CV F1 alone does not catch this failure mode.

**Honest accounting of the selection effect.** An earlier draft of this section claimed "no
LOO-based override was applied and no selection optimism was banked". That is not
supportable, and the correction matters more than the claim did:

* The decision to discard the 100-trial run and re-search at 300 was itself made **on LOO**.
  The trial count is a parameter of the selection procedure, and it was tuned against the
  same 33-fold set reported as the headline generalization metric. The stopping rule was
  effectively "search until LOO likes the answer."
* Within the final run, seven candidates were LOO-scored and the argmax is reported. The gap
  to the runner-up (0.8837 vs 0.8823) is about 1σ of the quoted band, and that band is seed
  noise only — it does not price in taking a maximum over seven evaluations.
* "The rule's own pick is also the best on LOO" is weaker evidence than it reads, because
  that run was kept *because* it produced a good LOO number.

Treat **0.8839 as optimistic by something on the order of the quoted ±**, not as a clean
held-out estimate. The direction of the result is solid and reproduces at single seeds; the
third decimal place is not something to bank. A genuinely clean number would need a search
budget fixed in advance and a LOO evaluation run once, after selection.

## Inference Latency

`.predict` on 1M random float32 rows, median of 7 runs, XGBoost `hist`, both models
benchmarked head-to-head on the same idle Linux box. This table supersedes the earlier
Apple Silicon numbers:

| Model | Features | Trees x depth | 1M rows | Throughput | Artifact |
|-------|----------|--------------|---------|------------|----------|
| Previous | 28 | 224 x 10 | 0.299 s | ~3.35M rows/sec | 1176 KB |
| **This model** | **34** | **168 × 9** | **0.310 s** | **~3.22M rows/sec** | **1268 KB** |

**Net cost: +8% artifact size; throughput is a wash.** The −4% above is **inside run-to-run
noise** and should not be quoted as a regression: repeat measurements on this box put the
sign on both sides of zero (one interleaved run had the new model 7% *faster*). Two effects
genuinely do oppose each other — 6 more columns to marshal into the DMatrix, against a
smaller tree ensemble (traversal cost 1512 vs 2240) — but this benchmark cannot resolve
which wins, and an earlier version of this paragraph asserted a mechanism at a precision the
data does not support.

Consumer-side feature computation adds **0.00 µs/pair**: all 6 added features are keys
`compute_name_similarity()` already returns.

⚠️ **Benchmark under load and you will get nonsense.** Interim measurements taken on this
box while an Optuna search and a LOO sweep were running reported 1.18M and 0.93M rows/sec
for these same two artifacts — a 3x understatement that also inverted the ranking's
magnitude. Only quote throughput measured on an idle machine.

## How to Reproduce

[RETRAINING.md](RETRAINING.md) has the commands to retrain the model, the development twin,
the checks that judged v1.0 and which of them run from the repo alone. The shipped model uses
the Optuna hyperparameters above (`SPARK_PORTABLE_XGB_PARAMS`).

## Known Limitations

- **v1.0 can't be retrained exactly from the public repo.** It trained on Tokyo's and
  Mumbai's labels, which were removed from the repo on 2026-12-12 because their licences
  don't allow redistribution (Tokyo: non-commercial only, no redistribution of copies;
  Mumbai: no licence). Only the current tree changed: the old files remain in git history
  and in GitHub's LFS storage. The model itself holds no source content and still ships. v1.1 retrains without them, and its development
  baseline is measured without them (RETRAINING.md, section 2).

- **v1.0 (frozen 2026-12-11) and its test-set read.** The one-time read of the feature-study
  holdout was CONDITIONAL: macro precision 0.913 (90% lower bound 0.882), recall 0.773, MCC 0.584
  ([registration](V1_HOLDOUT_REGISTRATION.md),
  [result](../research/v1_gate_2026-12/holdout_read_result.json)). Most of the recall shortfall
  is in short, low-coverage overlaps (under 10 m and under half of both lines). The holdout
  labelled many of them as matches in January and February 2026; they are the shape the December
  MI-3 rule questions and `pick_links` rules 1 and 2 mostly drop. Outside that zone, recall is
  0.876 and precision 0.910 (a diagnostic, not a gate:
  [`zone_split.py`](../research/v1_gate_2026-12/zone_split.py)). Choices and trade-offs:
  [`MATCHING_DECISIONS.md`](MATCHING_DECISIONS.md).
- **No independent number for this model.** The read spent the feature-study holdout, so its
  9 datasets rejoined development on 2026-12-11. Since 2026-12-12 the release test set is the
  test tiles: about a fifth of the map tiles of every dataset (zoom 14, about 1–2.5 km),
  drawn by a fixed hash and left out of development ([DEVELOPMENT.md](DEVELOPMENT.md), "Train
  and evaluate"). This model trained on every label but Sapporo, test tiles included, so its
  numbers on them are in-sample: the test tiles judge models trained from 2026-12-12 on. The
  reference for them, a development twin trained without the test tiles and read once on
  them, pooled: wrong / missed / F1 37 / 18 / 0.945 on 923 pairs (raw score at 0.5,
  in-region, without the 50 scored pairs the December audits reviewed, and optimistic: this
  model's features, parameters and calibration were chosen with those pairs in
  development). Test results are read pooled and by region, never by dataset. The
  development baseline, out of region with the test tiles left out: 187 / 288 / 0.880 on
  3,761 labels since Tokyo and Mumbai were removed (210 / 262 / 0.893 on 4,037 with them;
  [research/tile_split_2026-12](../research/tile_split_2026-12/README.md);
  [roadmap](ROADMAP.md#decisions-log), 2026-12-12). Label audits that pick pairs by model
  score or disagreement never touch the test tiles.
- **Hiking and pedestrian networks like Geneva's.** Recall is 0.63 there as read, and 0.65
  outside the short-overlap zone.
- **Short overlaps score low by training, not only by policy.** The December labels make most
  short, low-coverage overlaps at junctions, split points and road ends negatives (MI-3), so lowering the threshold won't recover them. Use
  `pick_links(..., keep_dropped=True)` to see what link picking dropped.
- **An aligner mistake looks like a different road.** There is no label for "right segment, wrong
  stretch", so such pairs were labelled `no_match`.
- **City datasets with no road class.** Hong Kong, Tunis, Nairobi and the French hiking trails
  have no class on the city side, so class features carry no signal there and link picking
  treats them as roads (the 50% short-link limit, not the foot and cycle 10%).
- **Use the engine, don't reimplement it.** The engine computes every feature with the same
  functions crosswalk trains on. Earlier Overture platform jobs reimplemented them and drifted
  (class similarity by subtype tier instead of `road_classes.compute_class_similarity`). Any
  other implementation must match `engine/examples/scored_pairs.json` (260 made-up pairs with
  expected features, raw scores and probabilities).
- **Name normalization** expands `names.STREET_ABBREVIATIONS` before comparing; a
  reimplementation must do the same.
- **Sinuosity is not capped.** It is a line's length over the distance between its ends, and
  NaN for a closed loop (`geometry.compute_sinuosity`).
- **One global calibration.** `probability` is the raw score through one isotonic map fitted
  on out-of-fold scores of all human labels. The 2026-12-06 ablation found that a global
  isotonic map barely helps when whole datasets are held out (leave-one-dataset-out), and that
  the best per-city thresholds range from 0.05 to 0.92 ([roadmap](ROADMAP.md), evidence). Its probabilities aren't on the 83-feature model's scale,
  so thresholds tuned for one don't carry over.
- **Version checks.** `MatchModel.load` refuses a model file other than the one its manifest
  names (`model_sha256`, the SHA-256 of the file), a model whose feature names differ from the
  engine's, whose manifest `feature_version` differs from `contract.FEATURE_VERSION`, or that
  was saved by a newer XGBoost or another major version, and calibration knots that aren't a
  monotone map into [0, 1] (`engine/crosswalk_engine/model.py`).
