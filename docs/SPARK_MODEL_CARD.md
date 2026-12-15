# Road matching model · v1.1

The bundled XGBoost model `2adb6e1650cc` estimates whether a source road and an
Overture road segment describe the same stretch of road. It scores each pair
independently in pandas or on Spark workers. The separate 83-feature model
powers the lab's `crosswalk stitch` pipeline.

**Use [`pick_links`](../engine/README.md#picking-links) for accepted links.**
Keep the geometries, all candidates and the `physical_conflict` flag. The picker
uses nearby junctions, directions and competing matches. It rejects flagged
stacked roads by default, even with a high probability.

## Inputs and scores

The [feature contract](../engine/crosswalk_engine/contract.py) defines 38 inputs.
The first 34 describe alignment, shape, coverage, names and road classes.
Four optional features compare bridge, tunnel and level evidence over the overlap.

**Why OSM only.** Training uses physical features for OSM ways. In an earlier
check, supplying city physical values raised misses across Helsinki, Utah and
Sydney from 44 to 85. Leave `physical_domains` empty for other sources.
See [physical inputs](../engine/README.md#bridges-tunnels-and-levels).

`score_pairs` returns the raw score and a globally calibrated `probability`.
Only human out-of-fold scores fit the isotonic map. The picker defaults to a
**calibrated probability of 0.5**. The pair evaluations below use **raw score
≥ 0.5** before calibration and link selection.

## Release evaluation

The development model `b8558945e121` trained on 3,760 human and 43,776 automatic
pairs outside test tiles. Of 929 human test pairs, 48 were excluded after audit.
On the remaining 881, precision was **92.9%** and recall **93.1%**.
[Split, counts and hashes](../research/v1_1_engine_2026-12/result.json)

<details>
<summary>Results by region</summary>

| Region | Pairs | True matches | Wrong | Missed | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Pooled** | **881** | **464** | **33** | **32** | **0.929** | **0.931** | **0.930** | **0.852** |
| Africa | 53 | 45 | 0 | 0 | 1.000 | 1.000 | 1.000 | 1.000 |
| East Asia | 36 | 18 | 6 | 0 | 0.750 | 1.000 | 0.857 | 0.707 |
| Europe | 127 | 61 | 8 | 8 | 0.869 | 0.869 | 0.869 | 0.748 |
| North America | 561 | 267 | 17 | 13 | 0.937 | 0.951 | 0.944 | 0.893 |
| Oceania | 43 | 29 | 1 | 0 | 0.967 | 1.000 | 0.983 | 0.947 |
| South America | 23 | 15 | 1 | 8 | 0.875 | 0.467 | 0.609 | 0.342 |
| South Asia | 3 | 3 | 0 | 0 | 1.000 | 1.000 | 1.000 | undefined |
| Southeast Asia | 35 | 26 | 0 | 3 | 1.000 | 0.885 | 0.939 | 0.815 |

</details>

North America contributes 561 of 881 pairs. South America has 8 misses among
15 true matches. South Asia has no negatives. Other tiles in these cities were
in training, and earlier audits saw some examples. The estimates may be optimistic.

| Question | Evidence |
|---|---|
| Does pair scoring generalize across regions? | [Leave-one-region-out](../eval/baselines/loro_spark_seed42.json) on 3,760 development pairs gave F1 **0.8926**, with 176 wrong and 241 missed. |
| How well does the picker select final links? | On Boston S2, filtered edge F1 rose from 0.9085 to **0.9127**. Both versions matched 60.17% of groups exactly and none of the six set labels exactly. Boston is a training city. |

## Known limitations

- **Stacked roads.** Seven of 15 flagged negatives reach the probability floor,
  up from five. The two additional cases in Casablanca and Barcelona are
  rejected by the picker. Without physical evidence both become links.
- **Short overlaps.** Junction slivers and road ends often score low. Use
  `keep_dropped=True` to distinguish a low score from a picker decision.
- **Local differences.** The global calibration can vary in quality by city.
  The Boston results do not establish final-link accuracy in an unseen city.

## Training and model files

The shipped refit uses 4,689 human pairs from 33 datasets and 43,779 automatic
OSM pairs. Each population has equal total weight. Drift and source-linked
examples split the automatic weight equally. About half the automatic rows
have physical values hidden. The refit includes eligible test tiles and
excludes Christchurch, so it has no independent holdout of its own.

The [manifest](../engine/crosswalk_engine/_model/spark_manifest.json) records
the feature order, parameters, calibration and checksum. The adjacent
`spark_model.json` is the machine-readable booster. Reformatting it changes its digest.

<details>
<summary>Export metadata and segment-grouped reporting metrics</summary>

The export records a separate segment-grouped reporting split. Its scores
use a different split from the release evaluation above.

<!-- BEGIN GENERATED METRICS (crosswalk export-spark-model --ship) -->
- **Trees:** 168, max_depth 9
- **Holdout match F1:** 0.926 raw / 0.927 production (seed-42 segment-grouped holdout, test_size 0.2)
- **CV F1 (match class):** 0.925 ± 0.008 (segment-grouped CV, training rows only)
- **Calibration (holdout ECE):** 0.0302 raw -> 0.0240 isotonic
- **Shipped model:** refit on all 48468 labels (4689 human, 0 agent); the holdout and CV numbers above come from the reporting model trained on 3731 of 4689 human labels
- **Datasets:** 35
- **Feature version:** 2026-12-10.3
- **Contract version:** 38f-f9c92f1bd9ee
- **Source commit:** 24f0375a77579e1424c9484f1bc34fd7d4d3ff8d (exported 2026-12-15)
<!-- END GENERATED METRICS -->

</details>

See [retraining](RETRAINING.md) for the recipe, the [runbook](RUNBOOK.md)
for runtime measurements and the [earlier model card](https://github.com/brad-richardson/crosswalk/blob/3c33f0747521dd337dff75a28a2555e87891733b/docs/SPARK_MODEL_CARD.md#earlier-engine-evaluations)
for previous refits, feature selection and the August 2026 booster benchmark.
