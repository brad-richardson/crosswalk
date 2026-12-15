# Taking over the engine: where to start

This guide describes engine 0.7.1, model `2adb6e1650cc` and feature version `2026-12-10.3`.
The v1.1 engine refit uses the public inputs. The [release evaluation](SPARK_MODEL_CARD.md#release-evaluation)
covers the development twin, the full refit’s Boston links and two tunnel score regressions.

- **Integrating the engine?** Start with the [API](../engine/README.md) and
  [link semantics](CONSUMER_CONTRACT.md). They describe what downstream users can rely
  on, including units, direction and how to identify an accepted link.
- **Evaluating a change?** The [model card](SPARK_MODEL_CARD.md) and
  [matching decisions](MATCHING_DECISIONS.md) explain the evidence for the current refit
  and the limits of the earlier evaluations. We prioritized avoiding a wrong ID
  when transferring attributes.
  A team looking for missing roads may weigh the same errors differently.
- **Maintaining a deployment?** The [Spark runbook](RUNBOOK.md) and
  [retraining guide](RETRAINING.md) describe how we ran and evaluated this version.
  The model choice, validation criteria, infrastructure and release process belong to
  the team maintaining the deployment.

## Scope of the proposed transfer

The proposal for [OvertureMaps/matchers](https://github.com/OvertureMaps/matchers)
has two parts.

- **Inference.** The [standalone engine](../engine/) includes the bundled model,
  spatial candidate search, pair scoring, link selection in pandas and Spark,
  examples, parity checks and tests. Each score uses 34 pair features and four
  optional physical features. The picker uses nearby lines, junctions and
  competing pairs at runtime.
- **Training and evaluation.** A separate directory includes the training
  recipe, human labels and a verified download for the automatic examples,
  38 model features, split assignments and paired lines. Cleared
  link labels support separate checks of the picker. The [retraining guide](RETRAINING.md)
  describes the original Crosswalk workflow.

Scoring needs only the bundled engine and model. Refitting uses the
[training tables](#data-storage) independently of the full network snapshot.
The CLI, older stitching pipeline, 83-feature lab model, network features and
published bridges stay here.

The [release evaluation](SPARK_MODEL_CARD.md#release-evaluation) answers two
different questions. Leaving out one region at a time gives **0.893 pair F1**
on development data. The **0.913 final-link edge F1** comes from Boston, a
training city. We have no independent estimate of final-link accuracy in a
new city for this refit. Christchurch remains reserved and unlabelled for a
possible future check.

## 1. What the engine does and doesn't do

It does:

- **Score pairs.** For a road and an Overture road segment, it gives the calibrated
  probability that they are the same road, where they overlap, and whether they are stacked
  ways (`physical_conflict`). Each score depends only on the two lines in the pair.
- **Pick links.** `pick_links` decides which scored pairs become links, for one area in
  pandas, or tile by tile on Spark (`spark.pick_links_by_tile`).
- **Find candidate pairs on Spark** with Sedona (`spark.find_nearby_pairs`).

It doesn't:

- merge geometry or carry attributes across;
- read files, a road network or a spatial index (you pass the tables);
- calibrate per city, or match relations, multi-part lines or non-road segments;
- build crosswalk's published bridge tables, which come from the lab's `crosswalk stitch`.

Full reference: [`engine/README.md`](../engine/README.md). Read its "Things to know" lists
once.

## 2. Install

The engine is one folder, `engine/`: the package `crosswalk_engine/` with its model in
`_model/`, its examples, tests, parity script, `pyproject.toml` and a copy of the MIT
licence. It isn't published on its own: the `crosswalk-py` wheel on PyPI includes the
package, with all of crosswalk. Install it with `pip install "./engine[xgboost,spark]"` from a
checkout (`xgboost-cpu` instead of `xgboost` for the CPU-only build; choose one), build a
wheel, or ship the package as a zip ([`RUNBOOK.md`](RUNBOOK.md), section 2). To copy it into
another repository, take the whole folder
([engine README, "Copying it elsewhere"](../engine/README.md#copying-it-elsewhere)). It is
laid out as a package of `OvertureMaps/matchers`; what porting it there takes is in
[the engine README, "Copying it into matchers"](../engine/README.md#copying-it-into-matchers).

**Pin your Spark stack.** Unpinned, `pip install "./engine[xgboost,spark]"` takes the newest pyspark
(4.1) and Sedona (1.9.1) the extra allows. That works for Spark 4.1. For the platform's
Spark 3.5, pin the cluster's pyspark, its Sedona (`apache-sedona==1.7.2` today) and
`pyarrow<26`. pyspark 3.5's `sql` extra, which the engine's `spark` extra uses, keeps numpy
below 2, but pip still picks pyarrow 26, which needs numpy 2; the Spark functions then fail
with "PyArrow >= 4.0.0 must be installed".

| Stack | Versions | Where |
|---|---|---|
| The platform's runtime | Python 3.11, Spark 3.5, Sedona 1.7.2 jars, XGBoost 3.2. Use PyArrow below 26 with NumPy 1.x. Both scale rehearsals used NumPy 2.4.6 and PyArrow 26.0.1. With Sedona 1.7 `pick_links_by_tile` falls back to its own grouping loop, so the 5 tests of the GraphFrames path fail on those jars, as `engine/tests/helpers.py` says | [`RUNBOOK.md`](RUNBOOK.md), section 1 |
| `OvertureMaps/matchers`' locked versions, plus the engine's other dependencies | Python 3.11, numpy 1.26, pandas 2.3, pyarrow 25, Spark 3.5, Sedona 1.9.1, XGBoost 3.2.0. CI's `engine-compat (spark 3.5)`, with XGBoost's full build; matchers locks the CPU-only build (`xgboost-cpu`), the same code. The engine's `dev` group (`uv sync` in `engine/`) installs these versions | [engine README, "Install and versions"](../engine/README.md#install-and-versions) |
| Spark 4.1 (AWS Glue 6.0's versions) | Python 3.13, numpy 2.3, Spark 4.1.1, Sedona 1.9.1's `4.1_2.13` jars, XGBoost 3.4.1. CI's `engine-compat (spark 4.1)` | same |

Spark 4.2 and later aren't tested: Sedona has no jars for them yet. The model loads with
XGBoost 3.2 or a newer 3.x, never an older one.

## 3. Run it on Spark

[`RUNBOOK.md`](RUNBOOK.md): Spark settings, the three stages (pairs, scores, links), the
numbers to expect from one area up to the Netherlands, what bad input does, and an estimate
for the planet.

## 4. What consumers get

[`CONSUMER_CONTRACT.md`](CONSUMER_CONTRACT.md): the links are `pick_links` output, not
thresholded scores; what one link promises and doesn't; accuracy per region; why to join on
(`id`, `base_id`) and never on `group`. The columns are in the engine README, "What each row
records".

### Where labels and links can differ

The [identity rules](MATCHING_MERGING_RULES.md) tell reviewers which pairs describe the
same way. The [picker](../engine/README.md#picking-links) decides which stretches to keep
after scoring. Inspect `drop_reason` with `keep_dropped=True` to see which rule rejected a
pair. The table describes the engine. Published lab bridges use a different picker.

| Case | What to expect from the engine | Checks |
|---|---|---|
| Next block or short carriageway leg | MI-3(d) accepts an end overlap when the leg has no centreline of its own and meets the other identity conditions. Rules 1 and 2 can still drop it as `sliver` or `shifted_junction`. The picker has no MI-3(d) exemption. | [Short links and junctions](../engine/tests/test_links.py) |
| One centreline, two carriageways | Rule 4 allows links to both if they run in opposite directions on either side, each at least 2 m away, and the centreline is two-way. Omitting `oneway` disables the exception. A null in a supplied column counts as two-way. | [Direction cases](../engine/tests/test_links.py) |
| Sidewalk inventory or route | Declare `network_kind="sidewalks"` to reject known street classes under rule 3b. A segment of unknown class can pass. `routes` and `mixed` use the same policy as `roads`. For a route, the declaration alone cannot tell which pavement it follows. | [Foot and cycle cases](../engine/tests/test_foot_cycle_guard.py) |
| Roundabout or turning loop | Labels match corresponding ring arcs and distinguish stubs that enter a turning loop from those that stop at its neck. A ring arc has no counterpart in a node or a through line. The picker has no dedicated identity test for rings or turning loops. Ordinary sliver and competition rules apply to arcs and spokes. Alignment skips the endpoint projection check for near-closed loops. A street loop counts as two arms where it closes at a junction. | [Ambiguous cases, case 8](AMBIGUOUS_CASES.md) |
| Bridge or tunnel | Pass the physical tags and declared domains described in [the runbook](RUNBOOK.md#4-the-three-stages). Rule 0 rejects even a high score when `physical_conflict` is true, unless explicitly overridden. | [Physical features](../engine/tests/test_physical.py) and [veto](../engine/tests/test_links.py) |

The v1.1 refit includes the junction-leg corrections (#580) and next-block audit (#585).
Rule 3b shipped independently in engine 0.7.0.

## 5. Check a copy against the fixtures

`engine/examples/scored_pairs.json` (258 made-up pairs) and `picked_links.json` (three areas)
hold the expected output. Two ways to check:

- the engine's tests, `pytest tests/test_examples.py tests/test_link_examples.py` in
  `engine/` (the tests need only the engine; engine README, "Copying it elsewhere");
- on the artifact you deploy, on the driver and in a Spark task:
  `engine/scripts/check_parity.py` ([`RUNBOOK.md`](RUNBOOK.md), section 6). It imports only
  the engine and its dependencies (pyspark for `--spark`), and the engine's tests run it
  (`engine/tests/test_parity_script.py`).

## 6. The model

The [model card](SPARK_MODEL_CARD.md) covers the v1.1 training data, the release
tile results and known limitations. The engine README explains `probability`.
[`MATCHING_DECISIONS.md`](MATCHING_DECISIONS.md) records the choices behind v1.0 and what
would reopen each.

## 7. Retraining

[Retraining](RETRAINING.md) describes our training recipe, the development baseline,
the release test tiles, and which checks run from the repo alone. In this repository,
replacing a bundled model requires owner approval.

### Data storage

Crosswalk stores its training files in Git LFS. The [matchers proposal](https://github.com/OvertureMaps/matchers/pull/75)
keeps the human and link labels in Git and downloads the engine tables from
`training/crosswalk_engine/2adb6e1650cc/` in the public R2 archive. A refit
needs 5.82 MiB. Including the paired lines for feature refresh brings the total
to 16.18 MiB. The proposal pins SHA-256 hashes and supports an HTTPS mirror
through `CROSSWALK_TRAINING_BASE`.

The full city networks in [snapshot S2](DEVELOPMENT.md#where-snapshots-are-kept)
total 3.11 GiB across 192 files. Full-area runs and snapshot rebuilds can
download them separately.

Brad is willing to keep hosting the existing snapshot files for public download
on Cloudflare R2. Treat that archive as read-only. The receiving team chooses
where to store working data, experiment outputs and future snapshots. No access
to Brad's cloud account is needed.

## 8. CI gates

These checks describe Crosswalk's CI. The tests, coverage configuration and parity
fixtures live in `engine/` and can be used independently of this repository's workflows.

| Gate | What fails it | Where |
|---|---|---|
| `lint` | `ruff format --check` or `ruff check` on the whole repository | `.github/workflows/ci.yml` |
| `test` | Any failing test in `tests/` on Python 3.14, the canary cases (`tests/critical/`) included. Runs on x86_64, which counts, and arm64, which shows divergence | same |
| `spark` | The Spark and Sedona tests on Python 3.11 and Spark 3.5, on the same two machines | same |
| `engine-compat (spark 3.5)`, `engine-compat (spark 4.1)` | The engine's tests, run from a copy of `engine/` with only the engine installed, on the stacks in section 2 | same |
| Coverage | Branch coverage of the engine under 90%, Spark workers included (in `engine-compat`) | same; engine README, "Install and versions" |
| `accuracy-floor` | Cross-region (LORO) wrong matches more than 10 above the [pinned baseline](../eval/baselines/loro_spark_seed42.json), F1 more than 0.006 below it, or stale inputs | `.github/workflows/accuracy-floor.yml`; [`RETRAINING.md`](RETRAINING.md), section 2 |

## 9. Known limits

- **Stacked ways are caught only where the road declares bridge, tunnel and layer**, which
  today means OSM ways. A city road can still link to a segment on a bridge above it.
  [`CONSUMER_CONTRACT.md`](CONSUMER_CONTRACT.md), "What a link doesn't promise";
  [`MATCHING_DECISIONS.md`](MATCHING_DECISIONS.md), decision 7.
- **Network kind defaults to roads.** Declare sidewalk inventories explicitly. See
  [where labels and links can differ](#where-labels-and-links-can-differ) for the limits
  of rule 3b. The wider foot and cycle guard for road networks remains parked
  ([roadmap decisions](ROADMAP.md#decisions-log), 2026-12-13).
- **No relation targets.** Pass ways. Same section of the contract; engine README,
  "Bridges, tunnels and levels".
- **No per-city calibration.** `probability` goes through one global map, and the best cutoff
  differs by city. Engine README, "The model"; [`SPARK_MODEL_CARD.md`](SPARK_MODEL_CARD.md),
  "Known Limitations". A per-city threshold is planned ([`ROADMAP.md`](ROADMAP.md), item 2.7).
- **Rebuilding the model.** The engine refit uses retained public inputs. The
  separate 83-feature lab model and the historical v1.0 engine used data that was
  later removed for licence reasons. The public tree cannot reproduce those older
  artifacts. See [Retraining](RETRAINING.md#5-what-runs-from-the-repo-alone).
- **Tiled link picking matches one call under stated conditions, not by proof.** Since
  0.6.0, `pick_links_by_tile` decides the rules that compare candidates over every tile
  together, gives each tile every road and segment within its halo (with boxes widened for
  projected edges, and classes resolved over all pairs), and measures each pair in its
  road's UTM zone; six reviews' made-up cases now come out as in one call. A seeded
  test (`test_differential`) also compares one call with the tiles on random areas it
  makes (street clusters and junction cases across zones, the antimeridian and the poles,
  with tables, missing ids and partial classes); it checks only what it makes. The
  conditions (halo at least twice the pairs' radius, edges within 2,000 km of their zone's
  meridian, and the locality of junctions) are in the engine README, "Large areas, by
  tile". On Spark, a component of more than 200,000 candidates, or a line with more than
  1,000 distinct pairs at or above the floor, is refused. Both limits can be raised.
  Rule 5 stops after 600 s on one set of conflicts, failing the job.
- **Spark Connect was checked by hand once, not in CI.** During review (2026-12-12) the
  engine ran on a local Spark 4.1.1 Connect server, with and without the GraphFrames plugin.
  CI's tests check the Connect code paths with a stand-in session only. No Databricks cluster
  has run the engine. Engine README, "Install and versions" ("Running on Databricks").
- **The 0.6.0 link stage costs 4.6 times as much as 0.2.0's.** The Netherlands was rerun
  on 0.6.0 on 2026-12-13, with Sedona 1.7.2's loop and with GraphFrames (Sedona 1.9.1).
  - Both gave identical output on all 51 million rows, and Spark's tiles equalled one
    `pick_links` call on the 13 areas checked.
  - The link stage took 0.37 ms a pair, against 0.08 ms on 0.2.0. Half of it is deciding
    rules 4 to 6 in one `applyInPandas` group per component, about 4.8 ms each.
  - Shuffle grew 9% with GraphFrames and 29% with the loop.
  - The 0.6.0 planet estimate was 1,200–3,600 vCPU-hours and 4.9–16 TB of link-stage
    shuffle.
  - Engine 0.7.1 batches whole components. On the Den Haag subset the link stage fell
    from 123 s to 54 s with Sedona 1.7.2. The country-scale timings above predate that
    change. A new country run is needed to update the planet estimate.

  [`RUNBOOK.md`](RUNBOOK.md), sections 3, 5 and 8;
  [`research/scale_rehearsal_2026-12-13/`](../research/scale_rehearsal_2026-12-13/README.md).
