# Retrain and judge a candidate engine model

How to build a new engine model (`engine/crosswalk_engine/_model/`) and decide whether it is
better than the one that ships. It covers the commands, the development twin, the checks
that judged v1.0, and which of them run from this repo alone.

A change to the engine's feature values requires a `FEATURE_VERSION` bump and a
compatible refit. Changes to labels, automatic examples or hyperparameters take effect
the next time you fit a model. You can evaluate them before deciding whether to update
the bundled model.

A change to link picking (`links.py`) needs no retrain: rebuild the link examples and run the
stitch gate (section 4). The lab's 83-feature model is separate (`crosswalk train`,
[ARCHITECTURE.md](ARCHITECTURE.md)).

The v1.0 holdout results from 2026-12-11 describe the development twin. The shipped
model was refit with those regions included. Section 2 shows how to try a new model
on development data. Replacing the bundled model in this repository
requires [owner approval](../AGENTS.md).

For attribute transfer, we prioritized avoiding wrong matches because they can attach
a value to the wrong road ([decision 2](MATCHING_DECISIONS.md)). For a routine refit,
a useful starting point is to explain why the inputs changed, compare both recipes on
the same development split where possible, and report wrong and missed matches.
Reproducibility can justify a refit even if accuracy stays flat. Section 4 records how
we evaluated v1.0. Section 3 describes the current release holdout.

## What is in the repo

| Input | Where | Notes |
|---|---|---|
| Human pair labels | `labels/human` | Plain CSV. Read through the label loaders, which leave out the test tiles' pairs (the current holdout since 2026-12-12) and any reserved datasets (currently Christchurch) by default ([DEVELOPMENT.md](DEVELOPMENT.md), "Train and evaluate") |
| Their features | `labels/features` | Parquet in Git LFS, like `labels/data` and the OSM rows. At the current `FEATURE_VERSION`, computed from snapshot S1 |
| Automatic OSM rows | `labels/auto/osm_drift`, `labels/auto/osm_physical` | The engine uses both sets. The native model uses only the drift set of the two ([README](../labels/auto/osm_physical/README.md)) |
| Canary cases | `tests/critical/` | Stored geometry; never used for training or tuning |
| Stitching labels | `labels/stitching/` | For the stitch gate |
| The v1.0 twin's record | `research/v1_gate_2026-12/twin_record.json` | Hashes of the twin read at v1.0 |

## 1. Only after a feature change: recompute the training rows

The committed features are at the current `FEATURE_VERSION`, so a retrain on the same
features skips this step. After a feature change, `AGENTS.md` ("Invariants", "Features") gives
the full order. In short:

1. **Bump `FEATURE_VERSION`** in `crosswalk.config` and `crosswalk_engine.contract` together (a
   test keeps them equal).
2. **Recompute the label features** from the pinned snapshot: `crosswalk snapshot migrate` and
   `crosswalk backfill --snapshot` ([DEVELOPMENT.md](DEVELOPMENT.md)). This needs the
   snapshot's data in `data/snapshots/S1`, which isn't in git. `data fetch` can't rebuild it:
   it always fetches the latest Overture release, and S1 is 2026-11-18.0.
   `uv run python scripts/fetch_snapshot.py S1` downloads it from the public bucket. Every
   file is there but Tokyo's and Mumbai's city files, withheld for good: their licences don't
   allow redistribution, and both datasets were removed from the repo on 2026-12-12 (#568).
   Sydney's file was approved the same day and is in the bucket. S1's manifest still names
   the two withheld files, and the snapshot commands check every file, so S1 from the bucket
   isn't usable on its own (DEVELOPMENT.md, "Where snapshots are kept"). Move the labels to a
   new snapshot instead (DEVELOPMENT.md, "Each new Overture release": `snapshot build`,
   `snapshot migrate`, `backfill --snapshot`).
3. **Rebuild the OSM rows.** Training refuses stale ones.
   - `labels/auto/osm_drift`: rebuild the pairs and run `refresh_features.py`
     ([`research/osm_drift_examples_2026-12`](../research/osm_drift_examples_2026-12/README.md)).
   - `labels/auto/osm_physical`: `research/physical_osm_2026-12/build_training_set.py`, which
     reads the study's pair tables that `run_all.sh` builds.

   Both need planet-scale inputs (section 5).
4. **Clear numba's cache** after changing a compiled function:
   `find src engine -name '*.nb[ic]' -delete`.

## 2. Measure on development labels

```bash
# The development baseline: leave one region out, the engine's 38 features, seed 42
uv run crosswalk eval --scheme loro --feature-set spark --seed 42

# Scores averaged over seeds (--seed is the first one, 0 when not given)
uv run crosswalk eval --scheme loro --feature-set spark --seeds 3
uv run crosswalk eval --scheme locity --feature-set spark --seeds 3

# A reporting model on the seed-42 80% split (not the twin, not the shipped model)
uv run crosswalk export-spark-model          # writes data/models/export/
```

- `--feature-set spark` fits each fold with the shipped recipe: `SPARK_PORTABLE_XGB_PARAMS`,
  human labels plus the OSM rows of other regions, raw scores at 0.5. It writes
  `summary.json`, per-group CSVs and `oof.parquet` under `benchmarks/harness/`.
- **The [pinned baseline](../eval/baselines/loro_spark_seed42.json)** records the current
  development inputs, seed-42 results and margins. It excludes the test tiles and reserved
  datasets. Compare runs only with the same label set and split manifest. The two
  December 13 correction batches (#580 and #585) changed the labels and required new baselines.
  The [decisions log](ROADMAP.md#decisions-log) records the earlier results.
- **CI holds this baseline as a floor.** The `accuracy-floor` workflow runs the first command
  above on `ubuntu-latest`, and `scripts/check_loro_floor.py` compares it with
  `eval/baselines/loro_spark_seed42.json`. It fails when wrong matches rise more than 10 above
  the baseline, or F1 falls more than 0.006 below it. Missed matches are reported but not
  gated on their own. Brad approved these margins on 2026-12-12; seeds 42–51 on that day's
  labels gave wrong 182–197 and F1 0.8783–0.8820.
  - The check also fails, as stale, when an input that moves the numbers differs from the
    baseline's. `summary.json` records each one: the labels (`labels_sha256`), the stored
    feature values used (`features_sha256`), the OSM training rows (`osm_rows_sha256` and
    their count), each dataset's region (`regions_sha256`), the feature list,
    `FEATURE_VERSION`, the XGBoost parameters, the xgboost and numpy versions, and the
    platform.
  - Re-pin in the same PR from CI, not from a local run: float results can differ by
    platform. Download the job's `loro-floor-run` artifact, unzip it, and run
    `uv run python scripts/check_loro_floor.py --output <unzipped artifact> --write`.
    `--write` refuses a run from a platform other than CI's (`Linux-x86_64`), a run whose
    tracked files weren't clean, and a run with unscored rows or a non-finite F1. Put the old
    and new wrong / missed / F1 in the PR text, with the reason.
  - A stale result also says whether the run is within the old limits. The reviewer checks
    that line: a FAIL there means the PR breaks the old floor, and re-pinning must not hide
    a code regression that came with a label or feature change. The reviewer also checks
    that the change in wrong matches by dataset (the job summary lists it) sits where the
    labels or features changed.
  - Re-pinning when only code or dependencies changed (the label, feature, OSM-row and
    region hashes unchanged) needs Brad's approval. So does any change to the margin.
  - The gate scores the features committed under `labels/features`. A bug in the engine's
    feature code shows only after those features are recomputed and committed (section 1).
- Count wrong matches per dataset in `oof.parquet` (`label`, `p`), not only F1. Read MCC and
  no-match F1 too.
- Compare runs only on one label set and split manifest (`labels_sha256` and
  `manifest_version` in `summary.json`). Use `paired_cluster_bootstrap` for an A/B on the same
  out-of-fold rows.
- **Seed noise:** the 2026-12-10 refits compared single-seed fits of each recipe (six for the
  earlier refits, five for the last two), by mean and range. A difference inside those ranges
  may reflect seed variation.
- To try other hyperparameters, call `crosswalk.evaluation.harness.run_oof(..., params=...)`
  from Python. To retune, run `uv run python scripts/tune_model.py --feature-set spark`. The
  default parameters in `ml.py` (`DEFAULT_XGB_PARAMS`) are for the 83-feature model; both sets
  are tuned with the same leakage-free protocol.
- `SPARK_PORTABLE_FEATURES` in `config.py` is `crosswalk_engine.contract.FEATURE_NAMES`, the 34
  pair-local features in model order; the engine model adds the 4 physical ones.

DEVELOPMENT.md ("Train and evaluate") has the harness's other schemes and the holdout rules.

## 3. The development twin and the test tiles

The shipped model is refit on every label but any reserved datasets, test tiles included,
so no held-out label can judge it. The **development twin** is the shipped recipe with the
test set left out: the model a test-set read scores. Since 2026-12-12 the test set is the
**test tiles**: about a fifth of the map tiles of every dataset, drawn by a fixed hash
(`crosswalk.evaluation.tile_split`; DEVELOPMENT.md, "Train and evaluate"). Every development
command leaves them out; `--include-holdout` brings them back with a warning.

To read a candidate on the test tiles, once, after it is chosen:

```bash
# The twin, trained once on development labels, scored on every test-tile pair
uv run python research/tile_split_2026-12/measure.py test OUT

# Or a native model trained without them: its own split plus every test-tile pair,
# the test-tile metrics printed on their own
uv run crosswalk train -o data/models/candidate.joblib
uv run crosswalk eval --model data/models/candidate.joblib --include-holdout
```

- **The reference** (2026-12-12, before Tokyo and Mumbai were removed; not re-read since):
  the seed-42 twin of v1.0's recipe, trained on 4,037 development labels, gives 37 wrong, 18 missed, F1 0.945 on 923 test-tile pairs (raw score
  at 0.5). Those are the 973 that pass the training checks less the 50 the December audits
  reviewed, which no test read scores (41 / 19 / 0.941 with them). It is in-region (the twin
  trained on the same cities' other tiles), so it doesn't compare with the out-of-region
  LORO baseline. It is also optimistic: v1.0's features, parameters and calibration were
  chosen while these pairs were development data, and the December audits screened them by
  model or rule.
- **Read it pooled and by region, never by dataset.** 14 datasets have under 20 test pairs,
  and Kisumu's are all matches, so they can't show a wrong match (DEVELOPMENT.md).
- **The release gate reads the twin; the shipped model trains on every label**, test tiles
  included, as at v1.0 (Brad, 2026-12-12): small cities would lose a fifth of their few
  labels otherwise.
- **The shipped v1.0 models trained on every label but Sapporo**, test tiles included, and
  Tokyo's and Mumbai's labels too. Their test-tile numbers are in-sample: the test tiles only
  judge models trained from 2026-12-12 on.
- Never use a test-tile number to choose features, parameters, thresholds or labels. Label
  audits that pick pairs by model score or disagreement never offer a test-tile pair (the
  audit rule, DEVELOPMENT.md).

`dev_reference.py` rebuilds v1.0's twin: it loads labels inside `holdout.v1_read_holdout()`,
which makes the v1.0 holdout current again, reserves Sapporo again and turns the tile split
off. Since 2026-12-12 its pinned hashes no longer reproduce from the repo: v1.0 trained on
Mumbai's labels and read Tokyo's, and both were removed for licence reasons. Only a local
copy of the removed files rebuilds them; it is never committed.

```bash
uv run python research/v1_gate_2026-12/dev_reference.py twin OUT        # model.json, manifest.json
uv run python research/v1_gate_2026-12/dev_reference.py folds OUT       # out-of-fold scores
uv run python research/v1_gate_2026-12/dev_reference.py harness OUT     # as eval --scheme fits them
uv run python research/v1_gate_2026-12/dev_reference.py summarize OUT JSON
```

- `crosswalk export-spark-model` without `--ship` is **not** the twin: it keeps the 80%
  reporting model. The twin needs `refit_full=True` with `exclude_holdout=True`, which no CLI
  command offers; `measure.py test` and `dev_reference.py` call `MLMatcher.train` directly.
- It uses seed 42, the seed `--ship` uses. The registration records byte-identical fits
  with 1, 3 and 4 threads.
- v1.0's twin is pinned by hash in [`V1_HOLDOUT_REGISTRATION.md`](V1_HOLDOUT_REGISTRATION.md),
  section 1, with its development numbers in the appendix (for example `eval --scheme loro
  --feature-set spark --seeds 5`: macro precision 0.874, recall 0.869, MCC 0.732). Those
  numbers leave out the v1.0 holdout's 9 datasets.

## 4. The checks that judged v1.0

The last refit before v1.0 (FEATURE_VERSION 2026-12-10.3) was judged on these, each against
the model before it. The numbers are means of five single-seed fits, out of region; a pair
flagged `physical_conflict` counts as no match.

| Check | What it counts | How | v1.0 |
|---|---|---|---|
| City labels | Wrong and missed matches on human labels, each region scored by a model trained without it, the v1.0 holdout left out | `ship_readout.py`; today `eval --scheme loro --feature-set spark` (section 2) | 176.8 wrong, 182.4 missed |
| OSM drift | Wrong and missed matches on OSM ways edited since the Overture release | `research/physical_osm_2026-12/ship_readout.py` | 114.0 wrong, 161.6 missed |
| Ref chains | Wrong matches on chains of OSM members | `ship_readout.py` | 36.6 wrong |
| Source-linked pairs | Wrong matches on unchanged OSM ways, and the stacked ones among them | `ship_readout.py` | 315.8 wrong (0 stacked), 14.6 missed |
| Canary cases | Cases that change state | `pytest tests/critical`, with the candidate in `_model/` | 0 failing |
| Stitch gate | Sliver-filtered edge-F1 and exact match of the links on Boston streets | `crosswalk eval --stitch us_boston_streets`, with the candidate in `_model/` | 0.9057 and 0.5847 (floors 0.82 and 0.51) |

- `ship_readout.py` trains its own out-of-region models the way `eval --scheme loro
  --feature-set spark` trains a fold, and scores every set at raw 0.5. It averages seeds 0, 1
  and 2 (`SEEDS`); for single-seed fits, change `SEEDS`. Usage:
  `ship_readout.py <data dir of run_all.sh> <out json> [workers]`. It imports a sibling module,
  so run it with `PYTHONPATH=research/physical_osm_2026-12`. It loads labels inside
  `v1_read_holdout()`, so it still leaves the v1.0 holdout's datasets out, as its committed
  results did.
- The canary test and the stitch gate read the model in `engine/crosswalk_engine/_model/`. To
  judge a candidate, copy its `model.json` and `manifest.json` there as `spark_model.json` and
  `spark_manifest.json` in a scratch branch; don't commit them without approval. The canaries
  are never a training or tuning signal ([`tests/critical/README.md`](../tests/critical/README.md)).
- Earlier refits and their numbers: [SPARK_MODEL_CARD.md](SPARK_MODEL_CARD.md), "Gates at the
  2026-12-10 reship" and the refit notes under it.
- **A test-set read** came last: one read of the feature-study holdout with the twin, against
  a bar agreed beforehand (V1_HOLDOUT_REGISTRATION.md). It came back CONDITIONAL. That read
  spent the holdout, and its 9 datasets rejoined development on 2026-12-11. The next test set
  is the test tiles (section 3), since 2026-12-12; Sapporo, reserved for it before, joined
  development that day.

## 5. What runs from the repo alone

| Step | From the repo and the public snapshot | Needs inputs outside the repo |
|---|---|---|
| Retrain on the committed features (new labels, new parameters) | Yes | |
| Recompute label features after a feature change | Only after moving to a new snapshot: S1's manifest still names Tokyo's and Mumbai's city files, which are withheld for good (licence), and the snapshot commands check every file. v1.1 publishes a self-contained snapshot without them | The withheld S1 city files |
| Rebuild the OSM rows after a feature change | No | Planet-wide OSM highway parquet at 2026-07-06 and 2026-11-30, and Overture 2026-07-22.0 segments (`run_all.sh`) |
| City labels, cross-region | Yes | |
| The development twin | Yes | |
| OSM drift, ref chains, source-linked pairs | No | The data directory `run_all.sh` builds from the same planet-scale inputs |
| Canary cases | Yes | |
| Stitch gate | Partly: `crosswalk data fetch all us_boston_streets` fetches the inputs, but always the latest Overture release, so the baseline may move | |
| Ship | Yes, with the owner's approval | |
| Rebuild v1.0 exactly (the twin, its read, the shipped model) | No | Tokyo's and Mumbai's labels and features, removed from the repo on 2026-12-12 for licence reasons |

## 6. Ship

With the owner's approval, from a clean tree:

```bash
uv run crosswalk export-spark-model --ship
uv run python scripts/build_engine_examples.py
```

- `export-spark-model --ship` refits on all labels (test tiles included, any reserved
  datasets left out) and the OSM rows, writes `spark_model.json` and `spark_manifest.json` into
  `engine/crosswalk_engine/_model/`, and regenerates the metrics block of
  [SPARK_MODEL_CARD.md](SPARK_MODEL_CARD.md). It refuses a tree with tracked changes.
- `build_engine_examples.py` rebuilds `engine/examples/scored_pairs.json` for the new model.
  `scripts/build_engine_link_examples.py` doesn't read the model; rerun it after a change to
  `links.py`.
- Raise `crosswalk_engine.__version__` if the engine's output or input changed.
- Accept canary changes in `tests/critical/known_failures.toml` with a one-line reason.
- Re-measure the stitch gate and update `stitch_gate.toml` when the model changes materially.
- Record the refit and its checks in the model card and the decisions log in
  [ROADMAP.md](ROADMAP.md).
- If `contract.PHYSICAL_CONFLICT_SHARE` changes, rebuild the examples too.
