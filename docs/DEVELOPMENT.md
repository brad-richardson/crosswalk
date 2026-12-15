# Development reference

Detailed guidance that moved out of the root `CLAUDE.md` on 2026-12-06. The short version, and the agent workflow, live in [`AGENTS.md`](../AGENTS.md).

## Web UI

```bash
# Install web dependencies
uv pip install -e ".[dev,web]"

# Launch web UI
uv run crosswalk ui

# Development mode with auto-reload
uv run crosswalk ui --reload
```

The web UI uses FastAPI + HTMX + Leaflet. Code in `src/crosswalk/web/`. Modes:

| Route | Purpose |
|-------|---------|
| `/dashboard` | Overview of datasets, label counts, and status |
| `/` (Labeling) | Label candidate pairs as match/no_match/unsure |
| `/review` | Review and correct existing labels |
| `/qa` | Integration QA for reviewing unmatched segments |
| `/audit` | Audit model predictions, feature distributions |
| `/batch` | Agent batch labeling generation and review |
| `/browser` | Browse features and labeled pairs per dataset |
| `/stitching-review` | Review and curate M:N group edge selections |

### Drift-aware "already reviewed" filter (stitching queue)

Stitch group ids are content hashes of the ref/target id sets, so re-running the
optimizer re-mints ids for already-reviewed geometry. The review queue (build
time: `crosswalk data stitch-batch`; serve time: `/stitching-review`) and the
agent panel feed (`crosswalk agent stitch-batch`) therefore do NOT filter on
exact group_id alone — they map prior labels onto current groups with the same
drift mapping eval uses (`recover_labeled_groups`, via
`labeling/stitch_coverage.py`):

- **Exact id / fully covered** (all current members were affirmatively kept by a
  prior label): treated as reviewed, excluded from the queue and from panel waves.
- **Partially covered** (the group gained members the label never saw): stays
  queued with a `prior_label` delta — the UI shows a coverage banner, prefills
  kept ∩ current, and flags new-since-label pills. Stays votable in panel waves.
- **No mapping**: queued as before.

`crosswalk agent stitch-batch --calibration` disables the reviewed exclusion for
deliberate calibration waves (voting on labeled groups to score voter accuracy).

### Reviewing your stitching choices offline

`scripts/render_review_diffs.py` reflects curated `/stitching-review` choices back
as annotated PNGs: a per-group overview (your selected refs/targets vs the
optimizer, with added/excluded connectors) plus per-diff zoom panels, and a
terminal summary table. It also flags likely **cross-product artifacts** — manual
/ de-anchored labels whose stored pairs are exactly the ref×target grid within the
candidate universe and add pairs beyond the optimizer (pair-level intent the
reviewer may not have expressed). Example:

```bash
uv run python scripts/render_review_diffs.py --data-root . \
    --dataset us_boston_streets --labeler brad --since 2026-07-05T14:40
```

## Adding a New Feature

**CRITICAL: Features must be added to multiple files to work end-to-end.**

There are two kinds of feature:

- **Pair-local** (needs only the two lines, their names and classes): lives in the engine,
  `engine/crosswalk_engine/`: `geometry.py`, `names.py` or `road_classes.py` for the
  computation, `features.py` for the batch featurizer. If the Spark model should use it, add it
  to `contract.py::FEATURE_NAMES` in `FEATURE_COLUMNS` order; that changes the contract version
  and needs a retuned Spark model (see [RELEASING.md](RELEASING.md)). Follow the engine's own
  rules in [`engine/README.md`](../engine/README.md): no imports from `crosswalk`.
- **Network** (needs the road graph, a spatial index or other context): lives in
  `src/crosswalk/features/`.

Then, for either kind:

1. **Add to config.py** (single source of truth for the 83):
   - Add to `FEATURE_CATEGORIES` dict under the appropriate category
   - `FEATURE_COLUMNS` is derived automatically from `FEATURE_CATEGORIES`
   - Add to `SEMANTIC_FEATURES` if it's a name/class feature

2. **Compute the feature** (see **Performance Requirements** below for vectorization/numba rules)

3. **Wire it through compute.py**:
   - Add to `compute_pair_features()` return dict
   - Add to `_get_error_features()` with a sensible default

4. **Bump `FEATURE_VERSION`** in `config.py`. Do this for any change to a feature's value, too.

5. **Recompute the label features** from the pinned snapshot: `crosswalk snapshot migrate data/snapshots/S1` (only needed if labels changed), then `crosswalk backfill --snapshot data/snapshots/S1 --include-agent`. A plain live `crosswalk backfill` refuses snapshot partitions; `--unmark-snapshot` overrides that and returns them to live features.

6. **Rebuild the OSM-drift examples** (`labels/auto/osm_drift`) with the scripts in [`research/osm_drift_examples_2026-12`](../research/osm_drift_examples_2026-12/README.md): rebuild the pairs, then `refresh_features.py` keeps every example and replaces its features. Then rebuild `labels/auto/osm_physical` with `research/physical_osm_2026-12/build_training_set.py`. Backfill can't recompute either, and training refuses them while their `feature_version` is stale.

7. **Reship both models** (`crosswalk train --ship`, `crosswalk export-spark-model --ship`; needs Brad), then run `uv run python scripts/build_engine_examples.py` so `engine/examples/scored_pairs.json` matches. The shipped-model tests fail until the artifacts carry the new `FEATURE_VERSION`.

**Automated verification:**
- Run `pytest tests/unit/test_label_store.py` - this test ensures feature parity
- `test_compute_pair_features_returns_all_declared_features` verifies all config features are computed
- `tests/unit/test_feature_consistency.py` verifies ML uses the same features

**Label storage architecture** (normalized format):
- `labels/human/dataset=*/data.csv` - Human label metadata (no features)
- `labels/agent/dataset=*/data.csv` - Agent label metadata (no features)
- `labels/features/dataset=*/data.parquet` - Computed features (keyed by gers_id, target_id)
- `labels/data/dataset=*/data.parquet` - Raw pair data (geometries, attributes)
- `labels/stitching/dataset=*/data.csv` - Curated M:N group edge selections
- `labels/auto/osm_drift/data.parquet` - Automatic OSM-drift examples with their features: training rows only, rebuilt by hand after a `FEATURE_VERSION` bump or a new feature ([README](../labels/auto/osm_drift/README.md)). `crosswalk eval --scheme` with the `full` feature set and `scripts/tune_model.py` don't use them (the `spark` feature set adds the automatic OSM rows to each fold's training set)

Features are stored separately from labels via `FeatureStore` (in `labeling/feature_store.py`).
At training time, `LabelStore.load_all()` joins labels with features automatically.

**Note:** `ml.py` imports `FEATURE_COLUMNS` from `config.py`, so no separate update needed there.

### Performance Requirements for Feature Code

**CRITICAL: Feature computation runs on every candidate pair (100K-1M+ pairs per dataset). All feature code must be optimized.**

Follow this performance hierarchy when implementing features:

1. **Vectorized Shapely** (preferred for geometry operations):
   - Use `shapely.get_point()`, `shapely.get_x()`, `shapely.get_y()` on numpy arrays of geometries
   - Use `shapely.line_interpolate_point(line, distances_array)` for point sampling
   - Use `shapely.distance(points_array, line)` for batch distance computation
   - Use `shapely.get_coordinates(points_array)` to extract coords from point arrays
   - These operate at the C level with no Python per-element overhead

2. **Vectorized numpy** (preferred for numeric computation):
   - Use `np.arctan2`, `np.degrees`, broadcasting, `np.diff` etc. on arrays
   - Avoid Python loops over numpy arrays — use broadcasting instead

3. **Numba `@njit(cache=True)`** (for loops that can't be vectorized):
   - Use for O(N*M) computations, coordinate-level iteration, complex branching
   - Add JIT helpers for network features to `src/crosswalk/features/_jit_helpers.py`. Features of the two roads alone belong in `engine/crosswalk_engine/`
   - Accept pre-extracted `np.ndarray` coords, not Shapely objects (numba can't handle them)
   - Always add `cache=True` to avoid recompilation across runs
   - After changing a compiled function that another file's compiled code calls, run `find src engine -name '*.nb[ic]' -delete`. Numba only notices changes in the caller's own file, so a backfill could mix old and new code
   - Can call other `@njit` functions (e.g., `angle_diff_numba`, `compute_heading_numba`)

4. **Never acceptable:**
   - Python `for` loops over geometry arrays calling Shapely methods per-element
   - Repeated `np.array(line.coords)` — extract coords once, pass as parameter
   - `line.interpolate()` in a loop — use vectorized `line_interpolate_point(line, distances)`

See `compute_crossing_angle_features()` in `geometric.py` for a reference implementation combining all three tiers: vectorized Shapely for sampling, vectorized numpy for heading computation, numba JIT for the O(N*M) angle matrix.

## Feature Computation Architecture

See [docs/ARCHITECTURE.md](ARCHITECTURE.md) for the full architecture including:
- the engine's 38 features (34 pair-local and 4 physical) and the 83 of the lab's model (source of truth: `config.py::FEATURE_COLUMNS`)
- three computation paths (ML inference, labeling UI, training)
- the pre-computation table (what's pre-computed and why)
- missing value handling (NaN passthrough to XGBoost, inf capping)
- link picking and every threshold
- the test coverage matrix for consistency

### Coverage Asymmetry

Reference (Overture) and target (local) datasets often have very different segmentation strategies. A short local segment (10m) matched against a long Overture segment (1km) will have `target_coverage ≈ 1.0` but `ref_coverage ≈ 0.01`. When filtering by coverage, prefer `max(ref_coverage, target_coverage)` over `min_coverage` — the latter unfairly penalizes legitimate matches with asymmetric segmentation.

### Backfill Architecture

**The backfill command MUST remain a thin wrapper around the shared pipeline.**

Backfill (`crosswalk backfill`) recomputes features for existing labeled pairs. It routes
through the same `prepare_worker_data()` → `_compute_feature_chunk()` code path that inference
uses. The only backfill-specific code handles:

1. **Geometry resolution**: Looking up stored geometries from the data store and building an
   augmented target GeoDataFrame that includes both raw data and stored-data segments
2. **Topology override**: Preferring stored topology over computed (3-tier fallback:
   stored > computed > NaN defaults)
3. **Persistence**: Saving results to FeatureStore/DataStore

If you add new features, new worker_data keys, or change the pipeline setup, backfill picks
it up automatically through the shared path. Do NOT add custom feature computation logic to
the backfill command — it defeats the purpose and causes train/test skew.

See `tests/unit/test_backfill_parity.py` for the test that enforces this invariant.

**Snapshot-pure backfill** (`docs/FEATURE_STUDY.md` D1–D5). Without `--snapshot`, backfill reads whatever is in `--data-dir`. For any ref whose id still exists there, it uses the *current* release's geometry and attributes, and network context always comes from that data dir. So a label's features depend on which release is on disk. To pin them:

```bash
crosswalk snapshot build S1 --overture-dir data --target-dir data/raw   # writes data/snapshots/S1/
crosswalk backfill --snapshot data/snapshots/S1 --include-agent
```

- `snapshot build` copies each dataset's Overture segments, connectors and target file whole, with a `manifest.json` holding the sha256 of every source and output file and the UTM zone each source selects.
- `--radius-m` clips instead: segments near labelled pairs, plus connector-hop closure. That's for portability only. Some context features aren't extent-invariant (the parallel-sibling distance breaks ties in spatial-index order; graph features depend on node order), so only whole copies are guaranteed to match inference.
- `backfill --snapshot` verifies the hashes and reads only the snapshot:
  - it never fetches;
  - it ignores stored topology unless `--stored-topology` is given;
  - it never writes back to `labels/data`;
  - it records the snapshot in each feature partition's `snapshot.json`. A later backfill from live data removes that marker.
- Backfill no longer fetches a missing Overture release silently; pass `--auto-fetch` to allow it.

**Label migration onto a snapshot** (`docs/FEATURE_STUDY.md` D3). Before training on a new snapshot, map the labels onto it:

```bash
crosswalk snapshot migrate data/snapshots/S1            # writes labels/migrations/S1.parquet + S1.json
crosswalk backfill --snapshot data/snapshots/S1 --include-agent
```

- **Ref side:** each stored pair's ref is carried, re-id'd or parked.
  - **carry:** same id, Hausdorff ≤ 5 m and ≤ 25% of the stored length, length within 10%.
  - **re-id:** the id is gone and exactly one snapshot segment is within 2 m and 5% length, with no runner-up within twice its distance and no near-parallel twin within (offset + 3 m) over half its length.
  - **park:** anything else, such as moved, split, merged or ambiguous.
- **Target side:** the same, with 1 m and 2%.
- **Pair checks:** a pair whose relative orientation flips, or whose target interval on the ref moves more than 0.1, is parked for re-verification.
- **Collisions:** two pairs landing on one snapshot pair keep the carried one.
- **Audit flag:** `ref_near_parallel` marks carries with a near-parallel neighbour, for audit.
- **Backfill:** when `labels/migrations/<snapshot_id>.parquet` exists, `backfill --snapshot` applies it.
  - Parked pairs get no features, and the rest are computed only from the snapshot's own features, under the label's original key.
  - A dataset with nothing to compute gets an empty, marked partition.
  - The table records the manifest hash and a per-dataset digest of the stored pair keys and geometry. A mismatch with either is refused: re-run `snapshot migrate` after adding labels.
- **Live writes:** a snapshot partition refuses live feature writes. A label added in the UI is saved without features (with a warning), and training reports it as missing features until `snapshot migrate` and `backfill --snapshot` are re-run.
- **Training:** human and agent labels leave out parked pairs. In strict mode, a feature store that mixes snapshots, or mixes snapshot and live partitions (within the datasets being loaded), is refused.
- **Never changed:** verdicts, ids and stored geometry. Parked pairs stay in the labels and are reported separately.
- **Target reclassification:** if a target file has a `crosswalk data reclassify` handler, reclassify a *copy* of the target files before building the snapshot, and point `--labels` at a scratch copy. Reclassify also rewrites `labels/data`, which must stay as it was at labeling time.

## Train and evaluate

To retrain the engine model and judge a candidate against v1.0, follow
[RETRAINING.md](RETRAINING.md). This section is the harness and holdout reference it uses.

```bash
uv run crosswalk eval --scheme loro                        # leave one region out: the headline
uv run crosswalk eval --scheme lodo --feature-set spark    # the engine's 38 features
uv run crosswalk train                                     # writes data/models/, not the shipped model
uv run crosswalk eval --model data/models/matcher_model_combined.joblib
```

- `eval --scheme` scores human labels only. `--feature-set full` fits on human labels alone.
  `--feature-set spark` also trains each fold on the engine's automatic OSM rows (never from a
  region the fold scores) under `lodo`, `locity`, `locountry` and `loro`; under `seg` and
  `spatial` the folds span every region, so it trains on human labels only and warns.
  The harness writes `summary.json`, per-group CSVs and `oof.parquet` under `benchmarks/harness/`.
  `seg`, `spatial`, `lodo`, `locity`, `locountry` and `loro` are the schemes; regions come
  from `src/crosswalk/evaluation/regions.toml`.
- **The v1.0 holdout rejoined development on 2026-12-11.** The feature-study holdout (7
  regions, 9 datasets: Berlin, Tokyo, Bogotá, Seattle, Geneva, Frisco, Nairobi; Tokyo was
  removed from the repo on 2026-12-12, see "Where snapshots are kept"), frozen on
  2026-12-06, was read once that day for the v1.0 decision
  ([`V1_HOLDOUT_REGISTRATION.md`](V1_HOLDOUT_REGISTRATION.md)). A read spends a holdout, so
  its datasets are now development data: every scheme, `train`, `analyze errors`, the tuning
  scripts and the label loaders use them like any other dataset. `V1_READ_REGIONS` in
  `crosswalk.evaluation.holdout` keeps the record of what it was, and must match the frozen
  record `research/feature_study_2026-12/holdout.json`. `research/v1_gate_2026-12/` rebuilds
  the development side of that read with `v1_read_holdout()`, which makes the v1.0 set the
  current holdout again for the duration. Its pinned results no longer reproduce from the
  repo alone, because Tokyo's and Mumbai's labels are gone. Harness runs from 2026-12-10 to 2026-12-11 left
  those datasets out, and runs before 2026-12-10 included them; their `labels_sha256` tells
  them apart. A model trained by default before 2026-12-11 left them out too, so
  `eval --model` no longer verifies its split: it warns, names that cause and says to
  retrain the model (it still exits 0, as for any split that no longer verifies). Models
  trained since record the holdout datasets they left out by name
  (`training_options.holdout_datasets_excluded`), and `eval --model` rebuilds their split
  from that list, so promoting the next holdout won't break it.
- **The release test set is the test tiles** (Brad, 2026-12-12). About a fifth of the map
  tiles of every labelled dataset are held out of development, within every dataset rather
  than as a held-out region (`crosswalk.evaluation.tile_split`, split `tiles-z14-v2`;
  `tiles-z14-v1` was the same draw with Tokyo and Mumbai, removed on 2026-12-12):
  - A pair's tile is the zoom-14 Web Mercator tile (about 2.4 km across at the equator, 1.2 km
    at 60°) that holds the midpoint of its target line, as first stored in `labels/data`.
    All pairs of one target line are on the same side. A relabel rewrites the stored row
    with the line's current geometry, so `DataStore.add` keeps the line's first point in
    `split_anchor_lon` / `split_anchor_lat` and carries it to every later row: a relabel
    after a source refresh doesn't move the line.
  - A tile is a test tile when the first 8 bytes of `sha256("<salt>|<city>|<z>/<x>/<y>")`, as
    a fraction, are below 0.18. `city` comes from `regions.toml`, so the datasets of one city
    (Boston's streets, sidewalks and bike network) share their test tiles and don't leak
    into each other through shared Overture segments.
  - The split reads only the dataset, ids and stored geometry, never a verdict. Correcting a
    label, or adding one elsewhere, moves no pair. Changing the zoom, point, salt, fraction
    or key is a new split: bump `TEST_SPLIT_VERSION`. So is changing a labelled dataset's
    city in `regions.toml`: `tests/unit/tile_split_pin.json` pins the dataset-to-city map
    and the test tiles drawn on 2026-12-12, and a test checks them against two digests in
    `tile_split.py` (`PINNED_CITY_MAP_SHA256`, `PINNED_TEST_TILES_SHA256`). Every labelled
    dataset must be in `regions.toml`.
  - `uv run python -m crosswalk.evaluation.tile_split` prints the test set per dataset and
    region. The first counts and the reasons for these choices are in
    [`research/tile_split_2026-12/`](../research/tile_split_2026-12/README.md).
  - A pair whose target line has no stored geometry has no tile and stays in development,
    with a warning. `tests/unit/test_tile_split.py` checks that every committed pair label
    has one.
  - Stitching labels are group labels with no stored geometry, so they have no test tiles:
    the stitch gate and the resolver read every group, and `eval --stitch` refuses
    `--include-holdout`.
- **The test tiles are the current holdout,** through the same mechanism as the v1.0 holdout
  before them. The development paths below leave their pairs out by default, row by row:
  human and agent labels and their features, and the automatic OSM rows whose way lies in a
  test tile (3 of the 1,287 drift rows on 2026-12-12). Run records name the split
  (`summary.json` and `feature_study_holdout` carry `test_split` and `test_tiles_excluded`)
  and count no test rows.
  - `--include-holdout` brings them back, warns, and records `holdout_included: true`.
    `eval --model --include-holdout` scores a model that trained without them on every
    test-tile pair as well as on its own split, and prints the test-tile metrics on their own,
    pooled and by region, when the artifact records `training_options.test_split` (a model
    trained on the test tiles gets no such block). With `--by-dataset`, its per-dataset lines
    then cover the model's own split only. That is the release read for a candidate: read it
    after the candidate is chosen, never to choose features, parameters, thresholds or
    labels.
  - **Test results are read pooled and by region, never by dataset** (Brad, 2026-12-12).
    14 datasets have under 20 test pairs: `au_melbourne_roads`, `br_sao_paulo_roads`,
    `ch_geneva_hiking_routes`, `ch_geneva_pedestrian_network`, `co_bogota_bike_network`,
    `co_bogota_roads`, `fi_helsinki_roads`, `in_thrissur_pmgsy_roads`, `jp_sapporo_roads`,
    `ke_nairobi_roads`, `sg_singapore_footpaths`, `us_austin_sidewalks`, `us_usfs_flathead`
    and `us_usfs_lolo` (`us_montana_missoula` has none). Kisumu's 20 test pairs are all
    matches, so they can't show a wrong match. More blind labels in those cities' test tiles
    (random order, no model score shown) are optional future work.
  - **No test read scores the 51 audited pairs** (Brad, 2026-12-12). Before the split, the
    December audits picked 54 pairs now in test tiles for review by model or by rule (52
    changed, 2 confirmed); Mumbai's 3 left with the dataset, leaving 51 (49 changed). They stay in their test tiles, so development never trains on
    them, and `eval --model --include-holdout`, `eval --scheme --include-holdout` and the
    research reads leave them out (`holdout.UNSCORED_TEST_PAIRS_PATH`, one row per pair
    with its ledger and the reason). `--ship` trains on them like every label.
  - **`--ship` trains on every label, the test tiles included** (Brad, 2026-12-12), as at
    v1.0: small cities would lose a fifth of their few labels otherwise. The release gate
    reads a development twin trained without the test tiles (RETRAINING.md, section 3).
  - A trained artifact records the split it left out (`training_options.test_split`, the
    definition with its version) and the reserved datasets by name
    (`training_options.reserved_datasets_excluded`). `eval --model` rebuilds the split on the
    same frame, refuses a split version this code doesn't define, and without
    `--include-holdout` drops test-tile rows from what it scores, whatever the model trained
    on.
  - The shipped v1.0 models trained on every label but Sapporo, so their test-tile numbers are
    in-sample. The test tiles only judge models trained from 2026-12-12 on. Even then the
    first reads are optimistic: v1.0's features, parameters and calibration were chosen while
    these pairs were development data, and the December audits screened them by model or
    rule (research note).
- **The audit rule** (Brad, 2026-12-12): a label tool that picks pairs by model score or model
  disagreement never offers a test-tile pair. This covers out-of-fold disagreement audits,
  rule-driven audit selection, agent batches and candidate pickers:
  - `analyze errors` never lists a test-tile pair, even with `--include-holdout`;
  - the labelling queue (`get_unlabeled_candidates`), model-scored `/labeling` batches
    (`generate_batch`) and the agent sampler (`agent_labeling.sampler`) skip candidates whose
    target line is in a test tile, or whose labelled line's stored point is
    (`holdout.candidate_lines_in_test_tiles`);
  - audit batches (`POST /labeling/audit-batch`) drop test-tile pairs from the list they are
    given, and say how many;
  - `agent consensus --disagreements` leaves out disagreements on test-tile pairs, which
    batches made before 2026-12-12 can hold;
  - agent test batches and sweeps read through the loaders, which leave the test tiles out,
    and few-shot examples skip test-tile pairs.

  The rule fails closed (`holdout.audit_excluded`): a pair or candidate whose tile isn't
  known (no stored target line, no geometry, no dataset) is left out too, the tools read the
  repo's `labels/data` wherever they run from, and they refuse to run when it is missing
  (`git lfs pull`).

  Build an audit list from `eval`'s `oof.parquet` or the loaders' defaults, which have no
  test-tile pair. A person may still label or correct a test-tile pair by hand (the review
  page, `apply_label_corrections.py`), without model scores. The pending rule-picked list
  (`labels/corrections/pending/`) holds no test-tile pair: the 5 that were came off it on
  2026-12-12, and a test checks it.
- **Sapporo joined development** (Brad, 2026-12-12). `jp_sapporo_roads`, reserved on
  2026-12-10 as the next holdout, is development data like any other dataset, with test
  tiles of its own. The reserved mechanism stays for a dataset set aside whole (left out of
  every path, ship included, with no opt-in). The v1.0 read left Sapporo out:
  `V1_READ_RESERVED` keeps that record, and `v1_read_holdout()` restores it with the v1.0
  holdout and no test tiles, keeping any dataset reserved since. Artifacts from before
  2026-12-12 record no reserved datasets; `eval --model` rebuilds their split without
  Sapporo.
- **Christchurch is reserved** (Brad, 2026-12-13). `nz_christchurch_streets` is the held-out
  region for link-level tests: about 100 roads to be labelled blind, every link of each, to
  compare `pick_links` with the grouping optimizer. `RESERVED_HOLDOUT_DATASETS` lists it, so
  the loaders, `eval` (LORO and the CI accuracy floor included), `train` and `--ship`,
  tuning, the LOO tools and the agent tools leave it out, inside `v1_read_holdout()` too.
  - **No review queue offers its pairs or groups.** `candidate_lines_in_test_tiles` and
    `audit_excluded` leave out every candidate or pair of a reserved dataset, so
    the labelling queue, model-scored `/labeling` batches, audit pickers and the agent
    sampler come back empty for it. `holdout.refuse_reserved` keeps it out of the stitching
    review queue: `data stitch-batch` refuses it by name, `--all`, `stitch-batch-all` and
    `stitch-refresh-queue` skip it, the combined queue drops a cached batch of it, and the
    `/stitching-review` pages don't serve it. `tests/unit/test_reserved_pickers.py` runs
    those queues on it and fails on any function in `src/` or `scripts/` that calls a picker
    (`select_stitching_batch`, `_stratified_sample`, `generate_top_k_alternatives`,
    `generate_scored_candidates_with_cache`, `sample_candidates`) without one of these
    guards, unless its allowlist says why. Its blind labels will need a path of their own.
  - **Its area, not just its city name.** `holdout_city_overlap` refuses another dataset
    only by its `regions.toml` city name, so a national or regional dataset covering
    Christchurch would pass it. `tests/unit/test_christchurch_reserved.py` also checks the
    geometry: no stored target line of another dataset (`labels/data`) and no automatic OSM
    row (every `labels/auto/*/data.parquet`) may have its midpoint within 0.1° of
    Christchurch's bbox. It also fails if Christchurch reaches an eval, training or ship
    frame.
  - Snapshot and Overture coverage: `research/christchurch_heldout_2026-12/`.
- **No whole dataset is held out.** `HOLDOUT_REGIONS` is empty since 2026-12-11, and the
  mechanism stays: while it holds datasets, the paths below leave them out by default and
  `--include-holdout` brings them back. With neither test tiles nor held-out datasets,
  `--include-holdout` is refused.
  - `crosswalk train` (without `--ship`) leaves the current holdout out of training, the 20%
    test split, the CV and `--refit-full`, records `training_options.exclude_holdout`,
    `test_split` and a `feature_study_holdout` block in the artifact's `training_metadata`,
    and `eval --model` rebuilds that split. OSM-drift examples from held-out countries still
    train; those in a test tile don't.
    `train --ship` and `export-spark-model --ship` train on every label except the reserved
    datasets, the current holdout (test tiles) included, after measuring their split, and
    both refuse `--include-holdout`. `export-spark-model` without `--ship` leaves the current
    holdout out like `train`. `MLMatcher.train()` itself defaults to `exclude_holdout=True`;
    the ship commands pass `False`. So a default `crosswalk train` and the shipped models
    split different labels, and `tests/regression/test_model_evaluation.py` gates CI's
    artifact on its own split and compares the bundled model with the shipped recipe trained
    in the test.
  - `crosswalk analyze errors`, `scripts/tune_model.py`, `scripts/physical_feature_experiment.py`
    and `eval_utils.run_loo_by_type_cv` (`include_holdout=True` to opt in). Tuning's split is
    the default `crosswalk train` split.
  - `crosswalk eval --stitch` refuses a held-out or reserved dataset, or one in their
    cities (the stitch gate, below). It has no test tiles.
  - Research scripts read through the label loaders, so they now see the v1.0 datasets.
    Their committed results from 2026-12-10 to 2026-12-11 left those datasets out.
    Three scripts still leave them out, as they did when their results were committed:
    `research/physical_osm_2026-12/city_frame.py` and `ship_readout.py` load labels inside
    `v1_read_holdout()`, and `research/network_alignment_2026-12/build.py` checks that
    `city_frame.py`'s output has none of `V1_READ_DATASETS`. Their other inputs (snapshots,
    OSM extracts) are not in the repo, so this was not rerun here.
- **The label loaders enforce it** (2026-12-10). `LabelStore.load_all`, `load_human_labels`,
  `load_agent_labels`, `FeatureStore.load_all`, `StitchingLabelStore.load_all` and
  `crosswalk.evaluation.holdout.label_partitions` take `purpose=` (default `"development"`)
  and `include_holdout=`; see `label_exclusions`. `"development"` drops the current holdout
  (the pair loaders drop test-tile rows, `holdout.drop_test_tile_rows`) and the reserved
  datasets, `include_holdout=True` keeps the current holdout, `"ship"` drops only the
  reserved, and `"backfill"`, `"snapshot"` and `"label_maintenance"` (label import,
  corrections, rekeys, schema migrations) read everything. Naming an excluded dataset in
  `required_datasets` raises. The review and audit pages, agent batches (`agent sweep`,
  `test-batch`, `stitch-batch`), `blocking-recall`, `class update-mappings` and the stitching
  tools refuse or skip both sets. `tests/unit/test_holdout_readers.py` fails on any other read
  of `labels/` and on any opt-in missing from its reviewed allowlist,
  `tests/unit/holdout_reader_allowlist.toml`.
- Each feature set is fitted with its own model's parameters: `full` with `DEFAULT_XGB_PARAMS`,
  `spark` with `SPARK_PORTABLE_XGB_PARAMS`, as `export-spark-model` fits the shipped Spark model.
  `summary.json` records them; `spark` runs from before 2026-12-10 used `DEFAULT_XGB_PARAMS`.
  To compare parameter sets, call
  `crosswalk.evaluation.harness.run_oof(..., params=...)` from Python.
- Compare numbers only within one split-manifest version and one label set
  (`manifest_version`, `labels_sha256` in `summary.json`). Use `paired_cluster_bootstrap`
  for an A/B on the same out-of-fold rows.
- `eval --model` scores a trained model on its own training-time holdout. It refuses a model
  refit on all labels (any `--ship` or `--refit-full` artifact, so every shipped model), which
  has no holdout, and prints its recorded holdout metrics instead.
- Judge models on wrong matches first (roadmap decision 2026-12-07): read MCC and no-match F1,
  and count the wrong matches per dataset in `oof.parquet` (`label`, `p`), not only F1.
- For anything that changes which links are picked, also run the stitch gate (below).

## Each new Overture release

Labels are tied to the release their features were computed from (snapshot S1 is release
2026-11-18.0). S1 holds every labelled dataset and every pair, test tiles included:
snapshots, migrations and backfill are whole-set mechanics, and S1's manifest doesn't mark
which pairs are held out. To move to a new release:

1. **Fetch** the new release's Overture segments and connectors for every labelled dataset, in
   a directory of their own. `crosswalk data fetch reference <dataset> --force -o <dir>`
   fetches the latest release.
2. **Build a snapshot:** `crosswalk snapshot build S2 --overture-dir <dir> --target-dir data/raw`
   (writes `data/snapshots/S2/`). Reclassify a copy of the targets first if a dataset has a
   `crosswalk data reclassify` handler (see "Label migration" above).
3. **Migrate the labels:** `crosswalk snapshot migrate data/snapshots/S2`. Each pair is
   carried, re-id'd or parked; the counts and reasons are in `labels/migrations/S2.json`. The
   move to S1 carried 5,116 of 5,578 pairs, re-id'd 3 and parked 459, mostly because the
   Overture segment was gone (296) or redrawn (125) (`labels/migrations/S1.json`). Adding
   Sapporo and Thrissur to S1 (below) carried all 80 of their pairs.
4. **Backfill:** `crosswalk backfill --snapshot data/snapshots/S2 --include-agent`.
5. **Optionally retrain** on the new snapshot: rebuild the OSM-drift examples if their inputs
   changed, reship both models (needs Brad), then `scripts/build_engine_examples.py`. Compare
   harness numbers before and after; they are on different label sets, so check
   `labels_sha256`.

Parked pairs keep their rows in `labels/`, with their verdicts, ids and stored geometry. They
get no features and are left out of training and evaluation until someone re-verifies them;
there is no review queue for that yet.

**Adding a dataset to an existing snapshot** (how Sapporo, then a reserved dataset, and
Thrissur joined S1 on 2026-12-10). `snapshot build` refuses a directory that isn't empty, so rebuild the snapshot
into a fresh one from its own files plus the new dataset's, all in one directory (symlinks are
fine), at the same Overture release:

```bash
crosswalk snapshot build S1 --overture-dir <dir> --target-dir <dir> --out <new S1 dir>
crosswalk snapshot verify <new S1 dir>
crosswalk snapshot migrate <new S1 dir>
crosswalk backfill --snapshot <new S1 dir> --include-agent
```

- Check that the new manifest only adds entries: every existing file keeps its sha256, UTM zone
  and release; only `created` and `code_commit` change. Copy it to `labels/snapshots/S1.json`.
- The manifest's hash changes, so the migration and every feature partition's `snapshot.json`
  are rewritten. The existing pairs' migration rows and feature values should come out the same.

### Where snapshots are kept

S0 and S1 are in the public `crosswalk-bridges` R2 bucket under `snapshots/<id>/`, with a
README and an ATTRIBUTION file. `uv run python scripts/fetch_snapshot.py S1` downloads one into
`data/snapshots/S1/` and checks every file against the manifest in `labels/snapshots/`.

- The Overture segments and connectors are there for every dataset in S1's manifest,
  Sapporo and Thrissur (added to S1 on 2026-12-10) included.
- City files are there only where `datasets/licenses.toml` approves publishing the geometry
  (`geometry_status = "approved"`); the bucket's README lists the ones withheld. Sydney's was
  approved on 2026-12-12 (CC BY 4.0) and is in the bucket. On 2026-12-12 every file of S1's
  manifest was in the bucket but Tokyo's and Mumbai's city files (below).
- **Tokyo's and Mumbai's city files are withheld for good.** Their licences don't allow
  redistribution (Tokyo: non-commercial only, no redistribution of copies; Mumbai: no
  licence), and both datasets were removed from the repo on 2026-12-12: labels, features,
  migration rows, dataset and region config. S0's and S1's manifests still name their files,
  because a manifest can't change without rebuilding the snapshot. v1.1 replaces S1 with a
  self-contained snapshot without them.
- **A downloaded snapshot isn't usable on its own.** `snapshot verify`, `snapshot migrate` and
  `backfill --snapshot` check every file in the manifest, so they refuse S1 without the two
  withheld city files. The script lists them and exits with status 2. The bucket copy is a
  backup of everything that may be published, not a complete replacement for the local one.
- Upload a new snapshot the same way: the Overture files always, a city file only when its
  `geometry_status` is `approved`, plus the manifest. Check the upload against the manifest
  hashes.

## Tuning a dataset's prune floor

The confidence-drop prune (ARCHITECTURE.md, "Link picking") only applies to datasets in
`resolver_prune_overrides`. To add one, tune its floor first (the #284 recipe, from the old
scaling roadmap's M2):

1. The dataset needs stitching labels (`labels/stitching/dataset=<name>/`) and its files
   under `data/raw`.
2. For each candidate floor, stitch with that floor and score it. `--picker lab` runs
   `crosswalk stitch` (the grouping optimizer and its prune) instead of the engine and only
   reports the metrics. The floor is read from the environment; `0` means keep everything:

   ```bash
   MATCHER_RESOLVER_PRUNE_OVERRIDES='{"<dataset>": 0.90}' \
       uv run crosswalk eval --stitch <dataset> --picker lab
   ```

3. Pick the floor with the best filtered edge-F1 and group exact match, and confirm it beats
   keeping everything. Since 2026-12-07, prefer the floor with fewer wrong links over one
   with more links found.
4. Add `{"<dataset>": <floor>}` to `resolver_prune_overrides` in `config.py`, and record the
   numbers in the PR.

A floor tuned with one model goes stale with the next: Boston's 0.96 was rechecked after the
OSM-drift examples, Seattle's 0.90 wasn't.

## Change Tracking

### Before/After Comparison for PRs

Worktrees have no `data/`. Run these from the main checkout, or check out the two revisions there in turn.

When making changes to matching logic, feature computation, or optimization, run before/after comparisons on the Boston datasets to track impact:

```bash
# Before changes (on main branch)
git checkout main
uv run crosswalk stitch us_boston_streets \
    -o data/output/before_us_boston_streets_bridge.parquet

# After changes (on feature branch)
git checkout feature-branch
uv run crosswalk stitch us_boston_streets \
    -o data/output/after_us_boston_streets_bridge.parquet
```

Always pass the **dataset name** (not raw `-r`/`-t` paths): since #350 the
resolver-prune allowlist keys on dataset identity, so a path-only invocation
runs with the prune off and the comparison numbers won't match production.

Include comparison in PR description:

| Dataset | Metric | Before | After | Delta |
|---------|--------|--------|-------|-------|
| us_boston_streets | Matched | 10025 | 10025 | 0 |
| us_boston_streets | Review | 1099 | 1099 | 0 |
| us_boston_streets | Unmatched | 19 | 19 | 0 |
| us_boston_streets | 1:N groups | 150 | 150 | 0 |

Note: Numbers may not change for code cleanup/edge case fixes - include comparison for transparency.

### Canary cases (every PR)

`tests/critical/` holds 71 hand-picked OSM-way and Overture-segment canary cases with stored geometry and owner-confirmed answers (bridges, tunnels, frontage roads, sidewalks, rail in streets, divided roads, interchanges, the antimeridian). They run with the shipped engine model in the normal test job, in about a minute, and are never used for training or tuning. Each case's state is pinned: the cases the engine gets wrong today are recorded in `known_failures.toml`, and CI fails on any change in either direction. To accept a change, update that file with a one-line reason in a reviewed PR (no owner sign-off needed); changing an expected answer or the set of cases needs the owner. See [`tests/critical/README.md`](../tests/critical/README.md).

### Stitch-level quality gate (matching-logic PRs)

For PRs touching the engine's scoring or link picking, the shipped Spark model, or the
stitching labels, also run the **stitch-level quality gate** before merging. It runs the
engine path that ships (every road and Overture segment within 50 m, `score_pairs` with
`spark_model.json`, then `pick_links`), scores the links against `labels/stitching/` and
enforces per-dataset floors on the sliver-filtered edge-F1 and group exact match, which
pair-level F1 does not measure:

```bash
uv run crosswalk eval --stitch us_boston_streets   # exits 1 below an armed floor
uv run crosswalk eval --stitch us_boston_streets --picker lab   # lab pipeline, metrics only
```

Boston takes about a minute on 8 processes (`--workers`); `--save-run DIR` keeps the links
and groups. It always refuses reserved datasets, including Christchurch.
`--include-holdout` applies only to whole datasets held out for evaluation. Stitching labels
have no test tiles, so the gate scores every group of an eligible dataset.

- **Where things live:** `crosswalk/evaluation/engine_stitch.py` (the run and the conversion
  into groups), `stitch_metrics.py` (label mapping and scores), `stitch_gate.py` (floors)
  and `stitch_gate.toml` (the engine settings and the floors, with each baseline). The
  machinery is tested in CI on committed fixtures (`tests/unit/test_stitch_gate.py`,
  `test_stitch_metrics.py`, `test_engine_stitch.py`); the gate itself needs `data/raw`.
- **What is scored:** each pair label maps to every current group its edges touch (group
  ids change when the picker regroups); the predicted edges are the links in those groups.
  Junction slivers are dropped from both sides before the filtered metrics. Set labels
  (membership only) are reported but not gated.
- **Arming:** a floor is enforced once `min_mapped_groups` pair labels map. `armed = true`
  keeps it enforced if mapping drops; `min_mapping_rate` and `min_labels_total` catch lost
  mappings and deleted labels. A requested gate fails closed on a malformed config.
- **Floors** are the measured baseline minus a margin (F1 −0.082, exact −0.0714). Re-measure
  and update `stitch_gate.toml`, with the baseline and date in its comment, when the labels,
  the model or the link-picking rules change materially.

Until 2026-12-10 the gate scored the lab's grouping optimizer through the `mbench` harness;
`research/history/BENCHMARKING.md` has that history.
