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

When adding a new ML feature (e.g., a new similarity metric), update ALL of these:

1. **Add to config.py** (single source of truth):
   - Add to `FEATURE_CATEGORIES` dict under the appropriate category
   - `FEATURE_COLUMNS` is derived automatically from `FEATURE_CATEGORIES`
   - Add to `SEMANTIC_FEATURES` if it's a name/class feature

2. **Compute the feature** in `src/crosswalk/features/` (geometric.py, semantic.py, etc.)
   - See **Performance Requirements** below for vectorization/numba rules

3. **Wire it through compute.py**:
   - Add to `compute_pair_features()` return dict
   - Add to `_get_error_features()` with a sensible default

4. **Backfill existing labels**: the feature store is snapshot-pinned (every partition has a `snapshot.json`), so recompute it from the snapshot: `crosswalk snapshot migrate data/snapshots/S1` (only needed if labels changed), then `crosswalk backfill --snapshot data/snapshots/S1 --include-agent`. A plain live `crosswalk backfill` refuses snapshot partitions; `--unmark-snapshot` overrides that and returns them to live features.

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
- `labels/auto/osm_drift/data.parquet` - Automatic OSM-drift examples with their features: training rows only, rebuilt by hand after a `FEATURE_VERSION` bump or a new feature ([README](../labels/auto/osm_drift/README.md)). `crosswalk eval` and `scripts/tune_model.py` don't use them, so their numbers describe a model trained on human labels only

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
- 83 features across 17 categories (source of truth: `config.py::FEATURE_COLUMNS`)
- Three computation paths (ML inference, labeling UI, training)
- Pre-computation table (what's pre-computed and why)
- Missing value handling (NaN passthrough to XGBoost, inf capping)
- Decision thresholds (ML scoring vs optimizer settings)
- Test coverage matrix for consistency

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

## Change Tracking

### Before/After Comparison for PRs

Worktrees have no `data/`. Run these from the main checkout, or check out the two revisions there in turn.

When making changes to matching logic, feature computation, or optimization, run before/after comparisons on the Boston datasets to track impact:

```bash
# Before changes (on main branch)
git checkout main
uv run crosswalk stitch us_boston_streets \
    -m xgboost -o data/output/before_us_boston_streets_bridge.parquet

# After changes (on feature branch)
git checkout feature-branch
uv run crosswalk stitch us_boston_streets \
    -m xgboost -o data/output/after_us_boston_streets_bridge.parquet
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

### Stitch-level quality gate (matching-logic PRs)

For PRs touching matching logic, feature computation, or the optimizer, also run
the **stitch-level quality gate** before merging. It enforces per-dataset floors
on the optimizer's M:N group edge selection (sliver-filtered edge-F1 / exact-match
vs `labels/stitching/`), which pair-level F1 does not measure:

```bash
# Fresh output for an armed dataset, then gate it (nonzero exit on regression)
uv run crosswalk stitch us_boston_streets \
    -m xgboost -o data/output/us_boston_streets_bridge.parquet
uv run mbench run crosswalk us_boston_streets -c mbench/datasets.toml --gate
```

The gate lives at benchmark time (not unit CI) because it needs `data/output`,
which CI doesn't have; its machinery is CI-tested via `mbench/tests/test_gate.py`.
Floors live in `mbench/datasets.toml` (`[gate.*]`) and auto-arm as the stitching
label base grows. See [`BENCHMARKING.md`](BENCHMARKING.md) "Stitch-level quality gate".
