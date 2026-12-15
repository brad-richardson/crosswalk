# Crosswalk: agent guide

Crosswalk links road linestrings (local datasets, and OSM ways after Overture segmentation) to Overture transportation segments (GERS ids), with linear-reference intervals. It's moving towards a small general-purpose matcher; **[`docs/ROADMAP.md`](docs/ROADMAP.md) is the source of truth** for direction, decisions and gates. Read it before starting non-trivial work, and update its status and decisions log when your work lands.

Other references:
- [README.md](README.md): install, usage, CLI.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): web UI, stitching review, adding features, performance rules, backfill, training and evaluation, each new Overture release, before/after and stitch gate.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): the engine, the two models, link picking and thresholds.
- [engine/README.md](engine/README.md): the engine's API, and what to know when you inherit it.
- [docs/LABELLING.md](docs/LABELLING.md): stitching labels and the LLM panel.
- [docs/RESEARCH_GRAVEYARD.md](docs/RESEARCH_GRAVEYARD.md): what was tried and dropped. Check it before re-proposing an idea.

## Commands

Use `uv` for everything.

```bash
uv sync --extra dev --extra ml --extra web          # as CI does
uv run ruff format . && uv run ruff check .          # CI lints the whole repo
uv run pytest tests/                                 # xdist; tests/performance skip here
uv run pytest tests/performance -n0                  # timing tests, run serially
uv run crosswalk --help
```

`tests/regression/test_training.py` runs only in CI (it skips unless `GITHUB_ACTIONS=true`, after CI trains a model). To run it locally: `uv run crosswalk train`, then `GITHUB_ACTIONS=true uv run pytest tests/regression/test_training.py`.

**Python:** development and CI run on 3.14 (`.python-version`). The floor stays at 3.11 because the engine has to run on the Overture platform's Glue 5.0 jobs (Python 3.11, Spark 3.5). The Spark job tests on 3.11, and ruff targets py311, so newer syntax can't slip in. The engine ships inside the `crosswalk-py` wheel (no separate distribution, decided 2026-12-08), so the whole package keeps the 3.11 floor. Exported models must load with the platform's xgboost (3.2.x), hence the `<3.3` cap.

**CI** (`.github/workflows/ci.yml`):
- **x86_64 runs everything:** lint, `uv lock --check`, model training plus the test suite, and Spark end-to-end. x86_64 is authoritative.
- **arm64** repeats the test and Spark jobs as an informational check.
- `main` has no branch protection, so check `gh pr checks` yourself.

**Worktrees** have no `data/` (it's gitignored). Run before/after comparisons and the stitch gate from the main checkout, or point at its data.

**XGBoost on a shared machine:** `n_jobs=-1` oversubscribes the CPU when other jobs are running; one fit has taken 292 s instead of 1.4 s. Cap threads for experiments.

## Code map

- **Engine** (`engine/crosswalk_engine/`): alignment, the 34 pair-local features and 4 physical ones (bridge, tunnel, level; given for OSM ways only), scoring with the Spark model and link picking (the interval assignment that `matching/interval_assignment.py` calls), as a self-contained package meant to be copied into other repos. Its rules are in [`engine/README.md`](engine/README.md); the main one is that it never imports `crosswalk`. Training uses the same alignment and feature functions, so changing a value there needs a `FEATURE_VERSION` bump and a retrain; `links.py` runs after scoring and doesn't. It ships inside the `crosswalk-py` wheel.
- **Matching** (`src/crosswalk/`): `matching/` (ML, optimizer), `features/` (network features, and the 83-feature assembly), `blocking/`, `resolution/`, `resolver/`, `topology/`, `pipeline/`, `utils/` (crs, linear_ref, geometry), `spatial.py`, `spark.py`, `model_export.py`, `_model/` (shipped artifacts), `config.py`, `errors.py`, `provenance.py`, `filenames.py`, `eval_utils.py`.
- **Lab** (`src/crosswalk/`): `agent_labeling/`, `labeling/`, `factory/`, `web/`, `fetch/`, `datasets/`, `quality/`, `integration/`, `integration_qa/`, `post_integration/`, `screen/`, `validation/`, `cli/`.
- Matching code still imports lab code in a few places (`matching/ml.py`, `resolver/*`, `pipeline/runner.py`, `blocking/spatial_index.py`). Don't add more.
- `research/`: dated experiment write-ups and scripts (history; not imported by `src/`).

## Invariants

- **Units:** the lab uses one local UTM zone per run. The engine scores a pair in the segment's UTM zone and tests link shapes in the road's zone. Cut both lines in the scoring projection. Distance thresholds are in metres. Never apply a fraction computed in metres to a lon/lat line, or vice versa.
- **Features:** `config.py::FEATURE_CATEGORIES` is the single source of truth for the 83; the 34 pair-local ones are `crosswalk_engine.contract.FEATURE_NAMES`; the engine model adds the 4 `PHYSICAL_FEATURE_NAMES`, which aren't among the 83 and come only with the OSM rows in `labels/auto` (city labels read NaN, decided 2026-12-10). A new feature touches config, `features/` (or the engine, for a pair-local one), `compute.py` (including its error defaults) and `FEATURE_VERSION`. Changing a feature value then needs, in order: `crosswalk snapshot migrate` and `crosswalk backfill --snapshot`; rebuilding `labels/auto/osm_drift` and `labels/auto/osm_physical` (training refuses stale examples); bumping `crosswalk_engine.contract.FEATURE_VERSION` with crosswalk's; reshipping both models (needs Brad); and `scripts/build_engine_examples.py`. `tests/unit/test_label_store.py` and `tests/unit/test_feature_consistency.py` enforce parity (details in DEVELOPMENT.md).
- **Backfill** stays a thin wrapper over the inference feature path (`tests/unit/test_backfill_parity.py`).
- **Shipped models:**
  - Matching uses the bundled artifacts (`src/crosswalk/_model/`; the engine model in `engine/crosswalk_engine/_model/`, package data that a copy of the engine carries) even when a local model exists. To use a local model, pass `crosswalk stitch --model-path …` or set `MATCHER_MODEL_PATH`.
  - The bundled artifacts must match `FEATURE_VERSION` (`tests/unit/test_shipped_model.py`, `tests/unit/test_shipped_spark_model.py`).
  - Reship (both commands refuse a tree with tracked changes, refit on all labels except any reserved datasets, test tiles included, after measuring the holdout, and record the holdout metrics in the artifact):
    - native model: `uv run crosswalk train --ship` (human labels plus `labels/auto/osm_drift`);
    - Spark model: `uv run crosswalk export-spark-model --ship` (human labels plus `labels/auto/osm_drift` and `labels/auto/osm_physical`; also regenerates the metrics block of `docs/SPARK_MODEL_CARD.md`), then `uv run python scripts/build_engine_examples.py`.
  - A shipped model has no holdout of its own, so `crosswalk eval --model` refuses it and prints its recorded holdout metrics.

  Reshipping needs Brad (see below).
- **Feature code is hot:** it runs on 100K–1M+ pairs. Vectorized shapely and numpy first, `@njit(cache=True)` for loops. No per-geometry Python loops.
- **Evaluation:** judge model and matching changes with the roadmap's harness (0.3) and the stitch gate (`crosswalk eval --stitch <dataset>`, which scores the engine path).
  - The headline metric is held-out-dataset (or held-out-region) performance, not segment CV.
  - **The v1.0 holdout is spent and rejoined development (2026-12-11).** The feature-study holdout (7 regions, 9 datasets) was read once for v1.0; its datasets are now development data everywhere. `V1_READ_REGIONS` in `crosswalk.evaluation.holdout` is the record of what it was; only `research/v1_gate_2026-12/` uses it, through `v1_read_holdout()`.
  - **The release test set is the test tiles (2026-12-12).** About a fifth of the map tiles of every labelled dataset (`crosswalk.evaluation.tile_split`: zoom-14 tiles keyed on the midpoint of each pair's stored target line, drawn by a fixed hash of city and tile). It is the current holdout: its pairs stay out of evaluation, development training (`train` and `export-spark-model` without `--ship`), tuning, the LOO tools and agent batches, row by row, and so do the automatic OSM rows in a test tile. `--include-holdout` brings them back with a warning; `eval --model --include-holdout` scores a model trained without them on every test-tile pair. `train --ship` and `export-spark-model --ship` use them, after measuring (Brad, 2026-12-12: the release gate reads a twin trained without them). Test results are read pooled and by region, never by dataset. The test-tile pairs the December audits reviewed (51 since Mumbai's 3 left with the dataset, and 2 more the junction-leg rule picked on 2026-12-13) are never scored (`holdout.UNSCORED_TEST_PAIRS_PATH`). Stitching labels have no test tiles. Never choose features, parameters or labels from test-tile numbers.
  - **The audit rule (2026-12-12).** A label tool that picks pairs by model score or model disagreement never offers a test-tile pair: out-of-fold disagreement audits, rule-driven audit selection, agent batches and candidate pickers (`analyze errors`, the labelling queue, `/labeling` batches, audit batches, `agent consensus --disagreements`, the agent sampler). It fails closed: a pair with no known tile is left out too, and the tools refuse to run without `labels/data`. Build an audit list from `eval`'s `oof.parquet` or the loaders' defaults, which leave the test tiles out. Brad may still label or correct a test-tile pair by hand.
  - **Sapporo joined development (2026-12-12)**, with test tiles like any other dataset. **`RESERVED_HOLDOUT_DATASETS` holds Christchurch** (`nz_christchurch_streets`, 2026-12-13): the held-out region for link-level tests, left out of every path (ship, LORO and the accuracy floor included) with no opt-in, and offered by no review queue (`holdout.candidate_lines_in_test_tiles`, `audit_excluded`, and `refuse_reserved` for the stitching queue); `tests/unit/test_christchurch_reserved.py` and `test_reserved_pickers.py` guard it, the latter with an AST rule over every picker. `HOLDOUT_REGIONS` (whole held-out datasets) is empty too. `v1_read_holdout()` restores the v1.0 read's state (v1.0 datasets held out, Sapporo reserved, no tiles) for `research/v1_gate_2026-12/`.
  - **The label loaders enforce this.** `LabelStore.load_all` / `load_human_labels` / `load_agent_labels`, `FeatureStore.load_all`, `StitchingLabelStore.load_all` and `holdout.label_partitions` leave the current holdout and any reserved datasets out by default (`purpose="development"`; the pair-label loaders drop test-tile rows). The opt-ins: `include_holdout=True` (an explicit `--include-holdout` run), `purpose="ship"` (any current holdout in, reserved out), and `purpose="backfill"`, `"snapshot"` or `"label_maintenance"`, the only ones that read the reserved datasets (backfill, snapshot build/verify, label import, corrections and migrations). `MLMatcher.train()` defaults to `exclude_holdout=True`. Read labels through these, or refuse a named dataset with `holdout.refuse_excluded`; `tests/unit/test_holdout_readers.py` fails on any other read of `labels/` and on any opt-in missing from `tests/unit/holdout_reader_allowlist.toml`, whose entries each need a reason.
  - `research/feature_study_2026-12/holdout_keys.csv` is the study's frozen record of the v1.0 holdout's verdicts. Keep it unchanged: `research/v1_gate_2026-12/` checks its hash.
  - Compare harness numbers only within one split-manifest version and one label set: `summary.json` records `manifest_version` and `labels_sha256`. A model's single holdout (`eval --model`) is not comparable across label versions.
- **Labels and data:**
  - **Label rows** (`labels/human`, `labels/agent`, `labels/stitching`, `labels/votes`) are curated ground truth. Never add, delete or rewrite them without asking Brad.
    - **The only exception** (Brad, 2026-12-06): work under [`docs/FEATURE_STUDY.md`](docs/FEATURE_STUDY.md) is delegated. This covers:
      - snapshot re-anchoring: new columns, a mapping table, park status;
      - the input fixes it lists;
      - the FEATURE_VERSION bumps that come with them.
    - These go through reviewed PRs, each with a migration report.
    - Additive schema changes are allowed. Verdicts, ids and stored labeling-time geometry and attributes are never rewritten.
  - **Automatic examples** (`labels/auto`) are training rows that no person labelled. Keep them out of holdouts, human label counts and `labels/human`. Ask Brad before adding or changing them.
  - **Derived stores** (`labels/features`, `labels/data`) may be regenerated by `crosswalk backfill` or a rekey in a reviewed PR, with before/after numbers.
  - **Removed datasets (Brad, 2026-12-12).** Tokyo (`jp_tokyo_emergency_roads`: non-commercial only, no redistribution of copies) and Mumbai (`in_mumbai_streets`: no licence) were removed from the repo for licence reasons: labels, features, votes, stitching labels, correction and migration rows, dataset and region config. `datasets/licenses.toml` marks them `status = "excluded"`. Never add back their labels, features, geometry or names anywhere in the repo; `tests/unit/test_licence_removed_datasets.py` checks `labels/` and the configs. Dated research records still hold some of their pair ids and aggregate numbers. History wasn't rewritten, so the old files remain in git history and in GitHub's LFS storage. S0's and S1's manifests still name their city files, which stay withheld from the bucket.
- **Canary cases** (`tests/critical/`) are never used for training or tuning (models, thresholds, features, link-picking constants). CI fails on any change of a case's state, in either direction. Accepting one doesn't need Brad: record the new state in `tests/critical/known_failures.toml` (add, update or remove the case's line, with a one-line reason) in a reviewed PR. Changing a case's expected answer, or adding or removing cases, needs Brad.
- **LLM labelers and voters** (`agent_labeling/stitch_runner.py`, `agent_labeling/runner.py::invoke_claude_batch`, `scripts/kimi_calib_harness.py`) run from a neutral cwd outside the repo, so they never see this file or `data/CLAUDE.md`. The opencode `vote` agent disables every tool, including `skill`. Keep it that way.

## Agent PR workflow

Brad has authorized agents to work through PRs autonomously in this repo:

1. Branch from `main` (use a worktree for parallel work); never push to `main` directly.
2. Open a PR with a clear body: what, why, verification, and before/after numbers for matching or model changes (see DEVELOPMENT.md).
3. Have an **independent subagent review** the PR (correctness, tests, invariants above, roadmap fit).
4. Fix every finding rated **should-fix or above**. Nits are optional; note the ones you skip.
5. **Merge (squash) once every check is green** (`gh pr checks`). If only an arm64 job fails, stop and ask: it usually means numeric divergence. No per-PR approval is needed otherwise.
6. **Ask Brad instead of proceeding** when the scope or the right call is ambiguous: product direction, or anything the roadmap doesn't cover. Always ask before:
   - changing label rows (except the feature-study delegation under Labels and data), or deleting untracked files, branches, worktrees or research history;
   - reshipping `_model/`, or bumping `FEATURE_VERSION` outside the feature-study delegation (see Labels and data);
   - pushing tags or bumping the version (CI publishes to PyPI);
   - running `crosswalk publish` or changing `site/` / Pages;
   - editing `.github/workflows`, secrets or repo settings;
   - force-pushing or rewriting history;
   - launching paid or quota-consuming LLM or agent-labeling runs;
   - changing what panel voters see;
   - changing a hand-off contract with the Overture platform (roadmap hand-offs).

   Deleting code through a reviewed PR is fine.

**Commit rules:**
- Imperative, descriptive subjects that explain why.
- Never amend unless Brad asks; address review with new commits.
- Keep PRs small and focused.
- This repo is **public**: no secrets, local paths, or non-public details of other projects.
