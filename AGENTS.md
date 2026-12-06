# Crosswalk: agent guide

Crosswalk links road linestrings (local datasets, and OSM ways after Overture segmentation) to Overture transportation segments (GERS ids), with linear-reference intervals. It's moving towards a small general-purpose matcher; **[`docs/ROADMAP.md`](docs/ROADMAP.md) is the source of truth** for direction, decisions and gates. Read it before starting non-trivial work, and update its status and decisions log when your work lands.

Other references:
- [README.md](README.md): install, usage, CLI.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): web UI, stitching review, adding features, performance rules, backfill, before/after and stitch gate.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): ML pipeline (being refreshed per roadmap 0.6).
- [docs/RESEARCH_GRAVEYARD.md](docs/RESEARCH_GRAVEYARD.md): what was tried and dropped. Check it before re-proposing an idea.

## Commands

Use `uv` for everything.

```bash
uv pip install -e ".[dev,ml,web]"
uv run ruff format . && uv run ruff check .        # CI runs both on the whole repo
uv run pytest tests/                               # xdist; tests/performance skip here
uv run pytest tests/performance -n0                # timing tests, run serially
uv run pytest tests/regression/test_training.py    # after ML changes
uv run crosswalk --help
```

CI (`.github/workflows/ci.yml`) runs on x86_64 and arm64: lint, `uv lock --check`, tests, mbench tests and Spark end-to-end. Python 3.11 in CI; `requires-python >=3.10`.

## Code map

- **Engine** (becomes `crosswalk-engine` in roadmap 1.1; keep it free of lab imports): `matching/` (alignment, ML, optimizer), `features/`, `blocking/`, `resolution/`, `resolver/`, `topology/`, `spatial.py`, `spark.py`, `model_export.py`, `_model/` (shipped artifacts), `config.py`.
- **Lab**: `agent_labeling/`, `labeling/`, `factory/`, `web/`, `fetch/`, `datasets/`, `quality/`, `integration*/`, `post_integration/`, `screen/`, `classification/`, `validation/`, `cli/`.
- `mbench/`: benchmark harness (own tests in CI). `research/`: dated experiment write-ups and scripts (history; not imported by `src/`).

## Invariants

- **Units:** geometry is projected to one local UTM zone per run, so all thresholds are in metres. Never apply a fraction computed in metres to a lon/lat line, or vice versa.
- **Features:** `config.py::FEATURE_CATEGORIES` is the single source of truth. A new feature touches config, `features/`, `compute.py` (including its error defaults), and needs a `crosswalk backfill`. `tests/unit/test_label_store.py` enforces parity (details in DEVELOPMENT.md).
- **Backfill** stays a thin wrapper over the inference feature path (`tests/unit/test_backfill_parity.py`).
- **Shipped model** in `src/crosswalk/_model/` must match `FEATURE_VERSION` (`tests/unit/test_shipped_model.py`). Reship with `uv run crosswalk train -o src/crosswalk/_model/matcher_model_combined.joblib` and `uv run crosswalk export-spark-model`, from a clean tree.
- **Feature code is hot:** it runs on 100K–1M+ pairs. Vectorized shapely and numpy first, `@njit(cache=True)` for loops. No per-geometry Python loops.
- **Evaluation:** judge model and matching changes with the roadmap's harness (0.3) and the stitch gate (`mbench run crosswalk <dataset> --gate`). Don't trust holdout numbers across label versions, or per-dataset `eval --model` numbers, until roadmap 0.3/0.5 land.
- **Labels and data** under `labels/` and `data/` are hand-curated. Never delete or rewrite them without asking Brad.

## Agent PR workflow

Brad has authorized agents to work through PRs autonomously in this repo:

1. Branch from `main` (use a worktree for parallel work); never push to `main` directly.
2. Open a PR with a clear body: what, why, verification, and before/after numbers for matching or model changes (see DEVELOPMENT.md).
3. Have an **independent subagent review** the PR (correctness, tests, invariants above, roadmap fit).
4. Fix every finding rated **should-fix or above**. Nits are optional; note the ones you skip.
5. **Merge (squash) when CI is green** on both architectures. No per-PR approval is needed.
6. **Ask Brad instead of proceeding** when the scope or the right call is ambiguous: product direction, anything the roadmap doesn't cover, deleting his work or data, changing labels, or a hand-off contract with tf-data-platform.

Commit rules: imperative, descriptive subjects explaining why; new commits rather than amends for review fixes; keep PRs small and focused.
