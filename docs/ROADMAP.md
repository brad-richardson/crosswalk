# Roadmap: crosswalk → general-purpose road matcher (phases 0–3)

Adopted 2026-12-06. Crosswalk-only. Work on the Overture transportation platform, which consumes crosswalk's Spark model, runs in parallel and Brad coordinates it with the contributors there. This plan only defines the **hand-offs** crosswalk gives the platform (see the end). Phase 4 (porting into `OvertureMaps/matchers`) is deferred.

**Stance:** crosswalk is Brad's repo, so it's fine to break things, delete, and experiment.
- No backwards-compatibility shims for internal APIs.
- Old paths sit behind a flag for at most one release, and only when an A/B test needs them.
- Every change is judged against the evaluation harness (0.3), not against intuition or the old docs.
- Experiments live on branches and in `research/`. They're merged when the harness says so, and archived when it doesn't.

**Goal:** one small, general matcher for "linestrings → Overture segments with intervals", trained mainly for the current production use (OSM ways after Overture segmentation). It has one featurizer, one model and one calibrated probability, and the platform can consume it as a wheel.

**Evidence behind this plan** (external review of `8a6ae3b`, 2026-12-06; summarised here because the review notes live outside the repo):
- **Projection audit.** The core path is clean: one UTM zone per run, metric thresholds. Bugs found:
  - `post_node_continuation_m` and `endpoint_heading_divergence` ignore `is_reversed` (task 0.4);
  - agent-labeling images are drawn square in degrees, so they're stretched east-west by 1/cos(lat), e.g. 2× at Helsinki (task 0.7);
  - several tools apply UTM fractions to lon/lat lines, with errors up to ~540 m (task 0.7);
  - the Spark contract states no CRS or units (task 1.5).
- **Generalisation ablation** (3 seeds, paired cluster-bootstrap CIs; feeds 0.3, 0.5, 0.6 and phase 2).
  - **The gap is between cities, not between neighbouring pairs.** Pooled F1:

    | Scheme | F1 |
    |---|---|
    | Segment-component CV | 0.925 |
    | Spatial-block CV | 0.927 |
    | Leave-one-dataset-out (LODO) | 0.901 (gap CI 1.5–3.6 points) |
    | Leave-one-city-out | 0.899 |
    | Leave-one-country-out | 0.894 |
    | Leave-one-region-out | 0.888 |

  - **Hardest unseen datasets:** São Paulo (0.65), Geneva hiking (0.69), Hong Kong (0.73), Seattle sidewalks (0.75), Bogotá roads (0.76). Most of them, apart from São Paulo and Geneva hiking, separate well (AUC ≥0.88) but get a badly placed threshold.
  - **Feature categories under LODO:** `class`, `alignment_coverage` and `crossing_angle` help everywhere. Names help only within cities already seen; for new cities they net to about 0. `vertex_density`, `endpoint_connectivity` and `graphlet` slightly hurt new cities. The July topology result doesn't reproduce: it came from a single-holdout read.
  - **Feature sets:** the Spark 34 with its own parameters equals the full 83 on LODO pooled F1 (0.9005 vs 0.9005), and is 0.005 lower on AUC. Exception: Boston bike (0.77 vs 0.96), where bike-beside-road needs crossing context.
  - **Data:** more datasets beats more labels from the same datasets at every budget, and the curve is still rising.
  - **Hyperparameters:** worth less than 0.003 F1, but the shipped depth-10 parameters are the worst-calibrated for new cities. Shallower trees tuned on dataset-grouped logloss do better.
  - **Calibration:** the global isotonic map barely helps under LODO. Per-city oracle thresholds range from 0.05 to 0.92.
- **Training-methodology review** (feeds 0.3 and 0.5). Retraining reproduces both shipped artifacts bit for bit, but:
  - **the holdout isn't stable:** removing one label changes about half of it, and 60–80% of today's holdout rows were training rows when the shipped hyperparameters were tuned;
  - **`eval --model --dataset` is mostly in-sample:** it filters before splitting, so 77% of the rows it scores are training rows;
  - **LODO leaks between same-city datasets:** 91% of Boston bike labels lie within 25 m of another Boston dataset's labels;
  - **match F1 has a high floor:** predicting "match" for everything already scores 0.77;
  - **shipped models train on only 80% of the labels;**
  - **calibration:** one global isotonic map makes sidewalk calibration worse, is off by more than 0.05 on 14 of 33 datasets, and leaves the glue threshold of 0.575 stale (it should now be 0.586);
  - **the Spark model card doesn't match** a reproduction of the shipped artifact.

---

## Phase 0: Clean up, fix, and set baselines

**Exit gate:** a lean repo, the reversal bug fixed, and a harness whose numbers everything later is judged against.

| # | Task | Notes |
|---|---|---|
| 0.1 | **Repo cleanup** (see the checklist below) | First, in small PRs. Aggressive is fine. |
| 0.2 | ✅ **Agent docs rewrite:** guidance in `AGENTS.md` (shared by all agent tools); `CLAUDE.md` imports it; detail moved to `docs/DEVELOPMENT.md` | Done 2026-12-06 (#488). Panel voters isolated from it in #490. |
| 0.3 | **Evaluation harness v1** (`crosswalk eval --scheme {seg,spatial,loro,locountry}`): splits come from a **hash of a stable key** propagated through segment components, so a new label never moves an old one. Report per-pair MCC, PR-AUC, no-match F1, Brier and ECE per dataset type, plus each dataset's trivial floor. Bootstrap CIs on the difference against a stored baseline. | Port the 2026-12-06 ablation harness (fold builders, paired cluster bootstrap) into `src/`; its scripts are committed under `research/` with the harness PR. The headline is **leave-one-region-out** (Boston, Fort Collins, Bogota, Singapore and Geneva datasets grouped), because LODO leaks between datasets in the same city. |
| 0.4 | **Fix the reversal bug** in `post_node_continuation_m` and `endpoint_heading_divergence` (`features/compute.py::_compute_intersection_overlap_features`), with a test that digitises an L-shaped road backwards | FEATURE_VERSION bump, backfill, retrain. → Hand-off H1. |
| 0.5 | **Fix the training flaws:** | |
| | (a) `eval --model --dataset`: split first, then filter, and refuse rows recorded in the artifact's split fingerprint | In progress: #489. |
| | (b) shipped models are refit on 100% of labels, with the calibrator fit on out-of-fold predictions over all rows | The 80% model is kept only for reporting metrics. |
| | (c) the glue threshold is derived from the artifact's calibration knots at load time, not hard-coded | Replaced by a single `p` in 1.6. |
| | (d) the model card and manifest metrics are generated by `export-spark-model` | |
| | (e) refuse to ship a model from a tree with tracked changes; remove the latent `eval_set=[(X_test, y_test)]` | |
| | (f) try per-type reliability, and Platt or beta calibration, against isotonic, under the harness | |
| | (g) retune hyperparameters with a dataset-grouped objective on logloss, once 0.3 splits are stable; prefer shallower trees; delete `best_params.json` | The ablation found nested dataset-grouped tuning gives logloss 0.276 vs 0.285, with F1 flat. |
| 0.6 | **Retire the 83-feature full model (decided 2026-12-06).** Pairwise moves to pair-local features only, so no network, graph or spatial-context features. The ablation supports this: Spark 34 ≈ full 83 under LODO. Candidates under LODO logloss/AUC: drop `vertex_density`; test a pair-local crossing-angle feature, which matters more for unseen cities, and for bike lanes beside roads. Emit `has_name_*` as 0, not NaN, when names are missing. | Record it in `docs/RESEARCH_GRAVEYARD.md` with the numbers; git history keeps the old model. |
| 0.7 | Fix the stretched agent-labeling images and the lon/lat substring tooling (`image_renderer`, `stitch_evidence`, `combiner`, web review) | Before generating more agent labels. |

## Phase 1: Engine extraction

**Exit gate:** `crosswalk_engine` is a small, pure, Spark-runnable package. The lab depends on it, never the reverse. Harness numbers are unchanged, apart from intended fixes.

| # | Task | Notes |
|---|---|---|
| 1.1 | **Engine/lab split (decided: uv workspace, two distributions).** `crosswalk_engine` (distribution `crosswalk-engine`) covers alignment, features, model, resolution and the I/O contract, with shapely, numpy and xgboost as its only dependencies. `crosswalk` (the lab: agent_labeling, factory, web, fetch/datasets, quality, integration, screen, classification, CLI) depends on the engine. The package boundary enforces the dependency direction, and the platform gets a small wheel for free. | Enforce with import-linter in CI. Delete dead code freely (e.g. the dead AEQD branch in alignment, unused fallbacks). |
| 1.2 | **Pure featurizer:** `featurize(ref, tgt, alignment, ctx) -> dict`, metres in and out, with no global state or dataset-wide context | The pair-local feature set from 0.6. |
| 1.3 | **Lightweight engine wheel** (no geopandas; shapely, numpy, xgboost only) with a pandas-UDF adapter, tested on Spark 3.5 / Python 3.11 locally | Public PyPI has everything needed: pyspark 3.5, apache-sedona, JDK 17, with `PYSPARK_PYTHON` pinned to the venv. → Hand-off H2. |
| 1.4 | **Parity fixtures:** golden pairs (reversed, curved, short, high-latitude, antimeridian) with expected features, published as a versioned artifact | → Hand-off H3, so the platform can run them in its CI. |
| 1.5 | **Narrow contract:** input GeoParquet (any CRS, optional `name`/`class`/`oneway` via one schema file); output `ref_id, ref_between, gers_id, gers_between, reversed, p`; one calibrated `p`; manifest records the CRS, units, latitude range and featurizer version | Replaces the dual model artifacts and their lockstep tests. → Hand-off H4. |
| 1.6 | **Collapse the threshold zoo** (the full model is already gone per 0.6). Today: the scoring 0.5/0.1, optimizer 0.75/0.5, glue 0.575/0.5-raw and bridge 0.5 thresholds, the calibrated/raw toggles, and the prune allowlist. Keep one calibrated `p` and a consumer-chosen cut. | Phase 3 removes the rest. |

## Phase 2: Training data (synthetic + OSM ↔ Overture)

**Exit gate:** the retrained model has no LODO regression on any dataset type in the human sets, and is better on the OSM ↔ Overture evaluation set.

| # | Task | Notes |
|---|---|---|
| 2.1 | **Synthetic generator** (`crosswalk.synth`, in the lab): from an Overture network, re-split and merge, offset 1–15 m, simplify or densify, drop or abbreviate names, collapse dual carriageways, add sidewalks and parallel service roads, and reverse digitisation. Output has known M:N truth with intervals. | Also the engine's property-test and regression suite. Experiment freely with the perturbation mix. |
| 2.2 | **OSM ↔ Overture pairs, crosswalk-side:** use the OSM `sources` (`record_id=w<way>@v` + `between`) already in public Overture releases as truth. Run crosswalk's spatial candidate generation with IDs ignored. ID-truth pairs are positives; the other candidates are hard negatives. | No platform dependency: public releases carry the mapping. Start with ~5 cities spanning latitude and density; the ablation says city diversity beats volume. |
| 2.3 | **Hard-case weighting:** human labels at weight 1; OSM-truth pairs down-weighted overall, with "hard" ones (low alignment coverage, offsets, re-segmentation) up-weighted | ID hits are easier than the platform's real ID misses. |
| 2.4 | **Retrain matrix under the harness:** human-only vs + OSM-truth vs + synthetic; report LODO per dataset type, with sidewalk/hiking/bike as guardrails | |
| 2.5 | **OSM ↔ Overture evaluation set:** a held-out set of cities from 2.2, plus ~300 hard cases reviewed by a human (or panel + human) | Proxy for the platform's ID-miss population until H5 arrives. |
| 2.6 | **Learning curves on the new data** | Baseline (2026-12-06): diversity beats volume, still rising at 32 datasets. Spend human labels on new cities and regimes, ~150–200 each. |
| 2.7 | **Per-city threshold from a small sample:** set a per-dataset threshold or intercept from about 50 labelled pairs | Upper bound about +0.03 macro-F1 under LODO; the largest single lever found. |

## Phase 3: Network resolution rebuilt

**Exit gate:** on the golden network set, at least as good as today's optimizer plus prunes, with no per-dataset thresholds.

| # | Task | Notes |
|---|---|---|
| 3.1 | **Golden network evaluation set:** 150–300 exact human groups stratified by dataset type, plus synthetic and OSM-truth groups as extra tiers | Today's 38 exact human rows can't separate designs. Uses partial observations: keep accepted, rejected and unknown edges separately; never infer the complement. |
| 3.2 | **Interval assignment:** per ref segment, maximise Σ covered length × p, with no overlap along ref or target, plus a connectivity bonus (weighted interval scheduling / dynamic programming over the linear reference) | Deterministic, explainable, threshold-light. |
| 3.3 | **Three-way A/B, then delete:** (a) the current optimizer + glue prune + resolver prune with allowlist; (b) the learned resolver with the fixes from `research/resolver_gap_diagnosis_2026-09-21.md` (`scale_pos_weight=1`, the optimizer's own decision as a feature; reported edge-F1 0.949 vs the optimizer's 0.943 on 319 groups); (c) interval assignment. Keep the winner, or (c) with (b) as a learned scorer. Delete the rest, plus the allowlist and the calibration-aware switching. | Re-derive anything tuned to the old resolver's 0.23 behaviour. |
| 3.4 | Expose the resolver through the engine wheel | → Hand-off H6. |

---

## Cleanup checklist (0.1)

- [x] **Untracked research (2026-12-06).**
  - Deleted the 09-09 deep dive, its metrics and the frontier stitch trial (72 files). Byte-identical copies, or ruff-format-only diffs, are preserved on the pushed branch `docs/repo-deep-dive-2026-09-09`, the head of open PR #487. Keep the branch if that PR is closed.
  - Committed with this roadmap: `research/resolver_gap_diagnosis_2026-09-21.md` (feeds 3.3) and the JEV trial (`research/jev_decision_model_trial_2026-09-21*`, negative verdict; graveyard entry added). Their scripts got `ruff format` / `ruff check --fix` (unused imports removed, imports sorted) and line-level `noqa`; behaviour is unchanged.
- [x] **Worktrees and branches (2026-12-06).** Removed two agent worktrees holding stale drafts of docs whose newer versions are on `main`, and pruned the dead scratch worktree. Deleted 33 `worktree-agent-*` branches, all fully merged into `main`.
- [ ] **`TODO.md`** (902 lines): live items become issues, ideas go to `docs/RESEARCH_IDEAS.md`, stale items are deleted. Replace it with a short pointer to this roadmap.
- [x] **Root clutter:** `light_aligner_benchmark.log` and `best_params.json` are gitignored local files, so no repo change is needed. `mbench/` (CI-tested) and `site/` (Pages) stay.
- [ ] **Stale docs:** `SPARK_MODEL_CARD.md` ("78-feature … not re-measured"), `ARCHITECTURE.md` (83-feature model as production), and the Feb/July ablation doc (superseded by the new report). Refresh after 0.6.
- [ ] **`scripts/`** (31): fold the ones still used into CLI subcommands; archive the rest to `research/scripts/`.
- [ ] **`research/`** (84 entries): add a short index (date, question, verdict). Older trials stay as history.
- [ ] **CI:** add import-linter (1.1), parity fixtures (1.4) and `eval --smoke`.

## Hand-offs to the Overture platform (Brad coordinates)

| ID | What crosswalk provides | When | Platform side (not in this plan) |
|---|---|---|---|
| H1 | Reversal-bug fix, new FEATURE_VERSION, retrained model | End of phase 0 | Matching fix in its feature reimplementation, shipped in the same release as the model |
| H2 | Engine wheel with Spark UDF adapter | Phase 1 | Replace its feature reimplementation |
| H3 | Parity fixtures artifact | Phase 1 | Run them in CI |
| H4 | Contract + manifest (CRS, units, latitude range, calibrated `p`) | Phase 1 | Re-derive its thresholds on calibrated `p` |
| H5 | (request) A sample of real ID-miss records from a production run | Phase 2, optional | Export only |
| H6 | Resolver through the engine | Phase 3 | Replace sequence detection and top-N selection (and the bugs in them) |

## Way of working

Single repo, so **lanes are optional**. By default one coordinating agent session runs bounded tasks with subagents in worktrees. PRs follow the "Agent PR workflow" in `AGENTS.md`.
- **When to add lanes:** a second long-lived lane becomes worth it in phase 2, when the data/eval work (2.1–2.6) can run for days alongside engine work (1.x / 3.x).
- **Rules:** this file is the source of truth (update status and the decisions log as work lands); harness numbers decide gates; experiments are merged only through the harness.

## Decisions log
- 2026-12-06: superseded untracked research and worktrees deleted (see 0.1).
- 2026-12-06: retire the 83-feature model; pairwise uses pair-local features only.
- 2026-12-06: engine/lab as two distributions in a uv workspace (coordinator's call; Brad had no preference).
- 2026-12-06: this plan moved into the repo as `docs/ROADMAP.md`.
- 2026-12-06: agent PR workflow adopted. Open the PR, run a subagent review, fix should-fix-and-above findings, merge when CI is green, ask when ambiguous (codified in `AGENTS.md`).
