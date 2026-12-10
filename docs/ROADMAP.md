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

## Transfer-ready gate

**Definition:** the Overture platform team, or `OvertureMaps/matchers`, can take the engine and run it in production without the crosswalk maintainers. Decided 2026-12-10 (Brad). Until this is met, the work is limited to the items below; everything else stays in the plan for later.

**Done**

| Item | PRs |
|---|---|
| Copyable engine folder, running on Spark with tiled link picking (H2) | #508, #509, #518, #542 |
| Contract and version columns (`engine_version`, `model_version`, `feature_version`) on every row (H4) | #508, #509, #542 |
| Parity fixtures (H3): `engine/examples/scored_pairs.json`, checked by `tests/engine/test_examples.py` | #509, kept current through #545 |
| Reproducible build: public snapshot S1, fetch script, ship-from-clean-tree, generated model card | #498, #501, #503, #522, #494 |
| Quality on OSM against the production model (282 drift and 140 ref-chain wrong matches): drift about 130 and ref chains about 41 on `main`, not strictly comparable with the older figures as labels have changed since. #546's refit, once merged, takes them to 124 and 40 | #535, #545 (#546 open) |

**To do, in order**
1. **Stacked-road false matches** (bridge, tunnel, level) back to at most #545's level. #546 raised them (stacked wrong 132 → 156 on source-linked pairs), and a separate study is working on the fix.
2. **Land the alignment speed PR** (#544).
3. **Scale rehearsal** on the platform runtime (Python 3.11, Spark 3.5, Sedona 1.7.2), with a runbook.
4. **One read of the untouched final test set** (0.3e) against a bar agreed beforehand, then freeze the model and `FEATURE_VERSION` as v1.0. Tagging is Brad's.
5. **Hand-off pack:** contract, model card, runbook, how to retrain, and known limits: the stacked-road canaries recorded as known failures, no relation targets, no per-city calibration promised, and the unpublished datasets.
6. **Cross-region (loro) accuracy floor in CI.** It needs a workflow change, so Brad.

**Parked until after the hand-off** (all stay in the plan below for later):
- phases 2 and 3 (synthetic generator, OSM-provenance training data, per-city thresholds, the resolver A/B);
- the direction-symmetric alignment score;
- label audits beyond the pending rule-picked pairs (44 once #546 merges);
- the `TODO.md` and research-index cleanup.

---

## Phase 0: Clean up, fix, and set baselines

**Exit gate:** a lean repo, the reversal bug fixed, and a harness whose numbers everything later is judged against.

| # | Task | Notes |
|---|---|---|
| 0.1 | **Repo cleanup** (see the checklist below) | First, in small PRs. Aggressive is fine. |
| 0.2 | ✅ **Agent docs rewrite:** guidance in `AGENTS.md` (shared by all agent tools); `CLAUDE.md` imports it; detail moved to `docs/DEVELOPMENT.md` | Done 2026-12-06 (#488). Panel voters isolated from it in #490. |
| 0.3 | **Evaluation harness v1** (`crosswalk eval --scheme {seg,spatial,lodo,locity,locountry,loro}`): | The 2026-12-06 ablation harness (fold builders, paired cluster bootstrap) now lives in `src/crosswalk/evaluation/` and reproduces the ablation baselines (loro F1 0.888, seg F1 0.928; both with the feature-study holdout, which `crosswalk eval` leaves out since 2026-12-10). The one-off ablation scripts stay out of the repo because they read platform-side artifacts. |
| | ✅ (a) **Frozen, versioned split manifests** (pair key → fold). New labels get a stable hash assignment, unless they join a component already in a fold, in which case they inherit that fold. When a new label links components in different folds, the manifest gets a new version, and old numbers aren't compared across it. | A stable hash alone can't guarantee both fixed assignments and component isolation. |
| | ✅ (b) **Regions defined in a checked-in file**, so same-city datasets share a fold. Report pooled *and* macro-by-region results with region-level bootstrap CIs. | The headline is leave-one-region-out, because LODO leaks between datasets in the same city. Note that it tests geography only, not new sources or time. |
| | ✅ (c) **Pair metrics:** MCC, PR-AUC, no-match F1, Brier, ECE per dataset type, and each dataset's trivial floor | |
| | (d) **End-to-end metrics** on stitch output: candidate-generation recall, interval accuracy, matched-length precision/recall, runtime and memory | A classifier can improve while the whole matcher misses roads or assigns wrong intervals. |
| | (e) **An untouched final test set:** a few regions never used for tuning, calibration or feature selection, read only at phase gates; tuning and calibration use nested grouped CV | |
| | (f) **Gate rules:** each phase gate names its metric, tolerance and confidence rule (e.g. "loro macro-MCC not worse than −0.005 at 90% CI"), plus a time limit after which Brad decides | Small strata ("no regression on any type") would otherwise make gates noisy or block forever. |
| 0.4 | ✅ **Fix the reversal bug** in `post_node_continuation_m` and `endpoint_heading_divergence` (`features/compute.py::_compute_intersection_overlap_features`), with a test that digitises an L-shaped road backwards | ✅ **Done** (#493, landed on `main` with #503; `features/compute.py` now delegates to the engine, whose `crosswalk_engine/geometry.py` pairs each target end with the reference end beside it). Tests: `test_identical_l_digitised_backwards_has_no_divergence`, `test_reversed_continuation_past_ref_start_is_measured` and `test_features_invariant_to_target_direction` in `tests/unit/test_intersection_overlap_reversal.py`; the engine's `scored_pairs.json` fixtures include reversed pairs. FEATURE_VERSION bump, backfill, retrain. → Hand-off H1. |
| 0.5 | **Fix the training flaws:** | |
| | (a) `eval --model --dataset`: split first, then filter, and refuse rows recorded in the artifact's split fingerprint | ✅ Done (#489): the holdout is reconstructed from the artifact and verified against its split fingerprint. |
| | ✅ (b) shipped models are refit on 100% of labels, with the calibrator fit on out-of-fold predictions over all rows | The 80% model is kept only for reporting metrics. |
| | ✅ (c) the glue threshold is derived from the artifact's calibration knots at load time, not hard-coded | Replaced by a single `p` in 1.6. |
| | ✅ (d) the model card and manifest metrics are generated by `export-spark-model` | |
| | ✅ (e) refuse to ship a model from a tree with tracked changes; remove the latent `eval_set=[(X_test, y_test)]` | |
| | (f) try per-type reliability, and Platt or beta calibration, against isotonic, under the harness | |
| | (g) retune hyperparameters with a dataset-grouped objective on logloss, once 0.3 splits are stable; prefer shallower trees; delete `best_params.json` | The ablation found nested dataset-grouped tuning gives logloss 0.276 vs 0.285, with F1 flat. |
| 0.6 | **Retire the 83-feature full model (decided 2026-12-06).** Pairwise moves to pair-local features only, so no network, graph or spatial-context features. The ablation supports this: Spark 34 ≈ full 83 under LODO. Candidates under LODO logloss/AUC: drop `vertex_density`; test a pair-local crossing-angle feature, which matters more for unseen cities, and for bike lanes beside roads. Emit `has_name_*` as 0, not NaN, when names are missing. | **Deletion is gated:** the reduced model must pass the 0.3 slice and end-to-end gates (sidewalk, bike, hiking slices; loro; stitch output) before the full path is deleted. **Status 2026-12-07:** the 83-feature model stays in production until that gate passes (Brad: keep 83 for now). The pair-local set hasn't been run through it yet. Record the result in `docs/RESEARCH_GRAVEYARD.md`. **Plan:** [`FEATURE_STUDY.md`](FEATURE_STUDY.md) gets from snapshot-pure labels to a per-feature KEEP/MOVE/DROP/FIX/REVIVE recommendation, from human labels, with graveyard features retested. Its [results](FEATURE_STUDY.md#results-and-recommendation-2026-12-07) are in. |
| 0.7 | Fix the stretched agent-labeling images and the lon/lat substring tooling (`image_renderer`, `stitch_evidence`, `combiner`, web review) | Before generating more agent labels. |
| 0.8 | ✅ **Maintenance pass** (this PR): require Python ≥3.11; `uv lock --upgrade` for both the main and `mbench/` locks (mbench retired 2026-12-10); bump ruff and the CI pins; bump xgboost, numba, shapely and geopandas | Engine limit: it must keep running on the platform's runtime (Python 3.11, Spark 3.5; Sedona 1.7.2 in transportation, 1.9.0 elsewhere) and emit xgboost JSON the platform can load. The training regression and shipped-model tests guard against drift; if model output changes, before/after numbers go in the PR. |
| 0.9 | **Production-population seed evaluation:** a small OSM ↔ Overture evaluation slice (2–3 cities from public releases, labelled per the 2.2 rules) plus, if available, a sample of real ID misses (H5) | Moved up from phase 2 (2.5) so feature retirement (0.6) and engine work are judged on the population that matters for adoption, not only on human-labelled local datasets. |

## Phase 1: Engine extraction

**Exit gate:** `crosswalk_engine` is a small, pure, Spark-runnable package. The lab depends on it, never the reverse. Harness numbers are unchanged, apart from intended fixes.

| # | Task | Notes |
|---|---|---|
| 1.1 | **Started 2026-12-08** (scope narrowed, see the decisions log). **Engine/lab split.** `crosswalk_engine` is a self-contained folder (`engine/crosswalk_engine/`) that ships inside the `crosswalk-py` wheel; the 2026-12-06 plan of a uv workspace with two distributions was dropped on 2026-12-08. The engine holds alignment, the 34 pair-local features (and, since 2026-12-10, 4 physical ones), scoring with the Spark model and link picking. The lab (`src/crosswalk/`: agent_labeling, factory, web, fetch/datasets, quality, integration, screen, CLI, the 83-feature model and the grouping optimizer) depends on the engine, never the reverse. | Enforce with import-linter in CI. Delete dead code freely (e.g. the dead AEQD branch in alignment, unused fallbacks). |
| 1.2 | **Done 2026-12-08** (`crosswalk_engine.features.compute_features`). **Pure, batch featurizer:** columnar in, columnar out (`featurize(pairs: arrays/Arrow) -> feature matrix`), metres only, with no global state or dataset-wide context. A per-pair convenience wrapper is fine, but not as the hot path. | The pair-local feature set from 0.6. |
| 1.3 | **Lightweight engine wheel** (no geopandas; shapely, numpy, xgboost only) with a pandas-UDF adapter, tested on Spark 3.5 / Python 3.11 locally | Public PyPI has everything needed: pyspark 3.5, apache-sedona, JDK 17, with `PYSPARK_PYTHON` pinned to the venv. → Hand-off H2. |
| 1.4 | **Parity fixtures:** golden pairs (reversed, curved, short, high-latitude, antimeridian) with expected features, published as a versioned artifact | → Hand-off H3, so the platform can run them in its CI. **Effectively done 2026-12-09:** `engine/examples/scored_pairs.json` holds 261 made-up pairs (171 when this landed) covering mid-latitude, equator, far north, southern, antimeridian, UTM zone edge and unusable inputs, with expected features, raw scores, probabilities and overlaps, checked by `tests/engine/test_examples.py` (regenerate with `scripts/build_engine_examples.py`). |
| 1.5 | **Narrow contract, specified before packaging:** input GeoParquet (CRS handling owned by the engine, optional `name`/`class`/`oneway` via one schema file); output `ref_id, ref_between, gers_id, gers_between, reversed, p` with **interval orientation defined**, plus explicit unmatched and error rows; manifest records CRS, units, supported latitude and extent, featurizer version and release provenance; behaviour at partition boundaries defined | Replaces the dual model artifacts and their lockstep tests. → Hand-off H4. |
| 1.6 | **Separate probability from policy.** The engine emits one `p` (calibrated as well as the harness supports, without promising per-city calibration). **Consumer policy** (accept/review cuts, per-city thresholds from 2.7) and **resolver costs** (phase 3) are separate, explicit inputs. This replaces today's scattered thresholds: scoring 0.5/0.1, optimizer 0.75/0.5, glue (derived from the calibrator)/0.5-raw, bridge 0.5, the calibrated/raw toggles and the prune allowlist. | Phase 3 removes the rest. |
| 1.7 | **Correspondence rules + seed golden set:** write down what counts as a match (a collapsed centreline vs both carriageways, sidewalks vs their street, partial overlaps, M:N splits). Label ~50 exact groups against those rules. | Moved up from 3.1. Phase 3's algorithm choice depends on these semantics; the graveyard already records competing pairs that are both correct. |

## Phase 2: Training data (synthetic + OSM ↔ Overture) (parked until the transfer-ready gate is met)

**Exit gate:** per the 0.3(f) rules: better on the OSM ↔ Overture evaluation set (0.9/2.5) and the untouched final test, with no loro regression beyond tolerance on the human sets.

| # | Task | Notes |
|---|---|---|
| 2.1 | **Synthetic generator** (`crosswalk.synth`, in the lab): from an Overture network, re-split and merge, offset 1–15 m, simplify or densify, drop or abbreviate names, collapse dual carriageways, add sidewalks and parallel service roads, and reverse digitisation. Output has known M:N truth with intervals. | **Tests first:** start with perturbations that have clear invariants (reversal, re-segmentation, densify or simplify, small offsets) as engine property tests. Add each perturbation to training separately, only if a real-data ablation supports it. Semantic ones (invented sidewalks, collapsed carriageways) need truth rules from 1.7. Split source networks into train and test before generating variants. |
| 2.2 | **OSM ↔ Overture pairs, crosswalk-side:** use the OSM `sources` (`record_id=w<way>@v` + `between`) already in public Overture releases as truth. Run crosswalk's spatial candidate generation with IDs ignored. Treat provenance as **partial supervision**, with three states:
- **positive:** the provenance overlaps the candidate's interval;
- **negative:** only candidates that are clearly disjoint, in provenance and geometry;
- **unknown:** everything else (overlapping representations, M:N), which never enters the loss.

Audit a sample of positives and of negatives by hand. Pin OSM versions and Overture releases, check `between` semantics, and keep shared source geometry out of both sides of any split. | No platform dependency: public releases carry the mapping. Start with ~5 cities spanning latitude and density; the ablation says city diversity beats volume. Risk: training on ID truth can reward rebuilding Overture's existing choices, so 0.9 includes real ID misses where possible. |
| 2.3 | **Hard-case weighting:** human labels at weight 1; OSM-truth pairs down-weighted overall, with "hard" ones (low alignment coverage, offsets, re-segmentation) up-weighted | ID hits are easier than the platform's real ID misses. Weighting can't fix systematically wrong labels, which is why 2.2 audits them. |
| 2.4 | **Retrain matrix under the harness:** human-only vs + OSM-truth vs + synthetic; report loro (pooled and macro) per dataset type, with sidewalk/hiking/bike as guardrails | |
| 2.5 | **OSM ↔ Overture evaluation set, expanded** from the 0.9 seed: held-out cities from 2.2, plus ~300 hard cases reviewed by a human (or panel + human) | Proxy for the platform's ID-miss population until H5 arrives. |
| 2.6 | **Learning curves on the new data** | Baseline (2026-12-06): diversity beats volume, still rising at 32 datasets. Spend human labels on new cities and regimes, ~150–200 each. |
| 2.7 | **Per-city threshold from a small sample:** set a per-dataset threshold or intercept from about 50 labelled pairs | Upper bound about +0.03 macro-F1 under LODO; the largest single lever found. Evaluate it on separate test labels, not the 50 used to fit. This is consumer policy (1.6), not a resolver threshold. |

## Phase 3: Network resolution rebuilt (parked until the transfer-ready gate is met)

**Exit gate:** per the 0.3(f) rules, on the golden network set and end-to-end metrics: not worse than today's optimizer plus prunes beyond tolerance, with no per-dataset *resolver* parameters. Consumer accept thresholds (2.7) are allowed.

| # | Task | Notes |
|---|---|---|
| 3.1 | **Golden network evaluation set:** grow the 1.7 seed to 150–300 exact human groups stratified by dataset type, plus synthetic and OSM-truth groups as extra tiers | Today's 38 exact human rows can't separate designs. Uses partial observations: keep accepted, rejected and unknown edges separately; never infer the complement. |
| 3.2 | **Started 2026-12-08** (`matching/interval_assignment.py`, off by default: `MATCHER_LINK_ASSIGNMENT=interval`). **Interval assignment, prototyped on the 1.7 cases first:** maximise Σ covered length × (utility of `p` vs abstaining). Overlap is allowed only where the 1.7 rules sanction it (e.g. a centreline matching both carriageways), plus a connectivity bonus. Per-ref dynamic programming can't enforce shared target capacity or connectivity on its own, so expect a global step (an ILP/min-cost-flow over a component, or per-ref DP with iterative reconciliation). | Deterministic and explainable. The utility makes weak isolated matches cost something rather than add free length. |
| 3.3 | **Three-way A/B, then delete:** (a) the current optimizer + glue prune + resolver prune with allowlist; (b) the learned resolver with the fixes from `research/resolver_gap_diagnosis_2026-09-21.md` (`scale_pos_weight=1`, the optimizer's own decision as a feature; reported edge-F1 0.949 vs the optimizer's 0.943 on 319 groups); (c) interval assignment. Keep the winner, or (c) with (b) as a learned scorer. Delete the rest, plus the allowlist and the calibration-aware switching. | Re-derive anything tuned to the old resolver's 0.23 behaviour. |
| 3.4 | **Started 2026-12-10** (`crosswalk_engine.links.pick_links`: interval assignment moved into the engine, the lab's `assign_links_by_interval` now calls it; `spark.pick_links_by_tile` runs it by tile on Spark). Expose the resolver through the engine wheel | → Hand-off H6. |
| 3.5 | **Tag unclear links with a reason** (next block, short piece in a junction, parallel line and so on), including the ones that are dropped, so each use can filter for itself. Named profiles are sets of those filters; build them only when a second real use needs different answers. | The reasons follow [`AMBIGUOUS_CASES.md`](AMBIGUOUS_CASES.md). Tags don't change which links are chosen by default. |

---

## Cleanup checklist (0.1)

- [x] **Untracked research (2026-12-06).**
  - Deleted the 09-09 deep dive, its metrics and the frontier stitch trial (72 files). Byte-identical copies, or ruff-format-only diffs, are preserved on the pushed branch `docs/repo-deep-dive-2026-09-09`, the head of open PR #487. Keep the branch if that PR is closed.
  - Committed with this roadmap: `research/resolver_gap_diagnosis_2026-09-21.md` (feeds 3.3) and the JEV trial (`research/jev_decision_model_trial_2026-09-21*`, negative verdict; graveyard entry added). Their scripts got `ruff format` / `ruff check --fix` (unused imports removed, imports sorted) and line-level `noqa`; behaviour is unchanged.
- [x] **Worktrees and branches (2026-12-06).** Removed two agent worktrees holding stale drafts of docs whose newer versions are on `main`, and pruned the dead scratch worktree. Deleted 33 `worktree-agent-*` branches, all fully merged into `main`.
- [x] **Dead code (2026-12-09).** Removed the score-propagation prototype (graveyard entry kept), the advisory geometry-only model switch, test-only feature helpers, settings and constants nothing reads, `run_pipeline(run_screen=…)` and an xfailed topology test. Feature values and `FEATURE_VERSION` are unchanged; `screen/` stays pending a decision.
- [ ] **`TODO.md`** (885 lines): live items become issues, ideas go to `docs/RESEARCH_IDEAS.md`, stale items are deleted. Replace it with a short pointer to this roadmap.
- [x] **Root clutter:** `light_aligner_benchmark.log` and `best_params.json` are gitignored local files, so no repo change is needed. `site/` (Pages) stays; `mbench/` was retired on 2026-12-10 (decisions log).
- [x] **Stale docs (2026-12-10).** Rewrote `ARCHITECTURE.md` around the engine, the two models, link picking and thresholds; moved the labelling-panel material to `LABELLING.md`. Corrected `SPARK_MODEL_CARD.md`, README, `AGENTS.md`, `DEVELOPMENT.md` (new: train and evaluate, each new Overture release, prune tuning) and `RELEASING.md`, and added a hand-over section to `engine/README.md`. Moved `EVAL_ROADMAP.md` and `SCALING_ROADMAP.md` to `research/history/`, and marked the Feb 2026 ablation doc as superseded. The web dashboard's buttons now call commands that exist.
- [x] **`scripts/` (2026-12-09).** Moved 13 finished one-off scripts to `research/scripts/` (listed in its README) and dropped the test of one of them; 17 remain. Folding live ones into the CLI is off the critical path; do it when touched.
- [x] **Public-repo hygiene (2026-12-09).** Replaced local absolute paths in docs, research notes and scripts (scripts take `--data-root` or default to the repo root). The `labels/stitching` rekey log still has some (label rows need Brad). Stopped tracking generated `analysis/` and `benchmarks/` outputs (now gitignored); the July ablation results moved to `research/results/ablation_2026_07/`. README counts, CLI name, issues link and tree corrected.
- [x] **Retired features (2026-12-10, approved by Brad).** Removed the road-class predictor (`classification/`, class-confusion and non-road detection, `class analyze/detect-non-roads/train-predictor/predict`; `class discover/update-mappings/suggest-mapping` stay), the deprecated `matcher` and `cbench` console scripts, and `crosswalk eval`'s default segment CV and `--loo` (with `tests/regression/test_loo_cv.py`): `--scheme seg`/`lodo` replace them, and `--cv-folds` is now `--folds` (`-k`, harness only). The `data stitch-*` label tools all stay: `stitch-reinterpret-sets` still finds unconverted labels, and the others serve ongoing review and supervision work (3.1, 3.3).
- [ ] **`research/`** (86 entries): add a short index (date, question, verdict). Older trials stay as history.
- [ ] **CI:** add import-linter (1.1), parity fixtures (1.4) and `eval --smoke`. Replace the cross-dataset floor that `tests/regression/test_loo_cv.py` gave (removed 2026-12-10) with a `--scheme lodo`/`loro` floor; that needs a workflow change, so Brad.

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
- 2026-12-06: engine/lab as two distributions in a uv workspace (coordinator's call; Brad had no preference). Replaced on 2026-12-08 by a copyable engine folder (below).
- 2026-12-06: this plan moved into the repo as `docs/ROADMAP.md`.
- 2026-12-06: plan reviewed by Astra (gpt-6-astra). Adopted:
  - frozen split manifests, defined regions, end-to-end metrics, an untouched test set and explicit gate rules (0.3);
  - feature-retirement deletion gated on slice and end-to-end results (0.6);
  - a production-population evaluation moved up (0.9);
  - correspondence rules and a seed golden set moved up (1.7);
  - a batch featurizer and a fuller contract (1.2, 1.5);
  - probability separated from policy (1.6);
  - OSM provenance as partial supervision (2.2);
  - synthetic data tests-first (2.1);
  - interval assignment with sanctioned overlap, abstention utility and global capacity (3.2).
- 2026-12-06: maintenance pass added (0.8).
- 2026-12-06: panel voters isolated from repo agent docs (#490). opencode seats had been loading the repo `CLAUDE.md` as rules in every earlier wave. Brad approved the provenance era bump to `2026-12-06.1`, so old and new ballots are separate invocation populations.
- 2026-12-06: agent PR workflow adopted. Open the PR, run a subagent review, fix should-fix-and-above findings, merge when CI is green, ask when ambiguous (codified in `AGENTS.md`).
- 2026-12-06: evaluation harness v1 (0.3a–c) landed as `crosswalk eval --scheme`. The ablation scripts were not committed under `research/` as planned, because they read platform-side artifacts; the harness supersedes them. Re-freezing a manifest keeps existing assignments and bumps the version only when a pair moves or disappears, or when new labels link frozen folds.
- 2026-12-06: feature study planned ([`FEATURE_STUDY.md`](FEATURE_STUDY.md)) and reviewed by Astra. Brad delegated the label-migration and label-management decisions:
  - features are computed from one pinned snapshot (an Overture release plus hashed target files), never from live inputs;
  - S1 = 2026-11-18.0 is the training anchor; S0 = 2026-07-22.0 is a reproduction check;
  - labels are re-anchored with carry / re-id / park rules and an explicit mapping table;
  - parked pairs keep their rows and go to a re-verify queue;
  - durable snapshot hosting is Brad's decision.
- 2026-12-07: **keep the 83 features in production for now** (Brad), after the [feature study](FEATURE_STUDY.md#results-and-recommendation-2026-12-07).
  - 16 features are redundant as a set on roads, but leaving them out gains little, and the 7-region holdout is too small to confirm it. No study model was scored on the holdout.
  - The move to pair-local features (0.6) is still the plan and still gated. It wasn't tested here.
  - Vehicle roads come before sidewalks, cycleways and paths. Rail and ferry are out of scope for now.
  - Next: OSM-drift training examples, which first need a larger audited set of redrawn roads.
- 2026-12-07: **a wrong match is much worse than a lost one** (Brad: they prefer ID churn over incorrect matching). Judge models, training data and thresholds on wrong matches first.
- 2026-12-07: **the 83-feature model also trains on 1,287 automatic OSM-drift examples** ([results](../research/osm_drift_examples_2026-12/README.md)). This is a first slice of 2.2, with two departures: the examples have weight 1, not less (2.3), and the new-id non-matches run beside the segment by design. They rely on the segment's source way still being there.
  - The examples narrowly failed both rules written before their tests. Brad chose to go ahead, given the priority above.
  - Cost: more missed matches on sidewalks in unseen regions (34 → 47 of 563), with no fewer wrong ones. Brad accepted this for now.
  - Boston's prune floor stays at 0.96 (Brad): 0.94 finds slightly more links but makes more wrong ones. Seattle sidewalks' floor (0.90) is unchecked.
  - The Spark model is unchanged; the examples haven't been tested with its 34 features.
- 2026-12-08: **short links are dropped below 50% coverage, not 10%, unless both lines are foot or cycle ways** (Brad, [results](../research/sliver_span_2026-12/README.md)). A link goes only if it is also under 5 m. In vehicle-road cities, human `no_match` pairs in the stitched output fall by about half (by a third with the labels before Brad's review).
  - Cost: outside Boston, human matches found fall by 1.1 pp.
  - Footpaths, sidewalks and cycleways keep 10%: on sidewalk labels, 50% would lose about 21 of 516 right matches to remove 1 wrong one.
  - To fix separately: the French winter hiking trails all have an unknown class (a mapping bug), so they get 50%.
  - Links across a divided road, or into a roundabout, stay unmatched when the other network doesn't draw them.
  - An exception for lines with nothing else to match was tested and left out: it mostly keeps those same pieces.
  - Next: test lining up matched junctions before measuring overlap (Brad's alignment idea). A simple local shift gains little.
- 2026-12-08: **the engine is a small folder that can be copied** (Brad: trim hard, keep it self-contained, shape it for `OvertureMaps/matchers`).
  - `engine/crosswalk_engine/` holds alignment and the 34 features of the Spark model. The resolver, the network features and the 83-feature model stay out.
  - It moved without changing any value for 2D lines, so nothing was retrained. Sinuosity now ignores elevation, as it already did for the 2D lines used in training.
  - This replaces the uv workspace with two distributions: the engine ships inside the `crosswalk-py` wheel until someone needs it on PyPI by itself.
  - It also scores pairs: a table of longitude/latitude pairs in, probabilities and overlaps out, directly or through Spark (1.3, 1.5), with 171 made-up example pairs to check copies against (1.4).
  - Picking one segment per road, and what to accept, is left to whoever adopts it.
- 2026-12-08: two follow-ups to the short-link rule were tested and rejected.
  - Shifting lines onto matched junctions before measuring overlap cut human matches found outside Boston from 84.6% to 78.7%, without fewer wrong ones.
  - Giving the French hiking trails the class `path` lost about 400 links, mostly paths that match tracks.
- 2026-12-08: Brad settled two match rules (1.7).
  - If both networks show the same junction a few metres apart, an overlap that exists only because of that shift isn't a match when it is under 10 m and under half of both lines. MI-3 now says so, which starts a new rubric version.
  - Two parallel city lines along one Overture road both link to it. MI-2 already allows this.
- 2026-12-08: interval assignment (3.2) is in the pipeline, off by default. The comparison with a learned resolver (3.3) comes before any change of default.
  - Parallel city lines may all link to one Overture road, but a link under 10 m is dropped when a longer one covers the same stretch (2026-12-09).
  - The engine has interval assignment since 2026-12-10 (3.4). The new-city test is still pending.
- 2026-12-09: **one definition for labels and the model: the same physical road** (Brad). Use cases that need other answers filter the links afterwards (3.5). [`AMBIGUOUS_CASES.md`](AMBIGUOUS_CASES.md) lists the hard cases and where the answer changed.
- 2026-12-10: **retired the road-class predictor, the `matcher`/`cbench` console scripts and `crosswalk eval`'s old segment CV and `--loo`** (Brad approved). `eval --scheme` is the only cross-validated evaluation; CI has no cross-dataset floor until one on `--scheme` is added (see 0.1). The `data stitch-*` label tools stay.
- 2026-12-10: **link picking is in the engine** (3.4 started): `crosswalk_engine.links.pick_links` takes the scored table and returns the chosen rows with a group. It is the lab's interval assignment, moved: the lab's `assign_links_by_interval` is now a thin adapter and picks the same links (checked against a frozen copy and on two real city centres). The probability floor is the caller's policy (1.6). Grouping stays the lab's default and isn't ported.
- 2026-12-10: **never train or evaluate on the output of the pipeline crosswalk feeds.** Automatic labels may use OSM history and the way a segment was cut from, never GERS id continuity or decisions made by crosswalk or by any Overture pipeline it is part of. Overture owning the feedback loop is accepted as the cost of a network-level matcher (Brad).
- 2026-12-10: **reported wrong matches become labels:** store the pair with its geometry.
- 2026-12-10: **a critical-cases set is planned:** a small must-pass test of unambiguous cases with stored geometry (pair cases and small scenes), never used for training (Brad approved; the first ~40 are to be drafted). Superseded below: they landed as canaries.
- 2026-12-10: **the rubric no longer calls pair labels recall-biased** (Brad approved), to match the 2026-12-07 decision that a wrong match is much worse than a lost one. PL-4, the labeling contract and Section 1 now say a doubtful pair is unsure, not match; a short overlap of the same way is still a match (MI-3). This starts a new rubric version.
- 2026-12-10: **the engine model compares bridges, tunnels and levels, for OSM targets only** (Brad approved the contract change, the backfill and the reship, and the OSM-only variant). Four alignment-aware physical deltas, computed only where the road declares the domain, and declared for OSM ways only: city road tables that record the domains lost recall from the values' presence alone. Trained with the physical study's OSM pairs and the drift examples, physical values hidden on half (Cm). Shipped with two alignment fixes (steep crossings, line-end rounding) and `FEATURE_VERSION` 2026-12-10.1, so both models were refit. City LORO wrong matches 300 → 241 (F1 0.8849 → 0.8862), OSM drift 129 and ref chains 34 wrong against production's 282 / 140, 9 canaries fixed, none broken. Relation targets (per-member ranges) aren't supported yet. [Study](../research/physical_osm_2026-12/README.md).
- 2026-12-10: **snapshots are hosted in the public `crosswalk-bridges` R2 bucket** (Brad), under `snapshots/S0/` and `snapshots/S1/`: Overture files for all 34 datasets and the city files of the 21 whose licences allow publishing geometry; the other 13 await licence review. `scripts/fetch_snapshot.py` downloads and checks them.
- 2026-12-10: **ten more city datasets may be published** (Brad), after a licence review: the six US datasets as public domain (Austin sidewalks, Fort Collins streets and sidewalks, Frisco trails, Helena, Missoula), Hong Kong and both Singapore datasets (Brad accepts their indemnities; Singapore's access date is the file's 2026-07-05), and São Paulo under CC BY-SA 4.0. Sydney (licence version unstated), Tokyo (non-commercial, no redistribution) and Mumbai (no licence) stay unpublished.
- 2026-12-10: **`crosswalk eval` leaves out the feature-study holdout by default** (Brad approved): every scheme, both feature sets and `eval --model` skip its 9 datasets, which `crosswalk.evaluation.holdout` now lists (a test keeps it equal to the study's frozen `holdout.json`). `--include-holdout` warns and records `holdout_included: true`. Harness numbers from before this include the holdout and aren't comparable (different `labels_sha256`). Training, `--ship` and the other label readers are unchanged.
- 2026-12-10: **the other development paths leave the feature-study holdout out too** (Brad approved): `crosswalk train` without `--ship` (training, its test split, CV and refit), `analyze errors`, `scripts/tune_model.py`, `scripts/physical_feature_experiment.py`, `eval_utils.run_loo_by_type_cv`, and `mbench run-batch` (datasets marked `holdout = true` in `mbench/datasets.toml`), each with `--include-holdout` (or `include_holdout=True`) to opt in. `train --ship` and `export-spark-model --ship` still train on every label. A default `crosswalk train` therefore no longer reproduces the shipped model's reporting split, and tuning now uses the default train split.
- 2026-12-10: **the critical cases landed as canaries, not a floor** (Brad), in `tests/critical/`. Brad reviewed every case: 71 kept, and the one he was unsure of dropped. Each case's state is pinned: 14 stacked-road and same-name cases are recorded known failures (5 since the physical features shipped), with no expectation that they get fixed. CI fails on any change of state, and accepting one is a reviewed edit to `known_failures.toml`; changing answers or cases needs Brad. The set stores its geometry and is never used for training or tuning. Brad's notes:
  - Bridges and direct overlaps are a weak case: the model has no layer features, and local data may have no layering at all. An experiment on OSM targets may change that, and the stacked-road canaries are its yardstick.
  - Road, rail and ferry datasets don't mix in practice, so the engine now drops segments whose Overture subtype isn't `road` wherever the subtype is given.
- 2026-12-10: **Sapporo's certified road network is added as `jp_sapporo_roads` and reserved as the Japanese region of the next holdout** (Brad). It is published under CC BY 4.0 for bridges and geometry, and is to be labelled blind, without model scores. It is not in `crosswalk.evaluation.holdout`, which keeps the frozen 7-region stage-4 set, so nothing yet keeps its labels out of development numbers: before its labels land, it needs a reserved-holdout list that `eval`, `train` and the tuning paths skip, plus `holdout = true` in `mbench/datasets.toml`.
- 2026-12-10: **Sapporo is reserved in code, and its route names no longer feed matching** (Brad). `RESERVED_HOLDOUT_DATASETS` in `crosswalk.evaluation.holdout` (`jp_sapporo_roads`) is left out by every path that leaves out the holdout, with or without `--include-holdout`, and by `train --ship` and `export-spark-model`, until its labels land and it is promoted into `HOLDOUT_REGIONS`. The administrative route name (路線名) is no longer the primary name: the fetch schema has no route property and an alias-only names struct would promote the alias to primary, so names stay empty and 路線名 is kept only in `source_tags`.
- 2026-12-10: **mbench retired; the stitch gate scores the engine path** (Brad approved). `crosswalk eval --stitch <dataset>` runs what ships (pairs within 50 m, `score_pairs` with the shipped Spark model, `pick_links` at 0.5) and applies the floors in `crosswalk/evaluation/stitch_gate.toml`; `--picker lab` reports the grouping optimizer's numbers for comparison. Boston on the engine path: filtered edge-F1 0.9057 and exact match 0.5847 on 118/119 pair labels; new floors 0.82 / 0.51, the old margins. The lab gate's baseline (0.912 / 0.571 on 2026-07-12) isn't directly comparable: fewer labels then, and the lab's groups map labels differently. The external-tool comparison (Hootenanny, Meili, GraphHopper, naive baseline) is recorded in `research/history/BENCHMARK_RESULTS.md` and reproducible from the tag `mbench-final`.
- 2026-12-10: **PMGSY rural roads around Thrissur, Kerala, are added as `in_thrissur_pmgsy_roads`, a training dataset (not holdout)** (Brad). Its bridges and geometry may be published under the Government Open Data License – India. It is fetched from the datameet mirror of the 2022 PMGSY snapshot because the official portal was unreachable. OSM there was checked and not traced from PMGSY. Its lines are whole planned roads (median 1 km, against 83 m for Overture segments), so most matches are many Overture segments to one road. Labelling it is still to do.
- 2026-12-10: **the first hand labels for Sapporo and Thrissur are in, and both datasets joined snapshot S1** (Brad labelled them; agent import). 80 pairs, labelled blind on a review page without model scores: 40 in `jp_sapporo_roads` (still reserved; every development, eval and ship path leaves it out, and its verdict mix isn't reported) and 40 in `in_thrissur_pmgsy_roads` (33 match, 6 no match, 1 unsure). S1 was rebuilt with `snapshot build` from its own files plus the two datasets' (same 2026-11-18.0 release; every existing file and hash unchanged), the migration carried all 80 new pairs, and the snapshot backfill left every existing feature file byte-identical. The default `crosswalk eval --scheme loro` now scores 25 datasets, Thrissur included. The two datasets' snapshot files aren't in the R2 bucket yet.
- 2026-12-10: **canary pair cases carry their surrounding network** (Brad approved). Each of the 57 pair cases gets a `context` (every Overture road segment and OSM highway way within 100 m of its way, from the same 2026-11-18.0 and 2026-11-30 releases), stored gzipped in `tests/critical/context/` and built by `scripts/build_canary_context.py`; expected answers, ids and the cases' own lines are unchanged. A second canary per pair, `test_pair_in_context`, checks the verdict when `pick_links` runs with that network: all 57 hold today, including the 14 known pair-score failures (5 since the physical features), so its `[in_context]` table in `known_failures.toml` starts empty. Network signals can be tested on the same context.
- 2026-12-10: **link picking's carriageway exception (rule 4) is narrower** (engine-review follow-up). A two-way road links to both one-way carriageways only when each lies at least 2 m to its side and the pairs carry an `oneway` column; without the column a road is no longer assumed two-way. A way drawn on one carriageway had also been linked to the other. `find_nearby_pairs` carries `oneway`, and filters pairs by distance after the bounding-box join. The frozen interval-assignment parity copy, which pinned the old rule, is deleted.
- 2026-12-10: **87 human pair labels corrected after a label audit, MI-1 to MI-4 clarified, and both models refit** (Brad decided every pair and approved the rubric changes and the reships). An LLM audit of 264 labels, mostly where the out-of-fold model disagreed most, flagged 94 as likely wrong; Brad changed 87 (81 match → no match, 6 no match → match) and confirmed 7. The corrections are a ledger in `labels/corrections/`, applied with `scripts/apply_label_corrections.py` (verdict, labeler, timestamp and a `label-audit-2026-12-10-pass1`/`-pass2` session id change; ids, aligned stretches and geometry don't; see `LABELLING.md`). None is in the feature-study holdout or Sapporo. The rubric now says: judge the role over the aligned stretch (MI-1); one network's single line matches both of the other's carriageways (MI-2); the shift exception covers split points and road ends between consecutive pieces, and never an overlap over half of either line (MI-3); a road line doesn't match a separately drawn cycleway or footway where that network also draws the roadway (MI-4). Readouts on the new labels, not strictly comparable: native holdout F1 0.928 → 0.937; engine city LORO wrong / missed / F1 241 / 303 / 0.8862 → 205 / 221 / 0.9089; OSM drift wrong 129 → 137 and ref-chain wrong 34 → 37 on unchanged truth: a small, consistent rise rather than noise (six single-seed fits each: drift 123–139 → 133–141, chains 34–37 → 36–39, source-linked 390–409 → 413–432), while drift misses fall 158–164 → 148–153; canaries unchanged.
- 2026-12-10: **the label loaders leave the holdout out by default** (holdout-hygiene audit; Brad's standing rule). `LabelStore`/`FeatureStore`/`StitchingLabelStore` bulk loaders and `holdout.label_partitions` drop the feature-study holdout and the reserved datasets unless a caller passes `include_holdout=True`, `purpose="ship"` (holdout in, reserved out) or a whole-set purpose (`backfill`, `snapshot`, `label_maintenance`), and a static test with a reviewed allowlist fails on any other read of `labels/`. The review and audit pages, `agent sweep`/`test-batch`/`stitch-batch`, `blocking-recall`, `class update-mappings`, the stitching tools and `export-spark-model` without `--ship` now leave them out too; `MLMatcher.train()` defaults to `exclude_holdout=True`. Shipped models are unchanged (same training fingerprints).
- 2026-12-10: **the engine closes its integration gaps for a production Spark pipeline** (Brad approved). Link picking runs by tile (`tiles`, `spark.pick_links_by_tile`: roads owned by their midpoint's tile, 5 km tiles and a 250 m halo by default, groups rebuilt over all tiles; equal to one call on the examples and a grid across tile edges); `pick_links` takes known junctions instead of finding them, and with `keep_dropped` says why each candidate isn't a link; scoring passes caller-named columns through and records `raw_score`, `engine_version`, `model_version` and `feature_version` on every row; segments without Overture's rules may give whole-segment `bridge`/`tunnel`/`layer` (lower fidelity, same features as the equivalent rule). The engine model moved into the engine package (`engine/crosswalk_engine/_model/`, `MatchModel.load_bundled`); `crosswalk.spark`'s accessors read it there. The Spark extra takes Sedona 1.7 (the functions it uses are all in 1.7; tests pass on 1.7.2's jars; CI still runs 1.9.0 only). Feature values, `FEATURE_VERSION` and the models are unchanged.
- 2026-12-10: **137 more human pair labels corrected (the 59 short-overlap labels Brad reviewed on 2026-12-07, and the wide audit's 85-pair batch), and both models refit once** (Brad approved the labels and the reships). *Reviewed short overlaps:* the `no_match` rows of #506's review list; draft #507 carried them with 140 more that the same-junction rule picked on 2026-12-08 and 2026-12-09, and was never merged. 52 change from match to no match through `labels/corrections/2026-12-07_short_overlap.csv` (labeler `brad`, session `short-overlap-2026-12`, and the review's own `labeled_at`, which the correction script now accepts); the other 7 were already no match from the audit above (`2026-12-07_short_overlap_confirmed.csv`). *Wide audit batch:* a rule-driven LLM audit of 611 labels (Sonnet, Opus and Fable judges) put 85 pairs in a batch that Brad approved by rule: 81 under MI-3 (shift overlap at a junction, split point or road end) and 4 under MI-1 (role over the stretch), all match → no match, through `labels/corrections/2026-12-10_wide_batch.csv` (session `label-audit-2026-12-10-wide-batch`). 60 of them are among #507's 140 rule-picked pairs. Ids, aligned stretches and geometry don't change; none is in the feature-study holdout or Sapporo. The other 80 rule-picked pairs don't change and wait for a later audit, listed in `labels/corrections/pending/short_overlap_rule_2026-12-08.csv` (35 of them are already no match from the audit above). Readouts on the new labels, not strictly comparable: native holdout F1 (raw / production) 0.937 / 0.936 → 0.935 / 0.931; engine 0.930 / 0.928 → 0.922 / 0.923; engine city LORO wrong / missed / F1 205 / 221 / 0.9089 → 190 / 180 / 0.9167; on unchanged OSM truth, drift wrong 137 → 131 and ref-chain wrong 37 → 40, source-linked wrong 415 → 444 (six single-seed fits each, which can fall either side of the 3-seed figure since that averages probabilities: drift 133–141 → 126–130, chains 36–39 → 38–43, source-linked 413–432 → 441–464). Canaries: one new failure, `tunnel-casablanca-almohades` (the boulevard way against the tunnel segment, 0.424 → 0.508), recorded in `known_failures.toml`; the reverse pair still fails (0.512 → 0.522). The model's readiness to match stacked and source-linked OSM pairs rises a little, the same direction as after the audit above.
- 2026-12-10: **engine feature fixes from a feature deep dive, `FEATURE_VERSION` 2026-12-10.2, and both models refit** (standing rule for version bumps on main). The offset search also starts where the segment's midpoint lies on the road, so a short segment on a long road is found (the grid steps a 24th of the road and the old seeds land on its ends; one `us_usfs_lolo` label pair goes from 1,541 m to 0.9 m Hausdorff); numbers get no soundex code and apostrophes are dropped; an overlap shorter than a billionth of the line is a point and cuts leave no slivers (one `no_match` label pair now compares whole lines and the 1 km check drops it: 4,984 human labels); overlapping flag rules add up; an id given two lines is refused; numba's disk cache is off by default. Five single-seed fits each against the refit above (mean [range]): city wrong 190.6 [187–194] → 187.0 [179–190], missed 187.8 → 190.8; drift wrong 128.4 → 130.0; ref chains 40.8 [38–43] → 41.0 [37–45]; source-linked 451 → 457. Canary `tunnel-casablanca-almohades` passes again. A direction-symmetric alignment score from the same deep dive was left out: in a leave-one-group-out ablation it alone raised ref-chain wrong matches (37.3 → 41.0, 3 seeds) and city misses, by retraining rather than through the chain pairs' own features.
- 2026-12-10: **the work narrows to a transfer-ready gate** (Brad): the goal is that the platform team or `OvertureMaps/matchers` can run the engine without the crosswalk maintainers. The plan now has a "Transfer-ready gate" section with what is done and an ordered to-do list (stacked-road false matches, #544, a scale rehearsal, one final-test read and a v1.0 freeze, a hand-off pack, a loro floor in CI). Phases 2 and 3, the direction-symmetric alignment score, label audits beyond the pending rule-picked pairs (44 once #546 merges) and the `TODO.md` cleanup are parked until after the hand-off, and stay in the plan.
