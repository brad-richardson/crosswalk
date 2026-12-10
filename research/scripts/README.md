# Archived scripts

Finished one-off scripts, moved here from `scripts/` on 2026-12-09 (roadmap 0.1). They are kept for history, so the research notes that cite them still point somewhere. They are not maintained or tested and may not run against current code; run them from the repo root if you try.

| Script | What it did | When |
|---|---|---|
| `ablation_study.py` | Feature ablations (single, category, category-only, coverage) with paired grouped-CV deltas; produced `research/results/ablation_2026_07/`. Superseded by `crosswalk eval --scheme`. | 2026-02 to 2026-07 |
| `benchmark_tomtom.py` | Matched TomTom-sourced Overture segments back to non-TomTom ones to test linking premerged data. | 2026-02 |
| `build_panel_phase2_runset.py` | Built the 50-60 group run set for the phase-2 agent stitching panel on `us_boston_streets`. | 2026-07 |
| `class_sim_ablation.py` | Ablated `compute_class_similarity` constants on the labelled feature matrix, without a backfill. | 2026-08 |
| `feature_diagnostics.py` | Markdown report of feature health across labelled datasets (constant, degenerate or dataset-specific features). | 2026-02 |
| `generate_stitching_deferred_audit.py` | Regenerated `research/stitching_deferred_audit.json`, the deferred stitching-label audit. | 2026-07 |
| `migrate_seattle_compkey.py` | Re-keyed `us_seattle_sidewalks` labels from ArcGIS OBJECTID to SDOT COMPKEY. | 2026-07 |
| `recover_stitch_observations.py` | Recovered scoped weak stitching observations from existing panel votes. | 2026-09 |
| `rekey_seattle_target.py` | Re-keyed the `us_seattle_sidewalks` target parquet from OBJECTID to COMPKEY (companion to the label migration). | 2026-07 |
| `run_codex_stitch_diagnostic.py` | Planned, ran and analysed isolated Codex stitching diagnostics. | 2026-07 |
| `tier_penalty_evidence.py` | Checked the hand-coded class-similarity constants against labels (empirical P(match)). | 2026-08 |

## Holdout guard (2026-12-10)

The label loaders now leave out the feature-study holdout and the reserved datasets by default (`crosswalk.evaluation.holdout`; see AGENTS.md). Re-running a script here, or one of the research LOO and tuning scripts below, no longer reads those datasets:

- `ablation_study.py` and `tier_penalty_evidence.py` (here);
- `research/spark_name_block_loo.py`, `research/spark_retune_candidates.py` and `research/spark_feature_expansion.py`;
- `research/jev_decision_model_trial_2026-09-21/build_corpus.py`.

Their committed results predate the guard and pooled every human label, so a re-run won't reproduce them exactly. `class_sim_ablation.py` leaves both out too; its `--include-holdout` flag uses the holdout again (and spends the stage-4 read), but the reserved datasets stay out either way.
