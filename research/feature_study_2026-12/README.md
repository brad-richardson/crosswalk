# Feature study, December 2026

Results and recommendation: [`docs/FEATURE_STUDY.md`](../../docs/FEATURE_STUDY.md#results-and-recommendation-2026-12-07).

| File | Contents |
|---|---|
| `features.csv` | One row per feature: verdict, duplicate group, membership of the 67 and 64 sets, and the change when it alone is removed (by region and by dataset, 95% CIs) |
| `feature_sets.json` | The 67- and 64-feature input lists |
| `harness.py` | Loads development labels with S1 features, keeps the holdout out, and runs grouped cross-validation with nested calibration |
| `stage1.py` | The drop-one and drop-group screen |
| `holdout.json`, `holdout_keys.csv` | The frozen 7-region holdout. No model has been scored on it: don't load it before a registration |

Run from this folder (about 8 workers; set `STUDY_N_JOBS` to change it):

```bash
CROSSWALK_REPO=../.. uv run python stage1.py out loro,lodo
```

- **`stage1.py` alone doesn't reproduce `features.csv`.** The table is rescored against 35 F0 fits (other seeds and column orders), because a single 5-seed reference is too noisy for the 0.003 logloss margin.
- The drift, stitching, label-noise and power scripts aren't in the repo: they read planet extracts and snapshots that only exist on the maintainer's machine.
- Exploratory: verdicts come from development labels only.
