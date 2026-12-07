# Feature study, December 2026

Results and recommendation: [`docs/FEATURE_STUDY.md`](../../docs/FEATURE_STUDY.md#results-and-recommendation-2026-12-07).

| File | Contents |
|---|---|
| `features.csv` | One row per feature: verdict, duplicate group, whether it's in the 67 and 64 sets, and the change when it alone is removed (by region and by dataset, 95% CIs) |
| `revived.csv` | Change when each of the 10 revived features, or a bundle of them, is added to the 83 (by region, 5 seeds) |
| `feature_sets.json` | The 67- and 64-feature input lists |
| `harness.py` | Loads development labels with S1 features, keeps the holdout out, and runs grouped cross-validation with nested calibration |
| `stage1.py` | The drop-one and drop-group screen |
| `holdout.json`, `holdout_keys.csv` | The frozen 7-region holdout. No model **from this study** was fitted to or scored on it. It isn't untouched: the shipped models train on all labels, and the 2026-12 ablation scored these datasets |

Run from this folder. The full screen takes several hours with the default 8 workers (`STUDY_N_JOBS`):

```bash
CROSSWALK_REPO=../.. uv run python stage1.py ../../data/experiments/feature_study loro,lodo
```

- **`stage1.py` alone doesn't reproduce `features.csv`.** The table is rescored against 35 F0 fits (other seeds and column orders), because a single 5-seed reference is too noisy for the 0.003 logloss margin.
- The drift, stitching, label-noise and power scripts aren't in the repo: they read planet extracts and snapshots that only exist on the maintainer's machine.
- Exploratory: verdicts come from development labels only.
