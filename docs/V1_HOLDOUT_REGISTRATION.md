# v1.0 holdout read: pre-registration

**Status:** the bar of section 4 and reading the holdout as-is, without relabelling, were
**APPROVED by Brad on 2026-12-11**. This text was then **amended after review on 2026-12-11**
(which rows are read and the 918-row check in section 2, the rule for undefined metrics in
section 4, the enforced time limit and the procedure in section 7) and **needs Brad's
re-approval before merge**. **The read has not run.** It runs once, with
[`read_holdout.py`](../research/v1_gate_2026-12/read_holdout.py), after this file is merged and
when Brad says so. Every number here comes from development labels only (`purpose="development"`
readers, holdout and reserved datasets left out).

This registers transfer-ready item 4 of the [roadmap](ROADMAP.md#transfer-ready-gate): one read
of the untouched final test set (0.3e) against a bar agreed beforehand, then a v1.0 freeze of
the engine model and `FEATURE_VERSION`. The rules follow 0.3(f): a named metric, a tolerance, a
confidence rule and a time limit after which Brad decides. The statistics reuse the stage-4
design of [`FEATURE_STUDY.md`](FEATURE_STUDY.md) (per-region values macro-averaged over the 7
holdout regions, percentile bootstrap over regions with 10,000 resamples, slices reportable only
with ≥ 100 labels over ≥ 2 regions).

Development numbers and the scripts: [`research/v1_gate_2026-12/`](../research/v1_gate_2026-12/)
(`dev_reference.py`, `dev_reference.json`, `twin_record.json`; the read: `read_holdout.py`).

## 1. The model read: the development twin

The shipped engine model (`engine/crosswalk_engine/_model/spark_model.json`) was refit with
`purpose="ship"`, which trains on the holdout after the 20% reporting split, so it cannot be read
on the holdout. The read uses its **development twin**: the shipped recipe with the holdout (and
the reserved `jp_sapporo_roads`) left out.

| | Shipped model | Development twin |
|---|---|---|
| Call | `export-spark-model --ship` → `MLMatcher.train(refit_full=True, osm_examples=True, engine_physical=True, exclude_holdout=False, seed=42, **SPARK_PORTABLE_XGB_PARAMS)` | the same with `exclude_holdout=True` (`dev_reference.py twin`) |
| Features | 38 (`ENGINE_MODEL_FEATURES`), contract `38f-f9c92f1bd9ee` | same |
| `FEATURE_VERSION` | 2026-12-10.3 | same |
| Hyperparameters | `SPARK_PORTABLE_XGB_PARAMS`, 168 trees, depth 9 | identical (manifest `hyperparams` equal except `n_jobs`) |
| Class weight | pinned `ENGINE_SCALE_POS_WEIGHT` = 1.3255984885206515 | same (source `pinned`) |
| OSM rows | 43,779 (`labels/auto/osm_drift` + `osm_physical`), weighted to total the human weight, physical hidden on half | same 43,779 rows, weighted to the twin's human weight |
| Calibration | isotonic on 5-fold segment-grouped OOF scores of the human rows | same procedure (44 knots) |
| Human labels | development + holdout | development only: 4,057 labels, 25 datasets, 20 cities |
| Labels and training code | as at source commit `7d7fb464` | unchanged since: no diff in `labels/`, `src/crosswalk/{matching,labeling,config.py}` to `ee6782c2` |

**Differences from the shipped recipe:** only the dataset scope. Two notes:
- `crosswalk export-spark-model` *without* `--ship` is **not** the twin: it keeps the 80%
  reporting model (`refit_full=False`). The twin needs `refit_full=True` with
  `exclude_holdout=True`, which no CLI command offers; `dev_reference.py twin` (and the read
  script, when the twin isn't on disk) makes the call through `dev_reference.build_twin`.
- `n_jobs` differs (4 instead of -1, for a shared machine). It doesn't change the model: fits
  with 1, 3 and 4 threads give byte-identical `model.json`.

**Pinned artifact** (seed 42, built from `ee6782c2` plus this branch's script):
- `model.json` sha256 `a47b6a45d0bb79a6030f9f5efb78f05bd3160c44efd9d2ba59711a0ab4a3aca3`
- calibration knots (`json.dumps(manifest["calibration"], sort_keys=True, separators=(",", ":"))`)
  sha256 `5b5d47e37a0359038e4e01a868be719eb340b508dfa01311eb0ee80ebda98f42`
- `manifest.json` itself isn't pinned: it records the source commit and `n_jobs`.
- `dev_reference.py`'s fold fitter reproduces this model exactly (max raw-score difference 0.0,
  same knots), so the development numbers below come from the same recipe.

**Seeds:** the gate reads the **seed-42** twin, the seed `--ship` uses, so the model read is the
one v1.0 would ship apart from scope. Seeds 43–46 are scored too, descriptively only. On
development the five seeds move macro precision by 0.003 (0.914–0.917), so seed choice can't
decide a gate.

## 2. The holdout

- **Definition, by reference only:** the 7 regions and 9 datasets of
  `crosswalk.evaluation.holdout.HOLDOUT_REGIONS` (`holdout.py` blob `ab77739e`), frozen
  2026-12-06. The rows are the frozen key list `research/feature_study_2026-12/holdout_keys.csv`
  (git blob `06decc8ad6c43e273c7b85aac9b385734d829033`) as recorded by
  `research/feature_study_2026-12/holdout.json` (sha256
  `3eab36d4a6db85f659c756d9a1a3ea4112a25e0451da89d0f6a3312745431605`). Labels added to these
  datasets after the freeze are not part of the read.
- **Rows read:** the frozen keys that the development loader accepts, through the same path as
  every development number and as training (`load_eval_frame`: match/no-match only, parked labels
  out, pairs with Hausdorff distance over 1 km dropped as corrupt, current feature version).
  FEATURE_STUDY.md counts 953 labels under the study's own loader; fewer can pass the training
  loader. Why is not established: it can't be checked without reading the holdout, and the read
  reports the counts. **Consistency check:** the loader must accept exactly
  **918** holdout rows (frozen or not), the number the shipped refit trained on: 4,975 human rows
  in its manifest less the twin's 4,057 development rows, through the same loader, with labels
  unchanged since. Any other number means labels or loader changed, and the read refuses before
  scoring. The number of frozen keys read, of frozen keys not loaded and of later rows left out
  are reported.
- **Unit:** the region (city or natural area) as in `HOLDOUT_REGIONS`; Bogotá's two datasets and
  Geneva's two are one region each.
- **Features:** each key's stored feature row at `FEATURE_VERSION` 2026-12-10.3. City rows carry
  no physical values (policy since 2026-12-10), as in training.
- **Verdicts: read as-is** (Brad, 2026-12-11): the frozen verdicts of the key list, which are
  also the stored labels (the read refuses if any differs). The holdout is not relabelled first.
- `jp_sapporo_roads` stays reserved and is not read.

**Rubric mismatch (disclosed):** no label correction has touched the holdout, so its verdicts
predate the 2026-12-10 rubric clarifications (MI-1 role over the stretch, MI-3 shift overlaps
decided by the counterpart test, MI-4 a road line against a separately drawn cycleway or
footway). On development, about 320 labels were corrected under them, almost all match → no
match, mostly where the out-of-fold model already said no match. The twin learned the corrected
rubric. On the holdout, the same kind of old-rubric match then counts against the model as a
**missed** match, so the expected direction is **lower measured recall and MCC**. Precision is
less exposed: a pair the model calls a match that the old rubric also called a match counts as
correct either way, so if anything measured precision is slightly flattered. That is why recall
and MCC guard rather than gate, and why a guard-only failure is conditional (section 4).

**Contamination (disclosed):** the holdout isn't untouched.
- FEATURE_STUDY.md's two stage-0 descriptive checks read holdout labels in aggregate (an
  end-only-match count, and by-label summaries of revived features). No model was scored on them.
- Every reship (`train --ship`, `export-spark-model --ship`) measures a 20% segment-grouped split
  of **all** human labels, holdout datasets included, before refitting on everything. Those F1
  figures (for example "holdout match F1 0.919 raw / 0.916 production") are in the model cards
  and the decisions log, and were seen during development. They mix holdout rows into about
  1,000 test rows and were never broken out by dataset, but they are aggregate information about
  models scored on part of the holdout.
- The shipped models themselves trained on the holdout (policy: it ships after measurement); that
  is why the read uses the twin.

## 3. Operating point

A pair is predicted a **match** when the twin's calibrated `probability` ≥ 0.5 and
`physical_conflict` is false: `pick_links`'s default `min_probability` (`below_floor` is
`probability < min_probability`) and the manifest's `threshold`. `physical_conflict` needs
physical inputs, which city rows don't have, so the flag is never set on the holdout. Link
picking (rules 1–6) is not applied: the labels are pairs. On the twin, calibrated 0.5 sits close
to a raw score of 0.5.

## 4. Gate

**Primary metric:** macro-by-region match **precision** (unweighted mean over the 7 regions of
TP / (TP + FP)). A wrong match is much worse than a missed one, so precision gates and the rest
guard.

**Guards:** macro-by-region match **recall** and macro-by-region **MCC**, point estimates.

As in development, every macro skips a region where the metric is undefined: precision when the
region has no predicted match, MCC when it has no predicted match or only one class. The bootstrap
resamples the regions that have a precision. Those regions are named in the result, and a macro
or bound that can't be computed fails its check. A row with no usable feature gets no
probability (as `MatchModel` scores it): it is never a predicted match, so a labelled match
there counts as missed, and that region's Brier and ECE are taken over scored rows only.

**Confidence rule:** percentile bootstrap over the 7 regions, 10,000 resamples, numpy
`default_rng(20261211)`. The one-sided 90% lower bound is the 10th percentile of the bootstrap
macro. With 7 units the inference is weak; that is disclosed with the result.

**Development reference** (seed-42 twin recipe, leave-one-city-out over the 20 development
cities, the analogue of a read on unseen cities; macro over cities): precision **0.914**, recall
0.909, MCC 0.791. City bootstrap of that macro: precision 5th/10th percentile 0.874 / 0.884.

**Development spread of a 7-city read:** 4,000 draws of 7 development cities, each a simulated
read of the twin's leave-one-city-out results. "Matched" draws take 4 road-only cities and 3 with
sidewalk labels, the nearest to the holdout's mix (development has no trail labels).

| Percentile of the draws | 1st | 5th | 10th | 50th |
|---|---|---|---|---|
| macro precision (matched) | 0.849 | 0.866 | 0.876 | 0.923 |
| its 90% lower bound (matched) | 0.782 | 0.797 | 0.810 | 0.887 |
| macro recall (matched) | 0.840 | 0.859 | 0.871 | 0.913 |
| macro MCC (matched) | 0.704 | 0.729 | 0.745 | 0.800 |

So a model that generalises exactly as on development would show a 7-region macro precision
anywhere from about 0.87 to 0.96, and the region bootstrap's lower bound sits about 0.04 under
the point estimate. Any bar near 0.914 fails often by chance.

### The bar (APPROVED, Brad, 2026-12-11)

| Check | Bar |
|---|---|
| Macro precision over the 7 regions, point | **≥ 0.88** |
| Its one-sided 90% lower bound (region bootstrap) | **≥ 0.80** |
| Macro recall, point (guard) | **≥ 0.85** |
| Macro MCC, point (guard) | **≥ 0.72** |

Derivation: 0.88 is about the 10th percentile of type-matched 7-city development reads (0.876);
the bound's 0.80 is about the 5th percentile of those reads' own lower bound (0.797), an absolute
floor against a pass carried by a few strong regions while one collapses; the guards sit near
the 5th percentile of matched reads (recall 0.859, MCC 0.729).

### Considered, not chosen

| | Strict | Lenient |
|---|---|---|
| Macro precision, point | ≥ 0.90 | ≥ 0.865 |
| Its one-sided 90% lower bound | ≥ 0.85 | not required |
| Macro recall / MCC | ≥ 0.87 / ≥ 0.75 | ≥ 0.84 / ≥ 0.70 |
| Derivation | reference − 0.014; bound = non-inferiority at δ = 0.06 | 5th percentile of matched reads |

Share of simulated 7-city development reads each would pass (every city's precision lowered by
the shift, recall and MCC as on development; matched / any draws):

| Precision shift | Strict | **Approved** | Lenient |
|---|---|---|---|
| none (generalises as on development) | 0.60 / 0.53 | **0.85 / 0.80** | 0.94 / 0.91 |
| −2 pp | 0.49 / 0.41 | **0.71 / 0.65** | 0.84 / 0.80 |
| −4 pp | 0.29 / 0.22 | **0.53 / 0.45** | 0.69 / 0.62 |
| −6 pp | 0.05 / 0.06 | **0.30 / 0.24** | 0.48 / 0.40 |
| −8 pp | 0.00 / 0.00 | **0.05 / 0.06** | 0.24 / 0.19 |

**Why the middle option:** strict fails about 40% of reads of a model that is exactly as good as on
development: that's the 7-region sample, not the model, and a failed read can't be repeated.
Lenient passes about half the reads of a model whose precision is 6 pp worse (about 1.7 times
the wrong matches), the error the project cares most about. The approved bar fails 15% of the
time by chance and passes a 6-pp-worse model about 30% of the time. No bar separates a 2–4 pp
loss from chance with 7 regions; FEATURE_STUDY.md reached the same conclusion about power. These
pass rates assume the holdout's labels follow the development rubric; the rubric mismatch
(section 2) makes a guard failure more likely than the table shows.

### Decision table

| Result | Outcome |
|---|---|
| Primary passes and both guards pass | **Pass** |
| Primary passes, a guard fails | **Conditional:** Brad decides (likely cause to check first: the rubric mismatch, section 2) |
| Primary fails | **Fail** |

## 5. Reported but not gated

- Pooled metrics; per-region precision, wrong matches, recall, missed matches, MCC, no-match F1,
  Brier (calibrated) and ECE (all in the gated result); per-region values and the macro at raw
  score ≥ 0.5, for comparison with harness numbers.
- **Slices by type** (road, sidewalk, path/trail, bike): reportable only with ≥ 100 labels over
  ≥ 2 holdout regions, decided from the read's own counts; smaller slices are descriptive. Bike
  is Bogotá bike alone (27 labels, one region), so it is descriptive. **Trails have no
  development labels**, so Geneva hiking and Frisco trails are the first trail measurement.
- Seeds 43–46 of the twin, for seed spread.
- Any region with precision under 0.75 is named in the report (development has one: Hong Kong,
  0.585, 44 wrong matches out of 106 predicted). Not a gate.

## 6. After the read

- **Pass:** freeze v1.0: the engine model at this recipe and `FEATURE_VERSION` 2026-12-10.3,
  refit with `--ship` (holdout included, as `holdout.py` says: the current holdout ships after it
  is measured). If labels and training code are unchanged, that is the artifact shipped today
  (`spark_model.json` sha256 `843cab1c…`); otherwise reship first, with Brad. The tag and version
  bump are Brad's.
- **Fail or conditional:** no tuning, threshold, feature or calibration change is made from holdout
  results, and these labels are not read again for a gate. The holdout is spent either way.
  Brad decides between freezing v1.0 with the result documented as a known limit, or more
  development work, whose next gate needs a new untouched set (Sapporo and other new regions).
- The result JSON (`research/v1_gate_2026-12/holdout_read_result.json`) is committed as written,
  and the outcome goes to the decisions log and the model card. This file stays as approved.

## 7. Procedure and time limit

1. This file is merged as approved. `read_holdout.py` pins its git blob (`REGISTRATION_BLOB`).
2. Brad says when to read. Then, from the repository root of a clean checkout of `main`:
   `uv run --frozen python research/v1_gate_2026-12/read_holdout.py <commit of the merged registration>`.
   Before loading any holdout row it refuses unless:
   - it runs from the repository root, on or before 2026-12-31, with no tracked changes, and HEAD
     is `origin/main` just fetched;
   - no result exists (beside the script, at HEAD or on `origin/main`) and no start marker exists
     (kept in the clone's shared git directory, so every worktree of the clone sees it);
   - this file at that commit (an ancestor of HEAD and of `origin/main`) and in the working tree
     has the pinned blob;
   - `holdout.json` has the sha256 of section 2 and `holdout_keys.csv` the git blob of section 2,
     and `holdout.json` records the key list's sha256 and the regions of `HOLDOUT_REGIONS`;
   - `FEATURE_VERSION` is 2026-12-10.3;
   - the twin (built from development labels if it isn't on disk) has the `model.json` and
     calibration hashes of section 1.
3. It fits the descriptive seed-43–46 twins (development labels only), writes the start marker,
   and loads the holdout (`load_eval_frame` with `include_holdout=True`, the one allowlisted
   opt-in). Before scoring it refuses, and removes the marker, if the loader doesn't accept 918
   holdout rows, a frozen verdict differs from the stored one, or a row has physical values
   (impossible by construction: the loader blanks them).
4. It scores once. It writes the gated result (verdict, macro, bootstrap, per region, row counts,
   HEAD and the blobs of the read's own code) atomically, refusing to overwrite a result, and
   prints the verdict. Then it adds the descriptive items; an error there is recorded in the
   file, not raised. Once scoring has started the marker stays for good (after a crash and after
   a successful read alike), so there is no second read from this clone. It prints aggregates only, never a pair.
5. **Time limit:** if the read hasn't run by **2026-12-31** (the script refuses after that), or a
   conditional result hasn't been decided within 7 days of the read, Brad decides on the v1.0
   freeze without a further read.

## 8. Risks accepted with the approval

- **Rubric mismatch** (section 2): lowers measured recall and MCC; handled by the conditional
  outcome rather than by relabelling.
- **Trails are out of distribution:** two of the seven regions (Geneva hiking routes, Frisco
  trails) have trail labels, and development has none.
- **Seven regions are few** (the tables above). One region like Hong Kong moves the macro by
  about 0.05.
- **Contamination** (section 2): stage-0 aggregates and the reship split metrics that mixed in
  holdout rows.

## Appendix: development reference numbers

Twin recipe, calibrated probability ≥ 0.5, development labels only (4,057 labels, 20 cities,
8 continental regions). Full detail in `research/v1_gate_2026-12/dev_reference.json`.

**Macro over units, five seeds (mean [min–max]):**

| Scheme | Precision | False-positive rate | Recall | MCC | Match F1 | No-match F1 | Brier |
|---|---|---|---|---|---|---|---|
| Leave one city out (20) | 0.916 [0.914–0.917] | 0.097 | 0.910 [0.907–0.913] | 0.792 [0.788–0.795] | 0.908 | 0.868 | 0.068 |
| Leave one region out (8, `--scheme loro`) | 0.861 [0.855–0.871] | 0.128 | 0.875 [0.864–0.884] | 0.724 [0.717–0.727] | 0.859 | 0.843 | 0.094 |

Seed 42, pooled: city 178 wrong / 150 missed (precision 0.917, recall 0.929); region 211 wrong /
154 missed (precision 0.903, recall 0.928). The harness's own fitting
(`crosswalk eval --scheme loro --feature-set spark --seeds 5`: class weight balanced per fold, raw
scores averaged over seeds 0–4, no calibration) gives macro precision 0.874, recall 0.869, MCC
0.732 for loro (pooled 176 wrong / 172 missed) and 0.922 / 0.911 / 0.799 for locity.

**By type (seed 42, macro over units that have the type):**

| Type | Scheme | Units | Labels | Wrong / missed | Precision | Recall | MCC | No-match F1 | Brier |
|---|---|---|---|---|---|---|---|---|---|
| road | city | 18 | 3,021 | 128 / 109 | 0.915 | 0.911 | 0.794 | 0.869 | 0.068 |
| sidewalk | city | 5 | 953 | 32 / 40 | 0.927 | 0.878 | 0.793 | 0.884 | 0.066 |
| bike | city | 1 | 83 | 18 / 1 | 0.667 | 0.973 | 0.606 | 0.747 | 0.150 |
| road | region | 8 | 3,021 | 140 / 123 | 0.866 | 0.871 | 0.730 | 0.848 | 0.091 |
| sidewalk | region | 2 | 953 | 52 / 30 | 0.905 | 0.803 | 0.697 | 0.831 | 0.098 |
| bike | region | 1 | 83 | 19 / 1 | 0.655 | 0.973 | 0.589 | 0.730 | 0.166 |

Path/trail: no development labels. Bike is Boston alone, so it is not reportable either.

**Per city (seed 42, leave one city out):**

| City | Labels | Matches | Wrong | Missed | Precision | Recall | MCC |
|---|---|---|---|---|---|---|---|
| au_melbourne | 87 | 73 | 3 | 2 | 0.959 | 0.973 | 0.782 |
| au_sydney | 217 | 113 | 10 | 8 | 0.913 | 0.929 | 0.834 |
| br_sao_paulo | 93 | 27 | 6 | 10 | 0.739 | 0.630 | 0.567 |
| ca_toronto | 73 | 36 | 1 | 1 | 0.972 | 0.972 | 0.945 |
| fi_helsinki | 75 | 45 | 2 | 7 | 0.950 | 0.844 | 0.764 |
| gb_london | 191 | 51 | 3 | 1 | 0.943 | 0.980 | 0.947 |
| hk_hong_kong | 176 | 62 | 44 | 0 | 0.585 | 1.000 | 0.599 |
| in_mumbai | 159 | 98 | 8 | 12 | 0.915 | 0.878 | 0.738 |
| in_thrissur | 37 | 33 | 0 | 9 | 1.000 | 0.727 | 0.473 |
| ke_kisumu | 103 | 100 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| nl_amsterdam | 168 | 77 | 19 | 7 | 0.787 | 0.909 | 0.699 |
| sg_singapore | 216 | 138 | 6 | 30 | 0.947 | 0.783 | 0.679 |
| tn_tunis | 185 | 145 | 0 | 15 | 1.000 | 0.897 | 0.807 |
| us_austin | 91 | 65 | 2 | 4 | 0.968 | 0.938 | 0.843 |
| us_boston | 957 | 362 | 32 | 5 | 0.918 | 0.986 | 0.921 |
| us_fort_collins | 428 | 294 | 7 | 10 | 0.976 | 0.966 | 0.908 |
| us_helena | 181 | 64 | 0 | 0 | 1.000 | 1.000 | 1.000 |
| us_philadelphia | 307 | 151 | 19 | 18 | 0.875 | 0.881 | 0.759 |
| us_salt_lake_city | 182 | 87 | 11 | 3 | 0.884 | 0.966 | 0.850 |
| us_usfs_montana | 131 | 104 | 5 | 8 | 0.950 | 0.923 | 0.710 |

**Per region (seed 42, leave one region out):** Africa 1.000 precision / 0.882 recall, East Asia
0.585 / 1.000, Europe 0.851 / 0.925, North America 0.913 / 0.969, Oceania 0.930 / 0.930, South
America 0.727 / 0.593, South Asia 0.944 / 0.779, Southeast Asia 0.943 / 0.833.

OSM rows in the folds: leave-one-city-out drops the OSM areas of the held-out city's country
(`MLMatcher.train`'s rule for `exclude_datasets`, which covers every OSM area within 100 km of a
development city); leave-one-region-out drops the region's OSM areas, as the harness does. The
twin keeps all OSM rows: none is within 100 km of a holdout city (`MLMatcher.train` docstring).

**Not measured:** the production comparator (the platform's February 2026 28-feature model) isn't
in this repo in a form the harness can score, so it is left out.
