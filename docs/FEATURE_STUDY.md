# Feature study: from today's labels to a feature-prune recommendation

2026-12-06. Sub-plan of roadmap tasks 0.4 and 0.6, with minimal parts of 0.9, 1.7, 2.1 and 2.2 pulled forward.
- The first draft was reviewed by Astra (gpt-6-astra), and all eight of its points were adopted ("Changes from review").
- **Revision 2 (same day)** follows two findings: OSM-provenance positives are circular, and the migration's unique-correspondence check was too broad. It was reviewed by Astra again ("Changes from review, revision 2").
- It also uses a later finding: the July-era Overture release (2026-07-22.0) is still on disk on the maintainer's machine.

**Endpoint:** a results section added to this document, containing:
1. **An internally validated set-level result:** the recommended deployment set (F3) against today's 83 (F0), tested once on a frozen holdout of 7 regions, with descriptive end-to-end checks ([`research/feature_study_2026-12/holdout.json`](../research/feature_study_2026-12/holdout.json)).
   - F3 vs pair-local-only (F1) is reported on the holdout too, descriptively.
   - It is **not** a clean confirmation: those datasets were in the 2026-12 ablation that produced the hypotheses.
   - A true confirmation needs newly labelled, independent regions (about 15–20 geographic units, sized by power simulation). Brad deferred that on 2026-12-06.
   - The first such region was reserved: Sapporo (`jp_sapporo_roads`, added 2026-12-10), to be labelled blind as the Japanese region of the next holdout. It is not part of this study's frozen holdout. On 2026-12-12 Brad dropped the held-out region for a test set of map tiles within every dataset, and Sapporo joined development ([DEVELOPMENT.md](DEVELOPMENT.md), "Train and evaluate").
2. **A per-feature verdict for each of the 83 plus the revived graveyard features:** KEEP / MOVE / DROP / FIX / REVIVE / insufficient evidence to remove / mixed, each with its evidence.
   - Each verdict is labelled **exploratory** or **internally validated**. Only the pre-declared stage-4 claims can be internally validated.
   - MOVE is an architectural recommendation (the network stage should recover this value), not a deletion. It does not authorize removing an N feature before a network stage shows it recovers the value.
3. **A branch** with F3 trained and evaluated, ready for a reship decision. Reshipping F3 and platform hand-off H1 are Brad's calls. (The M2 reship is of F0, today's 83 features, after the input fixes; Brad approved that on 2026-12-06.)

**Principle (Brad's caution):** drop a feature only on positive evidence that it doesn't help, on the human-label development regions and every reportable slice, *after* its inputs are verified present and correct. If the evidence is inconclusive, keep it ("insufficient evidence to remove", which is not the same as demonstrated benefit), or MOVE it if it needs network context. Conclusions are scoped to models trained on human labels.

## Results and recommendation (2026-12-07)

**Keep the 83 features in production for now** (Brad, 2026-12-07). 16 of them can be left out together without a loss beyond the margins on roads; sidewalks are inconclusive. But leaving them out gains little, and the planned holdout read is too small to confirm it. No model from this study was scored on the holdout, so every result here is **exploratory**.

Files: [`research/feature_study_2026-12/`](../research/feature_study_2026-12/README.md). Δ is always reduced − full; brackets are 95% CIs.

**Per-feature verdicts** ([`features.csv`](../research/feature_study_2026-12/features.csv)):

| Verdict | Features | Meaning |
|---|---|---|
| KEEP | 1 | `class_similarity`: removing it is clearly worse in both schemes |
| insufficient evidence to remove | 82 | kept |
| DROP | 0 | no removal has a strong enough reason |
| REVIVE | 0 | no revived feature helps with a CI that excludes 0 ([`revived.csv`](../research/feature_study_2026-12/revived.csv)) |

- **16 of the 82 are redundant as a set:** the ones outside the 67-feature list (`in_67` is false). Two of them, `degree_match_score` and `has_parallel_sibling_ref`, were slightly better when removed on fresh seeds too. That is a weak reason: the tests aren't adjusted for 16 comparisons and use the same regions.
- `route_prefix_match` can't be tested here, because it's missing on every labelled pair.
- **MOVE isn't assigned.** The plan gives it to inconclusive network-context features, but the pair-local/network split was never recorded per feature. That has to come first in 0.6.

**How the screen went:**
- 60 features are individually non-inferior on removal in both the region and dataset schemes. Part of that is redundancy: 35 features fall into 10 duplicate groups.
- **Most "better when removed" results were noise.** The first screen shared one unlucky 5-seed F0 run. After rescoring against 35 F0 fits, 16 removals still looked better; on fresh seeds only 5 did, with tiny effects.
- A 5-seed run has a logloss SD of about 0.002 from training randomness alone, against a margin of 0.003. The set comparisons below use 20 seeds unless noted. The fresh-seed replication used 10, and the duplicate-group runs 5.

**The 67-feature set against 83.** It keeps one to three features from each of 8 duplicate groups. A 64-feature set, with exactly one from each, gives similar results.

| Check | Result |
|---|---|
| Development labels, all 20 regions (4,050), the plan's primary metric | ΔAUC +0.0029 [−0.0007, 0.0075], Δlogloss −0.0076 [−0.0146, −0.0015]: passes. Much of it comes from trails (138 pairs) |
| Sidewalks (957 pairs, 5 regions) | ΔAUC −0.0009 [−0.0054, 0.0036]: **inconclusive** at the −0.004 slice margin. Δlogloss passes |
| Road datasets (2,872) | ΔAUC +0.0005 [−0.0015, 0.0033], Δlogloss −0.0038 [−0.0084, 0.0008] |
| Road datasets, questionable labels removed or flipped (76 here, 133 overall) | F1 changes by 0.002 at most. AUC passes; logloss is inconclusive, with point estimates inside the margin |
| Stitched output, 12 road datasets, 204 curated labels (5 seeds) | edge F1 −0.0025 [−0.0093, 0.0054]: passes its rule (lower bound above −0.02). Exact match −0.015 [−0.030, 0.001]. Curated edges found 85.6% → 84.0% |
| OSM drift, 60 areas in 40 countries, 148 days | inside the margins for split/merge, geometry edits and new ways beside existing ones. Geometry edits are measurably worse: Δlogloss +0.0014 [0.0002, 0.0027], with no more errors |
| Audited new roads (55 redrawn, 89 not a match) | both find all 55; wrong accepts 6 (83) and 7 (67) |
| Bike (83 pairs, one region) | logloss +0.021; too small to judge |

- **The stitched loss is in Boston** (118 of the 204 labels): curated edges found 82.9% → 80.5%, against 90.2% for both sets in the other 11 datasets. It goes away with Boston's 0.96 prune off (89.2% and 89.1%). With it on, two of five 67-feature models sit exactly on the gate's 0.50 exact-match floor.
- Matched length, without one very large Hong Kong group: precision 0.896 → 0.889, recall 0.959 → 0.945.
- Survivors in each duplicate group were chosen on the same development labels, so these estimates are optimistic.
- The questionable labels account for much of the logloss gain, so the claim is "as good", not "better".

**Why the holdout wasn't read:**
- The margins are tight enough: a change the size of either goes with about 0.15 pp of F1, against the 0.5 pp ceiling.
- **Power is too low.** At those margins a 7-region read passes 56% of the time if the gain is as large as on development, and 3% if the sets are truly equal. The plan asks for 80%.
- The fallback F3fb equals F0, because nothing is revived, so its test is empty.
- The holdout is kept for a later model that also changes the training data.

**Deviations from the plan:**
- Two stage-0 descriptive checks read holdout labels in aggregate (an end-only-match count, and by-label summaries of the revived features). No model was fitted to or scored on them, and the numbers aren't used. Any later registration must disclose this.
- **The 67 set isn't the plan's F3.** It comes from keep-one choices within duplicate groups plus a cautious margin, not from backward elimination of DROP features. With no DROP and no REVIVE, the plan's F3 is F0.
- Every set used the shipped hyperparameters; there was no nested tuning per set.
- Revived features were only added to F0, by region, with 5 seeds, against the unlucky F0 run. That run favours additions, so "none helps" should hold.
- The re-id heading check ran after stage 1 had started. All six variants gave the shipped statuses.
- Helsinki's stitch run was cropped to 300 m around labels instead of 2 km, for memory.
- F1 and F2 weren't run in stage 3, and neither were the Spark parity check, the synthetic suite or the open full-vs-clip checks. They no longer affect this decision, but **0.6 (pair-local only) still needs F1**.
- `junction_angle_similarity` wasn't revived, because its code was never committed. The revived pool is 10 features.

**What would help more than pruning:**
- **Training data.** In a scratch test with the 67-feature set, 1,287 automatically labelled OSM-drift examples cut wrong accepts on new vehicle ways beside existing ones from 7.4% to 4.9% in unseen countries. They also lowered confidence on redrawn roads (54 of 55 found instead of 55), which met the harm rule written before scoring. One pair is 79% of that loss, but it remains without it. So it was put on hold for a larger, fresh audited set. **Update, same day:** tested with 83 features and adopted; see [`research/osm_drift_examples_2026-12`](../research/osm_drift_examples_2026-12/README.md).
- **Boston's confidence-drop prune (0.96)** was tuned on an older model. With models that never saw Boston labels, it leaves edge F1 unchanged (0.876 with, 0.875 without) and raises unmatched streets from 1.6% to 3.5%. **Update, same day:** it does cut wrong links, from 11.9% to 7.6% of links on labelled streets. Wrong matches matter more than lost ones (Brad), so it stays at 0.96.

**Open questions for Brad:**
- Does `match` include the next block of the same street, touching end to end with no overlap? 120 of 2,389 development match labels (5.0%) look like that.
- Re-verifying the parked labels, and labelling new regions for a true confirmation.
- Durable snapshot hosting.

## Progress

Milestones: M1 plan; M2a snapshots and the S0 reproduction check; M2 migration, input fixes and the S1 baseline; M3 stages 0–2; M4 the recommendation.

- **M1 (#497):** the plan.
- **M2a (#498), snapshots S0 and S1:**
  - Whole copies of about 3.4 GB each, local under `data/snapshots/`; their manifests are in `labels/snapshots/`.
  - **S0 reproduces the stored July features exactly on 5,413 of 5,532 pairs (97.8%).** The other 119 trace to the input state when the features were last written (2026-08-07), which can't be reconstructed. Code and dependency changes contribute nothing.
  - The reversal A/B's drift was its scratch backfill reading 2026-11-18. It wasn't backfill instability.
- **Determinism and extent bugs found on the way:**

  | Bug | Status |
  |---|---|
  | Backfill pair order followed the hash seed, so native target degree varied between runs (21 Tokyo pairs) | fixed in #498 |
  | Inferred-graph construction followed input row order (graphlet / clustering) | fixed in #500 |
  | The sibling search broke ties in STRtree order, which depends on extent | fixed in #499 |
  | `transverse_neighbor_fraction_*` (≤ 36 pairs), `crossing_angle_min_*` (≤ 7) and target degree (≤ 7) still differ between full and 500 m-clipped inputs | open; whole copies are the default |

- **S1 targets:** four target files in `data/raw` had been re-fetched without `crosswalk data reclassify`: Kisumu 100% `unknown`, Bogotá 10%, Amsterdam 12%, Berlin 5%. That's the likely source of the July class inconsistency below. S1 is built from a reclassified copy; S0 keeps the raw files, so it still reproduces July.
- **Migration to S1** (`crosswalk snapshot migrate`, mapping table `labels/migrations/S1.parquet`):
  - 5,578 stored pairs: **5,116 carry, 3 re-id, 459 park (8.2%)**. 263 carries are flagged near-parallel; 255 of them have a human or agent label (the other 8 are stored pairs with no label, which never reach training).
  - Parked by cause: ref missing 296 (mostly splits and merges, median successor coverage 1.0), ref geometry changed 125, target missing or changed 32, interval or orientation changed 6.
  - **Audit:** 628 labelled pairs, with strata hidden from the reviewers.

    | Stratum | Result |
    |---|---|
    | flagged near-parallel carries (all labelled ones, drawn from an earlier table) | 255 of 256 same feature and extent |
    | random carries | 309 of 309 (error ≤ about 1%, 95% one-sided) |
    | re-ids | 3 of 3 |
    | parked | 2 of 60 show an obvious single successor |

    - Adjudicated from rendered geometry, without model scores. The random-carry bound assumes independent pairs; correlated road examples weaken it.
    - Class changed on 19 of the audited carries (e.g. residential → tertiary), all on the same feature. No separate attribute-only stratum was drawn.
    - Under the final rules, all 255 labelled flagged carries were audited (the one miss is now parked).

    - The one miss was a 5 m junction stub that turned onto the cross street. It added the rule that a carry needs Hausdorff ≤ 25% of the stored length; that rule parks 3 stubs.
    - Label-quality notes (no verdicts changed) feed the label-noise sensitivity analysis: 21 questionable labels, mostly `match` on short connectors, and inconsistent Boston sidewalk-vs-road verdicts.
  - Human match labels park more often than no-match (9.0% vs 6.5%).
  - Mumbai is the hot spot (about a third parked).

## What we know going in
- **Backfill mixes inputs.** It uses stored geometry, but live ref geometry and attributes whenever the id still exists, plus live target attributes and live network context. So a label's features depend on whichever release is on disk. The reversal A/B's re-backfill ran against 2026-11-18, while the stored July features came from 2026-07-22. Together with the live inputs, that explains its drift: −0.004 AUC out of distribution, with no difference attributable to code or dependency changes. Step 3 (the S0 reproduction) checks this.
- **The stored label data can't recompute features on its own:**
  - 35% of rows lack the `*_lr` attributes (oneway, speed, road_flags, subclass, names along the line);
  - names are missing for 938 ref and 510 target rows;
  - no connector graph or neighbours are stored, only per-pair topology summaries (`ref_topology`, `target_topology`, `target_topo_sampled`).
- **Two releases are available:**
  - **2026-07-22.0**, local only, in `data/raw/`, fetched 2026-08-07. It's what the July-era features were computed from.
  - **2026-11-18.0**, public, in `data/`.
  - Raw target files date from 2026-01 to 2026-07.
- **Human labels carried forward against each release** (unchanged + attributes-only + geometry moved under 5 m):

  | Release | Carried | Moved over 5 m | Successors only | Nothing covers |
  |---|---|---|---|---|
  | 2026-07-22 | 95.3% | 1.3% | 3.1% | 0.4% |
  | 2026-11-18 | 92.0% | 2.2% | 4.9% | 0.6% |

  Labels were made over many months, so no single release matches all of them.
- **The July features are internally inconsistent.** `class_similarity` disagrees with the stored attributes on 9.9% of pairs: Kisumu is all NaN, and there are 46 large flips, possibly from target-id reuse.
- **Overture added footway subclasses** between the releases, a train/serve shift.
- **45 pair-local (P) features, 38 network-context (N).** The graph features need context up to 2 hops (graphlet two-hop counts and squares); crossing angle uses Overture neighbours within 30 m.
- **Graveyard:** the P revivals are cheap (length ratio, centroid distance, overlap ratio, oneway/speed, traffic tier, projection distance, cardinal mismatch). Two are N (junction-angle, alignment-at-intersection). Spectral embedding was never merged.
- **Ablation candidates** (human LODO, July features) are **hypotheses only**:
  - vertex_density, endpoint_connectivity, graphlet and heading_consistency are slightly harmful out of distribution;
  - names help only in-distribution;
  - crossing angle is more valuable out of distribution;
  - Boston bike needs the N features.

## Label decisions (delegated by Brad to the coordinating agent; made now)

**D1. A label is an observation; features are a function of (label, snapshot).**
- Label rows and their stored labeling-time geometry and attributes are history, and are never rewritten. Schema changes are additive only: new columns or side tables such as the mapping table.
- Training features come from one pinned snapshot, i.e. a release plus hashed target files, with no live inputs.

**D2. Two snapshots, with S1 as the training anchor.**
- **S0 = 2026-07-22 plus today's raw targets.** It reproduces the July pipeline: a snapshot-mode backfill on S0 must reproduce the stored July features, apart from the known fixes. This validates the new backfill path against the old one and confirms the drift explanation.
- **S1 = 2026-11-18 plus the same targets.** The training anchor, because it's current (serving sees the new subclasses) and public.
- **A cross-release stability signal:** on pairs carried unchanged in both snapshots, how much a feature moves between S0 and S1. This feeds stage 0 integrity.

**D3. Migration rules, ref side (per pair, with an explicit old→new mapping table kept):**
- **carry:** the same id, Hausdorff ≤ 5 m (and ≤ 25% of the stored length) and length within 10%.
  - *Changed 2026-12-06:* the unique-correspondence check (no other S1 segment within offset + 3 m over ≥ 50% of the length) only **flags** carries for the audit.
  - As first written, it would have parked 454 additional carries. The competitors were crosswalks crossing roads and sidewalks 3–4 m beside streets: distinct features, not switches. A carried id is its own identity evidence.
- **Interval and orientation:** the aligned interval and `is_reversed` must still agree, else re-verify.
- **re-id:** a single unambiguous successor (Hausdorff ≤ 2 m, length within 5%, no second candidate within 2× that distance). The unique-correspondence check applies here, with competitors limited to near-parallel ones (heading within 20°).
  - The 20° threshold was checked on 2026-12-06: 10°, 20° and 30°, with whole-segment headings and with local tangents modulo 180°, all give the same statuses.
- **park:** everything else. That covers geometry moved over 5 m, splits and merges, ambiguous cases and failed checks.
- Attribute-only changes carry, but they're **audited** (below), because a new subclass can change sidewalk or carriageway interpretation.

**Migration rules, target side:**
- Verify `target_id` identity by comparing stored target geometry against the raw feature under that id.
- On a mismatch, look the target up again by geometry. Reject ambiguous matches; if no match is found, park the pair.

**D4. Audit, and selective attrition.**
- **Migration audit:** rendered pairs reviewed by agents, with no paid runs and no model scores. As run: all labelled flagged carries, all re-ids, 300 random unflagged carries stratified by dataset × label (both signs), and 60 parked pairs; 628 in total. Results are in the Progress section.
- **Targeted parked sample:** 60 pairs weighted to the hot spots (Mumbai, Singapore footpaths, Nairobi, Lolo). The agent verdicts the ones it can, and the rest form the re-verify queue.
- **Retention report:** by verdict, dataset type, migration cause and a difficulty proxy (alignment coverage, offset).
- If retention is selective in a slice, the recommendations for that slice are scoped to the retained population and flagged.

**D5. Snapshot context artifacts.**
- **Dependency-complete clipping:** keep whole features intersecting a 500 m buffer around labelled pairs, plus the 3-hop closure on the connector graph, plus referenced connectors, on both the ref and target sides.
- **Stability test:** N features computed on the clip must equal those computed on the unclipped files for the S0 and S1 labels. If not, grow the clip until they do.
- Snapshot mode bypasses backfill's stored-topology override.
- Every artifact is hashed in a manifest: release, target sha256, clip parameters, transformation code version. Experimental feature definitions are hashed too.
- **Storage:** the measured size is about 300 MB of segments per snapshot at full columns (zstd), plus connectors and targets. Slimmed to the needed columns it's expected to be about 0.3–0.5 GB per snapshot.
  - Snapshots live locally under `data/snapshots/<id>/`, which is gitignored. Only the hashed manifest goes in git.
  - Durable hosting (LFS quota vs release assets vs a bucket) is a **decision for Brad**. Nothing is lost meanwhile, because the local copies persist.

**D6. Going forward.**
- New labels record their snapshot id. Feature-store rows are keyed by (FEATURE_VERSION, snapshot).
- Re-anchoring is a deliberate batch step with a migration report: when we want newer attributes, not on every release.
- Backfill's silent auto-fetch is removed.

**D7. Input fixes before judging** (each its own reviewed PR):
- **Routing:** a `FEATURE_VERSION` bump forces a refit and reship (`test_shipped_model.py`).
  - Fixes that only remove arbitrary order-dependence go to `main` with no bump: #498 backfill order, #500 graph order.
  - Fixes that shift a feature's distribution go to the **`study/feature-prune`** branch: #493 reversal, #499 sibling tie-break.
  - Brad later allowed bumps with refit and reship on `main` too, so the study branch is folded into `main` with one bump and an F0 refit/reship (the S1 baseline, M2).
- **Kisumu class NaN:** a data-prep gap (unreclassified targets), fixed in S1's target copy rather than in code.
- **`has_name_*`:** crosswalk already emits 0 when names are absent; the NaN is the platform's. That's a hand-off item.
- **`oneway_match` / `speed_limit_similarity`:** these are revived features, computed in the step-7 side-car from snapshot attributes.

## Populations

**H: human labels on S1.** The only population that produces verdicts.
- After migration, 5,003 human match/no-match labels are retained over 33 datasets. The 454 parked human labels (of 459 parked pairs) are reported separately (Brad: they stay parked for now).
- **Development:** 20 regions (24 datasets), 4,050 labels. A region is a city or a natural area; datasets that share one (Boston, Singapore, Fort Collins) are held out together.
- **Holdout:** 7 regions (9 datasets), 953 labels: Berlin, Tokyo, Bogotá, Seattle, Geneva, Frisco and Nairobi.
  - **Spent 2026-12-11.** It was read once for the v1.0 decision ([`V1_HOLDOUT_REGISTRATION.md`](V1_HOLDOUT_REGISTRATION.md)), not for this study's stage 4, and its datasets then rejoined development. `V1_READ_REGIONS` in `crosswalk.evaluation.holdout` keeps the list; `HOLDOUT_REGIONS` is empty until the next holdout, the reserved Sapporo, is promoted.
  - Frozen on 2026-12-06, before stage 1. The frozen rows are the key list [`holdout_keys.csv`](../research/feature_study_2026-12/holdout_keys.csv): all 1,011 human match/no-match labels in these datasets. `holdout.json` records its hash and the S1 manifest hash. The per-file hashes there are informational only, because backfill rewrites `labels/data`.
  - Of those, 954 were retained by the migration at the freeze; the audit's 25%-of-length carry rule parked one more, so 953 are read.
  - Holdout labels are never used for selection, tuning, calibration or screening. Stage 0 may read holdout features, never holdout labels.
  - Labels added later to these datasets are not part of the read, and never enter development.
  - **Reportable holdout slices are limited:** bike is Bogotá bike alone (27 labels, one region), so the holdout can't validate the Boston-bike N-feature question. Stage 4 claims cover only slices with ≥ 100 labels over ≥ 2 holdout regions.
- **Label noise:** the migration audit flagged about 21 questionable verdicts (mostly `match` on short connectors) and inconsistent Boston sidewalk-vs-road verdicts. Stage 3 reruns the key comparisons with the flagged labels removed, and with them flipped, as a sensitivity check.

**O: OSM-provenance pairs. Not used in stages 0–4** unless a specific diagnostic question arises, and never for verdicts.
- The pilot covered Munich, Portland and Lima, about 5×5 km each. Its scripts and notes are kept outside the repo.
- **`between` semantics:** it's a fraction of the segment's geodesic length, in digitisation direction (p99 0.005 m over 1,192 intervals).
- **OSM side:** version and geometry checks reject 0.8–5.1% of entries; with the dated Geofabrik 2026-11-01 extract, ≤ 0.16%. The release's real OSM cutoff is about 2026-11-01.
- **Positives are circular:** 99.7–99.99% are exact geometric copies of the Overture segment, and 98–99.7% have the same class.
  - So O can't judge geometry, class or name features.
  - Topology and segmentation are shared with Overture too, so it can't independently judge the N features either.
- **Consequences:** O is excluded from all verdicts, R2 (H + O training) is dropped, and conclusions are scoped to models trained on human labels.
- **Before any diagnostic use:**
  - An audit of 100 positives and 100 near or touching negatives per city, oversampling short segments, parallel sidewalks and crossings. It needs ≥ 95% precision with a two-sided 95% Wilson lower bound ≥ 90%. Easy and hard negatives are reported separately, and the unknowns are inspected for excluded hard matches.
  - **Partial pairs:** interval share = provenance-supported aligned length ÷ aligned length. It needs reference intervals set independently (provenance or manual), interval precision **and recall**, absolute supported metres and segment share, short / partial / M:N cases audited separately, and sensitivity at 0.5 / 0.8 / 0.95. It's audit metadata, never a serving feature.
- **O-hist** (pairs linked by the same OSM way ID in a years-old extract) is deferred. A pilot would only be worth it for a specific robustness question: 100 changed-geometry cases across three cities, split into unchanged, redigitised and physically changed roads, held to the same precision rule.

**S: synthetic.** A diagnostic, never a gate.
- Generated on S1 networks in the development regions.
- Perturbations (offset, vertex spacing, endpoint trims, splits, simplification) are fitted on **development H only**, preserving their joint dependencies.
- It also keeps fixed stress cases beyond the observed residuals: reversal, re-split, densify/simplify, small offsets, name abbreviation, parallel copies at 8–25 m.

## Study

**Pool:**
- the 83 current features;
- **revived P:** length_ratio, centroid_distance_m, overlap_ratio, oneway_match, speed_limit_similarity, same_traffic_tier/tier_incompatible, projection_distance_m, cardinal_direction_mismatch;
- **revived N:** alignment_at_intersection. (junction_angle_similarity was planned, but its code was never committed.)
- Computed as a side-car table keyed by (pair, snapshot), hashed.
- Deferred: the new pair-local crossing proxy (only if stage 3 shows that F1 loses the crossing value) and spectral embedding.

**Training:** development H only. Every candidate set gets the same nested, region-grouped tuning budget, and calibration is nested too.

**Aggregation:**
- **Primary:** macro over development regions of Δlogloss and ΔAUC. Δ is always reduced − full.
- **Secondary:** pooled.
- **Slices** (sidewalk, bike, hiking, road_poor) are reported only where n ≥ 100 pairs over ≥ 2 regions. Smaller slices are descriptive and limit any claim that covers them.
- **Seeds:** 5 for estimator stability. They don't add geographic sample size; CIs bootstrap regions, never pairs or seeds.

**Margins (δ):**
- ΔAUC −0.002 and Δlogloss +0.003 macro, 2× for reportable slices.
- **Operational justification, in stage 3, before stage 4:** δ is mapped to F1 at the fixed operating threshold and to matched-length precision/recall on the stitch gate. If δ allows more than 0.5 pp of operating-point F1 loss, it is tightened before the stage-4 registration.

**Stage 0: integrity (every feature):**
- NaN and coverage, separating genuinely absent from failed extraction, and spot-checking suspicious non-missing values;
- Spark parity;
- S0↔S1 stability;
- invariance response (S), plus the open extent-invariance items (`transverse_neighbor_fraction_*`, `crossing_angle_min_*`, target degree).

A feature that fails is FIXed and re-run. Invariance sensitivity triggers a FIX attempt. It becomes a DROP reason only if no fix works and the value comes from digitisation artefacts.

**Stage 1: screen, every feature and every group** (development H only):
- Drop-one for each of the 83 current features, add-one for the 10 revived ones, and drop-group for each of the 17 categories and the revived groups.
- Leave-one-region-out and leave-one-dataset-out.
- **Redundancy clusters** come from training-fold Spearman correlation **plus** mutual information **plus** missingness patterns, across categories.
  - Within a cluster, drop-one is uninformative, so the cluster gets a group drop and a "keep-best-one" variant.

**Stage 2: build sets.**
- **F1 = the pair-local subset of F0.** A reference that measures what the N features add; it is not a deployment candidate.
- **F2 = F1 + the revived P features.**
- **F3, the deployment candidate:** start from F0. Remove stage-1 DROP candidates by backward elimination (groups first, then single features, in order of evidence), re-checking each removal on the reduced set. Then add REVIVE features, tested as add-one against **both F0 and the reduced set**, plus the bundles they plausibly interact with (oneway+speed, the tier pair).
  - N features stay in F3 unless they are DROP. KEEP, MOVE and insufficient-evidence N features are all kept, so F3 is the set that would actually ship.
- **F3fb, the fallback:** F3 with every DROP restored (F0 plus REVIVE features). It's defined from F3 before the holdout is read, so it doesn't depend on any stage-4 result.

**Stage 3: development comparison.**
- F0, F1, F2, F3 and F3fb on development H, with slices, plus the label-noise sensitivity check.
- End-to-end stitch-gate checks for F0 vs F3: interval accuracy and matched-length P/R. Candidate recall is only measurable against independently enumerated correspondences, so it's reported where labels allow and marked otherwise.
- **Power:** simulate 7-region reads by resampling 7 development regions (matched to the holdout's types where possible) under the development Δ estimates. A claim is registered only if its estimated power is ≥ 80% under the full stage-4 procedure. The rest stay exploratory.
- Then the **stage-4 registration** is frozen before the holdout is opened, as a document committed with its hash: F3, F3fb, the hyperparameters, the claim families, α and the final δ.
  - The coordinating agent writes it under the rules below; Brad is notified at that point and can veto before the read.
  - The read script refuses to run unless the registration hash matches.

**Stage 4: internal validation on the frozen holdout (read once).**
- **Models:** each set is fit on all of development H with the registered hyperparameters and nested isotonic calibration. Probabilities are averaged over the 5 seeds.
- **Statistic:** per-region Δ on the 7 holdout regions, macro-averaged. The interval is a percentile bootstrap over regions, 10,000 resamples.
- **Non-inferiority of removal** (Δ = reduced − full): the lower AUC bound > −δ_AUC **and** the upper logloss bound < +δ_logloss, for the macro and for every reportable slice the claim covers (at 2δ).
- **Test levels:** each hypothesis gets a one-sided bootstrap p-value per metric and per covered slice. Its p-value is the largest of these, because all of them must pass. The multiplicity procedures below compare these p-values, so the bound tested at each step is the level-adjusted one. The one-sided 95% bounds are what gets reported, not what gets tested.
- With 7 units the inference is weak, and that is disclosed.

1. **Set level (the gate):** F3 vs F0 and F3fb vs F0, as a graphical procedure at total α = 0.05.
   - Each starts at α/2.
   - A passing F3fb passes its level to F3, as in Holm.
   - A passing F3 passes its level on to the claims. So the claims run at α only if both set-level tests pass, and at α/2 if only F3 passed.

   | Outcome | Recommendation |
   |---|---|
   | F3 passes | recommend F3; go to the claims at the level F3 passes on (α or α/2) |
   | only F3fb passes | recommend F3fb; no feature claims are validated |
   | neither passes | no set is validated; production stays on F0 and the F3 branch is exploratory |

2. **Claims** (≤ 10 in total, only if F3 passed). Three families, tested serially, each Holm at the level passed on from the gate; a family is tested only if **every** claim in the one before it passed:
   - **A, restored groups:** each dropped redundancy or interaction group G, as (F3) − (F3 + G). Selection: every dropped group of ≥ 2 features, at most 4, largest first.
   - **B, single DROPs:** (F3) − (F3 + f). Selection: N features first, then by serving or parity cost, filling the budget left after A and C.
   - **C, REVIVE:** superiority of the revived feature, as Δ = (F3 − f) − F3. It passes if the one-sided 95% upper AUC bound < 0 **and** the lower logloss bound > 0. Selection: every REVIVE feature, at most 3.
3. **A final set mixing passed and failed claims** lies between F3 and F3fb. It is not directly validated, and is labelled exploratory.
4. **Descriptive, not tested:** F3 vs F1 on the holdout, and the stitch-gate checks (interval accuracy, matched-length P/R) for the recommended set vs F0.

Parked pairs are reported descriptively. Development numbers are development evidence throughout.

**Verdicts:**
- **DROP:** non-inferior on removal on development H in every reportable slice, plus a positive reason: it improves something, it's a digitisation artefact with no working fix, or it has a parity or serving cost with no benefit. It's "internally validated" only if its stage-4 claim passes.
- **Non-inferior on removal with no positive reason:** insufficient evidence to remove (kept).
- **KEEP:** helps (CI excludes 0) with no harm beyond δ.
- **Insufficient evidence to remove:** anything inconclusive. It's kept, and recorded as such; for an N feature the verdict is MOVE.
- **MOVE:** an N feature that would otherwise be KEEP or inconclusive. The recommendation names its measured value as the target for the network stage. It stays in F3.
- **FIX:** fails integrity.
- **REVIVE:** a pair-local graveyard feature that's KEEP on F1/F3. A revived N feature that would be KEEP is MOVE.
- **Mixed** (helps beyond δ in one slice, hurts beyond δ in another): reported as such, kept by default, and the conflict goes to Brad's decision list.

## Sequence (each step its own PR under the agent PR workflow)
1. ✅ **Plan:** this document **(M1)**, ROADMAP 0.6 and the decisions log, plus AGENTS.md on delegated label migration.
2. ✅ **Snapshot mode** (#498): S0/S1, manifests, `backfill --snapshot`.
3. ✅ **S0 reproduction check** (97.8% exact) **(M2a)**.
4. **Migration to S1** (✅ #501, audited); input fixes (#493, #499, #500); then the FEATURE_VERSION bump, the S1 backfill, the F0 refit/reship and the H baseline **(M2)**.
5. ✅ **O pilot** (3 cities): finding: circular, so not used for verdicts. Revision 2 of this plan, with the holdout frozen.
6. **S suite** (calibrated on development H) and **side-car revived features**; harness: development/holdout split, macro-by-region, slices, label-noise sensitivity.
7. ✅ **Stages 0–2** **(M3)**, except Spark parity, the synthetic suite and the open clip checks. Results go to `research/feature_study_2026-12/`.
8. **Stage 3** (✅ 83 vs 67 features; F1 and F2 not run; stage 4 not run, see Results) plus the stitch-gate checks, δ justification and power simulation; then the **stage-4 registration**, then the **stage-4 read** **(M4)**.
9. ✅ **Recommendation** (Results, above): keep 83 for now, so there is no F3 branch.

Push notifications to Brad: M2 (S1 baseline), M3 (stages 0–2 done), the stage-4 registration, M4 (recommendation), and whenever blocked.

**Expected decisions for Brad at the end:**
- re-verifying the parked labels (human or paid panel);
- whether to label new independent regions for a true confirmation;
- durable snapshot hosting;
- reshipping F3 and the H1 timing;
- whether N features stay in the pairwise model until a network stage exists;
- **platform hand-offs found so far:**
  - the Spark port of the intersection-overlap features lacks #493's reversal fix;
  - the platform emits NaN for `has_name_*` when name columns are missing.

## Changes from review (Astra, 2026-12-06)

*Superseded by revision 2 where they conflict: R2, scaling O, the overlap cities, "pilot before scale" for O, and "confirmed" (now "internally validated").*
1. Migration validity:
   - unique-correspondence and interval/orientation checks;
   - mapping table;
   - ambiguous target recovery rejected;
   - audits stratified by type, including attributes-only and negatives.
2. O negatives:
   - the class-based rule was removed as circular;
   - negatives need other-way provenance plus geometric disjointness;
   - `between` semantics are verified;
   - minimal correspondence rules come first;
   - audits are per city, with intervals.
3. Fixed:
   - cross-population exclusion rules;
   - version **and** geometry match, with rejection rates;
   - the overlap cities as a controlled agreement study;
   - biases reported rather than "fixed".
4. Statistics:
   - per-feature verdicts are exploratory unless confirmed by the pre-declared stage-4 feature-level tests (Holm);
   - macro by geography is primary;
   - margins are justified;
   - minimum slice sizes;
   - R2 weights frozen;
   - nested tuning and calibration with equal budgets;
   - seeds are not treated as sample size.
5. Every feature is screened individually, as well as by group:
   - redundancy uses Spearman, MI and missingness across categories;
   - revived features are tested against F0 and the reduced set, with bundles;
   - the invariance-to-FIX/DROP contradiction is resolved.
6. Selective attrition:
   - retention report;
   - an early targeted parked audit, Mumbai first;
   - slice-scoped claims.
7. Snapshots:
   - dependency-complete clips with a stability test;
   - the topology override is bypassed;
   - hashes;
   - a measured storage budget, local with manifests in git, and hosting as a decision.
8. Faster path:
   - pilot before scale;
   - migration CLI polish and the crossing proxy deferred;
   - end-to-end checks on the final set;
   - MOVE is architectural only.

Also added (not from review): S0 as a reproduction check, and S0↔S1 feature stability.

## Changes from review, revision 2 (Astra, 2026-12-06)
1. **Confirmation:** the old H datasets aren't untouched, so stage 4 is **internal validation** on a frozen 7-region holdout. A true confirmation needs about 15–20 new independent regions (deferred by Brad).
2. **Stage 4 is a pre-registered hierarchy:**
   - the set-level gate, then ≤ 10 claims with Holm correction in a fixed gatekeeping order;
   - Δ = reduced − full, both metrics, every covered slice;
   - the bootstrap is over regions.
3. **Groups and fallback:** dropped groups are restored together. A fallback set (F3fb) is frozen before the read. "Kept by default" is recorded as insufficient evidence to remove.
4. **O:** dropped as a training population (R2) and kept as a diagnostic for **all** feature families, excluded from verdicts. Conclusions are scoped to H-trained models.
5. **Migration:**
   - same-id carries only *flag* near-parallel neighbours;
   - the uniqueness check gates re-ids, against near-parallel competitors;
   - the audit covered all labelled flagged carries, all re-ids and 300 random carries.
   - The 20° threshold was provisional here; the later check changed no status (D3).
6. **Partial-interval rule:** kept for O diagnostics only, with independent reference intervals, interval precision and recall, supported metres and segment share, sensitivity at 0.5 / 0.8 / 0.95, and audit by type.
7. **Any O interpretation needs an audit first:** 100 positives and 100 near negatives per city, with a Wilson lower bound ≥ 90%.
8. **O-hist:** deferred; a 100-case audited pilot only for a specific robustness question.
9. **S:** calibrated on development H only, with fixed stress cases kept. MOVE doesn't authorize removal before a network stage.

**Changed after internal review of revision 2:**
- F3fb is defined before the read.
- The gate has a decision table and passes its level on as a graphical procedure.
- The claim families have named passing rules and use bootstrap p-values with Holm.
- REVIVE claims have a superiority criterion.
- The claim selection rule and the approver are stated, and a power simulation sizes the claim list.
- F3 keeps the MOVE features.
- The holdout is frozen as a key list.

