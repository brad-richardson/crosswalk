# Feature study: from today's labels to a feature-prune recommendation

2026-12-06. Sub-plan of roadmap tasks 0.4 and 0.6, with minimal parts of 0.9, 1.7, 2.1 and 2.2 pulled forward.
- The first draft was reviewed by Astra (gpt-6-astra). This version adopts all eight of its points, as listed in "Changes from review" at the end.
- It also uses a later finding: the July-era Overture release (2026-07-22.0) is still on disk on the maintainer's machine.

**Endpoint:** a results section added to this document, containing:
1. **A confirmed set-level result:** the recommended feature set (F3) against today's 83 (F0) and pair-local-only (F1). It's confirmed on frozen held-out cities, with end-to-end checks.
2. **A per-feature verdict for each of the 83 plus the revived graveyard features:** KEEP / MOVE / DROP / FIX / REVIVE, each with its evidence.
   - Each verdict is labelled **exploratory** or **confirmed**. Only the pre-declared feature-level tests in stage 4 make a verdict "confirmed".
   - MOVE is an architectural recommendation (the network stage should recover this value), not a deletion.
3. **A branch** with F3 trained and evaluated, ready for a reship decision. Reshipping and platform hand-off H1 stay Brad's call.

**Principle (Brad's caution):** drop a feature only on positive evidence that it doesn't help, on every population and in both training regimes, *after* its inputs are verified present and correct. If the evidence is inconclusive, keep it, or MOVE it if it needs network context.

## Progress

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
  | The sibling search broke ties in STRtree order, which depends on extent | fixed in #499, study branch |
  | `transverse_neighbor_fraction_*` (≤ 36 pairs), `crossing_angle_min_*` (≤ 7) and target degree (≤ 7) still differ between full and 500 m-clipped inputs | open; whole copies are the default |

- **S1 targets:** four target files in `data/raw` had been re-fetched without `crosswalk data reclassify`: Kisumu 100% `unknown`, Bogotá 10%, Amsterdam 12%, Berlin 5%. That's the likely source of the July class inconsistency below. S1 is built from a reclassified copy; S0 keeps the raw files, so it still reproduces July.
- **Migration to S1** (`crosswalk snapshot migrate`, mapping table `labels/migrations/S1.parquet`):
  - 5,578 stored pairs: **5,116 carry, 3 re-id, 459 park (8.2%)**. 268 carries are flagged near-parallel for the audit.
  - Parked by cause: ref missing 296 (mostly splits and merges, median successor coverage 1.0), ref geometry changed 125, target missing or changed 32, interval or orientation changed 6.
  - **Audit:** 628 labelled pairs, with strata hidden from the reviewers.

    | Stratum | Result |
    |---|---|
    | flagged near-parallel carries | 255 of 256 same feature and extent |
    | random carries | 309 of 309 (error ≤ about 1%, 95% one-sided) |
    | re-ids | 3 of 3 |
    | parked | 2 of 60 show an obvious single successor |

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
  - As first written, it parked 454 carries. The competitors were crosswalks crossing roads and sidewalks 3–4 m beside streets: distinct features, not switches. A carried id is its own identity evidence.
- **Interval and orientation:** the aligned interval and `is_reversed` must still agree, else re-verify.
- **re-id:** a single unambiguous successor (Hausdorff ≤ 2 m, length within 5%, no second candidate within 2× that distance). The unique-correspondence check applies here, with competitors limited to near-parallel ones (heading within 20°).
- **park:** everything else. That covers geometry moved over 5 m, splits and merges, ambiguous cases and failed checks.
- Attribute-only changes carry, but they're **audited** (below), because a new subclass can change sidewalk or carriageway interpretation.

**Migration rules, target side:**
- Verify `target_id` identity by comparing stored target geometry against the raw feature under that id.
- On a mismatch, look the target up again by geometry. Reject ambiguous matches; if no match is found, park the pair.

**D4. Audit, and selective attrition.**
- **Migration audit:** the coordinating agent reviews rendered pairs itself, with no paid runs. It's stratified by migration type (carry, attributes-only, re-id), including **negatives**: 30 per type.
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
  - The study branch bumps `FEATURE_VERSION` and refits as needed (Brad: bumps are fine for iteration). It reaches `main` only with the reship decision.
- **Kisumu class NaN:** a data-prep gap (unreclassified targets), fixed in S1's target copy rather than in code.
- **`has_name_*`:** crosswalk already emits 0 when names are absent; the NaN is the platform's. That's a hand-off item.
- **`oneway_match` / `speed_limit_similarity`:** these are revived features, computed in the step-7 side-car from snapshot attributes.

## Populations

**H: human labels on S1**, plus the parked set reported separately. Primary for semantics.

**O: OSM-provenance pairs.**
- **Minimal correspondence rules first:** a written subset of roadmap 1.7, covering when a target way corresponds to a segment interval, dual carriageways, sidewalks vs streets, and M:N. O's label rules are derived from it.
- **`between` semantics are verified empirically before use:** whether it's a fraction of the Overture segment's length, measured in which metric, and in which orientation. Interval projection onto the candidate's alignment is defined explicitly.
- **OSM side:** Overture 2026-11-18 was built from planet 2026-11-07. Current Geofabrik extracts are kept only if the way version equals the `@v` **and** the way's geometry matches the Overture-side geometry implied by its provenance interval. Rejection rates are reported per city. Historical extracts are used only if mismatch rates are high.
- **Labels:**
  - **positive:** provenance links this way to this segment, and the provenance interval overlaps the aligned interval (the threshold is set from the correspondence rules and checked in the audit, not assumed to be 50%);
  - **negative:** the segment's provenance covers the aligned interval with *other* ways only, **and** the pair is geometrically disjoint by the rules. No class-based negatives (that would be circular with `class_similarity`);
  - **unknown:** everything else, never scored.
- **Bias:** version filtering favours stable roads, and provenance favours ID hits. Both biases are reported, and not "fixed" by stratification. Real ID misses (H5) are added if Brad can get a sample.
- **Pilot first:** 3 cities (one dense European, one US sidewalk-heavy, one Global South), audited:
  - 30 per label state **per city**, with Wilson intervals;
  - precision of 95% or more required (lower bound ≥ 90%), or the rules are revised.
  - Then scale to about 12 cities: 8 new and 4 overlapping with H. The overlap cities are a **controlled agreement study** between O and H, not training data.

**S: synthetic.** Generated from S1 networks in O's training cities; variants inherit their source city's partition.
- **Invariance diagnostics:** reversal, re-split, densify and simplify, small offsets, name abbreviation. They report how far each feature moves. Moving isn't wrong in itself; it's input to the FIX question.
- **Regime probes:** parallel copies at 8–25 m (no_match), and perturbed partial overlap.
- Not a gate.

**Cross-population exclusion (fixed before any R2 run):**
- holding out an H region excludes O examples from that region and any shared source geometry;
- holding out an O city excludes H labels there;
- the overlap cities are never in R2 training;
- the 3 untouched O test cities are chosen and frozen before stage 1, from regions where H has no labels.

## Study

**Pool:**
- the 83 current features;
- **revived P:** length_ratio, centroid_distance_m, overlap_ratio, oneway_match, speed_limit_similarity, same_traffic_tier/tier_incompatible, projection_distance_m, cardinal_direction_mismatch;
- **revived N:** junction_angle_similarity, alignment_at_intersection.
- Computed as a side-car table keyed by (pair, snapshot), hashed, with no FEATURE_VERSION churn.
- Deferred: the new pair-local crossing proxy (only if stage 3 shows that F1 loses the crossing value) and spectral embedding.

**Regimes:**
- **R1:** H only.
- **R2:** H plus O training cities, with O's weight **frozen before the runs**. It's chosen once on a fold-internal criterion, then fixed.
- Both use the same nested, geography-grouped tuning budget for every candidate set. Calibration is nested too.

**Aggregation:**
- **Primary:** macro over geographic units (regions for H, cities for O) of Δlogloss and ΔAUC.
- **Secondary:** pooled.
- **Slices** (sidewalk, bike, hiking, road_poor) are reported only where n ≥ 100 pairs over ≥ 2 datasets. Smaller slices are descriptive.
- **Seeds:** 5 for estimator stability. They don't add geographic sample size, and the CIs bootstrap geographic units.

**Margins (δ, justified):**
- ΔAUC −0.002 and Δlogloss +0.003 macro. That's about 1/10 of the LODO gap (ΔAUC −0.021, Δlogloss about +0.03). It's comparable to the smallest category effects the ablation could resolve (ΔAUC ±0.0015–0.005 with CIs), so smaller effects can't be told apart from noise on this data.
- 2× for reportable slices.
- **Operational check:** F1 at a fixed operating threshold, and matched-length precision/recall on the stitch gate for F3 only.

**Stage 0: integrity (every feature):**
- NaN and coverage, separating genuinely absent from failed extraction, and spot-checking suspicious non-missing values;
- Spark parity;
- S0↔S1 stability;
- invariance response;
- H↔O distribution shift.

A feature that fails is FIXed and re-run. Invariance sensitivity triggers a FIX attempt (e.g. normalise for digitisation). It becomes a DROP reason only if no fix works and the value comes from digitisation artefacts.

**Stage 1: screen, every feature and every group.**
- Drop-one for each of the 83 current and 11 revived features (the traffic-tier pair counts as two), and drop-group for each of the 17 categories and the revived groups.
- R1 and R2; H-loro, H-lodo, O by city, O-hard.
- Redundancy clusters come from training-fold Spearman correlation **plus** mutual information **plus** missingness patterns, across categories. Within a cluster, drop-one is uninformative, so the cluster gets a group drop and a "keep-best-one" variant.

**Stage 2: build sets.**
- **F1 = pair-local**, then backward elimination of stage-1 DROP candidates in order of evidence, re-checking each removal on the reduced set.
- Revived features are tested as add-one against **both F0 and the reduced set**, plus the bundles they plausibly interact with (oneway+speed, the tier pair).
- The result is F3.

**Stage 3: development comparison.** F0, F1, F2 (F1 + revived) and F3, across all populations and regimes. This gives the end-to-end checks on the stitch gate for F0 vs F3: candidate recall, interval accuracy, matched-length P/R.

**Stage 4: confirmation (pre-declared before stage 1; read once):** on the untouched O test cities. Re-verified parked pairs are added as a secondary set only if at least 200 exist by then; otherwise they are reported descriptively.
- (a) F3 vs F0 and F3 vs F1, set-level non-inferiority by the δ rule;
- (b) feature-level tests for every claim, with Holm correction across them: F3 + feature vs F3 for each DROP, and F3 vs F3 − feature for each REVIVE.

A claim that fails (b) is reported as exploratory, and is KEEP by default. H-loro numbers are development evidence throughout.

**Verdicts:**
- **DROP:** non-inferior on removal everywhere in both regimes, plus a positive reason: it improves something, it's a digitisation artefact with no working fix, or it has a parity or serving cost with no benefit.
- **KEEP:** helps anywhere (CI excludes 0) with no harm beyond δ.
- **MOVE:** an N feature that would otherwise be KEEP. The recommendation names its measured value as the target for the network stage.
- **FIX:** fails integrity.
- **REVIVE:** a pair-local graveyard feature that's KEEP on F1/F3. A revived N feature that would be KEEP is MOVE.
- **Mixed** (helps beyond δ in one population or slice, hurts beyond δ in another): reported as such, and KEEP by default; the conflict goes to Brad's decision list.
- **Inconclusive:** KEEP (P) or MOVE (N).

## Sequence (each step its own PR under the agent PR workflow; pilot before scale)
1. ✅ **Plan:** this document **(M1)**, ROADMAP 0.6 and the decisions log, plus AGENTS.md on delegated label migration.
2. **Snapshot mode:** build S0 and S1 locally, with dependency-complete clips and manifests. `backfill --snapshot` with no live inputs, no auto-fetch and no topology override. Tests: two `data/` dirs give identical output; clip vs unclipped stability.
3. **S0 reproduction check:** S0 against the stored July features. Every differing pair is explained. **(M2a)**
4. **Migration to S1:** carry, re-id and park rules, the mapping table, the target-id check, the audits and the retention report. Input fixes (D7) and #493 land here; then backfill on S1 and the H baseline. **(M2)**
5. **Minimal correspondence rules,** and the O pilot (3 cities) with its audit. **(M3a)**
6. **Scale O;** freeze the test cities and exclusions. S suite. **(M3)**
7. **Side-car revived features;** harness extension: populations, regimes, exclusion, macro-by-geography, slices.
8. **Stages 0–2.** Results go to `research/feature_study_2026-12/`.
9. **Stage 3** plus the stitch-gate checks, then the **stage 4 read.** **(M4)**
10. **Recommendation** (results section here), and the F3 branch ready for a reship decision.

Push notifications to Brad: M1 (plan merged), M2a/M2 (snapshots and migration), M3a/M3 (O pilot audit, populations ready), M4 (recommendation), and whenever blocked.

**Expected decisions for Brad at the end:**
- re-verifying the remaining parked labels (human or paid panel);
- durable snapshot hosting;
- reshipping F3 and the H1 timing;
- whether N features stay in the pairwise model until a network stage exists;
- whether O becomes phase-2 training data.
- **platform hand-offs found so far:**
  - the Spark port of the intersection-overlap features lacks #493's reversal fix;
  - the platform emits NaN for `has_name_*` when name columns are missing.

## Changes from review (Astra, 2026-12-06)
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
