# Research Graveyard

Features that were implemented, tested, and removed or parked due to insufficient contribution to model performance.

---

## Length Ratio (Removed 2026-02-15)

### What It Was
A geometric feature computing the ratio of full segment lengths:
- `length_ratio` — `min(full_len_a, full_len_b) / max(full_len_a, full_len_b)` (0-1 scale)

Part of the "Geometric" feature group. Deliberately used **full** segment geometries (not aligned sublines), since the aligned ratio is always ~1.0.

### Why Removed
- **Segmentation artifact**: Full segment length is an arbitrary data decision. A 50m local road overlapping a 500m Overture segment gives length_ratio=0.1, penalizing a perfectly valid match. The project's design principle is that segmentation should never affect matching quality.
- **Subsumed by coverage features**: `ref_coverage`, `target_coverage`, `min_coverage`, and `coverage_ratio` capture the alignment relationship without encoding absolute segment lengths. Coverage is the #1 most important feature category by ablation (-1.72% F1).
- **Zero impact**: Ablation showed no F1 degradation when excluded. Not in permutation importance top 14.

### Ablation Results (Feb 2026)
| Config | CV F1 | Accuracy |
|--------|-------|----------|
| Baseline (74 features) | 0.917 +/- 0.007 | 90.0% |
| Excluding length_ratio + centroid_distance_m (72 features) | 0.918 +/- 0.006 | 90.1% |

---

## Centroid Distance (Removed 2026-02-15)

### What It Was
A geometric feature computing the distance between segment centroids:
- `centroid_distance_m` — `shapely.distance(centroid(line_a), centroid(line_b))` (meters)

Part of the "Geometric" feature group. Computed on aligned subline geometries.

Also used in `_validate_training_pairs()` to filter corrupted training pairs (>500m threshold). This check was removed; the Hausdorff distance check (>1000m) provides equivalent coverage.

### Why Removed
- **Redundant**: Single-point summary that's fully captured by richer features: hausdorff distance (3 variants), buffer_iou (2 variants), lateral_offset (3 variants), and edge_distance_rmse.
- **Low importance**: Not in permutation importance top 14 (below +0.11% F1 drop). Falls in the "geometric" category which showed only -0.25% F1 as a group (redundant classification).
- **Zero impact**: See ablation results above (jointly removed with length_ratio).

---

## Alignment at Intersection (Removed 2026-02-12)

### What It Was
A binary feature indicating whether both alignment boundary endpoints fall at intersection nodes on the reference side:
- `alignment_at_intersection` - 1.0 if both boundaries have degree > 2, else 0.0

Part of the "Intersection Overlap" feature group (alongside `post_node_continuation_m` and `endpoint_heading_divergence` which were kept).

### Implementation
1. Used `compute_aligned_topology_at_position()` to get degree at `overture_start_frac` and `overture_end_frac`
2. If both degrees > 2, returned 1.0; else 0.0
3. Only used ref-side topology (Overture connectors)

### Ablation Results
| Feature | Importance Rank | Importance Score |
|---------|-----------------|------------------|
| `alignment_at_intersection` (pre-audit) | 75/75 (dead last) | 0.00% |
| `alignment_at_intersection` (post-audit) | 59/75 | 0.70% |

After correcting 46 mislabeled training pairs (identified via `post_node_continuation_m` audit), importance rose from zero to 0.70%, but still well below the upper 2/3 threshold (0.78%).

### Why Removed
- **Binary design limits discriminative power**: 0/1 value can't capture gradient of intersection overlap severity
- **Confounded by roundabouts**: Roundabout segments legitimately have high-degree nodes at both boundaries, causing false positives in the audit (most flagged pairs were correct matches)
- **Signal already captured**: The combination of low `post_node_continuation_m` + high `endpoint_heading_divergence` captures the same pattern continuously
- **No F1 impact**: Dropping the feature changed CV F1 from 0.909 to 0.907 (within noise)

### Lessons Learned
1. Binary features struggle when the underlying pattern has a continuous distribution
2. Topology-dependent features are sensitive to segmentation differences between datasets
3. Feature importance can improve dramatically with label quality (0% → 0.7% after fixing 46 mislabels), but binary design puts a ceiling on it

---

## Junction Angle Similarity (Removed 2026-02-03)

**Commit:** `81c0d55`

### What It Was
Three features comparing the geometric pattern of junctions (inter-edge angles) at segment endpoints:
- `junction_angle_similarity_from` - Similarity at 'from' endpoint
- `junction_angle_similarity_to` - Similarity at 'to' endpoint
- `junction_angle_similarity_avg` - Average of from and to

### Implementation
1. At each endpoint node, computed bearing to each neighboring node
2. Sorted bearings and computed angles between consecutive edges (junction signature)
3. Compared signatures using:
   - Direct element-wise comparison for same-degree junctions
   - Histogram comparison (30° bins) for different degrees
4. Tried both forward/reverse orientations, picked best match

### Ablation Results
| Feature | F1 Delta | Classification |
|---------|----------|----------------|
| `junction_angle_similarity_from` | -0.00001% | redundant (noise-level) |
| `junction_angle_similarity_to` | -0.00001% | redundant (noise-level) |
| `junction_angle_similarity_avg` | -0.00001% | redundant (noise-level) |

### Why Removed
- **Negligible contribution**: F1 delta was essentially zero (within measurement noise)
- **Moderate computation cost**: Required graph traversal at each endpoint, bearing calculations, angle sorting
- **Poor ROI**: The complexity didn't justify the ~0% improvement
- **Existing coverage**: Existing topology features (`degree_match_score`, `degree_signature_similarity`) already capture junction complexity at lower cost

### Lessons Learned
1. Degree-based features may already capture junction patterns sufficiently
2. Angle-based features add geometric precision but at computation cost
3. In urban networks with regular grids, junction angles are often similar (90°) making comparison less discriminative

---

## One-Way Direction & Speed Limit Features (Parked 2026-02-03)

**Branch:** `feature/oneway-speed-limit`

### What They Were
Two features leveraging Overture's road property data:
- `oneway_match` - Compatibility score for one-way direction (0.0-1.0)
- `speed_limit_similarity` - Ratio-based similarity for speed limits (0.0-1.0)

### Implementation

**One-Way Direction:**
- Parsed from Overture `access.forward`/`access.backward` fields
- Values: "forward", "backward", "both", "none"
- Scoring: same direction = 1.0, opposite = 0.1, one bidirectional = 0.5, missing = 0.5

**Speed Limit:**
- Parsed from Overture `speed_limits` array
- Normalized to km/h internally (mph converted via `* 1.60934`)
- Similarity: `min(ref, target) / max(ref, target)`

Both used linear referencing pattern for alignment-aware extraction.

### Ablation Results
| Feature | F1 Delta | Classification |
|---------|----------|----------------|
| `oneway_match` | +0.12% (when removed) | NOISE |
| `speed_limit_similarity` | +0.12% (when removed) | NOISE |

**Note:** Positive delta means removing the feature *improves* F1 score.

### Why Parked
- **Net negative impact**: Both features hurt model performance when included
- **Hypothesis**: Overture represents divided roads as centerlines while many target datasets split them into separate carriageways. This causes:
  - One-way mismatches (Overture "both" vs target "forward"/"backward")
  - Speed limit discrepancies (different limits per direction)
- **Data still fetched**: `oneway_lr` and `speed_limit_kph_lr` columns remain in parquet for future experimentation

### Revisit Conditions
- When target datasets consistently use centerline representation
- When separate matching mode exists for divided/undivided roads
- After implementing road representation detection (centerline vs split carriageways)

### Lessons Learned
1. Road representation differences (centerline vs carriageway) can make semantically-correct features harmful
2. Features need to account for dataset representation differences, not just attribute values
3. Keeping data fetch separate from feature usage allows easy re-enabling without re-fetching

---

## Spectral Embedding Similarity (Parked 2026-01-27)

**Branch:** `feature/spectral-embeddings` (commit `0628bde`, never merged)

### What It Was
A single feature using Laplacian eigenvector embeddings to capture global network structure:
- `spectral_embedding_similarity`

### Implementation
1. Computed normalized graph Laplacian for ref and target networks
2. Extracted 32 smallest non-trivial eigenvectors using `scipy.sparse.linalg.eigsh`
3. Used algebraic trick (eigsh on A_norm with `which='LM'`) for ~14x speedup over naive approach
4. Compared embedding vectors between matched endpoints

### Ablation Results
| Feature | Importance Rank | Importance Score |
|---------|-----------------|------------------|
| `spectral_embedding_similarity` | #43/57 | 0.0045 |

### Why Parked
- **Low importance**: Ranked near bottom of feature importance
- **High computation cost**: Eigenvector decomposition is expensive, even with optimizations
- **Marginal benefit**: Global network structure less useful than local topology for segment matching

### Lessons Learned
1. Local topology features (graphlets, degree signatures) outperform global embeddings for segment-level matching
2. Spectral methods may be more useful for graph-level tasks (entire network comparison) rather than element-level matching
3. The 14x speedup wasn't enough to justify the still-expensive computation for minimal gain

---

## Zero-Importance Features (Removed 2026-01-25)

**Commit:** `890c34b`

### What They Were
Five features removed after showing zero or near-zero importance in model evaluation:
- `projection_distance_m` - Distance along projection axis
- `cardinal_direction_mismatch` - 1.0 if N/S or E/W conflict in street names
- `length_bin_ref` - Categorical length bin for reference segment
- `length_bin_target` - Categorical length bin for target segment
- `length_bin_match` - Whether length bins match

### Why Removed
- **Zero feature importance**: XGBoost assigned effectively zero importance to all five features
- **Redundancy**: `projection_distance_m` redundant with other distance metrics; length bins redundant with continuous `length_ratio`
- **Rare signal**: `cardinal_direction_mismatch` rarely triggered (most streets don't have cardinal prefixes)

### Lessons Learned
1. Categorical binning of continuous features (length bins) often loses information vs. keeping the continuous version
2. Features based on rare string patterns (cardinal directions) may not have enough signal
3. Multiple distance metrics can be redundant - keep the most discriminative ones

---

## Traffic Tier Features (Removed 2026-01-31)

**Commit:** `3886dcd`

### What They Were
Two features for comparing road classification compatibility:
- `same_traffic_tier` - 1.0 if same tier (vehicle/pedestrian/cycling), 0.0 otherwise, 0.5 if unknown
- `tier_incompatible` - 1.0 if vehicle↔pedestrian mismatch, 0.0 otherwise

### Implementation
Road classes grouped into tiers:
- **Vehicle**: motorway, trunk, primary, secondary, tertiary, residential, service, unclassified
- **Pedestrian**: footway, path, pedestrian, steps
- **Cycling**: cycleway

### Why Removed
- **Backfill required**: Features weren't in existing labels, would need full backfill
- **Uncertain value**: `class_similarity` already captures class relationships
- **Deferred**: Functions kept in `semantic.py` for potential future use

### Status
Parked in TODO.md - may revisit if class_similarity proves insufficient for cross-tier matching scenarios.

---

## Overlap Ratio (Removed 2026-01-23)

**Commit:** `fe4540d`

### What It Was
- `overlap_ratio` - Ratio of geometric overlap between candidate segments

### Why Removed
- **Always 1.0**: Due to blocking/candidate generation, all candidates already have significant geometric overlap
- **No discriminative power**: Feature had zero variance in practice

### Lessons Learned
1. Features derived from blocking criteria are often useless - the blocking already filtered for them
2. Always check feature variance before adding to model

---

## Structure-Aware Score Propagation (Parked 2026-07-03)

**Commit/Branch:** `experiment/score-propagation`

#### What It Was
A post-scoring, pre-optimizer step that adjusts per-pair confidences using network
topology: **boost** a pair when a topologically-consistent neighbor (same physical
corner, different segments on both sides) is a confident match, **dampen** a pair when
a non-adjacent competitor (same target/ref, different road) is confident. Bounded,
damped iteration in logit space. Gated behind `enable_score_propagation` (default off).

#### Why Parked
- **Net neutral-to-negative on two datasets.** Boston streets: −1 false-positive
  target (target F1 +0.0018) but pair F1 0.9746→0.9708 and stitch F1 0.9531→0.9429.
  Seattle sidewalks: target F1 0.8750→0.8627, pair F1 0.7919→0.7832. **No knob setting
  (rounds 1–3, boost-only, low-beta, gentle) beat the flag-off baseline on the
  composite.**
- **No headroom against a calibrated scorer.** The combined XGBoost model is already
  ~0.99 pair-F1 on Boston; an unsupervised structural prior can only add noise. Where
  there is headroom (sidewalks), the geometric dampen term is miscalibrated — many
  "competing" parallel pairs (dual carriageways, both-side sidewalks) are both correct,
  so dampening destroys true recall.

#### Lessons Learned
1. Label-free structural priors need real headroom; they don't help a scorer already at
   0.99 F1 and actively hurt when the "competition" signal isn't validated against labels.
2. A geometric competitor is not a wrong match — parallel real roads/sidewalks compete
   geometrically but are both true. Dampening needs learned/validated edge potentials.
3. Kept flag-gated-off for a while (clean, 1.7 s on 199K pairs, byte-identical when
   off) as a revisitable dead-end. Full record: `research/score_propagation_experiment.md`.

#### Code Removed (2026-12)
The module (`matching/score_propagation.py`), its `enable_score_propagation` /
`score_propagation_*` settings, the runner hook and its tests were deleted. The last
commit that has them is `a16b798f`; recover with
`git show a16b798f:src/crosswalk/matching/score_propagation.py` (tests:
`tests/unit/test_score_propagation.py`). `research/ablate.py` imports the module and
no longer runs without it.

---

## LLM Decision Model (jev) for Pairs and Stitch Groups (Rejected 2026-09-21)

**Write-up:** [`research/jev_decision_model_trial_2026-09-21.md`](../research/jev_decision_model_trial_2026-09-21.md)

#### What It Was
TypeSafe's `jev-1.13` "System One" decision model (via OpenRouter's alpha decisions endpoint), tried as (a) a zero-shot pair matcher, (b) extra features or pseudo-labels for XGBoost, and (c) a joint resolver for M:N stitch groups. 5,457 pair calls and 638 stitch-group calls cost $0.47.

#### Results
| Surface | jev | Baseline |
|---|---|---|
| Pair AUC (zero-shot) | 0.80 | XGBoost OOF 0.97 |
| XGBoost + 4 jev features, F1 | 0.9255 | 0.9270 without |
| Stitch edge-F1 / exact-group (informed) | 0.904 / 0.52 | optimizer 0.943 / 0.78 |

#### Why Rejected
- Far below the existing models on both surfaces. As a feature it adds nothing, since its signal comes from the same evidence XGBoost already has.
- Pseudo-labels hurt XGBoost under simulated label scarcity.

#### Lessons Learned
- The trial's stitch baseline exposed a real resolver defect, an inverted `scale_pos_weight` (see `research/resolver_gap_diagnosis_2026-09-21.md`, carried into roadmap 3.3).

---

## Ten removed features, retested (2026-12-07)

The feature study added these back to the 83-feature model, one at a time and in bundles, on 20 development regions: `length_ratio`, `centroid_distance_m`, `overlap_ratio`, `oneway_match`, `speed_limit_similarity`, `same_traffic_tier`, `tier_incompatible`, `projection_distance_m`, `cardinal_direction_mismatch`, `alignment_at_intersection`.

**None helps with a CI that excludes 0**, alone or together. The traffic-tier pair has the best point estimate (AUC +0.0017, logloss −0.003). Numbers: [`revived.csv`](../research/feature_study_2026-12/revived.csv); limits: [`FEATURE_STUDY.md`](FEATURE_STUDY.md#results-and-recommendation-2026-12-07).

---

## Template for Future Entries

### Feature Name (Removed/Parked YYYY-MM-DD)

**Commit/Branch:** `hash` or `branch-name`

#### What It Was
Brief description of the feature(s).

#### Implementation
How it was computed.

#### Ablation Results
| Feature | F1 Delta / Importance | Classification |
|---------|----------------------|----------------|
| `feature_name` | X.XX% | classification |

#### Why Removed
- Reason 1
- Reason 2

#### Lessons Learned
- Insight 1
- Insight 2
