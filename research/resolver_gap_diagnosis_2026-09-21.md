# Why the Learned Resolver Trails the Heuristic Optimizer

**Date:** 2026-09-21
**Context:** Fell out of [jev_decision_model_trial_2026-09-21.md](jev_decision_model_trial_2026-09-21.md),
which needed a stitch-level baseline and found the learned resolver scoring *below*
the heuristic it was meant to improve on.
**Scripts:** `jev_decision_model_trial_2026-09-21/resolver_dive.py`, `resolver_dive2.py`
**Headline:** Two changes — one of them a one-line weighting fix — take the resolver
from **0.9074 → 0.9490** edge-F1 and past the heuristic optimizer (0.9429), on the
existing 319 labeled groups, with **no new ground truth**.

## The gap

Scored as an edge *selector* against `labels/stitching/` (319 groups, 1,813 edges,
24 datasets, out-of-fold grouped by `group_id`):

| Model | P | R | edge-F1 | exact-group |
|---|---|---|---|---|
| optimizer heuristic | 0.9107 | **0.9774** | **0.9429** | **0.781** |
| learned resolver (as shipped) | **0.9363** | 0.8802 | 0.9074 | 0.683 |

Note the shape: the resolver is *more precise* but much less complete. It is
systematically under-predicting `keep`. That is the tell.

(In production the resolver is not the selector — it is wired only as a
confidence-drop prune behind the `resolver_prune_enabled` /
`resolver_prune_overrides` allowlist. So this is a measurement of unrealised
potential, not of a live regression.)

## H1 — `scale_pos_weight` is inverted for this data. Confirmed.

Stitch edges are **82.9% keep**. Positives dominate. But `evaluate._make_model`
applies the standard rare-positive formula:

```python
spw = (n_neg / n_pos) if n_pos else 1.0   # 310/1503 = 0.206
```

`scale_pos_weight = 0.206` down-weights the *majority* KEEP class by ~5×, which is
exactly backwards here and directly explains the precision/recall shape above. The
formula is right for the pairwise matcher (where negatives dominate); it was carried
into a surface with the opposite balance.

Setting `spw=1` and changing nothing else:

| variant | P | R | F1@0.5 | best F1 | @thr |
|---|---|---|---|---|---|
| resolver, shipped spw | 0.936 | 0.880 | 0.9074 | 0.9328 | 0.23 |
| **resolver, spw=1** | 0.900 | 0.967 | **0.9320** | 0.9323 | 0.54 |

**+0.025 edge-F1 for a one-line change.** It also relocates the optimal threshold
from 0.23 back to ~0.5, so the shipped 0.5 cut becomes correct instead of badly
mismatched. Anything currently tuned around the 0.23 behaviour (including prune
floors in `resolver_prune_overrides`) should be re-derived after this lands.

## H2 — "it needs more ground truth" is true but slow. Partly confirmed.

Learning curve by number of labeled groups (mean of 6 seeds, held-out groups):

| n_groups | resolver | + optimizer decision | optimizer (flat reference) |
|---|---|---|---|
| 40  | 0.8552 | 0.8645 | 0.9439 |
| 80  | 0.8951 | 0.9220 | 0.9425 |
| 120 | 0.8949 | 0.9230 | 0.9395 |
| 160 | 0.9001 | 0.9305 | 0.9433 |
| 200 | 0.8995 | 0.9285 | 0.9373 |
| 240 | 0.9234 | 0.9434 | 0.9450 |

The curve **is** still rising at 240 groups, so the standing assumption is not wrong
— more stitching labels do help. But it is the expensive lever. Note that
`+optimizer decision` at **80 groups (0.9220)** already matches plain resolver at
**240 groups (0.9234)**: the framing fix below is worth roughly **3× the label
budget**.

## H3 — The resolver relearns the job instead of correcting the heuristic. Confirmed.

`resolver.features.FEATURE_COLUMNS` (25 features) does **not** include the
optimizer's own decision:

```
confidence, conf_rel_max, conf_rel_mean, conf_rank_frac, conf_is_group_min,
gers_span, local_span, max_span, min_span, degree_ref, degree_tgt, is_bridge,
is_sliver, n_share_ref, n_share_tgt, n_edges, n_corridors,
n_assignment_components, largest_biconnected_block, oversized_group,
num_refs, num_targets, match_type_1N, match_type_N1, match_type_MN
```

So the model must rediscover everything the optimizer already encodes, from scratch,
on 1,813 edges — rather than learning the much smaller function *"where does the
heuristic go wrong?"* The optimizer runs first in the pipeline, so `selected` is
legitimately available at inference time.

Adding it as a single feature (with `spw=1`):

| variant | P | R | F1@0.5 | best F1 | exact-group |
|---|---|---|---|---|---|
| optimizer heuristic | 0.911 | 0.977 | 0.9429 | — | 0.781 |
| resolver, shipped | 0.936 | 0.880 | 0.9074 | 0.9328 | 0.683 |
| + richer geometry (22 extra feats) | 0.931 | 0.899 | 0.9147 | 0.9358 | 0.756 |
| + optimizer decision | 0.956 | 0.920 | 0.9376 | 0.9486 | **0.803** |
| **+ optimizer decision, spw=1** | 0.927 | 0.972 | **0.9490** | 0.9501 | **0.812** |

This is the first configuration that **beats the heuristic on both edge-F1 (0.9490
vs 0.9429) and exact-group match (0.812 vs 0.781)**, and AUC rises 0.878 → 0.932.

Richer geometry (22 extra columns already present in the edge table — hausdorff,
coverage, lateral offset, name similarity, buffer IoU, crossing angles) helps a
little on its own (+0.007) but is largely redundant once the optimizer decision is
in. Worth adding, but it is the small lever.

### It behaves like a corrector, not a replacement

With `+optimizer decision`, the model deviates from the heuristic on only **79 of
1,813 edges (4.4%)**, and on those deviations it is right 50 times vs the optimizer's
29 — **net +21 edges**. That is the desired shape: leave a strong heuristic alone and
intervene only where the labels say it errs.

### It generalizes to unseen datasets

Leave-one-dataset-out (the regime the per-dataset gate cares about):

| | mean edge-F1 |
|---|---|
| optimizer | 0.9379 |
| resolver (as shipped) | 0.9090 |
| **+ optimizer decision** | **0.9472** |

`+optimizer` ≥ optimizer on **12/19 datasets**, and the wins land where the
heuristic is weakest (`us_seattle_sidewalks` 0.844 → 0.853, `de_berlin_roads` 0.921
→ 0.951, `hk_hongkong_roads` 0.941 → 0.985). Plain resolver is *below* the optimizer
on 14/19.

## Recommended order of work

1. **Fix `scale_pos_weight` in `resolver/evaluate.py::_make_model`** for the
   keep-dominant stitch surface. +0.025 edge-F1, one line, no new labels. Re-derive
   any threshold or prune floor tuned against the old behaviour.
2. **Add the optimizer's decision to `resolver.features.FEATURE_COLUMNS`** and bump
   `RESOLVER_FEATURE_VERSION` (currently `2026-07-15.1`). This reframes the model as
   a residual corrector and is what actually clears the heuristic. Worth ~3× the
   label budget.
3. **Fold in the richer geometry** already sitting in the edge table (+0.007 alone,
   mostly redundant after step 2, but cheap).
4. **Then** keep growing `labels/stitching/` — the curve is still rising, but it is
   the slowest lever of the four, and steps 1–3 cost nothing in labeling time.

Caveats: 319 groups is a small evaluation base and several LODO datasets have
n < 40. Step 2 makes the resolver structurally dependent on the optimizer's output,
so a change to optimizer behaviour now invalidates the resolver artifact — the
feature version bump and the stitch-level quality gate
(`mbench run crosswalk <ds> --gate`) should both be treated as load-bearing.
