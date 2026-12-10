# Network alignment before scoring, December 2026

**Question:** does aligning each target line to a path through the Overture network first, cutting it at the path's segment boundaries, and only then scoring each pair on its stretch, beat today's pair-first alignment (each pair aligned on its own, `crosswalk_engine.alignment`)?

**Answer: no, not by fixing the stretches.** The path's stretches agree with today's alignment almost everywhere: for half the on-path pairs they move by under 0.2 m, and for 9 in 10 by under 4 m. Swapping them in (N1) changes almost nothing: the same wrong matches and misses on every readout, and one more canary passes. The misses this was meant to explain have other causes. The 10 Thrissur matches the engine misses have the right stretch already: the target runs 10 to 40 m beside the segment, and the model rejects the offset. thr-32 is a 7 m overlap at the target's end, which both alignments find and the model scores 0.95.

The network does carry a strong signal, but it is **membership** (is this segment on the target's path), not the stretch. A model retrained on sliced targets (NS2) or given the on-path bit outright (E0r+path) makes about a quarter fewer wrong matches on city labels and half as many on ref chains, and misses fewer. But that is the July "on the map-matched path" idea again, with the same risk: canary pairs where a parallel cycle track, frontage road or stacked deck is the only nearby segment start matching. Recommendation below.

Nothing here is a shipped model.

## Method

**Network alignment** (`netalign.py`, an HMM solved with Viterbi). For each target, the candidates are the road segments within 50 m (the blocking radius).

- **Observations:** a point every 4 m along the target (at most 2,500 points, so the step grows on routes over 10 km), each with the target's heading.
- **States:** each candidate in each direction, plus one off-network state.
- **Emissions:** `0.5 (d / 10 m)^2 + 4 (1 - cos θ)`, where d is the distance to the segment and θ the angle between target and segment in the state's direction. The off-network state costs as much as a segment 30 m away, so stretches that are offset further, or have no segment, don't snap.
- **Transitions:**
  - Staying on a segment costs the along-track mismatch (`|progress along the segment - progress along the target| / 4 m`).
  - A move to another segment must pass a shared junction: an end of one within 1 m of the other, ends or interior. It costs 1 plus the same mismatch over the route through the junction.
  - The path may also cross one candidate shorter than 3 steps between two junctions without an observation on it.
  - Leaving or rejoining the network costs 3 each way. Anything else (a jump between unconnected segments, a U-turn) has to go off the network.

**Slicing.** The best path is cut where its state changes. Each segment on the path gets one stretch:

- **Where the path changes segment through a junction:** the target is cut at the junction's projection onto the target, and the segment's stretch ends exactly at the junction.
- **Where the path leaves or joins the network, or at the target's ends:** the cut is pulled back to where the segment really ends beside the target.
- **A segment the path visits twice in the same direction:** its runs are merged.

`test_netalign.py` covers the slicing: collinear pieces, a piece digitised the other way, far and moderate offsets, the nearer of two parallels, a target running beyond the network, a short piece between two junctions, a turn at a junction, junctions on an interior, and features with and without an override.

**Features.** The engine's own `compute_features`, with the path's stretch passed in as the pair's alignment (`compute_features_with` replaces only the engine's alignment call, `align_line_arrays`). Pairs whose segment isn't on the path keep today's alignment and features, so parallels and sidewalks are still scored as today. There are two feature variants:

- **n1:** the stretch on the whole lines. Coverage features describe the stretch as a share of the whole target.
- **ns, "sliced":** the target cut to its stretch, so the pair compares the stretch with the segment's part, and target coverage is 1.

**Arms:**

| Arm | Features | Model |
|---|---|---|
| E0 | today's alignment | shipped engine model (calibrated) |
| N1 | n1 | shipped |
| NS | ns | shipped |
| E0r | today's alignment | shipped parameters, retrained on city development labels |
| N2 | n1 | retrained, as E0r |
| NS2 | ns | retrained, as E0r |
| E0r+path (ablation) | today's alignment + on-path bit | retrained, as E0r |

- **Retraining:** city development labels only. The feature-study holdout and reserved datasets are left out (`crosswalk.evaluation.holdout`), and no canary, Thrissur or OSM pair is trained on.
- **City readout:** out of region (leave-one-region-out, 8 regions). This is the same split and parameters as arm A of [`physical_osm_2026-12`](../physical_osm_2026-12/README.md) (branch `research/physical-osm`, PR #531); its E0r numbers reproduce A's (300 wrong, 274 missed; A had 301 and 272). Each figure is the mean of 3 seeds, raw score at 0.5.
- **Other readouts:** the retrained arms are all-city models with an isotonic map from 5-fold segment-grouped out-of-fold scores (as the shipped model is calibrated), 3 seeds averaged, calibrated probability at 0.5. The shipped arms use the engine's calibrated probability at 0.5.

## Results

Wrong matches first (false-match rate among non-matches), then missed matches.

### 1. City development labels, out of region (4,040 pairs: 2,386 matches, 1,654 non-matches)

| Arm | Wrong | Missed | Recall | F1 |
|---|---|---|---|---|
| E0r | 300 (18.1%) | 274 | 0.885 | 0.880 |
| N1 (E0r's models on n1) | 301 (18.2%) | 262 | 0.890 | 0.883 |
| NS (E0r's models on ns) | 314 (19.0%) | 223 | 0.907 | 0.890 |
| N2 | 292 (17.7%) | 260 | 0.891 | 0.885 |
| **NS2** | **234 (14.1%)** | **227** | 0.905 | **0.904** |
| E0r+path | 219 (13.2%) | 214 | 0.910 | 0.909 |

- **Spread:** F1 varies by under 0.005 between seeds in every arm.
- **NS2 by type:** the gain is on roads (good-geometry roads: 141 wrong and 177 missed become 114 and 150; poor-geometry roads: 53 and 44 become 22 and 15). Sidewalks get slightly worse (87 wrong and 50 missed become 91 and 61).
- **The shipped model on these labels is in-sample** (it was trained on them): 30 wrong and 56 missed on e0, 39 and 72 on n1, 87 and 67 on ns. It has learned today's alignment, so these numbers don't measure the variants.

### 2. Thrissur PMGSY roads (39 owner-labelled pairs, thr-*: 33 matches, 6 non-matches; thr-32 "unsure" reported apart)

| Arm | Wrong | Missed |
|---|---|---|
| E0 | 0 | 10 |
| N1 | 0 | 10 |
| NS | 0 | 10 |
| E0r | 0 | 7 |
| N2 | 0 | 7 |
| NS2 | 0 | 4 |
| E0r+path | 0 | 1 |

- **The engine's 10 misses:** thr-03, 04, 06, 08, 09, 11, 15, 20, 35 and 36. Every one is on the target's path, and the path's stretch is the engine's own to within a few metres. The aligned parts are 9 to 38 m apart (`diag.py thr-36`: the whole 2.3 km route runs 15 to 20 m beside a chain of 9 segments). The model rejects the offset, not a wrong stretch. NS2 and E0r+path recover most of them because being on the path outweighs the offset.
- **thr-32**, the owner's "offset, probably has a match but not this stretch": the target's last 7 m run onto the segment past a junction. Both alignments find that same 7 m stretch, and every arm scores it a match (0.94 to 0.996). Network alignment doesn't fix it. A rule for short overlaps at a target's end would.

### 3. OSM pairs from the physical experiment (out of sample for every arm)

| Arm | Drift / ID-miss, 11,676 (3,461 matches): wrong | missed | Ref chains (relation stand-in), 4,223 (1,168 matches): wrong | missed |
|---|---|---|---|---|
| E0 | 280 (3.4%) | 28 | 96 (3.1%) | 1 |
| N1 | 280 (3.4%) | 27 | 96 (3.1%) | 2 |
| NS | 299 (3.6%) | 23 | 96 (3.1%) | 2 |
| E0r | 333 (4.1%) | 23 | 130 (4.3%) | 0 |
| N2 | 304 (3.7%) | 21 | 105 (3.4%) | 1 |
| **NS2** | **271 (3.3%)** | 25 | **44 (1.4%)** | 2 |
| E0r+path | 249 (3.0%) | 23 | 52 (1.7%) | 0 |

- **Coverage:** drift is the new drift-style pairs (17 areas) only. The 1,264 committed drift examples are spread over the world, and their surrounding segments weren't extracted.
- **Chains:** these are whole routes over many segments (median 58 candidates per chain), the shape this idea was for. Their path stretches move by under 1.6 m for 99% of pairs, and the shipped model's decisions change on 1 pair.

### 4. Canary cases (60 road cases; readout only)

| Arm | Pass | Changes against E0 |
|---|---|---|
| E0 | 46 | (as `known_failures.toml`) |
| N1, NS | 47 | fixes `samename-beijing-picai-hutong-cycleway` |
| E0r | 46 | none |
| N2 | 47 | fixes Beijing |
| NS2 | 46 | fixes Beijing; breaks `bridge-seoul-seobinggo-overpass` |
| E0r+path | 42 | breaks Seoul, `cycleway-paris-champs-elysees`, `frontage-lima-paseo-republica`, `samename-chicago-lower-wacker-service` |

All five new failures are pair cases. A pair case stores one segment, so its path has no alternative and the pair is "on the path" by construction. In a real run the cycle track or frontage road would have its own segment to take the path, but a stacked deck (Seoul, Wacker) wouldn't: the two decks lie in the same place in plan. That is the parallel and stacked snapping that made July's Meili feature a no-ship, and here the model is the only thing standing in its way.

### How far the stretches move, and runtime

| | City | Thrissur | Drift | Chains |
|---|---|---|---|---|
| Matches on the path | 84% | 100% | 98.6% | 99.9% |
| Non-matches on the path | 11% | 17% | 2.6% | 0.2% |
| Stretch moved (m), median / 90th / 99th percentile, on-path pairs | 0.1 / 4.0 / 66 | 1.2 / 16 / 41 | 0.0 / 1.5 / 22 | 0.0 / 0.0 / 1.6 |
| Shipped decisions changed by N1 (now right) | 31 (3, in-sample) | 0 | 11 (6) | 1 (0) |

Runtime, one core, every candidate of 1,000 sampled targets:

| | E0 features | Network alignment | N1 features | N1 total / E0 |
|---|---|---|---|---|
| City (24 candidates per target) | 21.0 s | 6.6 s | 20.1 s | 1.27 |
| Drift (24 per target) | 11.6 s | 2.1 s | 11.1 s | 1.14 |
| Thrissur routes (94 per target, 37 targets, scaled) | 247 s | 152 s | 233 s | 1.56 |

The alignment is a compiled Viterbi over (points × states) with sparse junction transitions. Its cost grows with route length times candidates, so long rural routes are the expensive case.

## Recommendation

1. **Don't adopt network alignment to set stretches (N1, N2).** It costs 14% to 56% more runtime, makes the engine need every candidate of a target together (it is pair-local today), and changes no readout beyond noise. The premise didn't hold: today's per-pair alignment already finds the stretch the path would. Offset lines and long routes fail on the model's judgement of offset and coverage, not on where the stretch is.
2. **Path membership is the real signal, and it is the July idea again.** NS2 and E0r+path cut wrong matches by 22 to 27% on city labels and by 60 to 66% on ref chains, against E0r, and miss fewer. The no-ship for Meili tested an 83-feature model that already had network context; the pair-local 34-feature engine has none, which is why the bit helps here. But it rewards whatever the path snaps to. In the canaries that shows up as parallel and stacked failures, and city sidewalks get no better. If it is pursued, it should be as an explicit, gated feature, with these conditions:
   - it is tested on canaries rebuilt with their full neighbourhoods (pair cases have one segment, so they can't measure this fairly);
   - it is masked for foot and cycle targets;
   - it is checked against stacked roads together with the physical deltas of [`physical_osm_2026-12`](../physical_osm_2026-12/README.md), which address exactly the stacked cases the path can't tell apart.

   Slicing (NS2) is a weaker, indirect form of the same bit (target coverage of exactly 1 marks an on-path pair), with fewer canary breaks.
3. **For the Thrissur misses**, look at the offset tolerance instead: per-dataset thresholds (roadmap 2.7) or a feature for a constant offset along the whole stretch. thr-32 needs a rule for short overlaps at a target's end.

## Caveats

- **The truth in the OSM sets favours membership.** Source-linked and ref-chain truth comes from Overture `sources` (the segment was cut from that way), so true matches usually share the way's geometry, and on-path is nearly the definition. The city labels (84% of matches on the path against 11% of non-matches) are the fairer test of that signal.
- **The canary pair cases can't measure path arms fairly** (above). Scenes can: no scene changed state in any arm.
- **Parameters weren't tuned:** σ 10 m, off-network at 30 m, β 4 m, switch 1, off 3. Tuning them would have meant tuning on the readouts. The unit tests and `diag.py` show sensible paths on Thrissur routes and chains. A tighter off-network cost would turn some offset stretches off the network, but with N1 those pairs would only fall back to today's alignment.
- **Junctions are found geometrically** (ends within 1 m of another candidate), not from Overture connectors, so the same rule works for canaries that store no connectors. Pieces outside the 50 m blocking radius can't be on a path.
- **Thrissur has 39 labelled pairs.** Its numbers are illustrative.
- **Datasets:** 3 of the 4,043 city development pairs are missing: their target or segment isn't among S1's road lines. Holdout, reserved (Sapporo) and canary labels were never loaded for training. Sapporo verdicts were never read.

## Files

| File | Contents |
|---|---|
| `netalign.py` | Network alignment (HMM, Viterbi, slicing) and features with a given alignment |
| `test_netalign.py` | Unit tests for the slicing (pytest, no data) |
| `build.py` | Candidates, paths and e0/n1/ns features for city, Thrissur, drift and chain pairs |
| `canary.py` | Canary pairs with the three variants, and the test's pass rules for any probabilities |
| `shipped.py` | The shipped engine model's calibrated score |
| `experiment.py` | Arms and readouts |
| `runtime.py` | Runtime per 1,000 targets |
| `summarize.py` | Collects `results.json` (with stretch statistics and runtime) |
| `diag.py` | Prints a Thrissur target's path, run by run |
| `run_all.sh` | Order of the steps and the inputs they need |
| `results.json` | All results |
