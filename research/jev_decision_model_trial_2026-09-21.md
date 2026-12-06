# Jev (TypeSafe System One) Decision Model — Pair & Stitch Trial

**Date:** 2026-09-21
**Model:** `typesafe/jev-1.13` via OpenRouter
**Verdict:** **Negative for both surfaces.** Do not adopt for pair matching or stitch
resolution. The trial did, however, surface a concrete resolver defect — see
[resolver_gap_diagnosis_2026-09-21.md](resolver_gap_diagnosis_2026-09-21.md).
**Total spend:** $0.47 (5,457 pair calls + 638 stitch-group calls), zero API errors.

## What jev is

Not a chat model. TypeSafe's first "System One" model: modality `text->decisions`.
It takes a `state` (string / JSON object / array) plus a map of named typed
`questions` and returns typed answers with probabilities — no prose, no reasoning
trace. Three primitives:

| primitive | returns |
|-----------|---------|
| `noul`    | probability the yes/no question is true |
| `choice`  | selected option + probability per option + confidence (≤255 options) |
| `score`   | score + probability per level + confidence (2–10 ordered levels) |

Operational facts worth recording, because several are non-obvious:

- **Absent from the default catalog.** `GET /api/v1/models` returns 440 models and
  zero jev hits. It only appears under `?output_modalities=decisions`.
- **Different endpoint.** `POST https://openrouter.ai/api/alpha/decisions`
  (`/api/v1/decisions` → 404). Native TypeSafe form is
  `POST https://api.typesafe.ai/v1/systemone`.
- **Cannot ride the opencode path.** Every existing panel voter shells out to a CLI
  (`invoke_claude`, `invoke_opencode`). Jev is not a chat model, so it needs its own
  HTTP transport — `jev_client.py` in this directory is a minimal one (retry +
  backoff on 429/529).
- 32K context, 28.8K max completion, `supported_parameters: []`.
- **Text only. No image input.** This is the structural blocker for panel work.
- Pricing `$0.042/M` input, **$0 output**. Measured: **$0.000069/call, 0.32s latency**
  → ~$69 per million candidate pairs.

## Harness

All scripts in this directory; every XGBoost number uses the repo's own machinery
(`DEFAULT_XGB_PARAMS`, `create_segment_groups`, `GroupKFold`, `_make_model`,
`resolver.features`) so baselines are honest and out-of-fold.

The raw results are committed gzipped. To re-run the analysis scripts, first `gunzip -k jev_decision_model_trial_2026-09-21/*.jsonl.gz`.

```bash
# pair-level
python build_corpus.py     # 5,457 human labels + 83 features + raw names/classes, 33 datasets
python run_jev.py          # concurrent, resumable JSONL cache
python analyze.py          # out-of-fold XGBoost vs zero-shot jev
python distill.py          # label-scarcity pseudo-labeling
python triage.py           # cold start + error-detection value

# stitch-level
python stitch_build.py     # 1,813 edges / 319 labeled groups / 24 datasets
python stitch_run.py blind      # one call per group, all edges in context
python stitch_run.py informed   # same, plus the optimizer's proposal as context
python stitch_eval.py
```

The shipped model trained on these labels, so it is never scored directly —
all XGBoost figures are segment-grouped out-of-fold.

## Pair-level result: not competitive

| Model | AUC | acc | F1 |
|---|---|---|---|
| XGBoost (out-of-fold, 83 feats) | **0.9705** | 0.9115 | 0.9270 |
| jev zero-shot P(match) | 0.7999 | 0.6987 | 0.7166 |
| jev zero-shot noul | 0.8134 | 0.6841 | 0.6933 |
| jev zero-shot choice (argmax) | — | 0.7092 | 0.7303 |
| XGBoost + 4 jev features | 0.9707 | 0.9098 | 0.9255 |
| XGBoost on jev features only | 0.8374 | 0.7876 | 0.8281 |

0.80 vs 0.97. As an added feature it contributes nothing (+0.0002 = noise), which is
expected: jev's signal is derived from the same 83 features XGBoost already has.

### Pseudo-labeling actively hurts

The motivating idea was cheap scale — label thousands of pairs with jev and feed
XGBoost. Tested by simulating label scarcity (train on N human labels vs N human +
jev pseudo-labels on the rest, segment-disjoint folds, pseudo-labels down-weighted
to 0.3):

| human budget | human only | + jev pseudo (all) | + jev pseudo (conf ≥ .75) |
|---|---|---|---|
| 250  | **0.9276** | 0.8527 | 0.9010 |
| 500  | **0.9532** | 0.8764 | 0.9277 |
| 1000 | **0.9606** | 0.9078 | 0.9522 |
| 2000 | **0.9652** | 0.9483 | 0.9636 |

Worse at every budget, even confidence-gated. At ~71% label accuracy, 4,100 cheap
labels poison 250 clean ones.

**The deeper point is the left column: 250 human labels already reach 0.928 AUC and
all 5,457 reach 0.970.** Label volume is not the binding constraint on the pair
matcher, so cheap scale-up has little headroom to buy in the first place.

### No cold-start or triage value either

Leave-one-dataset-out (XGBoost trained on the other 32 datasets) averages **0.925
AUC vs jev 0.827**; jev wins on 2/32, both marginal. It collapses on exactly the
MI-4 cross-mode datasets — F1 0.11 `ch_geneva_pedestrian_network`, 0.33
`sg_singapore_footpaths`, 0.53 `us_boston_bike_network`.

As an error detector for XGBoost's mistakes, the free baseline wins outright:

| signal | error-detector AUC |
|---|---|
| XGBoost's own uncertainty (free) | **0.8754** |
| jev disagreement | 0.6386 |
| jev 1 − confidence | 0.6253 |
| XGB uncertainty + jev disagreement | 0.8506 |

At a 10% review budget XGBoost's own uncertainty catches 46% of its errors; jev
catches 29%. Adding jev to the free signal makes it *worse*.

### Its confidence carries no usable resolution

An earlier hypothesis was that jev's calibrated probabilities would beat the panel's
self-reported confidence (`EDGE_INSTRUCTION`: *"Confidence is a self-report, not a
correctness weight"*). Measured on this task, that is **wrong** — purity is flat
across the entire confidence range:

```
P(match)>=0.50  n=2509 (46.0%)  purity=0.828
P(match)>=0.70  n=1271 (23.3%)  purity=0.821
P(match)>=0.80  n= 724 (13.3%)  purity=0.823
P(match)>=0.90  n= 251 ( 4.6%)  purity=0.825
P(match)>=0.95  n=  96 ( 1.8%)  purity=0.833
```

There is no high-confidence regime to exploit. `P(match)` is directionally
informative up to ~0.6, then saturates.

## Stitch-level result: also below both baselines

Ground truth: 319 labeled groups / 1,813 edges / 24 datasets from
`labels/stitching/`, built through `resolver.train._build_combined_table`. One jev
call per group with **every edge in context**, so groups were resolved jointly
rather than edge-by-edge. Two arms: *blind*, and *informed* (shown the optimizer's
proposal, framed non-normatively per SA-6).

| Model | P | R | edge-F1 | AUC | exact-group |
|---|---|---|---|---|---|
| optimizer heuristic (production) | 0.9107 | **0.9774** | **0.9429** | — | **0.781** |
| learned resolver XGB (out-of-fold) | **0.9363** | 0.8802 | 0.9074 | 0.8783 | 0.683 |
| jev blind | 0.8947 | 0.8929 | 0.8938 | 0.7610 | 0.514 |
| jev informed | 0.9154 | 0.8929 | 0.9040 | 0.8121 | 0.524 |

The exact-group gap (0.52 vs 0.78) is the damning one — per-edge errors compound
across a group.

**The tie-break steelman also fails.** On the 288 edges where the optimizer and the
learned resolver already disagree, jev scores 0.604 (blind) / 0.615 (informed) —
barely above a coin flip. A 3-way majority vote gives F1 0.9374, *worse* than the
optimizer alone at 0.9429. Where jev disagrees with the optimizer at all, the
optimizer is right ~3:1 (213 vs 72 blind; 162 vs 55 informed).

Per match type, the only flicker of signal is M:N, where jev edges past the *learned
resolver* but both still lose to the heuristic:

| match_type | n | optimizer | resolver | jev informed |
|---|---|---|---|---|
| 1:N | 570 | **0.967** | 0.938 | 0.934 |
| M:N | 878 | **0.917** | 0.883 | 0.894 |
| N:1 | 365 | **0.962** | 0.912 | 0.879 |

Note: sliver-filtered splits were computed but are meaningless here — only 8 of
1,813 edges carry `is_sliver`, since pruning removes them upstream.

## What this trial does *not* test

Jev is a **System One** model by design — TypeSafe's own framing, Kahneman's
fast-thinking. It returned all 319 groups in 8 seconds. So this establishes that a
*cheap structured classifier* cannot resolve stitch groups from structural features.
It does **not** test whether deliberative reasoning pays off at stitch level; the
frontier panel (fable / astra / muse at high effort, with the overview and zoom
PNGs) remains the only thing that has both reasoning and the visual evidence.

The pattern across both surfaces suggests the images are doing much of the work: the
learned resolver and jev both operate on structural features and both land in the
0.89–0.91 band, while the hand-built geometric heuristic beats them both.

## Recommendation

Drop jev for pair matching and stitch resolution. The economics are genuinely
attractive ($0.000069/call, 0.32s) but for a decision quality that is not usable
here: an 83-feature vector is a far richer input than a 1,653-token JSON
serialization of it, and XGBoost extracts much more from it than a general decision
model does zero-shot.

The one surface these results do not speak to is *meta* questions about evidence
sufficiency — e.g. "will the frontier panel reach consensus on this group?" — which
is a different question from road identity. Untested; ~$0.25 to try against the 417
stitching labels.
