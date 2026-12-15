# Labelling

How crosswalk's stitching labels are stored, scored and produced, including the LLM panel
that proposes some of them. Pair labels (`labels/human`, match / no_match / unsure per
candidate pair) are described in [DEVELOPMENT.md](DEVELOPMENT.md) ("Label storage
architecture") and their rules in [MATCHING_MERGING_RULES.md](MATCHING_MERGING_RULES.md).
Label rows are curated ground truth: see [`AGENTS.md`](../AGENTS.md) before changing any.

**Correcting a pair label** (first used 2026-12-10). A verdict that a review overturns is
changed in place, never by adding or deleting a row: list each correction in a ledger under
`labels/corrections/` (label id, pair, old and new verdict, labeler, a `session_id` naming the
review, and the row's previous labeler, timestamp and session id; an optional `labeled_at` keeps
the time of a review decided before the ledger is applied), then run
`uv run python scripts/apply_label_corrections.py <ledger>`. It goes through
`LabelStore.update_label`, so only `label`, `labeler`, `labeled_at` and `session_id` change;
ids, the aligned stretch and the stored geometry and features don't. It refuses a pair that
doesn't resolve to exactly one row, a stored verdict that isn't the ledger's old one, and the
held-out datasets (none since 2026-12-11), the reserved datasets (Christchurch since
2026-12-13) and their cities. The v1.0 holdout's datasets and Sapporo are development data, so their labels
can be corrected. So can a test-tile pair, by hand; but a list of pairs to audit that a
model or a rule picked never includes one (the audit rule, DEVELOPMENT.md, "Train and
evaluate"). Record confirmed labels, which change
nothing, in a separate `*_confirmed.csv` beside the ledger. Proposed corrections that wait for
an audit, and change nothing yet, are listed under `labels/corrections/pending/`; none is in
a test tile (the 5 that were came off the list on 2026-12-12). Features don't depend on the verdict, so no backfill is needed;
the shipped models are refit (needs Brad).

This material moved here from `ARCHITECTURE.md` on 2026-12-10, unchanged apart from module
names. The panel sections describe the panels as they were when written; the code in
`src/crosswalk/agent_labeling/stitch_runner.py` is the reference for the current ones.

## Which rules a pair label was made under

A pair-label row records `labeler`, `labeled_at` and `session_id`, but not the rules it was
judged by. The rules changed twice in ways that move verdicts, so read a verdict with the
rules in force at its `labeled_at`. A row's `labeled_at` is the time of its latest verdict: a
correction through the ledger replaces it with the time of the review.

**One labeller.** Every human pair label was made by one person, the repo owner (`labeler` is
the same on every row). There is no second labeller and no measure of agreement between
people. The LLM panel studies (for example `research/agent_stitching_panel_eval.md`) measure
how often a model agrees with these labels, which is a different thing.

The table counts the rows in `labels/human` on 2026-12-11, with Sapporo (then reserved) left
out and parked pairs included. All dates and times are UTC: `labeled_at` as stored, and a rule's date is when its PR merged
into `main`.

| `labeled_at` | Rules in force | Rows (match / no match / unsure) |
|---|---|---|
| 2026-01-12 to 2026-02-11 03:21 | **No written rule set.** The README defined a match as the part of a segment that *best* represents part of the local segment, so a pair could be `no_match` because another candidate fitted better, not only because it was another road | 2,927 (1,688 / 1,224 / 15) |
| 2026-02-11 03:21 to 2026-02-19 (the first rows are dated 02-12) | **First canonical rules** (#167, 2026-02-11 03:21): a match needs the same network role (ALONG, ACROSS, TURN, INTERNAL), and a colinear overlap under 10 m near a node, where the lines then diverge, is no match | 1,354 (909 / 443 / 2) |
| 2026-02-20 03:55 to 2026-02-27 | **Recall-leaning** (#202, 2026-02-20 03:55): the 10 m rule is removed, and short overlaps at intersections are matches with low confidence, for the stitch step to prune. #204 (2026-02-20) audited the `no_match` labels under this policy | 885 (380 / 492 / 13) |
| 2026-03 to 2026-11 | Still recall-leaning. #430 (2026-07-14) unified the rubric across the agent workflows; commit 3f9b4881 (2026-07-17) added the MI-4 cycleway gate, and #453 (2026-07-17) softened it. No human pair label is dated in this period | 0 |
| 2026-12-07 to 2026-12-10 | **December rules**, in steps (below). These rows were made under versions up to `2026-12-10+9add384b1a7a`; the current version, `2026-12-15+b6f24b100c2f`, adds the 2026-12-13 steps (MI-3(d), and MI-4's route and sidewalk-inventory rulings), the 2026-12-14 rings and loops (MI-2, MI-3(e)) and the 2026-12-15 turning circle at a divided road's end (MI-2) ([MATCHING_MERGING_RULES.md](MATCHING_MERGING_RULES.md)) | 361 (40 / 311 / 10) |

The December steps, and the rows made under each (by `session_id`):

- **#510 (2026-12-08 23:17):** an overlap caused only by a shifted junction isn't a match. The
  52 reviewed short overlaps (`short-overlap-2026-12`, all match → no match) were decided while
  it was being written: they keep their review times, 2026-12-07 22:48 to 22:55, and landed
  in #543.
- **#520 (2026-12-10 02:12):** pair labels are no longer recall-leaning; a doubtful pair is unsure.
  The 40 blind labels of `in_thrissur_pmgsy_roads` (session `20790511`) were made under it.
- **#537 (2026-12-10 17:33):** MI-1 to MI-4 clarified, with the first audit's corrections
  (`label-audit-2026-12-10-pass1` and `-pass2`, 87 rows). The wide audit's batch
  (`label-audit-2026-12-10-wide-batch`, 85 rows dated 18:22 to 18:23, all match → no match)
  followed, and landed in #543 (19:45) with the 52 short overlaps.
- **#546 (2026-12-10 22:45):** MI-3's counterpart test for shift overlaps. The wide audit's
  individual decisions (`label-audit-2026-12-10-wide-individual`, 97 rows) were made with it.
- **2026-12-13 (Brad):** MI-3(d), an exception to the shift overlap: a one-way carriageway leg that
  overlaps only the end of a single line running between the two carriageways, at a junction, is a
  match, unless the leg's own stretch already has a line between the carriageways (a next-block
  shift stays no match).
- **2026-12-13 (Brad):** MI-4, two rulings. A route line drawn on the roadway matches the road,
  even where the other network draws a footway alongside; it matches the footway only where it
  is drawn on it. A sidewalk inventory's line never matches a street.
- **2026-12-14 (Brad):** rings and cul-de-sac loops. A ring piece doesn't match a line that only
  enters or crosses the ring, where the other network draws a node or a line through (MI-3(e)); a
  spoke from the rim to the centre matches no ring piece, and no approach unless it is the
  approach's own line carried on. A stub that enters a cul-de-sac loop matches every piece of it,
  and none when it stops at the neck; a ring drawn smaller or larger is the same ring, matched arc
  to arc (MI-2). Rings cut at different points are left until 20 drawn pairs are labelled. No
  label was changed.
- **2026-12-15 (Brad):** a turning circle at the end of a divided road, whose only arms are the
  road's two carriageways, is a cul-de-sac loop: a stub reaching its centre matches every piece of
  it. A service driveway that dead-ends off a loop is not an arm (MI-2). No label was changed.

So 5,166 of the 5,527 rows predate the December rules, and 885 were made under the
recall-leaning rules that December reversed for short overlaps.
[MATCHING_DECISIONS.md](MATCHING_DECISIONS.md) (decision 3) says what that costs. The v1.0
test set was labelled in January and February too.

## Stitching labels

`/stitching-review` curates M:N group edge selections into
`labels/stitching/dataset=*/data.csv` (see `labeling/stitching_store.py`). Schema:

| Column | Meaning |
|--------|---------|
| `group_id` | Deterministic group hash (ref/target id sets) |
| `dataset_id` | Dataset partition |
| `selected_edges` | JSON `[{ref_id, target_id}, ...]` — the endorsed pair set (empty for set rows) |
| `match_type` | `1:1` / `1:N` / `N:1` / `M:N` |
| `num_refs`, `num_targets` | Segment counts (membership sizes for set rows) |
| `labeler` | Reviewer id; `panel_*` = LLM-panel auto-accept (non-human) |
| `labeled_at`, `session_id` | Provenance (`session_id = deanchored_v1` marks de-anchored reviews) |
| `label_semantics` | `pair` (default) or `set` |
| `ref_ids`, `target_ids` | Set-label membership as JSON id arrays (empty for pair rows) |
| `notes` | Optional reviewer note |
| `adjudication_scope` | `membership`, `exact_resolution`, `exact_identity`, `reject_all`, or `partial_identity` (in-progress pairwise-wizard save: `edge_dispositions` covers only a subset of the candidate universe, all other fields are preserved from the prior row, and the group stays queued — never a completed review) |
| `edge_dispositions` | JSON per-candidate decisions: resolution `keep`/`drop` plus identity `match`/`no_match`/`unsure` |

**Pair vs set semantics.** A **pair** label's `selected_edges` is the authoritative
per-pair truth the reviewer endorsed — used for explicit option-card
ratifications and for the LLM panel's exported consensus. A **set** label records
only that *these refs and these targets form one matched group*: the reviewer
asserted MEMBERSHIP, not individual pairings (the mobile UI makes per-pair
adjudication impractical). Manual and de-anchored submits therefore record a set
label — membership in `ref_ids`/`target_ids`, `selected_edges` empty — rather
than expanding the active pill cross-product into pairs the reviewer never
adjudicated.

The ordinary UI remains intentionally lightweight. Reviewers can opt into an
**exact-edge** confirmation step, which records both the resolver decision
(keep/drop) and the pair matcher's physical-identity decision for each displayed
candidate. `crosswalk data stitch-pairwise-revisit --labeler <name>` builds the
special `__pairwise__` queue from that reviewer's prior, still-current decisions
and preselects their former resolution so this information can be backfilled
quickly. A dropped resolver edge is not implicitly a pairwise `no_match`: it can
still represent the same physical feature but be redundant in the global
resolution, so identity is always recorded separately.

Loaders default a missing/blank `label_semantics` to `pair` (NaN-safe), so CSVs
predating these columns read as ordinary pair labels; the columns migrate lazily
on the next save. Historical cross-product manual labels are converted to set
semantics with `crosswalk data stitch-reinterpret-sets` (uses the shared
`agent_labeling.xprod` cross-product detector; panel rows and non-artifact
ratifications are left untouched; idempotent, with a `.csv.bak` backup).

**Eval.** Pair labels are scored on edge-level precision/recall/F1 and exact
match (the stitch gate's enforced metrics). Set labels are excluded from those
pools and scored on membership exact-match / boundary precision / coverage — see
[DEVELOPMENT.md](DEVELOPMENT.md) "Stitch-level quality gate". The set-label scoring core is
`crosswalk.agent_labeling.stitch_eval.set_label_metrics`, which the gate's
`crosswalk.evaluation.stitch_metrics` imports.

**Drift-aware review queue.** `group_id` is a content hash of the exact
ref/target id sets, so regenerating the optimizer output re-mints ids for
already-reviewed geometry — an exact-id "already reviewed" filter would re-queue
a relabeled group as brand new (the Bogotá `3c3e6853` → `8e32a935` case).
`labeling/stitch_coverage.py` classifies every current group against the
dataset's labels using the SAME drift mapping eval/rekey use
(`stitch_eval.recover_labeled_groups`: pair labels by selected-edge overlap, set
labels by membership overlap, #354 deterministic tie-break). Semantics per
current group G and mapped label L (kept membership = set-label
`ref_ids`/`target_ids`, or pair-label edge endpoints ∪ id columns):

| Coverage | Rule | Queue behavior |
|----------|------|----------------|
| Exact id | L's `group_id` survives verbatim | Reviewed → excluded (pre-drift behavior, id-stable paths unaffected) |
| Full | G.refs ⊆ L.kept_refs AND G.targets ⊆ L.kept_targets | Reviewed → excluded (re-review would be a mechanical re-approve) |
| Partial | maps, but G has members outside L's kept universes | Queued with `prior_label` delta (banner, kept ∩ current prefill, new-member pill flags) |
| None | no label maps | Queued as before |

Applied at batch build (`cli/data.py::_generate_stitch_batch_for_dataset`),
serve time (`web/services.py::get_unreviewed_stitch_groups`, per owning dataset
in the `__all__` queue, recomputed fresh each request), and the agent panel feed
(`crosswalk agent stitch-batch`; `--calibration` lifts the exclusion for
deliberate ground-truth waves). A merged group covered only by the UNION of
several labels is never auto-excluded — one label must fully cover it.

## Panel v5: the quad composition and the quorum consensus rule

The consensus panel (`crosswalk agent stitch-run`, `agent_labeling/stitch_runner.py`)
runs each voter through its own CLI. The blessed **v5 default** (2026-07-10) is the
four-seat quad: `claude`/claude-opus-4-8 (medium) + `codex`/gpt-5.6-terra (medium)
+ `kimi`/Kimi K2.6 + `muse`/Muse Spark 1.1. Across the named panel
configurations, three logical seats use the **opencode** transport, each under
its OWN provider name: Kimi (provider name
`kimi`, `openrouter/moonshotai/kimi-k2.6`, via opencode's native OpenRouter auth
stored by `opencode auth`); the residual v3-era Qwen voter (provider name
`opencode`, `openrouter/qwen/qwen3-vl-235b-a22b-instruct`; only in the
`v3-candidate`/`no-agy` panels); and the Muse voter (provider name `muse`,
`meta/muse-spark-1.1`, Meta's OpenAI-compatible developer API).

**Quorum consensus rule (v5).** `compute_consensus` auto-accepts when **all
valid (non-abstaining) votes agree and at least 3 are valid**
(`agree == n_valid >= 3`), replacing the pre-v5 `agree == len(votes)` rule under
which a single abstention (e.g. a voter timeout) blocked an otherwise-clean
3-of-4 agreement. The two accept tiers stay distinguishable end-to-end: a full
4/4 accept is `unanimous` (labeler `panel_unanimous_v5`), a 3-of-4 accept over
an abstention is `quorum` (route reason `quorum`; labeler `panel_quorum_v5`).
The analogous `quorum_none` remains human review because NONE can also mean no
exact offered option or insufficient evidence; only a human-confirmed empty
selection becomes reject-all truth. A recomposed decomposed group with ANY
quorum-accepted sub-verdict mints
`panel_quorum_decomposed_v5`). Quorum forgives **abstention only, never
disagreement** — a dissenting valid vote still routes to human review — and the
size / class-consistency / low-confidence gates all still apply on top,
evaluated over the valid votes. For any 3-voter panel (v2/v3/v4 re-runs) the
rule is routing-identical to the old one (all-valid agreement at quorum IS full
unanimity with 3 voters; an abstention drops below quorum), proven by an
exhaustive old-vs-new sweep in `tests/unit/test_stitch_agent.py`. The pre-v5
`abstention` route reason is retired from live routing (its case now
auto-accepts as `quorum`) but kept in `panel_routing` so historical
consensus.csv rows keep deriving and rendering faithfully.

**Each opencode-transport seat carries its own provider name (`kimi`, `muse`, and
the residual `opencode`/Qwen), not the shared transport name.** The provider string
is a keying field in several places (vote-provenance dedupe on
`(source_batch, group_id, provider)`; the panel monitor's per-voter stats; the
`provider=letter` minority strings; the resume-consistency provider-set check; the
`--*-model` CLI overrides). The v5 quad seats **both** Kimi and Muse,
so a shared name would put two indistinguishable voters in one wave (collapsed
provenance rows = silent vote loss, pooled monitor stats, an ambiguous `--*-model`).
Distinct names keep every voter addressable; each invoker is resolved via
`_INVOKERS["kimi" | "muse" | "opencode"] -> invoke_opencode`, and the `--agent`
threading keys on the resolved invoker (not the name) so Muse still gets its
tool-less `vote` agent. `--kimi-model` / `--muse-model` pin Kimi / Muse; the kept
`--opencode-model` now targets only the residual Qwen seat.

Historical panels stay addressable for reproduction: `v4` (the former 3-seat
default: claude + codex/gpt-5.6-terra + kimi), `v3`/`v2` (claude + codex + agy),
`v3-candidate`, `no-agy`, `v4-candidate` (the #397 validation composition), and
`meta-candidate` (the v4 trio with kimi **swapped** for muse — superseded by v5,
which seats both). `quad-candidate` is now an alias of the v5 default: it was
the calibration composition that recorded the 2026-07-10 quad wave (53 groups /
212 ballots) whose replay motivated the quorum rule — muse posted the top exact
accuracy (~67% vs claude 65 / codex 63 / kimi 57) with 0/53 abstains at
~$0.03/vote, with a monitored recall-leaning A-bias that the consensus rules
structurally contain (a dissent only blocks auto-accept; it never mints).
Non-blessed compositions are still refused by the `stitch-export`
`(provider, model)` gate without `--allow-nonstandard-panel` and never mint a
blessed labeler.

The opt-in `v6-candidate` is the lean three-seat Claude + Codex + Muse panel;
it removes Kimi but is not the default and remains nonstandard until its
human-labeled calibration gate passes. Its era identity binds both the exact
voter roster and `MATCHING_RUBRIC_VERSION`. Pre-rubric canaries with the same
roster are deliberately era-less: they must be regenerated and rerun under the
current rubric, not stamped as v6 after the fact. The
`v6-agy-calibration`/`v6-flex-calibration` panels add a route-provenanced Gemini
seat for experiments only; Gemini is not part of the v6 production candidate.

The follow-up `v7-candidate` keeps the same lean Claude + Codex + Muse family
mix but returns Codex to `gpt-5.6-sol` and uses high effort for all three seats
(Muse's actual high-reasoning setting remains pinned in `opencode.json`). V7 is
a new provenance era, not an in-place edit of v6: v6 remains reproducible as
the Terra/medium breadth-wave roster. Like v6, v7 remains nonstandard until its
canonical-rubric replay is manually reviewed and explicitly promoted.

Setup (no machine-level config required):

- **Provider**: a project-level [`opencode.json`](../opencode.json) at the repo
  root defines a custom `meta` provider (`@ai-sdk/openai`,
  `baseURL: https://api.meta.ai/v1`). The OpenAI SDK adapter is required because
  Muse reasoning uses the Responses API; `@ai-sdk/openai-compatible` does not
  expose that method. opencode resolves this config by walking up from the
  working directory to the Git root, so it is picked up automatically when
  `stitch-run` is invoked from the repo. The API key is referenced via
  `{env:META_API_KEY}` — **never inlined**. `META_API_KEY` (in `.env`) is loaded
  into the process environment by `crosswalk`'s `load_dotenv()` and inherited by
  the opencode subprocess.
- **Tool-less `vote` agent**: `opencode.json` also defines a model-agnostic `vote`
  agent with all tools disabled. Under opencode's default `build` agent a voter
  burns its turn on (auto-rejected) `ls`/`cat`/`read` tool calls instead of
  answering — a voter with the evidence-pack PNGs already force-attached needs no
  tools. **Both** the `OPENCODE_KIMI` and `MUSE` specs set `opencode_agent="vote"`,
  threaded to `invoke_opencode` as `--agent vote`. Kimi was moved onto `vote` after
  the 2026-07-10 quad-candidate calibration wave, where it timed out (480s) on 7/30
  groups under `build` — its successful votes ran a median 37s / max 172s (bimodal
  answer-fast-or-stall-forever, not slow thinking) — while Muse on the same
  transport and identical packs had 0/30 timeouts (median 19s) under `vote`. The
  `--agent` threading keys on the resolved invoker, so this is invocation plumbing
  only: the export gate keys voter identity on `(provider, model)` pairs, leaving
  the blessed composition unchanged. The residual v3-era Qwen seat passes no
  agent and is byte-identical to before this knob existed.
- **Output budget**: Muse emits hidden reasoning tokens; a low output budget
  truncates its JSON mid-object (`finish_reason: "length"`, `content: null`). The
  `muse-spark-1.1` model entry sets a generous `limit.output` (32000), and the
  spec carries a 480s timeout (reasoning runs long on large packs; `--timeout`
  still overrides).
