# Crosswalk

**The public rosetta stone between local government transportation data and the open map.** Crosswalk publishes a **bridge table** for each city — a mapping from that city's local street/path IDs to [Overture Maps](https://overturemaps.org/) GERS (Global Entity Reference System) IDs — so any dataset keyed to those local IDs becomes joinable to the open map in one line of SQL.

**[Browse the published bridge tables live](https://brad-richardson.github.io/crosswalk/)** — look up how your city's street IDs map to the open map, right in your browser. This is an early work in progress: coverage grows city by city, and [feedback is welcome](https://github.com/brad-richardson/crosswalk/issues).

> **Named "crosswalk"** because that is the data-integration term for exactly what this tool produces — a table mapping IDs in one scheme to another (here: local IDs ↔ Overture GERS IDs) — and, fittingly, a literal road feature. Installed from PyPI as [`crosswalk-py`](docs/RELEASING.md) (the console script is `crosswalk`). Previously named `matcher`; the old `matcher` console script was removed on 2026-12-10.

## Why this matters

A city already keys mountains of operational data to its own street IDs: crash records, pavement condition, permits, bike counts, curb regulations, 311 requests, snow routes. Today that data is trapped in each city's local ID scheme. **One bridge table per city retroactively unlocks *all* of it** — join `local_id → gers_id` once and every locally-keyed dataset lands on a stable, shared, institutionally-backed map identifier. The IDs are the product.

Concretely, a bridge table lets you:

- **Join local attributes to the open map** — put crash counts, pavement scores, or curb rules onto Overture geometry ([worked SQL example](docs/examples/join-city-data.md); [real-data demo: Seattle's open sidewalk-hazard queue on Overture](docs/examples/seattle-sidewalk-join-demo.md)).
- **Cross-reference between cities** — the same GERS id anchors data from every city that publishes a bridge, so a multi-city analysis stops being N bespoke joins.
- **Track change over time** — GERS ids are stable across Overture releases; compare matches release-to-release to detect churn.

The metric that matters is **join-ability** — cities with a cleared license and a published bridge table, times the locally-keyed datasets each unlocks — **not** geometry coverage. Crosswalk is deliberately *not* a geometry-import or map-completion project: Overture and vendor pipelines conflate geometry *into* the graph; crosswalk publishes the external ID mappings that make the graph *more useful*. (Sidewalks, cycleways, and trails are supported wherever Overture/OSM already cover them — e.g. Seattle — but coverage is not the mission.)

Prior efforts validated the demand: [SharedStreets](https://sharedstreets.io/) built a widely-cited cross-referencing layer so curb and safety data could be shared across basemaps, but its core referencing system had to invent its own identifiers and has seen little development since ~2023. GERS is the stable, institutionally-backed target that layer lacked — crosswalk maps local IDs straight onto it. And the license discipline is deliberate (the [OpenAddresses](https://openaddresses.io/) lesson): clearing a source's license once, publicly and machine-readably, *is* part of the product — see [`datasets/licenses.toml`](datasets/licenses.toml) and [docs/PUBLISHING.md](docs/PUBLISHING.md).

Published bridge tables are queryable in your browser (no download) via the DuckDB-WASM live browser under [`site/`](site/) ([deployed to GitHub Pages](https://brad-richardson.github.io/crosswalk/)); see [docs/PUBLISHING.md](docs/PUBLISHING.md).

Building on crosswalk's links? [docs/CONSUMER_CONTRACT.md](docs/CONSUMER_CONTRACT.md) says which table is the output, what one link promises and doesn't, and how accurate links are per region.

Running the engine on a platform? [docs/HANDOFF.md](docs/HANDOFF.md) is the entry point: install, running on Spark, parity checks, the model, retraining, the CI gates and the known limits.

### When to use crosswalk vs a map-matcher

Crosswalk is a **matcher + stitch-resolver** — it produces GERS bridge tables (segment ↔ segment correspondences), not merged geometry. It is not the only way to relate path-like data to a network, and honesty about that is the point:

- **If you just need pair-level correspondence of path-like data (GPS traces, a road layer) to a routable Overture/OSM network, [Valhalla Meili](https://github.com/valhalla/valhalla) is excellent** — say so plainly. It is fast, ARM-native, and hits perfect recall on our benchmarks.
- **Crosswalk's benchmark F1 edge carries home-field advantage**: the shipped model was trained on labels from the same datasets it is benchmarked on, while Meili and GraphHopper ran zero-shot. [research/history/BENCHMARK_RESULTS.md](research/history/BENCHMARK_RESULTS.md) has the numbers (recorded with the mbench harness, retired 2026-12-10; the tag `mbench-final` reproduces them) and the benchmark's own methodology caveats (this home-field caveat is stated here, not there).
- **What crosswalk does that a map-matcher does not:** bidirectional coverage QA (which *reference* segments have no local counterpart, not just the other way around); M:N group semantics (stitching/bridge groups map-matchers don't emit); cross-modal handling (sidewalk ≠ road ≠ cycleway); calibrated confidence plus a human/agent review workflow; and it works on non-routable or messy inputs and on local↔local matching, not only trace-to-graph snapping.
- An [ensemble with Meili was tested and did not help](research/meili_ensemble_experiment.md) — crosswalk does not promise ensembling.

Crosswalk determines which local segments correspond to Overture GERS segments, producing a bridge file that links local IDs to GERS IDs, each row carrying a confidence score and a match/review decision. Unmatched local segments fall out as a by-product — candidates for addition to Overture — but that is secondary to the join.

## Pipeline Stages

The conflation pipeline has two stages. See [docs/MATCHING_MERGING_RULES.md](docs/MATCHING_MERGING_RULES.md) for the full canonical ruleset, and [docs/AMBIGUOUS_CASES.md](docs/AMBIGUOUS_CASES.md) for pairs where the answer is unclear or depends on the use.

1. **Stitch** (`crosswalk stitch`) — Candidate generation, feature computation, ML pair scoring, and link picking (M:N grouping by default, or interval assignment). A wrong link is much worse than a lost one ([roadmap](docs/ROADMAP.md), decision of 2026-12-07), so short or doubtful links are dropped and thresholds are judged on wrong matches first. Pair *labels* record physical identity; MI-3 decides overlaps at a junction, split point or road end, which in effect holds much of the precision policy in the labels as well as in the link step ([decisions and trade-offs](docs/MATCHING_DECISIONS.md)). The fuller graph-level resolution in Section 2 (neighbourhood support, junction anchors) is *planned*, not built. ([Section 1](docs/MATCHING_MERGING_RULES.md#section-1-pair-matching-rules-pure-identity), [Section 2](docs/MATCHING_MERGING_RULES.md#section-2-graph-level-resolution-planned))

2. **Merge** *(Planned)* — Integrates accepted matches into the base network. Geometry replacement, attribute transfer, net-new gating. ([Section 3](docs/MATCHING_MERGING_RULES.md#section-3-merging-rules-network-integration))

### What Is a Match?

A match requires that the aligned overlapping portions represent the **same network role**, not just overlapping geometry. Two segments that intersect or overlap spatially are not necessarily a match — they must represent the same physical traveled way (same road in the real world), even if segmentation, naming, or classification differ.

- **Match**: The aligned portions of the GERS segment and the local segment represent the same physical traveled way with the same network role.
- **No Match**: Not the correct correspondence — either a different physical feature, or the correct corresponding feature is a different candidate.
- **New** (conceptual): A property of a segment, not a pair — emerges when a local segment has `no_match` against every candidate. Still labeled `no_match` at the pair level; "new" is the segment-level conclusion.

### Network Roles

Matching is constrained by the segment's role in the network.

- **ALONG** — Longitudinal/corridor movement (road mainlines, bike lanes, sidewalks, intersection-internal slices). Matches with other ALONG segments.
- **ACROSS** — Crossing/transverse movement (crosswalks, rail crossings). Never matches ALONG or TURN.
- **TURN** — Hierarchy/facility transitions (ramps, slip roads, curb ramps — not regular turns at intersections). Matches only with same role and intent.

### Common Edge Cases

| Scenario | Result | Why |
|----------|--------|-----|
| Different segmentation points | Match | Same road, just split differently between datasets |
| Split carriageways vs single centerline | M:N Match | Carriageway modeling and segmentation may differ between datasets |
| One network draws one line for the road, the other two carriageways | M:N Match, both carriageways | The single line stands for the whole road, wherever in its width it is drawn; where both draw two, each matches only its nearer counterpart |
| Road vs parallel sidewalk | No Match | Different physical features, even if close together |
| Road vs a separately drawn cycleway or footway, where that network also draws the roadway | No Match | The roadway line is the road's counterpart, however close the other line is drawn |
| Same road, different names | Match | Names are a signal, not a requirement |
| Opposite carriageways of divided road | No Match | Different physical traveled ways, even if part of the same road |
| Road vs crosswalk at intersection | No Match | Different roles: ALONG vs ACROSS |
| Crosswalk meets sidewalk at a corner | No Match | They share only the corner; a crosswalk-tagged line lying on a sidewalk-tagged one for most of its length is a match |
| Short overlap at intersection | Match, except the next row | Same traveled way. The link step usually drops it when it covers under half of each line (a tenth for two foot or cycle ways) and under 5 m ([details](docs/ARCHITECTURE.md#short-links)) |
| Overlap at a junction, split point or road end where each line has another counterpart that carries it on past the overlap | No Match | Consecutive pieces each have their own match. Under 10 m and under half of both lines only raises the question; where one line has no other counterpart, it is a match only if the roles agree, the lines are in the same place and the overlap is that line's largest share; a piece straddling a single node matches its clearly larger share, and neither when near-even ([MI-3](docs/MATCHING_MERGING_RULES.md#shift-overlaps-mi-3)) |
| A one-way carriageway leg that overlaps only the end of a single line running between the road's own two carriageways, at a junction | Match, whatever the shares | The single line stands for the whole road and is the leg's best available match. Only where the leg's own stretch has no line of its own between the carriageways (otherwise it is an ordinary next-block shift), the names agree and the other network draws no line along either carriageway; not frontage or service roads, slip lanes or a couplet ([MI-3(d)](docs/MATCHING_MERGING_RULES.md#shift-overlaps-mi-3)) |
| Short colinear overlap near node | Match | Same traveled way for that subsegment; the same short-link rule applies to the link |

### Intersection Rule

Never match different roles based on overlap alone (e.g., crosswalk overlapping a road is still No Match). For same-role overlaps near intersections: if any subsegment represents the same physical traveled way, the pair is labelled a match regardless of length, except for the shift overlap above. That is a labelling rule. The links crosswalk outputs lean the other way: a wrong link costs more than a lost one, so the link step drops short pieces (the rule in the table above) rather than keep them for a later stage.

### M:N Matching

Multiple segments on either side can correspond to each other. The most common case: Overture models a divided road as two split carriageway segments while the local dataset uses a single centerline (or vice versa). Combined with different segmentation points, this produces M:N match groups.

## How It Works

The pipeline uses a machine learning approach to identify corresponding road segments between datasets, even when geometries don't align perfectly or naming conventions differ.

```mermaid
flowchart TB
    subgraph Data["1. Data Acquisition"]
        A[Identify Data Source] --> B[Create Dataset Config]
        B --> C[Fetch Local Dataset]
        C --> D[Fetch Overture Reference]
    end

    subgraph Match["2. Stitch Pipeline"]
        D --> E[Generate Candidates<br/>Spatial indexing + filters]
        E --> F[Compute 83 Features<br/>Geometric, semantic, topological]
        F --> G[Score with XGBoost]
        G --> I[Pick Links<br/>M:N grouping or interval assignment]
        I --> J{Quality<br/>Acceptable?}
    end

    subgraph Label["3. Labeling Loop"]
        J -->|No| K[Launch Labeling UI]
        K --> L[Label Match/No-Match]
        L --> M[Retrain Model]
        M --> F
    end

    subgraph Output["4. Integration"]
        J -->|Yes| N[Generate Bridge File<br/>local_id → GERS_id + confidence]
        N --> O["Merge<br/>(Planned) Network integration"]
        O --> P[QA Review]
        P --> Q[Final Network]
    end

    style Data fill:#e1f5fe
    style Match fill:#fff3e0
    style Label fill:#f3e5f5
    style Output fill:#e8f5e9
```

### Key Concepts

| Concept | Description |
|---------|-------------|
| **Bridge File** | Links local segment IDs to Overture GERS IDs with confidence scores |
| **M:N Matching** | Multiple segments on either side can match (different carriageway modeling or segmentation) |
| **Features** | 83 features across 17 categories in the shipped model: geometric, semantic, topological, alignment, and more. The engine's Spark model uses 38: 34 pair-local ones and 4 physical (bridge, tunnel, level) ones |
| **Labeling** | Human-in-the-loop training data creation via web UI |

## Quick Start

Match your own road data against Overture in three commands — **no training, no
dataset config, no clone**. A pretrained model ships inside the package (kept in
lockstep with the feature code by CI), so `stitch` works out of the box:

```bash
# 1. Install (until the first PyPI release is published, install from a clone
#    instead: pip install . — see docs/RELEASING.md)
pip install crosswalk-py

# 2. Fetch the Overture reference for your data's area (bbox derived automatically)
crosswalk fetch-overture --clip-target my_roads.parquet -o ref.parquet

# 3. Match — writes a GERS bridge table
crosswalk stitch -r ref.parquet -t my_roads.parquet -o bridge.parquet
```

`fetch-overture` also takes an explicit `--bbox xmin,ymin,xmax,ymax` and a
`--release` pin; the Overture release used is recorded in a `.meta.yaml` sidecar
next to the output.

### Your input file

`stitch` reads your road file through fixed column names. Both `stitch` and
`fetch-overture --clip-target` check the file before doing any work.

- **Format.** GeoParquet is best. A shapefile, GeoPackage or GeoJSON also works:
  anything that isn't Parquet is read with `geopandas.read_file`.
- **CRS.** The file must have a CRS. Any CRS works; the data is reprojected to a
  local UTM zone in metres. `stitch` stops with an error if the CRS is missing.
- **`id` (required).** One unique ID per road. It becomes `local_id` in the bridge
  and `id` in the unmatched report. If it's missing, `stitch` stops and lists the
  columns it found.
- **`names` (optional).** The street name: a plain string, or an Overture-style
  struct with a `primary` field. Without it fewer roads match, so `stitch`
  warns.
- **`class` (optional).** The road class in Overture's vocabulary: `motorway`,
  `trunk`, `primary`, `secondary`, `tertiary`, `residential`, `living_street`,
  `service`, `unclassified`, `track`, `footway`, `sidewalk`, `cycleway`, `path`,
  `pedestrian`, `bridleway`, `steps`, and the `_link` forms. Values outside that
  list can't be compared with Overture's, and `stitch` warns about them. If your
  data has no road class, leave the column out. `stitch` warns, because fewer
  roads match without it.
- **Geometry.** Lines. A MultiLineString is flattened to one line: parts that
  touch are merged, otherwise only the longest part is kept. Points, polygons
  and empty geometries are dropped.

To convert a shapefile with its own column names:

```python
import geopandas as gpd

roads = gpd.read_file("centrelines.shp")  # keeps the shapefile's CRS
roads = roads.rename(columns={"SEGMENT_ID": "id", "ST_NAME": "names"})
roads["id"] = roads["id"].astype(str)  # the bridge stores ids as strings
roads[["id", "names", "geometry"]].to_parquet("my_roads.parquet")
```

Next to the bridge (`bridge.parquet` above), `stitch` writes:

- `bridge_unmatched.parquet`: the roads without a confident match, with their
  `id`, `names` and `class`, the geometry (in the run's local UTM CRS) and an
  `unmatched_reason` (`no_match_found` or `low_confidence_review`);
- `bridge_groups.json` and `bridge_candidates.parquet`: the M:N groups and the
  scored candidates, for the review tools.

Each is named after the bridge file, so runs with different `-o` paths don't
overwrite each other. Without `-o`, the bridge goes to the current directory as
`<your file's name>_bridge.parquet`, and the other files are named to match.

Logs show INFO and above. Add `--verbose` for DEBUG.

### Full workflow (configured datasets, retraining)

For a *configured* dataset (YAML in `datasets/`) with labeling and retraining:

```bash
# 1. Fetch all data (target + Overture reference) for a dataset
crosswalk data fetch all us_boston_streets

# 2. Run matching (uses the bundled pretrained model by default;
#    writes data/output/us_boston_streets_bridge.parquet)
crosswalk stitch us_boston_streets

# 3. If match quality needs improvement, label more examples (auto-discovers datasets)
crosswalk ui

# 4. Retrain, then explicitly opt into the local artifact for an experiment
crosswalk train
crosswalk stitch ... --model-path data/models/matcher_model_combined.joblib
```

Production matching deliberately stays on the bundled, CI-validated artifact
even when `data/models/` contains a locally trained file. Use `--model-path` for
one run, or set `MATCHER_MODEL_PATH`, to opt into another artifact explicitly.

## Installation

```bash
pip install crosswalk-py        # from PyPI once published (console script is `crosswalk`)
pip install -e ".[dev]"         # from a clone, for development
```

Until the first PyPI release is published (see [docs/RELEASING.md](docs/RELEASING.md)),
install from a clone: `pip install .`

### System Dependencies

OSM data fetching requires `osmium-tool` for efficient PBF extraction:
```bash
# macOS
brew install osmium-tool

# Ubuntu/Debian
apt install osmium-tool
```

If not available, the system falls back to pyosmium (slower but no system deps).

### Optional Dependencies

The core install covers `stitch` and `fetch-overture` end to end (XGBoost and the
bundled pretrained model included). Extras add maintainer tooling:

```bash
# Polygon-to-centerline conversion (pygeoops)
pip install -e ".[ml]"

# For web UI (labeling, QA, review)
pip install -e ".[web]"

# All optional dependencies
pip install -e ".[dev,ml,web]"
```

## Workflow Details

### Step 1: Data Acquisition

Fetch Overture reference data and your local dataset. Local data typically comes from:
- State/county GIS portals (ArcGIS FeatureServers)
- OpenStreetMap extracts
- Internal road databases

```bash
# YAML-free: fetch the Overture reference for any area (see Quick Start)
crosswalk fetch-overture --clip-target my_roads.parquet -o ref.parquet
crosswalk fetch-overture --bbox -71.06,42.35,-71.03,42.37 -o ref.parquet

# Fetch all data (target + Overture reference) for a configured dataset
crosswalk data fetch all us_boston_streets

# Fetch target data only (from ArcGIS/WFS)
crosswalk data fetch target us_boston_streets
crosswalk data fetch target --prefix us_boston  # All datasets for a region

# Fetch reference data only (Overture by default)
crosswalk data fetch reference us_boston_streets
crosswalk data fetch reference us_boston_streets --source osm  # Use OSM instead

# List available datasets
crosswalk data fetch list
```

See [docs/DATASET_INGESTION.md](docs/DATASET_INGESTION.md) for detailed instructions on adding new datasets.

### Step 2: Stitch (Feature Computation + Matching + Optimization)

The shipped model uses 83 features for each candidate pair across 17 categories (`FEATURE_COLUMNS` in `config.py`). The engine (`engine/crosswalk_engine/`) computes the 34 pair-local ones, a subset of these, and its Spark model adds 4 physical ones (bridge, tunnel and level agreement, for OSM ways only) that aren't among the 83: 38 in all. All 83 by category:

| Category | Count | Examples |
|----------|-------|----------|
| Geometric | 9 | Hausdorff distance (mean, p95), buffer IoU (5m/15m), heading delta, angle histogram, edge distance RMSE |
| Name Similarity | 10 | Levenshtein, Jaro-Winkler, token sort, Soundex, Metaphone, presence flags, numeric match, route prefix |
| Class | 1 | Road class similarity |
| Endpoint/Connectivity | 3 | Min/max endpoint proximity, shared endpoint count |
| Lateral Offset | 3 | Median, IQR, 95th percentile |
| Topology | 22 | Degree features (incl. target-native), dead-end/intersection flags and matches, interior junction count/jaccard/position similarity, shared anchor count |
| Alignment Coverage | 5 | Ref/target/min/max coverage, coverage ratio |
| Graphlet | 2 | Network topology similarity, endpoint degree similarity |
| Clustering | 3 | Local clustering coefficient (ref/target), delta |
| Sinuosity | 3 | Ref/target sinuosity, delta |
| Heading Consistency | 3 | Ref/target consistency, delta |
| Vertex Density | 3 | Ref/target density, ratio |
| Length | 2 | Minimum length, aligned length |
| Shape Complexity | 3 | Ref/target complexity (significant turns), delta |
| Parallel Sibling | 5 | Parallel sibling detection, fraction, offset ratios, representation mismatch |
| Crossing Angle | 4 | Min crossing angle (ref/target), transverse neighbor fraction (ref/target) |
| Intersection Overlap | 2 | Post-node continuation distance, endpoint heading divergence |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete feature reference and computation architecture.

```bash
crosswalk stitch us_boston_streets                     # a configured dataset
crosswalk stitch us_boston_streets -p precision        # keep only links with confidence >= 0.7
crosswalk stitch -r ref.parquet -t my_roads.parquet -o bridge.parquet   # any two files
```

`-p` picks a stitch profile: `recall` writes every match and review row link picking returns,
`balanced` (the default) drops rows below 0.5 confidence, `precision` below 0.7. Pass a dataset name when
you can: the per-dataset prune (see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)) only runs
for a named dataset.

### Step 3: Labeling Loop

When match quality isn't sufficient, use the labeling UI to create training data:

```bash
# Launch web UI (auto-discovers all datasets with data in data/raw/)
crosswalk ui
```

Label pairs as `match`, `no_match`, or `unsure`, then retrain:

```bash
crosswalk train
crosswalk eval --scheme loro  # Grouped out-of-fold evaluation, leave one region out
```

### Step 4: Integration

Merge unmatched segments into the reference network:

```bash
crosswalk analyze integrate data/raw/overture_segments.parquet \
    -t boston_streets:data/output/boston_streets_bridge.parquet:data/output/boston_streets_unmatched.parquet:1 \
    -o data/integrated
```

### Dataset Classification

Discover class mappings for new datasets:

```bash
# Basic discovery - analyzes dataset structure
crosswalk class discover data/raw/new_dataset.parquet

# With match-based analysis (more accurate)
crosswalk class discover data/raw/new_dataset.parquet \
    --reference data/raw/overture_segments.parquet \
    --bridge data/output/new_dataset_bridge.parquet
```

## CLI Reference

### Top-Level Commands

| Command | Description |
|---------|-------------|
| `crosswalk stitch` | Run the stitch pipeline (pair matching + M:N optimization) |
| `crosswalk fetch-overture` | Fetch Overture road segments for a bbox (or `--clip-target`), no dataset YAML needed |
| `crosswalk train` | Train the 83-feature model on labeled data (optional — a pretrained model is bundled; `--ship` rebuilds the bundled one) |
| `crosswalk export-spark-model` | Train and export the engine's 38-feature model (`--ship` rebuilds the bundled one) |
| `crosswalk eval` | Grouped out-of-fold evaluation with `--scheme` (`loro` is the headline), or score an existing model on its holdout with `--model` |
| `crosswalk backfill` | Recompute features for labeled pairs (`--snapshot` to compute them from a pinned snapshot) |
| `crosswalk snapshot build/verify/migrate` | Pin the data label features are computed from, and map labels onto a new snapshot (carry, re-id or park) |
| `crosswalk blocking-recall` | Measure how many labelled matches survive candidate generation |
| `crosswalk train-resolver` | Experimental: train the learned M:N edge selector (not used in production) |
| `crosswalk ui` | Launch web UI (labeling, label review, integration QA) |
| `crosswalk version` | Show version information |

### Command Groups

| Group | Command | Description |
|-------|---------|-------------|
| **data** | `data fetch target` | Fetch local road data |
| | `data fetch reference` | Fetch Overture/OSM reference |
| | `data fetch all` | Fetch both target and reference |
| | `data fetch list` | List available datasets |
| | `data fetch overture` / `data fetch osm` | Fetch the Overture or OSM reference alone |
| | `data fetch verify` | Verify dataset configs are valid and reachable |
| | `data reclassify` | Fix wrong road class mappings in raw parquet and the data store |
| | `data stitch-*` | Stitching-label tools (batch, queue, rekey, reinterpret sets, pair bridge) |
| | `data topology` | Reconstruct network topology |
| | `data repair` | Repair topology issues |
| | `data quality` | Dataset quality fingerprint |
| | `data validate` | Validate data file versions |
| | `data cache` | Compute and cache features for dataset(s) |
| **analyze** | `analyze bridge` | Evaluate bridge file (matching output) quality |
| | `analyze screen` | Screen segments for valid network additions |
| | `analyze errors` | Analyze prediction errors and diagnose model issues |
| | `analyze labels` | Show label statistics across datasets |
| | `analyze integrate` | Integrate unmatched segments |
| | `analyze validate` | Run validation experiments (Overture provenance) |
| **class** | `class discover` | Discover class mappings |
| | `class update-mappings` | Derive class mappings from labelled matches |
| | `class suggest-mapping` | Suggest initial class mappings by keyword |
| **factory** | `factory run` | Stitch many datasets, versioned and resumable |
| | `factory reoptimize` | Re-run link picking from cached scores (~2 s) |
| | `factory delta` | Report GERS match churn between two factory releases |
| | `factory publish` | Assemble and sync the public bridge-table tree |
| | `factory status` | List factory releases and per-dataset summaries |
| **agent** | `agent batch` | Generate candidates for agent labeling |
| | `agent run` | Run agent on batch |
| | `agent import` | Import agent labels from CSV |
| | `agent consensus` | Analyze agent consensus |
| | `agent stitch-*`, `test-batch`, `sweep`, `eval-sweep`, `panel-stats`, `export` | Stitching panel runs and evaluation (see [docs/LABELLING.md](docs/LABELLING.md)) |

Run `crosswalk --help` or `crosswalk <command> --help` for detailed options.

## Project Structure

```
src/crosswalk/
├── cli/                # CLI entry point and command groups
├── config.py           # Pydantic settings & feature definitions (source of truth)
├── fetch/              # Data fetching (Overture, OSM, ArcGIS)
├── features/           # Feature computation (geometric, semantic, topological)
├── blocking/           # Candidate generation via spatial indexing
├── matching/           # 83-feature model (ml.py), grouping optimizer, interval assignment
├── pipeline/           # End-to-end pipeline orchestration
├── resolution/         # Bridge file generation
├── resolver/           # Experimental learned M:N edge selector (research only)
├── evaluation/         # Grouped evaluation harness (crosswalk eval --scheme)
├── factory/            # Batch, versioned stitching of many datasets (crosswalk factory)
├── _model/             # Shipped 83-feature model (joblib); the engine model is in engine/crosswalk_engine/_model/
├── topology/           # Network topology reconstruction
├── labeling/           # Label, feature, and data stores
├── datasets/           # Dataset configuration & discovery
├── integration/        # Unmatched segment integration
├── integration_qa/     # QA app for integration review
├── screen/             # Screening tests (water bodies, buildings, landcover)
├── quality/            # Quality metrics, fingerprinting, reports
├── post_integration/   # GPS drift detection, island detection, topology repair
├── validation/         # Ground-truth validation experiments
├── web/                # FastAPI + HTMX web UI (labeling, QA, review, audit, stitching)
├── agent_labeling/     # AI agent labeling batch generation
└── utils/              # Shared utilities

engine/                 # crosswalk_engine: alignment, 34 pair-local and 4 physical features, Spark-model scoring, link picking (self-contained)
│   └── examples/       #   Example scored pairs and picked links that copies of the engine check against
eval/manifests/         # Frozen fold assignments for crosswalk eval --scheme
datasets/               # YAML dataset configs (us_boston_streets.yaml, etc.)
labels/                 # Normalized training labels
│   ├── human/          #   Human labels (metadata CSV)
│   ├── agent/          #   Agent labels (metadata CSV)
│   ├── features/       #   Computed features (Parquet)
│   ├── data/           #   Raw pair data & geometries (Parquet)
│   ├── stitching/      #   Curated M:N group edge selections (CSV)
│   ├── migrations/     #   How labels map onto each pinned snapshot (snapshot migrate)
│   ├── snapshots/      #   Manifests of the pinned snapshots
│   └── auto/           #   Automatic training examples, not human labels (Parquet)
docs/                   # Architecture docs, dataset ingestion guide
research/               # Point-in-time research documents; finished one-off scripts in research/scripts/, superseded plans in research/history/
```

## Add your city

Every city that publishes a bridge table increases join-ability for everyone. The
recipe is deliberately lightweight — no new machinery, just a source entry and the
factory workflow:

1. **Describe the source** — add a dataset YAML under `datasets/` (see
   [docs/DATASET_INGESTION.md](docs/DATASET_INGESTION.md) for the template). The
   essentials: the **data URL** (ArcGIS/WFS/OGC/download), the modality (`road`,
   `sidewalk`, `bike`, `trail`), and the **local ID column** that keys the city's
   other datasets — that column becomes `local_id` in the bridge and is the whole
   point of the join.
2. **Clear the license** — add an entry to
   [`datasets/licenses.toml`](datasets/licenses.toml) with the source URL and
   status. A dataset stays `pending_review` (excluded from publication) until a
   human verifies the source terms and flips it to `approved` with a `license` +
   `attribution`. The publisher **never guesses a license** — clearing it once,
   publicly and machine-readably, is part of the product.
3. **Run and publish** — `crosswalk stitch` (or `crosswalk factory run` for batch)
   produces the bridge table; `crosswalk factory publish` license-gates it and
   assembles the public tree. See [docs/FACTORY.md](docs/FACTORY.md) and
   [docs/PUBLISHING.md](docs/PUBLISHING.md).

## Development

```bash
# Run tests
pytest tests/

# Timing-sensitive performance tests skip under the default parallel run
# (tests/performance/conftest.py); run them serially:
pytest tests/performance -n0

# Format and lint (CI lints the whole repo)
ruff format . && ruff check .
```

See [AGENTS.md](AGENTS.md) for development workflow and commit conventions, and [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for the feature addition checklist.

## License

See [LICENSE](LICENSE) for details.
