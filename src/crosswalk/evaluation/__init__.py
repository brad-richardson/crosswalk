"""Grouped evaluation harness (roadmap 0.3).

``crosswalk eval --scheme ...`` scores a feature set and parameter set with
out-of-fold predictions under a grouping scheme, and reports pooled, per-dataset
and per-region metrics with cluster-bootstrap confidence intervals.

Schemes:

- ``seg``: 5 folds over segment components (pairs sharing a segment stay together).
- ``spatial``: 5 folds over segment components merged with H3 res-6 cells (~36 km2).
- ``lodo``: leave one dataset out.
- ``locity``: leave one city out (same-city datasets held out together).
- ``locountry``: leave one country out.
- ``loro``: leave one region out. The headline generalisation number.

Any datasets reserved for a later holdout are left out of every run, and so is the current
holdout (:mod:`crosswalk.evaluation.holdout`) unless ``include_holdout`` /
``--include-holdout`` is passed. Since 2026-12-12 the current holdout is the test tiles
(:mod:`crosswalk.evaluation.tile_split`): about a fifth of the map tiles of every dataset.
The v1.0 holdout (7 regions, 9 datasets) was read once on 2026-12-11 and rejoined
development.

Geography comes from ``regions.toml`` in this package. ``seg`` and ``spatial``
fold assignments are deterministic hashes of each component and can be frozen in
a versioned manifest (see :mod:`crosswalk.evaluation.folds`).
"""

from .folds import SCHEMES, Fold, ManifestConflictError, build_manifest, make_folds
from .harness import EvalFrame, load_eval_frame, run_oof
from .holdout import RESERVED_HOLDOUT_DATASETS, V1_READ_DATASETS, V1_READ_REGIONS
from .metrics import pair_metrics, paired_cluster_bootstrap, summarize
from .regions import dataset_geography, load_regions

__all__ = [
    "RESERVED_HOLDOUT_DATASETS",
    "SCHEMES",
    "V1_READ_DATASETS",
    "V1_READ_REGIONS",
    "EvalFrame",
    "Fold",
    "ManifestConflictError",
    "build_manifest",
    "dataset_geography",
    "load_eval_frame",
    "load_regions",
    "make_folds",
    "pair_metrics",
    "paired_cluster_bootstrap",
    "run_oof",
    "summarize",
]
