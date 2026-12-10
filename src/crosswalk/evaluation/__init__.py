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

The feature-study holdout (:mod:`crosswalk.evaluation.holdout`: 7 regions, 9 datasets)
is left out of every run unless ``include_holdout`` / ``--include-holdout`` is passed.

Geography comes from ``regions.toml`` in this package. ``seg`` and ``spatial``
fold assignments are deterministic hashes of each component and can be frozen in
a versioned manifest (see :mod:`crosswalk.evaluation.folds`).
"""

from .folds import SCHEMES, Fold, ManifestConflictError, build_manifest, make_folds
from .harness import EvalFrame, load_eval_frame, run_oof
from .holdout import HOLDOUT_DATASETS, HOLDOUT_REGIONS
from .metrics import pair_metrics, paired_cluster_bootstrap, summarize
from .regions import dataset_geography, load_regions

__all__ = [
    "HOLDOUT_DATASETS",
    "HOLDOUT_REGIONS",
    "SCHEMES",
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
