"""The feature-study holdout: 7 regions, 9 datasets kept out of development numbers.

``docs/FEATURE_STUDY.md`` froze these datasets on 2026-12-06 for its stage-4 read. Their
labels are never used for selection, tuning, calibration or screening, so
``crosswalk eval``, ``crosswalk train`` (not ``--ship``), ``crosswalk analyze errors``,
``eval_utils.run_loo_by_type_cv`` and the tuning and physical-feature scripts leave them
out unless ``--include-holdout`` (``include_holdout=True``) is passed, and say which way
each run went. ``crosswalk eval --stitch`` refuses them, and datasets in a holdout city.

This module is the single source of truth for the dataset list in ``src/``. The
study's frozen record, ``research/feature_study_2026-12/holdout.json`` (with the hash
of the frozen key list), stays as it was; a unit test checks that the two lists agree.

``RESERVED_HOLDOUT_DATASETS`` are datasets set aside for the NEXT holdout (Sapporo, 2026-12-10).
Sapporo has 40 blind hand labels (2026-12-10) in ``labels/human``, like any other dataset, but
it is not in the frozen study record, so it is a separate set.
Every path that leaves out the holdout also leaves them out, ``--include-holdout`` does not
bring them back, and ``train --ship`` / ``export-spark-model`` do not train on them (the
current holdout is shipped after it is measured; a reserved dataset has not been). They stay
out until they are promoted into ``HOLDOUT_REGIONS`` (and ``docs/FEATURE_STUDY.md``) by
hand; there is no flag for them.

Nothing here keeps a holdout verdict: :func:`holdout_label_rows` only counts CSV records.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path
from typing import Any

#: Holdout region (a city or natural area) -> its datasets, as frozen on 2026-12-06.
HOLDOUT_REGIONS: dict[str, tuple[str, ...]] = {
    "berlin": ("de_berlin_roads",),
    "tokyo": ("jp_tokyo_emergency_roads",),
    "bogota": ("co_bogota_roads", "co_bogota_bike_network"),
    "seattle": ("us_seattle_sidewalks",),
    "geneva": ("ch_geneva_hiking_routes", "ch_geneva_pedestrian_network"),
    "frisco": ("us_frisco_trails",),
    "nairobi": ("ke_nairobi_roads",),
}
HOLDOUT_DATASETS: frozenset[str] = frozenset(
    d for datasets in HOLDOUT_REGIONS.values() for d in datasets
)

#: Datasets reserved for the next holdout. Always excluded from development, evaluation and
#: shipping until promoted into :data:`HOLDOUT_REGIONS`.
RESERVED_HOLDOUT_DATASETS: frozenset[str] = frozenset({"jp_sapporo_roads"})


def excluded_datasets(include_holdout: bool = False) -> frozenset[str]:
    """Datasets a development or evaluation run leaves out.

    The reserved datasets are always out; the feature-study holdout is out unless
    ``include_holdout``.
    """
    if include_holdout:
        return RESERVED_HOLDOUT_DATASETS
    return HOLDOUT_DATASETS | RESERVED_HOLDOUT_DATASETS


def labelled_datasets(labels_dir: Path) -> list[str]:
    """Datasets with a human-label partition under ``labels_dir`` (names only)."""
    human = Path(labels_dir) / "human"
    if not human.is_dir():
        return []
    return sorted(p.name.split("=", 1)[1] for p in human.glob("dataset=*") if p.is_dir())


def holdout_label_rows(labels_dir: Path) -> dict[str, int]:
    """Human-label rows per holdout dataset present under ``labels_dir``.

    A CSV record count (any verdict, parked rows included), not the number of match/no_match
    labels a run would score. No field is kept, so no verdict is read.
    """
    counts = {}
    for ds in sorted(HOLDOUT_DATASETS & set(labelled_datasets(labels_dir))):
        path = Path(labels_dir) / "human" / f"dataset={ds}" / "data.csv"
        if not path.is_file():
            counts[ds] = 0
            continue
        with open(path, newline="", encoding="utf-8", errors="replace") as f:
            counts[ds] = max(sum(1 for _ in csv.reader(f)) - 1, 0)
    return counts


def holdout_city_overlap(datasets: Iterable[str]) -> dict[str, str]:
    """Datasets outside the holdout that share a city with it: dataset -> city.

    The holdout is whole regions, so a new labelled dataset in a holdout city would bring
    that city's geography into development. Datasets missing from ``regions.toml`` are
    skipped here; the harness rejects them when it looks up their geography.
    """
    from .regions import load_regions

    regions = load_regions()
    cities = {regions[d]["city"] for d in HOLDOUT_DATASETS if d in regions}
    return {
        d: regions[d]["city"]
        for d in sorted(set(datasets) - HOLDOUT_DATASETS)
        if d in regions and regions[d]["city"] in cities
    }


def check_no_holdout_city_overlap(labels_dir: Path) -> None:
    """Refuse a development run when a non-holdout labelled dataset is in a holdout city."""
    refuse_holdout_city_overlap(labelled_datasets(labels_dir))


def refuse_holdout_city_overlap(datasets: Iterable[str]) -> None:
    """:func:`check_no_holdout_city_overlap` for datasets already in hand."""
    overlap = holdout_city_overlap(datasets)
    if overlap:
        raise ValueError(
            f"Labelled datasets share a city with the feature-study holdout: {overlap}. "
            "Decide whether they join the holdout (crosswalk.evaluation.holdout, and "
            "docs/FEATURE_STUDY.md) before running development evaluation, or pass "
            "--include-holdout."
        )


def holdout_record(labels_dir: Path, include: bool) -> dict[str, Any]:
    """What a run did with the holdout, for its summary and console output."""
    rows = holdout_label_rows(labels_dir)
    return {
        "holdout_included": bool(include),
        "holdout_datasets": sorted(HOLDOUT_DATASETS),
        "reserved_holdout_datasets": sorted(RESERVED_HOLDOUT_DATASETS),
        "holdout_datasets_present": sorted(rows),
        "holdout_datasets_excluded": [] if include else sorted(rows),
        "holdout_label_rows_excluded": 0 if include else int(sum(rows.values())),
    }


def holdout_warning() -> str:
    """The console warning for ``--include-holdout``."""
    regions = ", ".join(HOLDOUT_REGIONS)
    return (
        f"--include-holdout: this run uses the feature-study holdout ({len(HOLDOUT_REGIONS)} "
        f"regions, {len(HOLDOUT_DATASETS)} datasets: {regions}). Those labels are reserved "
        "for the stage-4 read (docs/FEATURE_STUDY.md); numbers from this run spend them and "
        "are not development numbers."
    )
