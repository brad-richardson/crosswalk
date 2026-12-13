"""The holdout: labels kept out of development numbers until they are read.

Since 2026-12-12 the current holdout is the **test tiles**: about a fifth of the map tiles of
every labelled dataset (:mod:`crosswalk.evaluation.tile_split`). There is one mechanism for
every kind of holdout:

- :data:`CURRENT_TEST_SPLIT` is the tile split in force. Development leaves the pair labels
  of its test tiles out (human and agent labels, and their features), and
  ``--include-holdout`` (``include_holdout=True``) brings them back, with a warning. The test
  tiles are a release test set: read them for a candidate model that trained without them,
  not to choose features or parameters.
- ``HOLDOUT_REGIONS`` holds whole datasets out the same way. **It is empty since
  2026-12-11.** The v1.0 holdout below was read once that day and is spent, so its datasets
  rejoined development.
- ``RESERVED_HOLDOUT_DATASETS`` are datasets set aside for a later holdout: every reader
  leaves them out, ``--include-holdout`` never brings them back, and ``train --ship`` /
  ``export-spark-model --ship`` never train on them, and no candidate picker offers their
  pairs (:func:`candidate_lines_in_test_tiles`). Sapporo (``jp_sapporo_roads``, reserved
  2026-12-10) joined development on 2026-12-12 and got test tiles like any other dataset.
  **Since 2026-12-13 it holds Christchurch** (``nz_christchurch_streets``, Brad): the
  held-out region for link-level tests, to be labelled blind, whole road by whole road.

**The audit rule** (Brad, 2026-12-12): a label tool that picks pairs by model score or model
disagreement never offers a test-tile pair: out-of-fold disagreement audits, rule-driven
audit selection, agent batches and candidate pickers. Its development loaders already drop
them; tools that pick unlabelled candidates call
:func:`crosswalk.evaluation.tile_split.lines_in_test_tiles`. A person may still label or
correct a test-tile pair by hand.

``V1_READ_REGIONS`` keeps the record of the spent holdout: the 7 regions and 9 datasets that
``docs/FEATURE_STUDY.md`` froze on 2026-12-06, read once for v1.0 on 2026-12-11
(``docs/V1_HOLDOUT_REGISTRATION.md``), with ``V1_READ_RESERVED`` (Sapporo), which that read
left out. The study's frozen record, ``research/feature_study_2026-12/holdout.json`` (with the
hash of the frozen key list), stays as it was; a unit test checks that the two lists agree.
:func:`v1_read_holdout` restores that state (the v1.0 datasets held out, Sapporo reserved, no
tile split) for ``research/v1_gate_2026-12/``, which rebuilds the development side of that
read.

This module is the single source of truth for these lists in ``src/``. ``crosswalk eval``,
``crosswalk train`` (not ``--ship``), ``export-spark-model`` (not ``--ship``), ``crosswalk
analyze errors``, ``eval_utils.run_loo_by_type_cv`` and the tuning and physical-feature
scripts leave the holdout out unless ``--include-holdout`` is passed, and say which way each
run went. ``crosswalk eval --stitch`` refuses holdout datasets; stitching labels are group
labels with no stored geometry, so the tile split doesn't apply to them.

Label readers enforce this by default. The bulk loaders (``LabelStore.load_all``,
``load_human_labels``, ``load_agent_labels``, ``FeatureStore.load_all``,
``StitchingLabelStore.load_all``) and :func:`label_partitions` take a ``purpose``
(:data:`LabelPurpose`) and leave out :func:`label_exclusions` for it: ``"development"`` (the
default) drops the current holdout and the reserved datasets, ``include_holdout=True`` brings the
current holdout back, ``"ship"`` drops only the reserved datasets, and only the whole-set
mechanics (``"backfill"``, ``"snapshot"``, ``"label_maintenance"``) read every partition.
The pair-label loaders also drop test-tile rows when :func:`excludes_test_tiles` says so
(:func:`drop_test_tile_rows`). ``tests/unit/test_holdout_readers.py`` fails on any other way
of reading ``labels/`` and on any opt-in that isn't in its reviewed allowlist.

Run records (:func:`holdout_record`) name datasets and the split's definition only, and count
no rows.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from loguru import logger

from .tile_split import TILE_SPLIT, TileSplit, pair_sides

#: The v1.0 read's holdout: region (a city or natural area) -> its datasets, as frozen on
#: 2026-12-06 and read once on 2026-12-11. Development data since then; kept as the record.
V1_READ_REGIONS: dict[str, tuple[str, ...]] = {
    "berlin": ("de_berlin_roads",),
    "tokyo": ("jp_tokyo_emergency_roads",),
    "bogota": ("co_bogota_roads", "co_bogota_bike_network"),
    "seattle": ("us_seattle_sidewalks",),
    "geneva": ("ch_geneva_hiking_routes", "ch_geneva_pedestrian_network"),
    "frisco": ("us_frisco_trails",),
    "nairobi": ("ke_nairobi_roads",),
}
V1_READ_DATASETS: frozenset[str] = frozenset(
    d for datasets in V1_READ_REGIONS.values() for d in datasets
)
#: When the v1.0 read ran and its holdout rejoined development.
V1_READ_DATE = "2026-12-11"

#: The current holdout: region -> datasets left out of development, with an
#: ``--include-holdout`` opt-in. Empty since the v1.0 read (2026-12-11).
HOLDOUT_REGIONS: dict[str, tuple[str, ...]] = {}
HOLDOUT_DATASETS: frozenset[str] = frozenset(
    d for datasets in HOLDOUT_REGIONS.values() for d in datasets
)

#: Datasets reserved for a later holdout. Always excluded from development, evaluation and
#: shipping until promoted into :data:`HOLDOUT_REGIONS`. Sapporo left it for development on
#: 2026-12-12. Christchurch (Brad, 2026-12-13) is the held-out region for link-level tests:
#: an unseen country whose council draws divided arterials as one centreline where Overture
#: splits them. ``tests/unit/test_christchurch_reserved.py`` checks it stays out.
RESERVED_HOLDOUT_DATASETS: frozenset[str] = frozenset({"nz_christchurch_streets"})
#: What was reserved when the v1.0 holdout was read (2026-12-11): that read left it out.
V1_READ_RESERVED: frozenset[str] = frozenset({"jp_sapporo_roads"})

#: The tile split in force: its test tiles are the current holdout (since 2026-12-12).
#: ``None`` inside :func:`v1_read_holdout`.
CURRENT_TEST_SPLIT: TileSplit | None = TILE_SPLIT


def require_current_holdout() -> None:
    """Raise ``ValueError`` when there is no current holdout for ``--include-holdout``.

    The flag only ever brings back the test tiles and :data:`HOLDOUT_REGIONS`, never the
    reserved datasets, so with neither it would change nothing. Refusing it keeps a run from
    looking as if it included a holdout.
    """
    if HOLDOUT_DATASETS or CURRENT_TEST_SPLIT is not None:
        return
    raise ValueError(
        "--include-holdout: there is no current holdout (no test tiles and no held-out "
        "datasets), so the flag would change nothing. Datasets reserved for a later holdout "
        "(RESERVED_HOLDOUT_DATASETS) have no opt-in."
    )


def excludes_test_tiles(
    purpose: LabelPurpose = "development", include_holdout: bool = False
) -> bool:
    """Whether a reader with this ``purpose`` leaves the test-tile pairs out.

    Development does, unless ``include_holdout``; ``"ship"`` and the whole-set purposes read
    them; nothing does while no split is current (inside :func:`v1_read_holdout`).
    """
    return CURRENT_TEST_SPLIT is not None and purpose == "development" and not include_holdout


def drop_test_tile_rows(
    df: pd.DataFrame,
    labels_dir: Path | str,
    *,
    purpose: LabelPurpose = "development",
    include_holdout: bool = False,
) -> pd.DataFrame:
    """``df`` without its test-tile pairs, when ``purpose`` leaves them out.

    ``df`` needs ``dataset`` and ``target_id``; ``labels_dir`` is the labels root (its
    ``data/`` holds the target lines). A pair whose target line has no stored geometry has no
    tile: it stays, with a warning, since its side can't be known.
    """
    if df.empty or not excludes_test_tiles(purpose, include_holdout):
        return df
    if "dataset" not in df.columns or "target_id" not in df.columns:
        raise ValueError("drop_test_tile_rows needs dataset and target_id columns")
    split = CURRENT_TEST_SPLIT
    assert split is not None
    sides = pair_sides(df, labels_dir, split)["side"].to_numpy()
    unknown = int((sides == "unknown").sum())
    if unknown and (Path(labels_dir) / "data").is_dir():
        logger.warning(
            f"{unknown} label rows have no stored target geometry, so no test tile; they "
            "stay in development (run crosswalk backfill to store it)"
        )
    return df[sides != "test"]


#: Test-tile pairs no test read scores (Brad, 2026-12-12): the 54 that the December 2026
#: audits picked for review by model or by rule (52 changed, 2 confirmed), before the split
#: existed. They stay in their test tiles, so development never trains on them; ``--ship``
#: trains on them like every label. One row per pair, with its ledger and the reason.
UNSCORED_TEST_PAIRS_PATH = Path(__file__).with_name("unscored_test_pairs.csv")


def unscored_test_pairs() -> frozenset[tuple[str, str, str]]:
    """``(dataset, gers_id, target_id)`` of the test-tile pairs no test read scores."""
    rows = pd.read_csv(UNSCORED_TEST_PAIRS_PATH, dtype=str)
    return frozenset(map(tuple, rows[["dataset", "gers_id", "target_id"]].to_numpy()))


def drop_unscored_test_pairs(df: pd.DataFrame) -> pd.DataFrame:
    """``df`` without the pairs of :data:`UNSCORED_TEST_PAIRS_PATH`, while a split is current.

    For every read that scores test-tile pairs (``eval --model --include-holdout``,
    ``eval --scheme --include-holdout``, ``research/tile_split_2026-12/measure.py test``).
    """
    if df.empty or CURRENT_TEST_SPLIT is None:
        return df
    keys = zip(
        df["dataset"].astype(str),
        df["gers_id"].astype(str),
        df["target_id"].astype(str),
        strict=True,
    )
    out = unscored_test_pairs()
    keep = [k not in out for k in keys]
    if not all(keep):
        logger.info(
            f"Leaving out {len(keep) - sum(keep)} test-tile pairs picked for review by a model or "
            "a rule before the split (holdout.UNSCORED_TEST_PAIRS_PATH)"
        )
    return df[keep]


#: The committed label tree, wherever the process runs from. Audit pickers read the stored
#: target lines here, so a run from another directory can't silently skip nothing.
REPO_LABELS_DIR = Path(__file__).resolve().parents[3] / "labels"


def _stored_lines_dir(labels_dir: Path | str) -> Path:
    data = Path(labels_dir) / "data"
    if not data.is_dir():
        raise FileNotFoundError(
            f"The audit rule needs the stored target lines in {data} to find the test tiles, "
            "and there are none. Point the tool at the labels directory (labels/data in Git "
            "LFS: git lfs pull)."
        )
    return data


def candidate_lines_in_test_tiles(
    dataset: str,
    geometries: Any,
    crs: Any = None,
    *,
    target_ids: Iterable[Any] | None = None,
    labels_dir: Path | str | None = None,
) -> Any:
    """For candidate pickers: which candidates the audit rule keeps out.

    The audit rule (2026-12-12): a tool that picks pairs by model score or disagreement never
    offers a test-tile pair, labelled or not. ``geometries`` are the candidates' target lines
    (a GeoSeries, or shapely geometries in ``crs``, lon/lat when ``None``). A candidate is out
    when its line lies in a test tile, when it has no geometry (fails closed), or, with
    ``target_ids``, when its line is labelled and its stored point is in a test tile (a source
    refresh may have moved the line since). Every candidate of a reserved or held-out dataset
    is out, split or no split: its pairs are labelled blind, never picked by a model.
    Otherwise all ``False`` while no split is current.
    """
    import numpy as np

    from .tile_split import is_test_tile, line_tiles, pair_tiles

    if dataset in excluded_datasets():
        return np.ones(len(geometries), dtype=bool)
    if CURRENT_TEST_SPLIT is None:
        return np.zeros(len(geometries), dtype=bool)
    import geopandas as gpd

    series = (
        geometries
        if isinstance(geometries, gpd.GeoSeries)
        else gpd.GeoSeries(list(geometries), crs=crs or "EPSG:4326")
    )
    if series.crs is not None and series.crs.to_epsg() != 4326:
        series = series.to_crs("EPSG:4326")
    tiles = line_tiles(series.to_numpy(), CURRENT_TEST_SPLIT)
    out = np.array([t == "" or is_test_tile(dataset, t, CURRENT_TEST_SPLIT) for t in tiles], bool)
    if target_ids is not None:
        labels_dir = REPO_LABELS_DIR if labels_dir is None else labels_dir
        _stored_lines_dir(labels_dir)
        stored = pair_tiles(labels_dir, [dataset], CURRENT_TEST_SPLIT)
        held = set(stored.loc[stored["test"].astype(bool), "target_id"])
        out |= np.array([str(t) in held for t in target_ids], dtype=bool)
    return out


def audit_excluded(df: pd.DataFrame, labels_dir: Path | str | None = None) -> Any:
    """For audit pickers: which labelled pairs (``dataset``, ``target_id``) they must not offer.

    The audit rule (2026-12-12): test-tile pairs, and pairs whose tile isn't known (no stored
    target line, or no dataset), so the rule fails closed. ``labels_dir`` defaults to the
    repo's (:data:`REPO_LABELS_DIR`), wherever the process runs. Raises ``FileNotFoundError``
    when it has no stored target lines. Every pair of a reserved dataset is out, split or no
    split (fails closed). Otherwise all ``False`` while no split is current.
    """
    import numpy as np

    if df.empty:
        return np.zeros(len(df), dtype=bool)
    datasets = df["dataset"].fillna("").astype(str).to_numpy()
    withheld = np.isin(datasets, list(RESERVED_HOLDOUT_DATASETS))
    if CURRENT_TEST_SPLIT is None:
        return withheld
    labels_dir = REPO_LABELS_DIR if labels_dir is None else labels_dir
    _stored_lines_dir(labels_dir)
    frame = pd.DataFrame({"dataset": datasets, "target_id": df["target_id"].astype(str).to_numpy()})
    in_test = (
        pair_sides(frame, labels_dir, CURRENT_TEST_SPLIT)["side"] != "development"
    ).to_numpy()
    return in_test | withheld


def labelled_pairs_excluded_from_audit(
    dataset: str, pairs: list[tuple[str, str]], labels_dir: Path | str | None = None
) -> Any:
    """:func:`audit_excluded` for ``(gers_id, target_id)`` pairs of one dataset."""
    frame = pd.DataFrame(
        {"dataset": dataset, "gers_id": [p[0] for p in pairs], "target_id": [p[1] for p in pairs]}
    )
    return audit_excluded(frame, labels_dir)


def all_test_tiles(labels_dir: Path | str) -> frozenset[str]:
    """Every tile that is a test tile of some labelled dataset under ``labels_dir``.

    Reads ``labels/data`` geometry only. Empty while no split is current.
    """
    if CURRENT_TEST_SPLIT is None:
        return frozenset()
    from .tile_split import pair_tiles

    tiles = pair_tiles(labels_dir, labelled_datasets(Path(labels_dir)), CURRENT_TEST_SPLIT)
    return frozenset(tiles.loc[tiles["test"].astype(bool), "tile"])


def drop_test_tile_auto_rows(
    rows: pd.DataFrame, labels_dir: Path | str, *, exclude: bool = True
) -> pd.DataFrame:
    """Automatic OSM rows (``labels/auto``) without those lying in a test tile.

    No person labelled them and they never score, but one in a test tile shares streets,
    and often Overture segments, with test pairs, so development training leaves it out
    (``exclude``); a shipping refit keeps it. The row's tile is that of its OSM way's midpoint
    (``target_wkb`` in the UTM zone ``epsg``), and it is out when that tile is a test tile of
    any labelled dataset.
    """
    if not exclude or rows.empty or CURRENT_TEST_SPLIT is None:
        return rows
    import numpy as np
    import pyproj
    import shapely

    from .tile_split import tile_ids

    held = all_test_tiles(labels_dir)
    if not held:
        return rows
    lon = np.full(len(rows), np.nan)
    lat = np.full(len(rows), np.nan)
    epsg = rows["epsg"].to_numpy()
    for code in pd.unique(epsg):
        at = np.flatnonzero(epsg == code)
        lines = shapely.from_wkb(rows["target_wkb"].to_numpy()[at])
        mid = shapely.line_interpolate_point(lines, 0.5, normalized=True)
        to_lonlat = pyproj.Transformer.from_crs(int(code), 4326, always_xy=True)
        lon[at], lat[at] = to_lonlat.transform(shapely.get_x(mid), shapely.get_y(mid))
    inside = np.isin(tile_ids(lon, lat, CURRENT_TEST_SPLIT.zoom), list(held))
    if inside.any():
        logger.info(f"Leaving out {int(inside.sum())} automatic OSM rows in test tiles")
    return rows[~inside]


@contextmanager
def v1_read_holdout() -> Iterator[None]:
    """Restore the holdout as the v1.0 read had it, inside the ``with`` block.

    The v1.0 datasets are the current holdout again, Sapporo is reserved again (with the
    datasets reserved now, which had no labels then, so the read is unchanged)
    (:data:`V1_READ_RESERVED`), and no tile split applies. For ``research/v1_gate_2026-12/``,
    which rebuilds the development side of that read (the development twin and its folds)
    exactly as it ran, and for tests of the holdout mechanism. Every reader looks the current
    holdout up in this module when it runs, so the whole mechanism applies in this process:
    loaders, ``exclude_holdout`` and ``include_holdout``. Worker processes don't see it, so
    load labels inside the block, not in workers. Not for development work, and not
    thread-safe.
    """
    global HOLDOUT_REGIONS, HOLDOUT_DATASETS, RESERVED_HOLDOUT_DATASETS, CURRENT_TEST_SPLIT
    saved = HOLDOUT_REGIONS, HOLDOUT_DATASETS, RESERVED_HOLDOUT_DATASETS, CURRENT_TEST_SPLIT
    HOLDOUT_REGIONS, HOLDOUT_DATASETS = dict(V1_READ_REGIONS), V1_READ_DATASETS
    # Datasets reserved since (Christchurch, 2026-12-13) stay reserved: research scripts
    # build training frames in here, and they had no labels at the read.
    RESERVED_HOLDOUT_DATASETS = V1_READ_RESERVED | saved[2]
    CURRENT_TEST_SPLIT = None
    try:
        yield
    finally:
        HOLDOUT_REGIONS, HOLDOUT_DATASETS, RESERVED_HOLDOUT_DATASETS, CURRENT_TEST_SPLIT = saved


def excluded_datasets(include_holdout: bool = False) -> frozenset[str]:
    """Whole datasets a development or evaluation run leaves out.

    The reserved datasets are always out; the held-out datasets (none since 2026-12-11) are
    out unless ``include_holdout``. The test tiles are left out row by row
    (:func:`drop_test_tile_rows`).
    """
    if include_holdout:
        return RESERVED_HOLDOUT_DATASETS
    return HOLDOUT_DATASETS | RESERVED_HOLDOUT_DATASETS


#: Why a reader loads labels. ``"development"`` (every reader's default) is evaluation,
#: training, tuning, analysis, agent batches and review pages; ``"ship"`` is the refit of a
#: shipped model (``train --ship``, ``export-spark-model --ship``), which uses the holdout
#: after it is measured; ``"backfill"``, ``"snapshot"`` and ``"label_maintenance"`` (label
#: import, corrections, rekeys and migrations) are the whole-set mechanics, the only readers
#: that see the reserved datasets.
LabelPurpose = Literal["development", "ship", "backfill", "snapshot", "label_maintenance"]

#: Purposes that read every partition, the reserved datasets included. None of them shows,
#: trains on or scores a verdict.
WHOLE_SET_PURPOSES: frozenset[str] = frozenset({"backfill", "snapshot", "label_maintenance"})


def label_exclusions(
    purpose: LabelPurpose = "development", include_holdout: bool = False
) -> frozenset[str]:
    """Datasets a label reader with this ``purpose`` leaves out.

    ``include_holdout`` applies to ``"development"`` only (an explicit ``--include-holdout``
    run); the other purposes refuse it, so it can't be read as a second opt-in.
    """
    if include_holdout and purpose != "development":
        raise ValueError(f"include_holdout applies to purpose='development' only, not {purpose!r}")
    if purpose == "development":
        return excluded_datasets(include_holdout)
    if purpose == "ship":
        return RESERVED_HOLDOUT_DATASETS
    if purpose in WHOLE_SET_PURPOSES:
        return frozenset()
    raise ValueError(f"Unknown label purpose {purpose!r}; expected one of {LabelPurpose}")


def refuse_excluded(
    datasets: Iterable[str],
    *,
    include_holdout: bool = False,
    purpose: LabelPurpose = "development",
) -> None:
    """Raise ``ValueError`` naming the requested datasets this reader may not load.

    For commands that take a dataset name: a reserved dataset is always refused, a holdout
    dataset unless ``include_holdout``. The message names datasets only.
    """
    blocked = sorted(set(datasets) & label_exclusions(purpose, include_holdout))
    if not blocked:
        return
    reserved = [d for d in blocked if d in RESERVED_HOLDOUT_DATASETS]
    held = [d for d in blocked if d not in RESERVED_HOLDOUT_DATASETS]
    parts = []
    if reserved:
        parts.append(
            f"{reserved} are reserved for the next holdout and are never read here "
            "(crosswalk.evaluation.holdout.RESERVED_HOLDOUT_DATASETS)"
        )
    if held:
        hint = (
            "; pass --include-holdout where the command offers it"
            if purpose == "development"
            else ""
        )
        parts.append(f"{held} belong to the current holdout{hint}")
    raise ValueError(". ".join(parts) + ".")


def refuse_reserved(datasets: Iterable[str]) -> None:
    """Raise ``ValueError`` naming any reserved dataset in ``datasets``.

    For review queues that may serve the current holdout blind but never a reserved dataset,
    whose labels come from a design of their own: the stitching review queue
    (``crosswalk data stitch-batch`` and the ``/stitching-review`` pages).
    """
    blocked = sorted(set(datasets) & RESERVED_HOLDOUT_DATASETS)
    if blocked:
        raise ValueError(
            f"{blocked} are reserved for the next holdout and are never queued for review "
            "(crosswalk.evaluation.holdout.RESERVED_HOLDOUT_DATASETS)."
        )


def reader_exclusions(
    *,
    purpose: LabelPurpose = "development",
    include_holdout: bool = False,
    required_datasets: Collection[str] | None = None,
    exclude_datasets: Collection[str] | None = None,
) -> set[str]:
    """The datasets a bulk label loader skips: the caller's ``exclude_datasets`` plus
    :func:`label_exclusions` for ``purpose``.

    Asking for an excluded dataset by name (``required_datasets``) raises rather than
    returning a frame without it.
    """
    guarded = label_exclusions(purpose, include_holdout)
    if required_datasets is not None:
        refuse_excluded(
            {str(d) for d in required_datasets} - {str(d) for d in exclude_datasets or ()},
            include_holdout=include_holdout,
            purpose=purpose,
        )
    return {str(d) for d in exclude_datasets or ()} | set(guarded)


def partition_dataset(partition: Path) -> str:
    """The dataset of a Hive partition directory (``dataset=<id>``)."""
    return Path(partition).name.removeprefix("dataset=")


def label_partitions(
    root: Path,
    *,
    purpose: LabelPurpose = "development",
    include_holdout: bool = False,
) -> list[Path]:
    """The ``dataset=*`` partition directories under a label root that ``purpose`` may read.

    The one way to walk ``labels/{human,agent,features,stitching,votes}`` (or another
    partitioned label root) outside the bulk loaders; sorted by name.
    """
    root = Path(root)
    if not root.is_dir():
        return []
    excluded = label_exclusions(purpose, include_holdout)
    return [
        p
        for p in sorted(root.glob("dataset=*"), key=lambda path: path.name)
        if p.is_dir() and partition_dataset(p) not in excluded
    ]


def labelled_datasets(labels_dir: Path) -> list[str]:
    """Datasets with a human-label partition under ``labels_dir`` (names only)."""
    human = Path(labels_dir) / "human"
    if not human.is_dir():
        return []
    return sorted(p.name.split("=", 1)[1] for p in human.glob("dataset=*") if p.is_dir())


def holdout_datasets_present(labels_dir: Path) -> list[str]:
    """The holdout datasets with a human-label partition under ``labels_dir`` (names only).

    Nothing of a partition is opened: a run record names the datasets it left out, and never
    counts their rows.
    """
    return sorted(HOLDOUT_DATASETS & set(labelled_datasets(labels_dir)))


def holdout_city_overlap(datasets: Iterable[str]) -> dict[str, str]:
    """Datasets outside the holdout that share a city with it (or with a reserved
    dataset): dataset -> city.

    The holdout is whole regions, so a new labelled dataset in a holdout city would bring
    that city's geography into development. Datasets missing from ``regions.toml`` are
    skipped here; the harness rejects them when it looks up their geography.
    """
    from .regions import load_regions

    regions = load_regions()
    # The reserved datasets' cities count too: they are the next holdout's regions.
    withheld = HOLDOUT_DATASETS | RESERVED_HOLDOUT_DATASETS
    cities = {regions[d]["city"] for d in withheld if d in regions}
    return {
        d: regions[d]["city"]
        for d in sorted(set(datasets) - withheld)
        if d in regions and regions[d]["city"] in cities
    }


def check_no_holdout_city_overlap(labels_dir: Path) -> None:
    """Refuse a development run when a non-holdout labelled dataset is in a holdout or
    reserved city."""
    refuse_holdout_city_overlap(labelled_datasets(labels_dir))


def refuse_holdout_city_overlap(datasets: Iterable[str]) -> None:
    """:func:`check_no_holdout_city_overlap` for datasets already in hand."""
    overlap = holdout_city_overlap(datasets)
    if overlap:
        hint = ", or pass --include-holdout" if HOLDOUT_DATASETS else ""
        raise ValueError(
            "Labelled datasets share a city with the current holdout or a dataset reserved "
            f"for the next one: {overlap}. Decide whether they join it "
            "(crosswalk.evaluation.holdout, and docs/FEATURE_STUDY.md) before running "
            f"development evaluation{hint}."
        )


def current_split_definition() -> dict[str, Any] | None:
    """The current tile split's definition, or ``None`` when none applies."""
    return CURRENT_TEST_SPLIT.definition() if CURRENT_TEST_SPLIT is not None else None


def holdout_record(labels_dir: Path, include: bool) -> dict[str, Any]:
    """What a run did with the holdout, for its summary and console output."""
    present = holdout_datasets_present(labels_dir)
    return {
        "holdout_included": bool(include),
        "holdout_datasets": sorted(HOLDOUT_DATASETS),
        "reserved_holdout_datasets": sorted(RESERVED_HOLDOUT_DATASETS),
        "holdout_datasets_present": present,
        "holdout_datasets_excluded": [] if include else present,
        "test_split": current_split_definition(),
        "test_tiles_excluded": excludes_test_tiles("development", include),
    }


def holdout_warning() -> str:
    """The console warning for ``--include-holdout``.

    Raises ``ValueError`` when there is no current holdout (:func:`require_current_holdout`),
    so every command that warns before using the holdout refuses the flag instead.
    """
    require_current_holdout()
    parts = []
    if CURRENT_TEST_SPLIT is not None:
        parts.append(f"the test tiles (split {CURRENT_TEST_SPLIT.version})")
    if HOLDOUT_DATASETS:
        regions = ", ".join(HOLDOUT_REGIONS)
        parts.append(
            f"{len(HOLDOUT_REGIONS)} held-out regions, {len(HOLDOUT_DATASETS)} datasets: {regions}"
        )
    return (
        f"--include-holdout: this run uses the current holdout ({'; '.join(parts)}). Those "
        "labels are the release test set; numbers from this run are not development numbers, "
        "and must not steer feature, parameter or label choices."
    )
