"""The holdout: datasets kept out of development numbers until their one read.

There are two kinds, and one mechanism for both:

- ``HOLDOUT_REGIONS`` is the *current* holdout: datasets that development leaves out, and that
  ``--include-holdout`` (``include_holdout=True``) brings back for a read. **It is empty
  since 2026-12-11.** The v1.0 holdout below was read once that day and is spent, so its
  datasets rejoined development. With no current holdout, ``--include-holdout`` has nothing to
  bring back, and the commands that offer it refuse it (:func:`require_current_holdout`).
- ``RESERVED_HOLDOUT_DATASETS`` are set aside for the NEXT holdout (Sapporo, 2026-12-10). It
  needs more blind labels before it can be read. Every reader leaves them out,
  ``--include-holdout`` never brings them back, and ``train --ship`` / ``export-spark-model``
  never train on them. They stay out until they are promoted into ``HOLDOUT_REGIONS`` (and
  ``docs/FEATURE_STUDY.md``) by hand; there is no flag for them.

``V1_READ_REGIONS`` keeps the record of the spent holdout: the 7 regions and 9 datasets that
``docs/FEATURE_STUDY.md`` froze on 2026-12-06, read once for v1.0 on 2026-12-11
(``docs/V1_HOLDOUT_REGISTRATION.md``). The study's frozen record,
``research/feature_study_2026-12/holdout.json`` (with the hash of the frozen key list), stays as
it was; a unit test checks that the two lists agree. Research scripts that reproduce results
from before 2026-12-11 use it: ``research/v1_gate_2026-12/`` through :func:`v1_read_holdout`,
to rebuild the development side of that read.

This module is the single source of truth for these lists in ``src/``. While a holdout is
current, ``crosswalk eval``, ``crosswalk train`` (not ``--ship``), ``crosswalk analyze errors``,
``eval_utils.run_loo_by_type_cv`` and the tuning and physical-feature scripts leave it out unless
``--include-holdout`` is passed, and say which way each run went. ``crosswalk eval --stitch``
refuses it, and datasets in a holdout or reserved city.

Label readers enforce this by default. The bulk loaders (``LabelStore.load_all``,
``load_human_labels``, ``load_agent_labels``, ``FeatureStore.load_all``,
``StitchingLabelStore.load_all``) and :func:`label_partitions` take a ``purpose``
(:data:`LabelPurpose`) and leave out :func:`label_exclusions` for it: ``"development"`` (the
default) drops the current holdout and the reserved datasets, ``include_holdout=True`` brings the
current holdout back, ``"ship"`` drops only the reserved datasets, and only the whole-set
mechanics (``"backfill"``, ``"snapshot"``, ``"label_maintenance"``) read every partition.
``tests/unit/test_holdout_readers.py`` fails on any other way of reading ``labels/`` and on
any opt-in that isn't in its reviewed allowlist.

Nothing here opens a holdout or reserved label file: run records (:func:`holdout_record`) name
datasets only, and count no rows.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Literal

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

#: Datasets reserved for the next holdout. Always excluded from development, evaluation and
#: shipping until promoted into :data:`HOLDOUT_REGIONS`.
RESERVED_HOLDOUT_DATASETS: frozenset[str] = frozenset({"jp_sapporo_roads"})


def require_current_holdout() -> None:
    """Raise ``ValueError`` when there is no current holdout for ``--include-holdout``.

    The flag only ever brings back :data:`HOLDOUT_REGIONS`, never the reserved datasets, so
    with no current holdout it would change nothing. Refusing it keeps a run from looking as if
    it included the next holdout.
    """
    if HOLDOUT_DATASETS:
        return
    raise ValueError(
        "--include-holdout: there is no current holdout. The v1.0 holdout was read on "
        f"{V1_READ_DATE} and rejoined development, so its datasets are already in every run. "
        "The datasets reserved for the next holdout (RESERVED_HOLDOUT_DATASETS) have no "
        "opt-in; promote them into crosswalk.evaluation.holdout.HOLDOUT_REGIONS by hand for "
        "their read."
    )


@contextmanager
def v1_read_holdout() -> Iterator[None]:
    """Make the v1.0 read's datasets the current holdout again, inside the ``with`` block.

    For ``research/v1_gate_2026-12/``, which rebuilds the development side of that read (the
    development twin and its folds) exactly as it ran, and for tests of the holdout mechanism.
    Every reader looks the current holdout up in this module when it runs, so the whole
    mechanism applies in this process: loaders, ``exclude_holdout`` and ``include_holdout``.
    Worker processes don't see it, so load labels inside the block, not in workers. Not for
    development work, and not thread-safe.
    """
    global HOLDOUT_REGIONS, HOLDOUT_DATASETS
    saved = HOLDOUT_REGIONS, HOLDOUT_DATASETS
    HOLDOUT_REGIONS, HOLDOUT_DATASETS = dict(V1_READ_REGIONS), V1_READ_DATASETS
    try:
        yield
    finally:
        HOLDOUT_REGIONS, HOLDOUT_DATASETS = saved


def excluded_datasets(include_holdout: bool = False) -> frozenset[str]:
    """Datasets a development or evaluation run leaves out.

    The reserved datasets are always out; the current holdout (empty since 2026-12-11) is
    out unless ``include_holdout``.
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


def holdout_record(labels_dir: Path, include: bool) -> dict[str, Any]:
    """What a run did with the holdout, for its summary and console output."""
    present = holdout_datasets_present(labels_dir)
    return {
        "holdout_included": bool(include),
        "holdout_datasets": sorted(HOLDOUT_DATASETS),
        "reserved_holdout_datasets": sorted(RESERVED_HOLDOUT_DATASETS),
        "holdout_datasets_present": present,
        "holdout_datasets_excluded": [] if include else present,
    }


def holdout_warning() -> str:
    """The console warning for ``--include-holdout``.

    Raises ``ValueError`` when there is no current holdout (:func:`require_current_holdout`),
    so every command that warns before using the holdout refuses the flag instead.
    """
    require_current_holdout()
    regions = ", ".join(HOLDOUT_REGIONS)
    return (
        f"--include-holdout: this run uses the current holdout ({len(HOLDOUT_REGIONS)} "
        f"regions, {len(HOLDOUT_DATASETS)} datasets: {regions}). Those labels are kept "
        "for its one read; numbers from this run spend them and are not development numbers."
    )
