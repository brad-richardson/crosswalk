"""The engine model's automatic OSM training examples (``labels/auto/osm_physical``).

The engine model (the Spark-portable one) trains on the human labels, the committed
OSM-drift examples (``labels/auto/osm_drift``) and the OSM pairs of the December 2026
physical-feature study: drift-style pairs and source-linked pairs from 17 areas. No person
labelled the OSM rows; they are training rows only and never enter a holdout, a human
label count or ``labels/human``. See ``labels/auto/osm_physical/README.md``.

Two rules come with them, both from that study (arm "Cm"):

- **Weight.** The OSM rows together weigh as much as the human rows they are trained
  with, half for drift pairs (the committed examples and the study's) and half for
  source-linked pairs.
- **Masking.** The physical values are hidden (NaN) on about half the OSM rows, chosen by
  a hash of the pair, so the model keeps a geometry-only rule for targets that declare no
  physical domain, such as most city datasets.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ENGINE_PHYSICAL_FEATURES, FEATURE_VERSION, SPARK_PORTABLE_FEATURES
from .osm_drift import load_osm_drift_examples

OSM_PHYSICAL_DATASET = "osm_physical"
#: Weight groups: each gets half the human rows' total weight.
OSM_GROUPS = ("drift", "source_linked")
#: Share of the OSM rows whose physical values training hides.
MASK_SHARE = 0.5


def osm_physical_dir(labels_dir: Path | str) -> Path:
    return Path(labels_dir) / "auto" / OSM_PHYSICAL_DATASET


def engine_osm_examples_present(labels_dir: Path | str) -> bool:
    """Whether ``labels_dir`` holds every file the engine's OSM rows come from."""
    from .osm_drift import osm_drift_path

    folder = osm_physical_dir(labels_dir)
    return all(
        path.is_file()
        for path in (
            osm_drift_path(labels_dir),
            folder / "data.parquet",
            folder / "drift_examples.parquet",
        )
    )


def load_engine_osm_examples(
    labels_dir: Path | str,
    *,
    exclude_countries: Iterable[str] = (),
    mask: bool = True,
    exclude_test_tiles: bool = True,
) -> pd.DataFrame:
    """The OSM rows the engine model trains on, with ``osm_group`` and ``region``.

    The committed drift examples within 10 km of a canary case or 50 km of a holdout city
    are left out (as in the study). With ``mask``, physical values are hidden on about
    half the rows (:func:`physical_hidden`). With ``exclude_test_tiles`` (development; a
    shipping refit passes False), rows in a test tile are left out
    (``crosswalk.evaluation.holdout.drop_test_tile_auto_rows``).

    Raises:
        FileNotFoundError: A file is missing.
        ValueError: The files don't fit the current feature contract or each other.
    """
    exclude = set(exclude_countries)
    folder = osm_physical_dir(labels_dir)
    drift = load_osm_drift_examples(
        labels_dir, exclude_countries=exclude, exclude_test_tiles=exclude_test_tiles
    )
    side = pd.read_parquet(folder / "drift_examples.parquet")
    keys = ["target_id", "gers_id"]
    drift = drift.merge(
        side[[*keys, "region", "excluded", *ENGINE_PHYSICAL_FEATURES]],
        on=keys,
        how="left",
        validate="1:1",
        indicator=True,
    )
    if (drift.pop("_merge") != "both").any():
        raise ValueError(f"{folder / 'drift_examples.parquet'} doesn't cover every drift example")
    drift = drift[drift.pop("excluded").isna()].assign(osm_group="drift")

    new = pd.read_parquet(folder / "data.parquet")
    columns = [*SPARK_PORTABLE_FEATURES, *ENGINE_PHYSICAL_FEATURES]
    missing = sorted(set(columns) - set(new.columns))
    stale = int((new["feature_version"] != FEATURE_VERSION).sum())
    if missing or stale:
        raise ValueError(
            f"{folder / 'data.parquet'} doesn't fit feature_version={FEATURE_VERSION}: "
            f"{stale}/{len(new)} rows are stale and {missing[:5]} are missing. Rebuild it "
            "as its README says."
        )
    if not new["label"].isin(["match", "no_match"]).all():
        raise ValueError(f"{folder / 'data.parquet'} has labels other than match and no_match")
    new = new[~new["country"].isin(exclude)].assign(
        dataset=OSM_PHYSICAL_DATASET,
        osm_group=np.where(new["set"] == "drift", "drift", "source_linked"),
    )
    from ..evaluation.holdout import drop_test_tile_auto_rows

    new = drop_test_tile_auto_rows(new, labels_dir, exclude=exclude_test_tiles)
    out = pd.concat([drift, new], ignore_index=True, sort=False)
    if mask:
        hidden = physical_hidden(out)
        out.loc[hidden, ENGINE_PHYSICAL_FEATURES] = np.nan
    return out


def physical_hidden(rows: pd.DataFrame) -> np.ndarray:
    """Rows whose physical values training hides: a fixed half, by a hash of the pair."""
    keys = rows["target_id"].astype(str) + "|" + rows["gers_id"].astype(str)
    return np.array(
        [
            int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < MASK_SHARE
            for k in keys
        ],
        dtype=bool,
    )


def osm_weights(groups: np.ndarray, n_human: int) -> np.ndarray:
    """Per-row weights: each OSM group present weighs half of ``n_human`` in total.

    With only one group present it weighs ``n_human`` alone, so the OSM rows together
    always weigh as much as the human rows.
    """
    groups = np.asarray(groups)
    weights = np.zeros(len(groups), dtype=np.float32)
    present = [g for g in OSM_GROUPS if (groups == g).any()]
    for group in present:
        rows = groups == group
        weights[rows] = n_human / len(present) / rows.sum()
    return weights
