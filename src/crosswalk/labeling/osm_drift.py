"""Automatic training examples from OSM changes (``labels/auto/osm_drift``).

Each row pairs an OSM way that changed after an Overture release with a segment of
that release. The verdict comes from OSM history and Overture's ``sources``, not from
a person, so these rows are training data only: they never enter a holdout, a human
label count or ``labels/human``. See ``labels/auto/osm_drift/README.md``.
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from ..config import FEATURE_COLUMNS, FEATURE_VERSION

OSM_DRIFT_DATASET = "osm_drift"


def osm_drift_path(labels_dir: Path | str) -> Path:
    return Path(labels_dir) / "auto" / OSM_DRIFT_DATASET / "data.parquet"


def load_osm_drift_examples(
    labels_dir: Path | str,
    *,
    exclude_countries: Iterable[str] = (),
    exclude_test_tiles: bool = True,
) -> pd.DataFrame:
    """Load the examples, leaving out ``exclude_countries`` (two-letter codes).

    With ``exclude_test_tiles`` (development; a shipping refit passes False), the examples
    in a test tile are left out too (``crosswalk.evaluation.holdout.drop_test_tile_auto_rows``).

    Raises:
        FileNotFoundError: the examples are not in ``labels_dir``.
        ValueError: they don't fit the current feature contract. ``crosswalk
            backfill`` can't recompute them: the network features need the OSM and
            Overture extracts they were built from.
    """
    path = osm_drift_path(labels_dir)
    if not path.is_file():
        raise FileNotFoundError(f"No OSM-drift examples at {path}")
    df = pd.read_parquet(path)
    missing = sorted(set(FEATURE_COLUMNS) - set(df.columns))
    stale = int((df["feature_version"] != FEATURE_VERSION).sum())
    if missing or stale:
        raise ValueError(
            f"{path} doesn't fit feature_version={FEATURE_VERSION}: {stale}/{len(df)} rows "
            f"are stale and {len(missing)} features are missing {missing[:5]}. `crosswalk "
            "backfill` doesn't cover these rows; rebuild them as described in the README "
            "beside the file, or train with --no-osm-examples."
        )
    if not df["label"].isin(["match", "no_match"]).all():
        raise ValueError(f"{path} has labels other than match and no_match")
    if df[FEATURE_COLUMNS].isna().all(axis=1).any():
        raise ValueError(f"{path} has rows without any features")
    from ..evaluation.holdout import drop_test_tile_auto_rows

    df = drop_test_tile_auto_rows(df, labels_dir, exclude=exclude_test_tiles)
    return df[~df["country"].isin(set(exclude_countries))].assign(dataset=OSM_DRIFT_DATASET)
