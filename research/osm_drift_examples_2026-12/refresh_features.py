"""Recompute the features of the committed OSM-drift examples, keeping every row.

After a FEATURE_VERSION bump, rebuild the pairs (classify.py and build_pairs.py, README.md),
then run this instead of select_examples.py: it takes each committed example's features
from the rebuilt pairs by (area, way_id, gers_id), checks that both lines are unchanged, and
leaves every other column (the label, the kind, the lines) as it was.
Usage: DRIFT_OUT=<results> refresh_features.py labels/auto/osm_drift/data.parquet
"""

import os
import sys
from pathlib import Path

import pandas as pd

from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION

KEY = ["area", "way_id", "gers_id"]


def main() -> None:
    path = Path(sys.argv[1])
    examples = pd.read_parquet(path)
    files = sorted(Path(os.environ["DRIFT_OUT"]).glob("*_pairs.parquet"))
    pairs = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    pairs = pairs.rename(columns={"region": "area"}).drop_duplicates(KEY)
    new = examples[KEY].merge(
        pairs[[*KEY, "ref_wkb", "target_wkb", "feature_version", *FEATURE_COLUMNS]],
        on=KEY,
        how="left",
    )
    missing = new["feature_version"].isna()
    if missing.any():
        raise SystemExit(f"{missing.sum()} examples aren't among the rebuilt pairs")
    for column in ("ref_wkb", "target_wkb"):
        if not (new[column].to_numpy() == examples[column].to_numpy()).all():
            raise SystemExit(f"{column} differs: the pairs weren't rebuilt from the same inputs")
    if set(new["feature_version"]) != {FEATURE_VERSION}:
        raise SystemExit(f"rebuilt pairs are at {set(new['feature_version'])}")
    before = examples[FEATURE_COLUMNS].astype(float)
    examples[FEATURE_COLUMNS] = new[FEATURE_COLUMNS].astype(float).to_numpy()
    examples["feature_version"] = FEATURE_VERSION
    changed = ~(
        (before == examples[FEATURE_COLUMNS]) | (before.isna() & examples[FEATURE_COLUMNS].isna())
    )
    print(f"{changed.any(axis=1).sum()} of {len(examples)} examples changed a feature")
    examples.to_parquet(path, index=False, compression="zstd")


if __name__ == "__main__":
    main()
