"""Dataset geography (city, country, region) from the checked-in ``regions.toml``."""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

REGIONS_PATH = Path(__file__).with_name("regions.toml")
GEOGRAPHY_KEYS = ("city", "country", "region")


@lru_cache(maxsize=1)
def load_regions(path: Path = REGIONS_PATH) -> dict[str, dict[str, str]]:
    """Map dataset name -> {"city", "country", "region"}."""
    with open(path, "rb") as f:
        data = tomllib.load(f)
    datasets = data.get("datasets", {})
    for name, geo in datasets.items():
        missing = [k for k in GEOGRAPHY_KEYS if not geo.get(k)]
        if missing:
            raise ValueError(f"{path}: dataset {name!r} is missing {missing}")
    return {name: {k: str(geo[k]) for k in GEOGRAPHY_KEYS} for name, geo in datasets.items()}


def dataset_geography(dataset: str) -> dict[str, str]:
    """Geography for one dataset; raises KeyError naming the file to update."""
    regions = load_regions()
    if dataset not in regions:
        raise KeyError(
            f"Dataset {dataset!r} has no entry in {REGIONS_PATH}. Add its city, "
            "country and region before evaluating it."
        )
    return regions[dataset]
