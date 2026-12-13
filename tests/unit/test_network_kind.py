"""Each dataset declares what its lines are for the engine's link picking (rule 3b)."""

from __future__ import annotations

import pytest
from crosswalk_engine.contract import NETWORK_KINDS
from pydantic import ValidationError

from crosswalk.datasets.schema import (
    DatasetConfig,
    get_datasets_dir,
    list_dataset_configs,
    load_dataset_config,
    network_kind_of,
)

# Sidewalk inventories: physical sidewalk (and crossing) lines, which never match a street.
SIDEWALKS = {
    "co_bogota_sidewalks",
    "sg_singapore_footpaths",
    "us_austin_sidewalks",
    "us_boston_sidewalks",
    "us_fort_collins_sidewalks",
    "us_philadelphia_sidewalks",
    "us_seattle_sidewalks",
}
# Walking and cycling routes and lanes, which may be drawn on a street and then match it.
# Geneva's pedestrian network is typed ``sidewalk`` but holds routes drawn on streets.
ROUTES = {
    "ch_geneva_pedestrian_network",
    "ch_geneva_hiking_routes",
    "ch_grand_geneva_cycle_schema",
    "co_bogota_bike_network",
    "fr_france_winter_hiking_traces",
    "us_boston_bike_network",
    "us_frisco_trails",
}


def _configs():
    return {
        name: load_dataset_config(get_datasets_dir() / f"{name}.yaml")
        for name in list_dataset_configs()
    }


def test_every_dataset_that_isnt_roads_declares_its_kind():
    """A dataset typed sidewalk, trail or bike must say what it is: its type can't (Geneva's
    pedestrian network is typed sidewalk and holds routes)."""
    configs = _configs()
    for name, config in configs.items():
        declared = "network_kind" in config.model_fields_set
        if config.type != "road" or name in SIDEWALKS | ROUTES:
            assert declared, f"{name} ({config.type}) must declare network_kind"


def test_the_declarations():
    found = {name: config.network_kind for name, config in _configs().items()}
    assert {n for n, k in found.items() if k == "sidewalks"} == SIDEWALKS
    assert {n for n, k in found.items() if k == "routes"} == ROUTES
    assert set(found.values()) <= set(NETWORK_KINDS)


def test_roads_unless_declared():
    assert network_kind_of("us_boston_streets") == "roads"
    assert network_kind_of("us_seattle_sidewalks") == "sidewalks"
    assert network_kind_of("no_such_dataset") == "roads"
    assert network_kind_of(None) == "roads"


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError, match="network_kind must be one of"):
        DatasetConfig(name="xx_test", network_kind="streets")
