"""The engine must pick the example links that copies of it check against."""

import json
from pathlib import Path

import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import pick_links

PATH = Path(__file__).parents[2] / "engine" / "examples" / "picked_links.json"
AREAS = json.loads(PATH.read_text(encoding="utf-8"))
REGENERATE = "if this change is intended, run scripts/build_engine_link_examples.py"


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
def test_picks_the_example_links(area):
    pairs = pd.DataFrame(area["pairs"], dtype=object)
    for column in ("geometry", "base_geometry"):
        pairs[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
        )
    links = pick_links(pairs, min_probability=area["min_probability"])
    expected = pd.DataFrame(area["links"])
    assert links.index.tolist() == expected["row"].tolist(), REGENERATE
    assert links["group"].tolist() == expected["group"].tolist(), REGENERATE
    assert links["component"].tolist() == expected["component"].tolist(), REGENERATE


def test_the_examples_cover_several_areas():
    assert {area["place"] for area in AREAS} >= {"mid_latitude", "far_north", "antimeridian"}
    assert all(area["links"] for area in AREAS)
