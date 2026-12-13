"""``fetch.include``: keep only rows whose column holds an allowed value (an allow-list).

Christchurch keeps ``ServiceStatus == "In Service"`` this way, so a status the council adds
later is dropped rather than slipping in, as it would through an ``exclude`` list.
"""

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from crosswalk.datasets.schema import FetchConfig
from crosswalk.fetch.arcgis import _transform_to_overture_schema
from crosswalk.fetch.target import _transform_download_data


def _gdf():
    line = LineString([(172.6, -43.5), (172.61, -43.5)])
    return gpd.GeoDataFrame(
        {"OID": [1, 2, 3], "ServiceStatus": ["In Service", "Proposed", "Something New"]},
        geometry=[line, line, line],
        crs="EPSG:4326",
    )


def _arcgis(**kwargs):
    base = dict(
        id_prefix="x",
        name_column=None,
        class_column=None,
        class_mapping=None,
        subclass_column=None,
        subclass_mapping=None,
        level_column=None,
        bridge_column=None,
        tunnel_column=None,
        status_column=None,
        status_mapping=None,
        source_name="test",
        id_column="OID",
    )
    return _transform_to_overture_schema(_gdf(), **{**base, **kwargs})


def test_arcgis_include_keeps_only_allowed_values():
    out = _arcgis(include={"ServiceStatus": ["In Service"]})
    assert [t["OID"] for t in out["source_tags"]] == [1]


def test_arcgis_include_on_a_missing_column_fails_closed():
    with pytest.raises(ValueError, match="include"):
        _arcgis(include={"NoSuchColumn": ["x"]})


def test_download_include_keeps_only_allowed_values():
    config = FetchConfig(id_prefix="x", id_column="OID", include={"ServiceStatus": ["In Service"]})
    out = _transform_download_data(_gdf(), config, source_name="test")
    assert len(out) == 1


def test_include_is_in_the_schema():
    import json
    from pathlib import Path

    schema = json.loads(
        (Path(__file__).parents[2] / "datasets/schema/dataset.schema.json").read_text()
    )
    fetch = schema["properties"]["fetch"]
    props = fetch.get("properties") or schema["$defs"][fetch["$ref"].split("/")[-1]]["properties"]
    assert "include" in props
