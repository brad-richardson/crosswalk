"""The PMGSY Thrissur dataset config: road classes and ids (in_thrissur_pmgsy_roads).

The rows imitate the source shapefile (Road_DRRP2, datameet mirror of the 2022 PMGSY
snapshot): ER_ID, RoadCatego with PMGSY's RR(...) prefix on its own rural roads, and
roads drawn as several parts that repeat ER_ID with the same attributes.
"""

from __future__ import annotations

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from crosswalk.datasets.schema import get_dataset_config
from crosswalk.fetch.target import _transform_download_data
from crosswalk.utils.spatial_id import compute_spatial_suffix

DATASET = "in_thrissur_pmgsy_roads"


@pytest.fixture(scope="module")
def fetch_config():
    config = get_dataset_config(DATASET)
    assert config is not None and config.fetch is not None
    return config.fetch


def _rows(er_ids, categories, lines):
    return gpd.GeoDataFrame(
        {
            "ER_ID": er_ids,
            "DRRP_ROAD_": [f"code{i}" for i in range(len(er_ids))],
            "RoadCatego": categories,
            "RoadName": [f"Road {i}" for i in range(len(er_ids))],
            "RoadOwner": ["KRRDA"] * len(er_ids),
            "geometry": lines,
        },
        crs="EPSG:4326",
    )


def _transform(gdf, fetch_config):
    return _transform_download_data(
        gdf, fetch_config=fetch_config, source_name=DATASET, dataset_type="road"
    )


def test_road_categories_map_to_overture_classes(fetch_config):
    categories = ["NH", "SH", "MDR", "RR(ODR)", "RR(VR)", "RR(TRACK)", "OT", None]
    lines = [
        LineString([(76.2 + 0.01 * i, 10.5), (76.2 + 0.01 * i, 10.51)])
        for i in range(len(categories))
    ]
    result = _transform(_rows(list(range(1, len(categories) + 1)), categories, lines), fetch_config)

    assert list(result["class"]) == [
        "trunk",
        "primary",
        "secondary",
        "unclassified",  # RR(ODR): rural ODRs are tagged like village roads in Overture
        "unclassified",
        "track",
        "unknown",  # OT: "other", no class
        "unknown",  # missing category
    ]
    assert result["names"].iloc[0] == {"primary": "Road 0"}
    # Attributes the config doesn't map (road code, owner) stay in source_tags.
    assert result["source_tags"].iloc[0]["DRRP_ROAD_"] == "code0"
    assert result["source_tags"].iloc[0]["RoadOwner"] == "KRRDA"


def test_road_parts_sharing_er_id_keep_distinct_ids(fetch_config):
    # ER_ID 885965 in the 2022 file: two parts of one road meeting end to end, about
    # 1.7 km and 1.0 km long. Their midpoints fall in different H3 cells, so the
    # spatial suffix keeps both, and both point back to the same source record.
    junction = (76.21798, 10.45900)
    parts = [
        LineString([(76.21652, 10.44510), junction]),
        LineString([(76.20890, 10.45956), junction]),
    ]
    result = _transform(_rows([885965, 885965], ["RR(VR)", "RR(VR)"], parts), fetch_config)

    assert len(result) == 2
    assert result["id"].is_unique
    assert all(i.startswith("in_thrissur_pmgsy_885965_") for i in result["id"])
    assert [s[0]["record_id"] for s in result["sources"]] == ["885965", "885965"]


def test_road_parts_in_one_h3_cell_collapse(fetch_config):
    # Why the YAML says to re-check before widening the bbox: two parts of one ER_ID
    # whose midpoints share an H3 cell get the same id, and fetch keeps the first.
    parts = [
        LineString([(76.2000, 10.5000), (76.2010, 10.5000)]),
        LineString([(76.2010, 10.5000), (76.2020, 10.5000)]),
    ]
    assert compute_spatial_suffix(parts[0]) == compute_spatial_suffix(parts[1])
    result = _transform(_rows([1, 1], ["RR(VR)", "RR(VR)"], parts), fetch_config)

    assert len(result) == 1
