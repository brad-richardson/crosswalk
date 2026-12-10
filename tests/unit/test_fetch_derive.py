"""Tests for source-specific derived columns (``fetch.derive``)."""

import json
import zipfile
from unittest.mock import MagicMock, patch

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString

from crosswalk.datasets.schema import DatasetConfig, FetchConfig, SourceConfig, get_dataset_config
from crosswalk.fetch.derive import (
    SAPPORO_ID_COLUMN,
    SAPPORO_KIND_COLUMN,
    apply_derivation,
    derive_jp_sapporo_roads,
)

# Kinds _sapporo_kind can return.
SAPPORO_KINDS = {
    "prefectural_major",
    "prefectural_general",
    "city_major",
    "city_wide",
    "city",
    "pedestrian_road",
    "cycle_road",
    "shared_path",
    "other",
}


def _row(route_type, ward, number, name, line, width_min=8.0, in_service="-"):
    return {
        "路線区分": route_type,
        "区コード": ward,
        "路線番号": number,
        "路線名": name,
        "幅員最小": width_min,
        "幅員最大": width_min,
        "供用区分": in_service,
        "geometry": line,
    }


def _sapporo_frame(rows):
    return gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")


EAST = LineString([(141.30, 43.05), (141.31, 43.05)])
WEST = LineString([(141.20, 43.06), (141.21, 43.06)])
MIDDLE = LineString([(141.25, 43.04), (141.26, 43.04)])


class TestSapporoIds:
    def test_single_part_route_gets_part_one(self):
        gdf = derive_jp_sapporo_roads(_sapporo_frame([_row("3", "20", "03775", "x線", EAST)]))
        assert gdf[SAPPORO_ID_COLUMN].tolist() == ["3-20-03775-1"]

    def test_parts_numbered_west_to_east_whatever_the_row_order(self):
        rows = [
            _row("2", "00", "00273", "一般道道花畔札幌線", EAST),
            _row("2", "00", "00273", "一般道道花畔札幌線", WEST),
            _row("2", "00", "00273", "一般道道花畔札幌線", MIDDLE),
        ]
        ids = derive_jp_sapporo_roads(_sapporo_frame(rows))[SAPPORO_ID_COLUMN].tolist()
        assert ids == ["2-00-00273-3", "2-00-00273-1", "2-00-00273-2"]

        reordered = derive_jp_sapporo_roads(_sapporo_frame(rows[::-1]))
        by_geom = dict(zip(reordered.geometry.to_wkt(), reordered[SAPPORO_ID_COLUMN], strict=True))
        assert by_geom[WEST.wkt] == "2-00-00273-1"
        assert by_geom[MIDDLE.wkt] == "2-00-00273-2"
        assert by_geom[EAST.wkt] == "2-00-00273-3"

    def test_part_number_ignores_line_direction(self):
        rows = [
            _row("3", "30", "00655", "中央支線７号線", EAST),
            _row("3", "30", "00655", "中央支線７号線", WEST),
        ]
        flipped = [
            _row("3", "30", "00655", "中央支線７号線", LineString(EAST.coords[::-1])),
            _row("3", "30", "00655", "中央支線７号線", LineString(WEST.coords[::-1])),
        ]
        a = derive_jp_sapporo_roads(_sapporo_frame(rows))[SAPPORO_ID_COLUMN].tolist()
        b = derive_jp_sapporo_roads(_sapporo_frame(flipped))[SAPPORO_ID_COLUMN].tolist()
        assert a == b == ["3-30-00655-2", "3-30-00655-1"]

    def test_same_bbox_west_edge_breaks_tie_on_south_edge(self):
        north = LineString([(141.20, 43.10), (141.21, 43.11)])
        south = LineString([(141.20, 43.00), (141.21, 43.01)])
        rows = [
            _row("3", "45", "00049", "山本線", north),
            _row("3", "45", "00049", "山本線", south),
        ]
        ids = derive_jp_sapporo_roads(_sapporo_frame(rows))[SAPPORO_ID_COLUMN].tolist()
        assert ids == ["3-45-00049-2", "3-45-00049-1"]

    def test_rows_without_geometry_are_dropped_before_numbering(self):
        rows = [
            _row("3", "20", "03775", "x線", None),
            _row("3", "20", "03775", "x線", EAST),
            _row("3", "20", "03775", "x線", LineString()),
        ]
        gdf = derive_jp_sapporo_roads(_sapporo_frame(rows))
        assert gdf[SAPPORO_ID_COLUMN].tolist() == ["3-20-03775-1"]

    def test_route_type_keeps_prefectural_and_city_numbers_apart(self):
        rows = [
            _row("2", "00", "00082", "主要道道西野真駒内清田線", EAST),
            _row("3", "00", "00082", "仮線", WEST),
        ]
        ids = derive_jp_sapporo_roads(_sapporo_frame(rows))[SAPPORO_ID_COLUMN].tolist()
        assert ids == ["2-00-00082-1", "3-00-00082-1"]

    def test_multilinestring_part_is_numbered_like_a_line(self):
        multi = MultiLineString([WEST.coords, MIDDLE.coords])
        rows = [
            _row("3", "30", "00669", "中野街道線", EAST),
            _row("3", "30", "00669", "中野街道線", multi),
        ]
        ids = derive_jp_sapporo_roads(_sapporo_frame(rows))[SAPPORO_ID_COLUMN].tolist()
        assert ids == ["3-30-00669-2", "3-30-00669-1"]

    @pytest.mark.parametrize(
        ("column", "values"),
        [
            ("区コード", [0]),  # "00" read as int: the leading zero is gone
            ("路線番号", [3775.0]),
            ("路線区分", [None]),
            ("路線番号", ["3775"]),
        ],
    )
    def test_unexpected_codes_raise(self, column, values):
        gdf = _sapporo_frame([_row("3", "20", "03775", "x線", EAST)])
        gdf[column] = pd.Series(values, index=gdf.index, dtype=object)
        with pytest.raises(ValueError, match=column):
            derive_jp_sapporo_roads(gdf)

    def test_empty_frame(self):
        empty = _sapporo_frame([_row("3", "20", "00001", "x", None)])
        gdf = derive_jp_sapporo_roads(empty)
        assert gdf.empty
        assert {SAPPORO_ID_COLUMN, SAPPORO_KIND_COLUMN} <= set(gdf.columns)


class TestSapporoKinds:
    @pytest.mark.parametrize(
        ("route_type", "name", "width", "kind"),
        [
            ("2", "主要道道小樽定山渓線", 8.0, "prefectural_major"),
            ("2", "一般道道花畔札幌線", 7.0, "prefectural_general"),
            ("2", "一般道道札幌恵庭自転車道線", 0.0, "cycle_road"),
            ("3", "上野幌自転車道横１号線", 8.0, "city"),  # the road beside a cycle road
            ("3", "中の川左岸自転車通線", 4.0, "cycle_road"),
            ("3", "八軒７条東２丁目自歩道線", 8.0, "shared_path"),
            ("3", "もみじ台歩道１４号線", 1.5, "pedestrian_road"),
            ("3", "札幌駅北口１号地下歩道線", 9.75, "pedestrian_road"),
            ("3", "富丘川歩道橋線", 3.8, "pedestrian_road"),
            ("3", "厚別北３条５丁目歩道２号線", 6.0, "pedestrian_road"),
            ("3", "歩道橋通線", 8.0, "city"),
            ("3", "主要市道真駒内篠路線", 10.0, "city_major"),
            ("3", "米里線", 20.0, "city_wide"),
            ("3", "米里線", 19.99, "city"),
            ("3", "平岸１条１１丁目２号線", 8.0, "city"),
            ("3", "平岸１条１１丁目２号線", float("nan"), "city"),
            ("9", "不明線", 8.0, "other"),
        ],
    )
    def test_kind(self, route_type, name, width, kind):
        gdf = derive_jp_sapporo_roads(
            _sapporo_frame([_row(route_type, "00", "00001", name, EAST, width_min=width)])
        )
        assert gdf[SAPPORO_KIND_COLUMN].tolist() == [kind]

    def test_yaml_maps_every_kind_except_other(self):
        config = get_dataset_config("jp_sapporo_roads")
        assert config is not None and config.fetch is not None
        mapping = config.fetch.class_mapping
        assert set(mapping) == SAPPORO_KINDS - {"other"}
        assert mapping["city"] == "unknown"
        assert mapping["pedestrian_road"] == "footway"


def test_unknown_derivation_is_rejected():
    with pytest.raises(ValueError, match="Unknown fetch.derive"):
        apply_derivation(_sapporo_frame([_row("3", "20", "00001", "x", EAST)]), "nope")


def test_derive_refused_for_non_download_sources(tmp_path):
    from crosswalk.fetch.target import fetch_dataset

    config = DatasetConfig(
        name="xx_test",
        source=SourceConfig(type="arcgis", url="https://example.com/FeatureServer/0"),
        fetch=FetchConfig(id_column="id", derive="jp_sapporo_roads"),
    )
    with (
        patch("crosswalk.fetch.target.get_dataset_config", return_value=config),
        patch("crosswalk.fetch.target.fetch_arcgis_layer") as arcgis,
    ):
        assert fetch_dataset("xx_test", output_dir=tmp_path) is None
    arcgis.assert_not_called()


def _fetch_sapporo_rows(tmp_path, rows, bbox=None):
    """Run the checked-in YAML's fetch block over ``rows`` through ``fetch_download``."""
    from crosswalk.fetch.target import fetch_download

    config = get_dataset_config("jp_sapporo_roads")
    assert config is not None and config.fetch is not None
    features = [
        {
            "type": "Feature",
            "geometry": None if r["geometry"] is None else r["geometry"].__geo_interface__,
            "properties": {k: v for k, v in r.items() if k != "geometry"},
        }
        for r in rows
    ]
    zip_path = tmp_path / "sapporo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(
            "roads.geojson",
            json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False),
        )
    with patch("crosswalk.fetch.target.requests.get") as mock_get:
        resp = MagicMock()
        resp.headers = {"content-type": "application/zip"}
        resp.iter_content = lambda chunk_size: [zip_path.read_bytes()]
        resp.raise_for_status = lambda: None
        mock_get.return_value = resp
        out = fetch_download(
            url="https://example.com/sapporo.zip",
            output_path=tmp_path / "out.parquet",
            file_format="geojson",
            fetch_config=config.fetch,
            source_name="jp_sapporo_roads",
            bbox=bbox or config.fetch.bbox,
            bbox_filter=True,
            dataset_type="road",
        )
    gdf = gpd.read_parquet(out)
    return gdf, {s[0]["record_id"]: c for s, c in zip(gdf["sources"], gdf["class"], strict=True)}


def test_sapporo_config_end_to_end(tmp_path):
    """The checked-in YAML's fetch block conforms a small Sapporo-shaped file."""
    rows = [
        _row("2", "00", "00273", "一般道道花畔札幌線", EAST),
        _row("2", "00", "00273", "一般道道花畔札幌線", WEST),
        _row("3", "45", "09230", "もみじ台歩道１４号線", MIDDLE, width_min=1.5),
        _row("3", "45", "02920", "上野幌自転車道横１号線", MIDDLE, width_min=8.0),
        _row("2", "00", "00814", "一般道道滝野上野幌自転車道線", WEST, width_min=0.0),
        _row("3", "60", "02523", "石山藤野線", MIDDLE, width_min=16.0, in_service="未供用"),
        _row("3", "20", "03775", "西茨戸３条１丁目２号線", None),
    ]
    gdf, by_record = _fetch_sapporo_rows(tmp_path, rows)
    assert by_record == {
        "2-00-00273-1": "secondary",
        "2-00-00273-2": "secondary",
        "3-45-09230-1": "footway",
        "3-45-02920-1": "unknown",
        "2-00-00814-1": "path",
    }
    assert all(i.startswith("jp_sapporo_") for i in gdf["id"])
    assert gdf["id"].is_unique
    # The administrative route name is not a street name: nothing the matcher compares.
    assert gdf["names"].isna().all() or all(n is None for n in gdf["names"])
    assert gdf["source_tags"].iloc[0]["路線名"] == "一般道道花畔札幌線"


def test_sapporo_ids_ignore_exclude_and_bbox(tmp_path):
    """A part dropped by ``exclude`` or the bbox doesn't renumber the route's other parts."""
    rows = [
        _row("3", "60", "02523", "石山藤野線", WEST, in_service="未供用"),
        _row("3", "60", "02523", "石山藤野線", EAST),
        _row("3", "30", "00669", "中野街道線", WEST),
        _row("3", "30", "00669", "中野街道線", EAST),
    ]
    _, by_record = _fetch_sapporo_rows(tmp_path, rows)
    assert set(by_record) == {"3-60-02523-2", "3-30-00669-1", "3-30-00669-2"}

    east_only = (141.28, 43.00, 141.40, 43.10)
    _, by_record = _fetch_sapporo_rows(tmp_path, rows, bbox=east_only)
    assert set(by_record) == {"3-60-02523-2", "3-30-00669-2"}
