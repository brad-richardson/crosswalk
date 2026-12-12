"""The engine's Spark functions: pass-through columns, provenance, whole-segment tags, and
link picking by tile, against the same functions called directly."""

import logging

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import pick_links
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

from .helpers import (
    AREAS,
    SPARK,
    antimeridian_pairs,
    create_roads,
    derived_junctions,
    example_pairs,
    long_road_pairs,
    missing_road_in_another_tile,
)

pytest.importorskip("pyspark", reason="pyspark not installed (the engine's spark extra)")
pytest.importorskip("sedona", reason="apache-sedona not installed (the engine's spark extra)")
pytestmark = SPARK

spark_functions = pytest.importorskip("crosswalk_engine.spark")

PAIR_SCHEMA = (
    "id string, base_id string, geometry binary, base_geometry binary, probability double, "
    "start double, end double, base_start double, base_end double, class string, "
    "base_class string, oneway string, base_oneway string"
)


def _to_spark(session, pairs, schema=PAIR_SCHEMA):
    names = [part.split()[0] for part in schema.split(", ")]
    rows = []
    for record in pairs.reindex(columns=names).to_dict("records"):
        rows.append(
            {
                k: (
                    None if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) else v
                )
                for k, v in record.items()
            }
        )
    for row in rows:
        for column in ("geometry", "base_geometry"):
            if row[column] is not None:
                row[column] = bytearray(row[column])
    return session.createDataFrame(rows, schema).repartition(3)


def _same_links(spark_rows, expected, keep_dropped=False):
    """Same rows, groups and drop reasons; components number the same groups."""
    actual = pd.DataFrame([row.asDict() for row in spark_rows])
    key = ["id", "base_id"]
    actual = actual.sort_values(key).reset_index(drop=True)
    expected = expected.sort_values(key).reset_index(drop=True)

    def plain(values):
        return [None if pd.isna(v) else v for v in values]

    assert actual[key].values.tolist() == expected[key].values.tolist()
    assert plain(actual["group"]) == plain(expected["group"])
    linked = actual["group"].notna()
    pairs = set(zip(actual["component"][linked], actual["group"][linked], strict=True))
    assert len(pairs) == actual["group"][linked].nunique() == actual["component"][linked].nunique()
    if keep_dropped:
        assert plain(actual["drop_reason"]) == plain(expected["drop_reason"])
    else:
        assert "drop_reason" not in actual


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
def test_picks_the_example_links_by_tile(sedona, area):
    pairs = example_pairs(area)
    floor = area["min_probability"]
    table = _to_spark(sedona, pairs)
    for keep_dropped in (False, True):
        picked = spark_functions.pick_links_by_tile(
            table, floor, tile_m=200.0, keep_dropped=keep_dropped
        )
        expected = pick_links(pairs, floor, keep_dropped=keep_dropped)
        _same_links(picked.collect(), expected, keep_dropped)


def test_picks_the_grid_links_by_tile(sedona, grid_pairs):
    table = _to_spark(sedona, grid_pairs)
    picked = spark_functions.pick_links_by_tile(table, 0.5, tile_m=500.0)
    assert picked.columns == [*table.columns, "group", "component"]
    _same_links(picked.collect(), pick_links(grid_pairs, 0.5))


def test_stacked_pairs_by_tile(sedona, grid_pairs):
    """Rule 0 on Spark: a flagged pair is dropped unless allowed, and a null flag is no flag."""
    pairs = grid_pairs.copy()
    linked = pick_links(pairs, 0.5).index
    conflicts = pd.array([False] * len(pairs), dtype="boolean")
    conflicts[pairs.index.get_indexer(linked[:2])] = True
    conflicts[pairs.index.get_indexer(linked[2:4])] = pd.NA
    pairs["physical_conflict"] = conflicts
    table = _to_spark(sedona, pairs, f"{PAIR_SCHEMA}, physical_conflict boolean")
    for allow in (False, True):
        picked = spark_functions.pick_links_by_tile(
            table, 0.5, tile_m=500.0, keep_dropped=True, allow_physical_conflict=allow
        )
        expected = pick_links(pairs, 0.5, keep_dropped=True, allow_physical_conflict=allow)
        assert (expected["drop_reason"] == "physical_conflict").sum() == (0 if allow else 2)
        _same_links(picked.collect(), expected, keep_dropped=True)


def test_a_long_road_brings_its_far_end_by_tile(sedona):
    pairs = long_road_pairs()
    road_junctions, segment_junctions = derived_junctions(pairs)
    schema = "geometry binary"
    given = {
        "road_junctions": road_junctions,
        "segment_junctions": segment_junctions,
    }
    for keep_dropped in (False, True):
        picked = spark_functions.pick_links_by_tile(
            _to_spark(sedona, pairs), 0.5, keep_dropped=keep_dropped
        )
        _same_links(
            picked.collect(), pick_links(pairs, 0.5, keep_dropped=keep_dropped), keep_dropped
        )
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs),
        0.5,
        keep_dropped=True,
        **{
            name: sedona.createDataFrame(
                [{"geometry": bytearray(g)} for g in table["geometry"]], schema
            )
            for name, table in given.items()
        },
    )
    expected = pick_links(pairs, 0.5, keep_dropped=True, **given)
    assert "shifted_junction" in set(expected["drop_reason"])
    _same_links(picked.collect(), expected, keep_dropped=True)


def test_a_tile_by_the_antimeridian_reaches_across_it(sedona):
    pairs = antimeridian_pairs()
    picked = spark_functions.pick_links_by_tile(_to_spark(sedona, pairs), 0.5, keep_dropped=True)
    _same_links(picked.collect(), pick_links(pairs, 0.5, keep_dropped=True), keep_dropped=True)


def test_networks_and_junctions_by_tile(sedona, grid_pairs):
    roads = grid_pairs[["id", "geometry"]].drop_duplicates("id")
    segments = grid_pairs[["base_id", "base_geometry", "base_class"]].drop_duplicates("base_id")
    segments = segments.set_axis(["id", "geometry", "class"], axis=1)
    # A segment end, and a point far away that no tile with pairs gets.
    corner = shapely.get_point(shapely.from_wkb(segments["geometry"].iloc[0]), 0)
    junctions = pd.DataFrame(
        {"geometry": [shapely.to_wkb(p) for p in (corner, shapely.Point(0, 0))]}
    )
    expected = pick_links(
        grid_pairs, 0.5, roads=roads, segments=segments, segment_junctions=junctions
    )

    def table(frame, schema):
        rows = [
            {k: bytearray(v) if isinstance(v, bytes) else v for k, v in r.items()}
            for r in frame.to_dict("records")
        ]
        return sedona.createDataFrame(rows, schema)

    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, grid_pairs),
        0.5,
        roads=table(roads, "id string, geometry binary"),
        # Sedona geometry is read too.
        segments=table(segments, "id string, geometry binary, class string").selectExpr(
            "id", "ST_GeomFromWKB(geometry) AS geometry", "class"
        ),
        segment_junctions=table(junctions, "geometry binary"),
        tile_m=500.0,
    )
    _same_links(picked.collect(), expected)


def test_a_tile_whose_only_table_id_is_missing(sedona):
    pairs, roads, segments = missing_road_in_another_tile()
    expected = pick_links(pairs, 0.5, roads=roads, segments=segments, keep_dropped=True)

    def table(frame):
        rows = [{"id": i, "geometry": bytearray(g)} for i, g in zip(frame["id"], frame["geometry"])]
        return sedona.createDataFrame(rows, "id string, geometry binary")

    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs),
        0.5,
        roads=table(roads),
        segments=table(segments),
        keep_dropped=True,
    )
    _same_links(picked.collect(), expected, keep_dropped=True)


def test_tiles_need_wkb_and_free_columns(sedona):
    pairs = example_pairs(AREAS[0])
    table = _to_spark(sedona, pairs)
    with pytest.raises(ValueError, match="group"):
        spark_functions.pick_links_by_tile(table.selectExpr("*", "'x' AS group"))
    with pytest.raises(ValueError, match="WKB"):
        spark_functions.pick_links_by_tile(
            table.withColumn("geometry", table["geometry"].cast("string"))
        )
    with pytest.raises(ValueError, match="missing"):
        spark_functions.pick_links_by_tile(table.drop("base_geometry"))
    with pytest.raises(ValueError, match="columns this function uses: __crosswalk_tile"):
        spark_functions.pick_links_by_tile(table.selectExpr("*", "1 AS __crosswalk_tile"))


def test_scores_carry_pass_through_columns_and_provenance(sedona, model_files):
    road = "LINESTRING (25 70.00001, 25.003 70.00001)"
    roads = create_roads(sedona, [("road", road, None, None, "primary", None)])
    segments = create_roads(
        sedona, [("segment", "LINESTRING (25 70, 25.003 70)", None, None, "primary", None)]
    ).selectExpr("*", "'yes' AS bridge", "1 AS layer")
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50).selectExpr(
        "*",
        "CAST(12345678901 AS long) AS source_row",
        "named_struct('surface', 'paved', 'lanes', array(2, 3)) AS attributes",
        "'bridge,tunnel,layer' AS physical_domains",
    )
    keep = ["geometry", "base_geometry", "source_row", "attributes", "base_bridge"]
    (score,) = spark_functions.score_nearby_pairs(pairs, *model_files, pass_through=keep).collect()
    (row,) = pairs.collect()
    for column in keep:
        assert score[column] == row[column], column
    assert row["base_bridge"] == "yes" and row["base_layer"] == 1

    local = pairs.toPandas()
    model = MatchModel.load(model_files[0].encode(), __import__("json").loads(model_files[1]))
    expected = score_pairs(local, model).iloc[0]
    for column in ("probability", "raw_score"):
        assert score[column] == pytest.approx(expected[column], abs=1e-9)
    for column in ("engine_version", "model_version", "feature_version"):
        assert score[column] == expected[column]
    with pytest.raises(ValueError, match="output columns"):
        spark_functions.score_nearby_pairs(pairs, *model_files, pass_through=["id"])


def test_the_score_schema_is_score_pairs_output():
    from crosswalk_engine.scoring import OUTPUT_COLUMNS

    names = [part.split()[0] for part in spark_functions.SCORE_SCHEMA.split(", ")]
    assert names == list(OUTPUT_COLUMNS) == list(spark_functions._SCORE_TYPES)


class _Conf(dict):
    def get(self, key, default=None):
        return super().get(key, default)

    def set(self, key, value):
        self[key] = value


class _ConnectSession:
    """What the checkpoint lookup sees of a Spark Connect session: a conf, no context."""

    def __init__(self, conf):
        self.conf = _Conf(conf)

    @property
    def sparkContext(self):
        raise NotImplementedError("Spark Connect has no SparkContext")


def test_with_spark_connect_checkpoints_follow_the_sessions_conf(caplog):
    lookup = spark_functions._checkpoint_dir
    with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
        assert lookup(_ConnectSession({}), None) is None
    assert "checkpoints are local" in caplog.text
    assert lookup(_ConnectSession({"spark.checkpoint.dir": "s3://a"}), None) == "s3://a"
    given = _ConnectSession({"spark.checkpoint.dir": "s3://a"})
    assert lookup(given, "s3://b") == "s3://b"
    assert given.conf["spark.checkpoint.dir"] == "s3://b"


def test_checkpoints_are_local_unless_a_directory_is_given(sedona, tmp_path, caplog):
    """Last in this module: the directory stays set on the session's context."""
    assert not sedona.sparkContext.getCheckpointDir()
    pairs = example_pairs(AREAS[0])
    expected = pick_links(pairs, 0.5)
    table = _to_spark(sedona, pairs)
    with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
        local = spark_functions.pick_links_by_tile(table, 0.5).collect()
    assert "checkpoints are local" in caplog.text
    caplog.clear()
    folder = tmp_path / "checkpoints"
    with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
        reliable = spark_functions.pick_links_by_tile(
            table, 0.5, checkpoint_dir=str(folder)
        ).collect()
    assert "checkpoints are local" not in caplog.text
    assert any(path.is_file() for path in folder.rglob("*")), "nothing was checkpointed there"
    _same_links(local, expected)
    _same_links(reliable, expected)
