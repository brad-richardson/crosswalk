"""The engine's Spark functions give the same answers as calling it directly."""

import json

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import EXAMPLES, NAMES, SPARK, create_roads

pytest.importorskip(
    "pyspark", reason="pyspark not installed (the engine's spark extra)"
)
pytest.importorskip(
    "sedona", reason="apache-sedona not installed (the engine's spark extra)"
)
pytestmark = SPARK

spark_functions = pytest.importorskip("crosswalk_engine.spark")

ROAD_FLAGS = "array<struct<values: array<string>, between: array<double>>>"
LEVEL_RULES = "array<struct<value: int, between: array<double>>>"
PHYSICAL_ROAD = ("bridge", "tunnel", "layer", "physical_domains")


def test_finds_and_scores_pairs(sedona, model_files):
    same = "LINESTRING (25 70.00001, 25.003 70.00001)"
    far = "LINESTRING (25 70.01, 25.003 70.01)"
    roads = create_roads(
        sedona,
        [
            ("same", same, "Main St", None, "service", "alley"),
            ("far", far, "Main St", None, "service", None),
        ],
    )
    segment = "LINESTRING (25.003 70, 25 70)"
    segments = create_roads(
        sedona, [("segment", segment, "中央大街", "Main Street", "residential", "link")]
    )
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    (pair,) = (row.asDict(recursive=True) for row in pairs.collect())
    for prefix, wkt in (("", same), ("base_", segment)):
        line = shapely.from_wkb(bytes(pair.pop(f"{prefix}geometry")))
        assert line.equals_exact(shapely.from_wkt(wkt))
    assert pair == {
        "id": "same",
        "names": {"primary": "Main St", "common": {"en": None}},
        "class": "service",
        "subclass": "alley",
        "base_id": "segment",
        "base_names": {"primary": "中央大街", "common": {"en": "Main Street"}},
        "base_class": "residential",
        "base_subclass": "link",
    }
    (score,) = spark_functions.score_nearby_pairs(pairs, *model_files).collect()
    assert (score["id"], score["base_id"], score["is_reversed"]) == (
        "same",
        "segment",
        True,
    )
    assert score["probability"] > 0.5


def test_pairs_only_road_segments(sedona):
    roads = create_roads(
        sedona, [("road", "LINESTRING (25 70.00001, 25.003 70.00001)", *[None] * 4)]
    )
    rows = [
        (name, "LINESTRING (25 70, 25.003 70)", *[None] * 4)
        for name in ("road", "rail", "x")
    ]
    segments = create_roads(sedona, rows).selectExpr("*", "nullif(id, 'x') AS subtype")
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    assert sorted(row["base_id"] for row in pairs.collect()) == ["road", "x"]


def test_physical_columns_reach_the_workers(sedona, model_files):
    """Overture's rules and the road's tags and domains travel with the pairs and are used."""
    from crosswalk_engine.scoring import pair_features

    road = "LINESTRING (25 70.00001, 25.003 70.00001)"
    roads = create_roads(
        sedona, [("road", road, None, None, "primary", None)]
    ).selectExpr(
        "*",
        "'yes' AS bridge",
        "CAST(NULL AS string) AS tunnel",
        "'1' AS layer",
        "array('bridge', 'tunnel', 'layer') AS physical_domains",
    )
    segments = create_roads(
        sedona,
        [("segment", "LINESTRING (25 70, 25.003 70)", None, None, "primary", None)],
    ).selectExpr(
        "*",
        "array(named_struct('values', array('is_bridge'), 'between', array(0.0D, 0.5D)))"
        " AS road_flags",
        "array(named_struct('value', 1, 'between', CAST(NULL AS array<double>))) AS level_rules",
    )
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    assert {"bridge", "tunnel", "layer", "physical_domains"} <= set(pairs.columns)
    assert {"base_road_flags", "base_level_rules"} <= set(pairs.columns)
    for arrow in ("true", "false"):  # without Arrow, structs arrive as Rows
        sedona.conf.set("spark.sql.execution.arrow.pyspark.enabled", arrow)
        physical = pair_features(pairs.toPandas()).physical
        np.testing.assert_allclose(
            physical, [[0.5, 0.0, 0.0, 0.0]], atol=1e-6, err_msg=arrow
        )
    (score,) = spark_functions.score_nearby_pairs(pairs, *model_files).collect()
    assert score["probability"] == score["probability"]  # scored


@pytest.mark.parametrize("latitude", [70, -70])
def test_radius_is_in_metres_on_every_side(sedona, latitude):
    metre = 1 / 111_400
    metre_east = metre / 0.342  # at 70 degrees north or south
    rows = []
    for metres in (40, 60):
        for side, x, y in (("n", 0, 1), ("s", 0, -1), ("e", 1, 0), ("w", -1, 0)):
            x0, y0 = 25 + x * metres * metre_east, latitude + y * metres * metre
            wkt = f"LINESTRING ({x0} {y0}, {x0 + x * 0.001} {y0 + y * 0.001})"
            rows.append((f"{side}{metres}", wkt, None, None, None, None))
    point = f"LINESTRING (25 {latitude}, 25.0000001 {latitude})"
    roads = create_roads(sedona, [("road", point, None, None, None, None)])
    pairs = spark_functions.find_nearby_pairs(
        roads, create_roads(sedona, rows), radius_m=50
    )
    assert {row["base_id"] for row in pairs.collect()} == {"n40", "s40", "e40", "w40"}


def test_matches_the_published_examples(sedona, model_files):
    path = EXAMPLES / "scored_pairs.json"
    examples = [
        e for e in json.loads(path.read_text()) if e["case"] != "unusable/missing"
    ]
    rows = []
    for example in examples:
        row = dict(example["input"])
        for column in ("geometry", "base_geometry"):
            row[column] = bytearray(shapely.to_wkb(shapely.from_wkt(row[column])))
        for column in ("names", "base_names"):
            if isinstance(row[column], str):
                row[column] = {"primary": row[column], "common": None}
        # The physical inputs, where an example has them (one Spark type per column).
        domains = row.get("physical_domains")
        row["physical_domains"] = (
            domains.split(",") if isinstance(domains, str) else domains
        )
        for column in (*PHYSICAL_ROAD, "base_road_flags", "base_level_rules"):
            row.setdefault(column, None)
        rows.append(row)
    sides = [
        f"{p}id string, {p}geometry binary, {p}names {NAMES}, {p}class string, {p}subclass string"
        for p in ("", "base_")
    ]
    physical = [
        "bridge string, tunnel string, layer string, physical_domains array<string>",
        f"base_road_flags {ROAD_FLAGS}, base_level_rules {LEVEL_RULES}",
    ]
    pairs = sedona.createDataFrame(rows, ", ".join([*sides, *physical])).repartition(3)
    scored = spark_functions.score_nearby_pairs(pairs, *model_files).collect()
    actual = {row["id"]: row.asDict() for row in scored}
    assert len(actual) == len(examples)
    for example in examples:
        row = actual[example["input"]["id"]]
        for column, expected in example["output"].items():
            value = None if pd.isna(row[column]) else row[column]
            if isinstance(expected, str):
                assert value == expected, (example["case"], column)
            else:
                assert value == pytest.approx(expected, abs=1e-6), (
                    example["case"],
                    column,
                )


def test_pairs_carry_oneway(sedona):
    road = "LINESTRING (25 70.00001, 25.003 70.00001)"
    roads = create_roads(sedona, [("road", road, *[None] * 4)]).selectExpr(
        "*", "'backward' AS oneway"
    )
    segments = create_roads(
        sedona, [("segment", "LINESTRING (25 70, 25.003 70)", *[None] * 4)]
    ).selectExpr("*", "'forward' AS oneway")
    (pair,) = spark_functions.find_nearby_pairs(roads, segments, radius_m=50).collect()
    assert (pair["oneway"], pair["base_oneway"]) == ("backward", "forward")


@pytest.mark.parametrize("latitude", [0, 47, 70, -70])
def test_a_long_diagonal_road_pairs_only_with_what_is_near_it(sedona, latitude):
    """From the engine review: the box of a long diagonal road paired everything inside it.

    Segments are scattered along the road and over its box. Every one within the radius of
    the road (in metres on the ground) must still be paired; most far ones aren't.
    """
    from pyproj import Geod, Transformer

    radius_m = 50.0
    geod = Geod(ellps="WGS84")
    start = (25.0, float(latitude))
    lon, lat, _ = geod.fwd(*start, 45, 20_000)  # 20 km to the north-east
    road = shapely.LineString([start, (lon, lat)])
    rng = np.random.default_rng(latitude + 90)
    rows, distance = [], {}
    for k in range(300):
        x0 = rng.uniform(start[0], lon)
        y0 = (
            rng.uniform(start[1], lat)
            if k % 3 == 0
            else np.interp(x0, *zip(start, (lon, lat), strict=True))
        )
        x0, y0, _ = geod.fwd(x0, y0, rng.uniform(0, 360), rng.uniform(0, 100))
        segment = shapely.LineString([(x0, y0), (x0 + 1e-4, y0 + 1e-4)])
        # On the ground: both lines in a projection centred on the segment.
        local = Transformer.from_crs(
            4326, f"+proj=aeqd +lon_0={x0} +lat_0={y0}", always_xy=True
        )
        on_ground = [
            shapely.LineString(
                np.column_stack(local.transform(*shapely.get_coordinates(line).T))
            )
            for line in (shapely.segmentize(road, 1e-4), segment)
        ]
        distance[f"s{k}"] = shapely.distance(*on_ground)
        rows.append((f"s{k}", segment.wkt, None, None, None, None))
    roads = create_roads(sedona, [("road", road.wkt, *[None] * 4)])
    pairs = spark_functions.find_nearby_pairs(
        roads, create_roads(sedona, rows), radius_m
    )
    paired = {row["base_id"] for row in pairs.collect()}
    near = {k for k, metres in distance.items() if metres <= radius_m}
    assert near <= paired, sorted(near - paired)
    assert len(near) > 50
    # Farther ones may be paired too, up to twice the box's margin: the radius in degrees
    # of longitude at the widest latitude (a little more than 3 radii at 70 degrees), with
    # degrees a little short of their length on the ground.
    slack = 2.02 * radius_m / np.cos(np.radians(abs(latitude) + 0.2))
    assert max(distance[k] for k in paired) <= slack
    assert (
        sum(metres > 1000 for metres in distance.values()) > 50
    )  # in the box, now left out


@pytest.mark.parametrize("table", ["roads", "segments"])
def test_a_repeated_id_is_refused(sedona, table):
    """Scores are keyed by (id, base_id): a repeated id made them join back twice over."""
    east = ("split", "LINESTRING (179.99 0.00001, 180 0.00001)", *[None] * 4)
    west = ("split", "LINESTRING (-180 0.00001, -179.99 0.00001)", *[None] * 4)
    other = ("other", "LINESTRING (179.99 0, 180 0)", *[None] * 4)
    tables = {"roads": [east, west], "segments": [other]}
    if table == "segments":
        tables = {"roads": [other], "segments": [east, west]}
    roads, segments = (
        create_roads(sedona, tables[name]) for name in ("roads", "segments")
    )
    # Raised when called: a lazy error was skipped by a count, a filter or a join (review).
    with pytest.raises(
        ValueError, match=f"{table} give the id 'split' to more than one row"
    ):
        spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    unchecked = spark_functions.find_nearby_pairs(
        roads, segments, radius_m=50, check_ids=False
    )
    assert len(unchecked.collect()) == 1


@pytest.mark.parametrize("side", ["roads", "segments"])
def test_a_nan_id_is_missing_not_the_string_nan(sedona, model_files, side):
    """From the stack review: a float NaN id was cast to "NaN", which passed as a real id."""
    near = "LINESTRING (25 70.00001, 25.003 70.00001)", "LINESTRING (25 70, 25.003 70)"
    numbered = sedona.createDataFrame(
        [(1.0, near[side == "segments"]), (float("nan"), near[side == "segments"])],
        "id double, wkt string",
    ).selectExpr("id", "ST_GeomFromWKT(wkt) AS geometry")
    other = create_roads(sedona, [("other", near[side == "roads"], *[None] * 4)])
    roads, segments = (numbered, other) if side == "roads" else (other, numbered)
    pairs = spark_functions.find_nearby_pairs(
        roads, segments, radius_m=50, check_ids=False
    )
    column = "id" if side == "roads" else "base_id"
    assert {row[column] for row in pairs.collect()} == {None, "1.0"}
    scored = spark_functions.score_nearby_pairs(
        pairs, *model_files, pass_through=["geometry", "base_geometry"]
    )
    picked = spark_functions.pick_links_by_tile(
        scored, 0.0, keep_dropped=True
    ).collect()
    reasons = {row[column]: row["drop_reason"] for row in picked}
    assert reasons[None] == "unusable" and reasons["1.0"] is None


def test_unique_ids_add_no_rows(sedona):
    road = ("road", "LINESTRING (25 70.00001, 25.003 70.00001)", *[None] * 4)
    segment = ("segment", "LINESTRING (25 70, 25.003 70)", *[None] * 4)
    roads, segments = create_roads(sedona, [road]), create_roads(sedona, [segment])
    checked = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    unchecked = spark_functions.find_nearby_pairs(
        roads, segments, radius_m=50, check_ids=False
    )
    assert checked.collect() == unchecked.collect()
    assert checked.columns == unchecked.columns


def test_a_pair_without_a_line_keeps_its_row_as_in_pandas(sedona, model_files):
    """find_nearby_pairs can't pair a road without a line; a pair given to score keeps its row."""
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import score_pairs

    segment = ("segment", "LINESTRING (25 70, 25.003 70)", *[None] * 4)
    roads = create_roads(sedona, [("nothing", None, *[None] * 4)])
    pairs = spark_functions.find_nearby_pairs(
        roads, create_roads(sedona, [segment]), 50
    )
    assert pairs.collect() == []
    line = bytearray(shapely.to_wkb(shapely.from_wkt(segment[1])))
    given = pd.DataFrame(
        {
            "id": ["nothing"],
            "base_id": ["segment"],
            "geometry": [None],
            "base_geometry": [line],
        }
    )
    schema = "id string, base_id string, geometry binary, base_geometry binary"
    (spark_row,) = spark_functions.score_nearby_pairs(
        sedona.createDataFrame(given, schema), *model_files
    ).collect()
    model = MatchModel.load(model_files[0].encode(), json.loads(model_files[1]))
    pandas_row = score_pairs(given.assign(base_geometry=[bytes(line)]), model).iloc[0]
    assert spark_row["id"] == pandas_row["id"] == "nothing"
    assert spark_row["probability"] is None and pd.isna(pandas_row["probability"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf], ids=["nan", "inf", "-inf"])
def test_a_road_with_a_coordinate_that_is_not_finite_is_not_paired(sedona, bad):
    """Sedona failed building a NaN road's search box, which failed the whole job; an
    infinite one's box paired it with every segment in its latitude band."""
    lines = {
        "good": shapely.LineString([(25, 70.00001), (25.003, 70.00001)]),
        "bad": shapely.LineString(
            [(25, 70.00001), (bad, 70.00001), (25.003, 70.00001)]
        ),
        "segment": shapely.LineString([(25, 70), (25.003, 70)]),
    }
    rows = [(name, bytearray(shapely.to_wkb(line))) for name, line in lines.items()]
    table = sedona.createDataFrame(rows, "id string, wkb binary").selectExpr(
        "id", "ST_GeomFromWKB(wkb) AS geometry"
    )
    roads, segments = table.where("id != 'segment'"), table.where("id = 'segment'")
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    assert [(row["id"], row["base_id"]) for row in pairs.collect()] == [
        ("good", "segment")
    ]
