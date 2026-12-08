"""The engine's Spark functions give the same answers as calling it directly."""

import json
from importlib.resources import files
from pathlib import Path

import pandas as pd
import pytest
import shapely

from tests.integration.test_spark_sedona_e2e import pytestmark, sedona  # noqa: F401

spark_functions = pytest.importorskip("crosswalk_engine.spark")

NAMES = "struct<primary: string, common: map<string, string>>"


@pytest.fixture(scope="module")
def model_files():
    folder = files("crosswalk") / "_model"
    return [(folder / f"spark_{name}.json").read_text() for name in ("model", "manifest")]


def _create_roads(session, rows):
    """Create a table from (id, WKT, primary name, English name, class) rows."""
    schema = "id string, wkt string, primary string, english string, class string"
    return session.createDataFrame(rows, schema).selectExpr(
        "id",
        "ST_GeomFromWKT(wkt) AS geometry",
        f"CAST(struct(primary, map('en', english)) AS {NAMES}) AS names",
        "class",
    )


def test_finds_and_scores_pairs(sedona, model_files):  # noqa: F811
    roads = _create_roads(
        sedona,
        [
            ("same", "LINESTRING (25 70.00001, 25.003 70.00001)", "Main St", None, "residential"),
            ("40m_west", "LINESTRING (24.99 70, 24.99895 70)", "Elm St", None, "residential"),
            ("far", "LINESTRING (25 70.01, 25.003 70.01)", "Main St", None, "residential"),
        ],
    )
    segments = _create_roads(
        sedona,
        [("segment", "LINESTRING (25.003 70, 25 70)", "中央大街", "Main Street", "residential")],
    )
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50)
    scores = spark_functions.score_nearby_pairs(pairs, *model_files).collect()
    by_id = {row["id"]: row for row in scores}
    assert set(by_id) == {"same", "40m_west"}
    assert by_id["same"]["base_id"] == "segment"
    assert by_id["same"]["is_reversed"] is True
    assert by_id["same"]["probability"] > 0.9
    assert by_id["40m_west"]["probability"] < 0.1


def test_matches_the_published_examples(sedona, model_files):  # noqa: F811
    path = Path(__file__).parents[2] / "engine" / "examples" / "scored_pairs.json"
    examples = [e for e in json.loads(path.read_text()) if e["case"] != "unusable/missing"]
    rows = []
    for example in examples:
        row = dict(example["input"])
        for column in ("geometry", "base_geometry"):
            row[column] = bytearray(shapely.to_wkb(shapely.from_wkt(row[column])))
        for column in ("names", "base_names"):
            if isinstance(row[column], str):
                row[column] = {"primary": row[column], "common": None}
        rows.append(row)
    sides = [
        f"{p}id string, {p}geometry binary, {p}names {NAMES}, {p}class string, {p}subclass string"
        for p in ("", "base_")
    ]
    pairs = sedona.createDataFrame(rows, ", ".join(sides)).repartition(3)
    scored = spark_functions.score_nearby_pairs(pairs, *model_files).collect()
    actual = {row["id"]: row.asDict() for row in scored}
    assert len(actual) == len(examples)
    for example in examples:
        row = actual[example["input"]["id"]]
        for column, expected in example["output"].items():
            value = None if pd.isna(row[column]) else row[column]
            assert value == pytest.approx(expected, abs=1e-6), (example["case"], column)
