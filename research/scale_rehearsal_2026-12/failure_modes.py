"""Bad input through the engine, in pandas and on Spark: a clear error or an explicit row.

Each case puts one bad road or segment next to good ones and records what comes back:
"error: <message>" if the call raised, otherwise the bad row's outcome (unscored, not
paired, dropped with a reason). A crash without a message, or a bad row that silently
scores or links, is a failure.

Usage: failure_modes.py [--spark --jars J1,J2 --engine-zip Z]   (prints JSON)
Run with the engine importable (PYTHONPATH=<engine zip>).
"""

import argparse
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import shapely

X, Y = 8.54, 47.37  # Zürich
D = 0.0005  # about 40 m


def line(*xy):
    return shapely.to_wkb(shapely.LineString(xy))


GOOD_ROAD = line((X, Y), (X + 4 * D, Y))
GOOD_SEGMENT = line((X, Y + 0.00002), (X + 4 * D, Y + 0.00002))

ROAD_CASES = {
    "null geometry": None,
    "empty line": shapely.to_wkb(shapely.from_wkt("LINESTRING EMPTY")),
    "NaN coordinate": line((X, Y), (math.nan, Y), (X + 4 * D, Y)),
    "all-NaN line": line((math.nan, math.nan), (math.nan, math.nan)),
    "infinite coordinate": line((X, Y), (math.inf, Y)),
    "zero length (repeated point)": line((X, Y), (X, Y)),
    "self-crossing line": line((X, Y), (X + 4 * D, Y), (X + 2 * D, Y + D), (X + 2 * D, Y - D)),
    "multi-part line": shapely.to_wkb(
        shapely.MultiLineString([[(X, Y), (X + 2 * D, Y)], [(X + 2 * D, Y), (X + 4 * D, Y)]])
    ),
    "point": shapely.to_wkb(shapely.Point(X, Y)),
    "polygon": shapely.to_wkb(shapely.box(X, Y - D, X + 4 * D, Y + D)),
    "truncated WKB": line((X, Y), (X + 4 * D, Y))[:-7],
    "coordinates in metres": line((465_000.0, 5_246_000.0), (465_200.0, 5_246_000.0)),
    "latitude over 90": line((X, 91.0), (X + 4 * D, 91.0)),
    "WKT text": "LINESTRING (8.54 47.37, 8.542 47.37)",
}
SEGMENT_SUBTYPES = {"rail segment": "rail", "water segment": "water", "unknown subtype": "ferry"}


_UNSET = object()


def pandas_case(bad_road=_UNSET, subtype="road", repeat_id=False):
    from crosswalk_engine.links import pick_links
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import score_pairs

    rows = [
        {"id": "good", "base_id": "s1", "geometry": GOOD_ROAD, "base_geometry": GOOD_SEGMENT},
        {"id": "bad", "base_id": "s1", "geometry": bad_road, "base_geometry": GOOD_SEGMENT},
    ]
    if subtype != "road":
        rows[1] |= {"geometry": GOOD_ROAD, "base_id": "s2"}
    if repeat_id:
        rows[1] |= {"id": "good", "geometry": line((X, Y), (X + 3 * D, Y + D))}
    pairs = pd.DataFrame(rows)
    pairs["base_subtype"] = ["road", subtype][: len(pairs)]
    try:
        scored = score_pairs(
            pairs,
            MatchModel.load_bundled(),
            pass_through=["geometry", "base_geometry", "base_subtype"],
        )
    except Exception as e:  # noqa: BLE001 - the point is to see what is raised
        return f"score_pairs error: {type(e).__name__}: {e}"
    bad = scored.iloc[-1]
    state = "scored" if pd.notna(bad["probability"]) else "unscored row"
    versions = all(
        isinstance(bad[c], str) for c in ("engine_version", "model_version", "feature_version")
    )
    try:
        picked = pick_links(scored, 0.5, keep_dropped=True)
        reason = picked.iloc[-1]["drop_reason"]
    except Exception as e:  # noqa: BLE001
        return f"{state}; pick_links error: {type(e).__name__}: {e}"
    return f"{state} (versions {'set' if versions else 'MISSING'}); pick_links: {'LINKED' if pd.isna(reason) else reason}"


def spark_cases(args):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark.sql import functions as F
    from sedona.spark import SedonaContext

    spark = SedonaContext.create(
        SedonaContext.builder()
        .master("local[1]")
        .config("spark.jars", args.jars)
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("OFF")
    spark.sparkContext.addPyFile(args.engine_zip)
    from importlib.resources import files

    from crosswalk_engine.spark import find_nearby_pairs, pick_links_by_tile, score_nearby_pairs

    model = files("crosswalk_engine") / "_model"
    model_json = (model / "spark_model.json").read_text()
    manifest_json = (model / "spark_manifest.json").read_text()

    def table(rows, subtype=False):
        schema = "id string, wkb binary" + (", subtype string" if subtype else "")
        frame = spark.createDataFrame(rows, schema)
        return frame.withColumn("geometry", F.expr("ST_GeomFromWKB(wkb)")).drop("wkb")

    def run(roads, segments):
        try:
            pairs = find_nearby_pairs(roads, segments, 50.0)
            scored = score_nearby_pairs(
                pairs, model_json, manifest_json, pass_through=["geometry", "base_geometry"]
            )
            links = pick_links_by_tile(scored, 0.5, keep_dropped=True).toPandas()
        except Exception as e:  # noqa: BLE001
            message = str(e).strip().splitlines()
            useful = [m for m in message if "Error" in m or "Exception" in m] or message
            return f"error: {type(e).__name__}: {useful[-1][:200]}"
        bad = links[links["id"].eq("bad") | links["base_id"].eq("bad")]
        if bad.empty:
            return "not paired (no row)"
        r = bad.iloc[0]
        state = "scored" if pd.notna(r["probability"]) else "unscored row"
        return (
            f"{state}; drop_reason: {'LINKED' if pd.isna(r['drop_reason']) else r['drop_reason']}"
        )

    found = {}
    good_segments = [("s1", bytes(GOOD_SEGMENT), "road")]
    for name, wkb in ROAD_CASES.items():
        if isinstance(wkb, str):
            continue  # Sedona's ST_GeomFromWKB never sees text
        roads = table([("good", bytes(GOOD_ROAD)), ("bad", None if wkb is None else bytes(wkb))])
        found[f"road: {name}"] = run(roads, table(good_segments, True))
    for name, subtype in SEGMENT_SUBTYPES.items():
        segments = table([*good_segments, ("bad", bytes(GOOD_SEGMENT), subtype)], True)
        found[f"segment: {name}"] = run(table([("good", bytes(GOOD_ROAD))]), segments)
    for name, wkb in ROAD_CASES.items():
        if isinstance(wkb, str) or wkb is None:
            continue
        segments = table([*good_segments, ("bad", bytes(wkb), "road")], True)
        found[f"segment: {name}"] = run(table([("good", bytes(GOOD_ROAD))]), segments)
    roads = table([("good", bytes(GOOD_ROAD)), ("good", bytes(line((X, Y), (X + D, Y + D))))])
    found["road: repeated id"] = run(roads, table(good_segments, True))
    spark.stop()
    return found


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--spark", action="store_true")
    p.add_argument("--jars")
    p.add_argument("--engine-zip")
    args = p.parse_args()
    found = {"pandas": {}}
    for name, wkb in ROAD_CASES.items():
        found["pandas"][f"road: {name}"] = pandas_case(bad_road=wkb)
    for name, subtype in SEGMENT_SUBTYPES.items():
        found["pandas"][f"segment: {name}"] = pandas_case(subtype=subtype)
    found["pandas"]["road: repeated id, two lines"] = pandas_case(repeat_id=True)
    if args.spark:
        found["spark"] = spark_cases(args)
    print(json.dumps(found, indent=1, ensure_ascii=False))
    np.seterr(all="ignore")


if __name__ == "__main__":
    main()
