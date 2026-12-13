"""Check a shipped copy of the engine against its parity fixtures, on the driver and on workers.

examples/scored_pairs.json (260 pairs: probability, raw score, overlap,
physical_conflict, versions)
and examples/picked_links.json (3 areas: the links pick_links picks), checked as
tests/test_examples.py and test_link_examples.py check them, but without the
engine's test suite: only the engine (from the zip or wheel you ship) and its
dependencies. With --spark, the pairs are also scored inside a Spark task, with the
engine shipped by addPyFile. In local mode that task inherits the driver's environment:
give --master to check a cluster's executors instead.

Usage: check_parity.py <examples dir> [--spark --engine-zip Z [--master M]]
Run with the engine importable (PYTHONPATH=<engine zip>). Exits 1 on any difference.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shapely

COLUMNS = ["probability", "raw_score", "start", "end", "base_start", "base_end"]
VERSIONS = ["engine_version", "model_version", "feature_version"]


def pairs_of(examples):
    """The examples' input pairs, with their lines as WKB, as score_pairs takes them."""
    table = pd.DataFrame([e["input"] for e in examples], dtype=object)
    for column in ("geometry", "base_geometry"):
        table[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(table[column]))), dtype=object
        )
    return table


def score(examples_json: str) -> str:
    """score_pairs on the examples, as JSON: runs wherever it is called (driver or worker)."""
    from crosswalk_engine.model import MatchModel
    from crosswalk_engine.scoring import score_pairs

    out = score_pairs(pairs_of(json.loads(examples_json)), MatchModel.load_bundled())
    out = out.astype(object).where(out.notna(), None)
    return json.dumps(out.to_dict("records"))


def compare(examples, actual: pd.DataFrame) -> list[str]:
    """Where ``actual`` differs from the examples' expected output, one line each."""
    expected = pd.DataFrame([e["output"] for e in examples])
    problems = []
    for column in COLUMNS:
        a = actual[column].astype(float).to_numpy()
        b = expected[column].astype(float).to_numpy()
        bad = ~(np.isclose(a, b, atol=1e-6, rtol=0) | (np.isnan(a) & np.isnan(b)))
        problems += [
            f"{examples[i]['case']}: {column} {a[i]} != {b[i]}"
            for i in np.flatnonzero(bad)
        ]
    for column in ["is_reversed", "physical_conflict", *VERSIONS]:
        for i, (a, b) in enumerate(zip(actual[column], expected[column], strict=False)):
            if a != b and not (pd.isna(a) and pd.isna(b)):
                problems.append(f"{examples[i]['case']}: {column} {a!r} != {b!r}")
    return problems


def check_links(path: Path) -> list[str]:
    """Where pick_links differs from the links in ``path`` (picked_links.json)."""
    from crosswalk_engine.links import pick_links

    problems = []
    for area in json.loads(path.read_text(encoding="utf-8")):
        pairs = pd.DataFrame(area["pairs"], dtype=object)
        for column in ("geometry", "base_geometry"):
            pairs[column] = pd.Series(
                list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object
            )
        links = pick_links(pairs, min_probability=area["min_probability"])
        expected = pd.DataFrame(area["links"])
        for name, got, want in (
            ("rows", links.index.tolist(), expected["row"].tolist()),
            ("groups", links["group"].tolist(), expected["group"].tolist()),
            ("components", links["component"].tolist(), expected["component"].tolist()),
        ):
            if got != want:
                problems.append(f"{area['place']}: {name} differ")
    return problems


def on_spark(args, examples_json: str) -> pd.DataFrame:
    """Score the examples in one Spark task, with the engine from ``--engine-zip``."""
    os.environ["PYSPARK_PYTHON"] = sys.executable
    from pyspark.sql import SparkSession

    builder = SparkSession.builder.master(args.master).config(
        "spark.ui.enabled", "false"
    )
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.addPyFile(args.engine_zip)
    payload = spark.sparkContext.broadcast(examples_json)

    def run(batches):
        for _ in batches:
            yield pd.DataFrame({"result": [score(payload.value)]})

    frame = spark.createDataFrame(pd.DataFrame({"x": [0]}))
    result = frame.mapInPandas(run, "result string").collect()[0]["result"]
    spark.stop()
    return pd.DataFrame(json.loads(result))


def main():
    """Check the examples on the driver and, with ``--spark``, in a Spark task."""
    p = argparse.ArgumentParser()
    p.add_argument("examples", type=Path)
    p.add_argument("--spark", action="store_true")
    p.add_argument("--engine-zip")
    p.add_argument("--master", default="local[1]")
    args = p.parse_args()
    examples_json = (args.examples / "scored_pairs.json").read_text(encoding="utf-8")
    examples = json.loads(examples_json)
    report = {}
    driver = pd.DataFrame(json.loads(score(examples_json)))
    report["driver: scored_pairs"] = compare(examples, driver)
    report["driver: picked_links"] = check_links(args.examples / "picked_links.json")
    if args.spark:
        report["worker: scored_pairs"] = compare(
            examples, on_spark(args, examples_json)
        )
    failed = False
    for name, problems in report.items():
        print(f"{name}: {'OK' if not problems else f'{len(problems)} differences'}")
        for line in problems[:10]:
            print("   ", line)
        failed |= bool(problems)
    print(f"{len(examples)} pairs")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
