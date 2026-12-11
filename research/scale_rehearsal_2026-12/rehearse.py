"""Run the engine's three Spark stages on one area and record what they cost.

find_nearby_pairs -> score_nearby_pairs -> pick_links_by_tile, each written to parquet
(so each stage's time is its own), on a local Spark with Sedona, the engine shipped as a
zip with addPyFile and numba's disk cache off, as on the platform.

Usage (from the repo root, with the Python 3.11 environment of the runbook):
  rehearse.py --roads R.parquet --segments S.parquet --out DIR --engine-zip Z --jars J1,J2
      [--cores 4] [--driver-memory 8g] [--radius 50] [--floor 0.5] [--tile-m 5000]
      [--halo 250] [--partitions N] [--pairs-per-partition 50000]

Writes DIR/pairs, DIR/scored and DIR/links (parquet) and DIR/metrics.json: rows in and
out, wall time, peak memory (JVM and Python workers, sampled), shuffle and spill (from
Spark's REST API), unscored rows, the probability distribution and link counts.
"""

import argparse
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq


class Peak:
    """Samples the RSS of the Spark JVM and its Python workers twice a second."""

    def __init__(self):
        self.me = psutil.Process()
        self.reset()
        self.stop = False
        threading.Thread(target=self.run, daemon=True).start()

    def reset(self):
        self.jvm = self.py_sum = self.py_max = self.total = 0
        self.workers = 0

    def run(self):
        while not self.stop:
            try:
                kids = self.me.children(recursive=True)
                jvm = sum(p.memory_info().rss for p in kids if "java" in p.name())
                py = [p.memory_info().rss for p in kids if "python" in p.name()]
            except psutil.Error:
                time.sleep(0.5)
                continue
            driver = self.me.memory_info().rss
            self.jvm = max(self.jvm, jvm)
            self.py_sum = max(self.py_sum, sum(py))
            self.py_max = max(self.py_max, max(py, default=0))
            self.workers = max(self.workers, len(py))
            self.total = max(self.total, jvm + sum(py) + driver)
            time.sleep(0.5)

    def snapshot(self):
        gb = 1 << 30
        return {
            "jvm_rss_gb": round(self.jvm / gb, 2),
            "python_workers_rss_sum_gb": round(self.py_sum / gb, 2),
            "python_worker_rss_max_gb": round(self.py_max / gb, 2),
            "python_workers_max": self.workers,
            "total_rss_gb": round(self.total / gb, 2),
        }


def rest(spark, path):
    url = f"{spark.sparkContext.uiWebUrl}/api/v1/applications/{spark.sparkContext.applicationId}"
    with urllib.request.urlopen(f"{url}/{path}") as r:
        return json.load(r)


def stage_io(spark, group):
    """Shuffle, spill and task time over the jobs of one job group."""
    stage_ids = {
        s for j in rest(spark, "jobs") if j.get("jobGroup") == group for s in j["stageIds"]
    }
    keys = (
        "shuffleWriteBytes",
        "shuffleReadBytes",
        "memoryBytesSpilled",
        "diskBytesSpilled",
        "inputBytes",
        "outputBytes",
        "executorRunTime",
        "numTasks",
    )
    total = dict.fromkeys(keys, 0)
    for s in stage_ids:
        try:
            attempts = rest(spark, f"stages/{s}")
        except OSError:
            continue  # skipped stages have no attempts
        for a in attempts:
            for k in keys:
                total[k] += a.get(k, 0) or 0
    gb = 1 << 30
    return {
        "jobs": sum(1 for j in rest(spark, "jobs") if j.get("jobGroup") == group),
        "stages": len(stage_ids),
        "tasks": total["numTasks"],
        "shuffle_write_gb": round(total["shuffleWriteBytes"] / gb, 3),
        "shuffle_read_gb": round(total["shuffleReadBytes"] / gb, 3),
        "spill_memory_gb": round(total["memoryBytesSpilled"] / gb, 3),
        "spill_disk_gb": round(total["diskBytesSpilled"] / gb, 3),
        "task_time_s": round(total["executorRunTime"] / 1000, 1),
    }


def build_spark(args):
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    os.environ.pop("CROSSWALK_ENGINE_NUMBA_CACHE", None)  # the platform's default: off
    from sedona.spark import SedonaContext

    local = Path(args.out) / "spark-local"
    builder = (
        SedonaContext.builder()
        .master(f"local[{args.cores}]")
        .appName("crosswalk-scale-rehearsal")
        .config("spark.jars", args.jars)
        .config("spark.driver.memory", args.driver_memory)
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        .config("spark.kryo.registrator", "org.apache.sedona.core.serde.SedonaKryoRegistrator")
        .config("spark.sql.shuffle.partitions", str(args.shuffle_partitions))
        .config("spark.local.dir", str(local))
        .config("spark.sql.execution.arrow.maxRecordsPerBatch", str(args.arrow_batch))
        .config("spark.executor.processTreeMetrics.enabled", "true")
        .config("spark.ui.retainedJobs", "100000")
        .config("spark.ui.retainedStages", "100000")
        .config("spark.sql.ui.retainedExecutions", "10000")
        .config("spark.ui.showConsoleProgress", "false")
    )
    spark = SedonaContext.create(builder.getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    spark.sparkContext.addPyFile(args.engine_zip)
    spark.sparkContext.setCheckpointDir(str(Path(args.out) / "checkpoints"))
    return spark


def parquet_rows(path):
    path = Path(path)
    files = sorted(path.glob("*.parquet")) if path.is_dir() else [path]
    return sum(pq.ParquetFile(f).metadata.num_rows for f in files)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--roads", required=True)
    p.add_argument("--segments", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--engine-zip", required=True)
    p.add_argument("--jars", required=True)
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--driver-memory", default="8g")
    p.add_argument("--radius", type=float, default=50.0)
    p.add_argument("--floor", type=float, default=0.5)
    p.add_argument("--tile-m", type=float, default=5000.0)
    p.add_argument("--halo", type=float, default=250.0)
    p.add_argument("--shuffle-partitions", type=int, default=64)
    p.add_argument("--pairs-per-partition", type=int, default=50_000)
    p.add_argument("--arrow-batch", type=int, default=10_000)
    p.add_argument("--partition-by", choices=["random", "id"], default="random")
    p.add_argument("--stages", default="pairs,score,links")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stages = args.stages.split(",")

    peak = Peak()
    t0 = time.time()
    spark = build_spark(args)
    from crosswalk_engine import __version__
    from crosswalk_engine.spark import find_nearby_pairs, pick_links_by_tile, score_nearby_pairs
    from pyspark.sql import functions as F

    metrics_path = out / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    metrics |= {
        "engine_version": __version__,
        "engine_from": sys.modules["crosswalk_engine"].__file__,
        "python": sys.version.split()[0],
        "spark": spark.version,
        "config": vars(args),
        "startup_s": round(time.time() - t0, 1),
    }

    def run(name, write):
        print(f"[{time.strftime('%H:%M:%S')}] {name} ...", flush=True)
        peak.reset()
        spark.sparkContext.setJobGroup(name, name)
        start = time.time()
        rows = write()
        wall = time.time() - start
        metrics[name] = {"wall_s": round(wall, 1), **rows, **peak.snapshot()}
        metrics[name] |= stage_io(spark, name)
        metrics_path.write_text(json.dumps(metrics, indent=1))
        print(f"  {json.dumps(metrics[name])}", flush=True)

    def read_lines(path):
        return spark.read.parquet(path).withColumn("geometry", F.expr("ST_GeomFromWKB(geometry)"))

    if "pairs" in stages:

        def pairs_stage():
            roads, segments = read_lines(args.roads), read_lines(args.segments)
            pairs = find_nearby_pairs(roads, segments, args.radius)
            pairs.write.mode("overwrite").parquet(str(out / "pairs"))
            return {
                "roads_in": parquet_rows(args.roads),
                "segments_in": parquet_rows(args.segments),
                "pairs_out": parquet_rows(out / "pairs"),
            }

        run("pairs", pairs_stage)

    if "score" in stages:

        def score_stage():
            pairs = spark.read.parquet(str(out / "pairs"))
            n = parquet_rows(out / "pairs")
            parts = max(args.cores * 4, -(-n // args.pairs_per_partition))
            if args.partition_by == "id":
                # Rows of one road together: its geometry repeats, and parquet compresses it.
                pairs = pairs.repartition(parts, "id").sortWithinPartitions("id", "base_id")
            else:
                pairs = pairs.repartition(parts)
            from importlib.resources import files

            model = files("crosswalk_engine") / "_model"
            keep = ["geometry", "base_geometry", "class", "base_class", "oneway", "base_oneway"]
            scored = score_nearby_pairs(
                pairs,
                (model / "spark_model.json").read_text(),
                (model / "spark_manifest.json").read_text(),
                pass_through=[c for c in keep if c in pairs.columns],
            )
            scored.write.mode("overwrite").parquet(str(out / "scored"))
            return {"pairs_in": n, "partitions": parts, "scored_out": parquet_rows(out / "scored")}

        run("score", score_stage)

    if "links" in stages:

        def links_stage():
            scored = spark.read.parquet(str(out / "scored"))
            links = pick_links_by_tile(
                scored, args.floor, keep_dropped=True, tile_m=args.tile_m, halo_m=args.halo
            )
            links.write.mode("overwrite").parquet(str(out / "links"))
            return {
                "scored_in": parquet_rows(out / "scored"),
                "rows_out": parquet_rows(out / "links"),
            }

        run("links", links_stage)

    metrics["spark_executors"] = [
        {k: e.get(k) for k in ("id", "maxMemory", "peakMemoryMetrics", "totalShuffleWrite")}
        for e in rest(spark, "allexecutors")
    ]
    spark.stop()
    peak.stop = True
    metrics["summary"] = summarize(out)
    metrics_path.write_text(json.dumps(metrics, indent=1))
    print(json.dumps(metrics["summary"], indent=1))


def summarize(out: Path) -> dict:
    """Unscored rows, the probability distribution and link counts, from the outputs."""
    found = {}
    if (out / "scored").exists():
        s = pd.read_parquet(out / "scored", columns=["id", "base_id", "probability"])
        p = s["probability"].to_numpy(dtype=float)
        bins = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0000001]
        hist = np.histogram(p[np.isfinite(p)], bins=bins)[0]
        found["scored"] = {
            "rows": len(s),
            "unscored": int((~np.isfinite(p)).sum()),
            "roads": int(s["id"].nunique()),
            "segments": int(s["base_id"].nunique()),
            "probability_hist": {
                f"{a:g}-{min(b, 1):g}": int(n) for a, b, n in zip(bins, bins[1:], hist)
            },
            "probability_quantiles": {
                q: round(float(np.nanquantile(p, float(q))), 4) for q in ("0.5", "0.9", "0.99")
            },
            "at_or_above_0.5": int((p >= 0.5).sum()),
        }
    if (out / "links").exists():
        cols = [
            "id",
            "base_id",
            "drop_reason",
            "group",
            "engine_version",
            "model_version",
            "feature_version",
        ]
        k = pd.read_parquet(out / "links", columns=cols)
        linked = k[k["drop_reason"].isna()]
        found["links"] = {
            "rows": len(k),
            "links": len(linked),
            "groups": int(linked["group"].nunique()),
            "roads_linked": int(linked["id"].nunique()),
            "segments_linked": int(linked["base_id"].nunique()),
            "drop_reasons": k["drop_reason"].value_counts(dropna=False).rename(str).to_dict(),
            "versions": k[["engine_version", "model_version", "feature_version"]]
            .drop_duplicates()
            .to_dict("records"),
        }
    return found


if __name__ == "__main__":
    main()
