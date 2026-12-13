# SPDX-License-Identifier: MIT
"""``spark.pick_links_by_tile``'s grouping without GraphFrames 0.11, for Sedona 1.7 and 1.8.

Their shaded jars bundle an older GraphFrames (without the "two_phase" algorithm), so the groups
are found here by spreading the smallest vertex along the links, the engine's own loop
before GraphFrames. It reaches into classic PySpark's JVM objects, so it needs a
SparkContext (not Spark Connect). This is the only module of the engine allowed to; it goes
away once the platform moves to Sedona 1.9 (with Glue 6).
"""

from typing import TYPE_CHECKING

from pyspark.sql import functions as F

if TYPE_CHECKING:
    from pyspark.sql import DataFrame, SparkSession


# The class behind connectedComponents' "two_phase" algorithm, new in GraphFrames 0.11.
# GraphFrames 0.10 (in Sedona 1.8.1's jar) already has local checkpoints, but not this.
TWO_PHASE_CLASS = "org.graphframes.lib.TwoPhase"


def jvm_has_graphframes(session: "SparkSession") -> bool:
    """Whether the JVM has GraphFrames 0.11 or later: the first with "two_phase"."""
    from py4j.java_gateway import JavaClass

    found = session.sparkContext._jvm  # noqa: SLF001
    for name in TWO_PHASE_CLASS.split("."):
        found = getattr(found, name)
    return isinstance(found, JavaClass)


def _keep(frame: "DataFrame") -> "DataFrame":
    """``frame`` computed once and cut from its lineage: reliably with a checkpoint directory.

    A local checkpoint is lost with its executor, failing the job.

    The result has no size estimate of its own. Spark gives a checkpoint the estimate of the
    plan it came from, and an inner join multiplies its sides' estimates, so through
    ``labels``' self-joins the estimate squared every round: on 12 million scored pairs
    planning ran out of memory multiplying it, after about 20 of the 24 rounds needed.
    Rebuilt from the checkpoint's rows (in the JVM), the frame starts again from Spark's
    default estimate.
    """
    try:  # pyspark 4: the classic DataFrame has its own class
        from pyspark.sql.classic.dataframe import DataFrame
    except ImportError:
        from pyspark.sql import DataFrame

    session = frame.sparkSession
    if session.sparkContext.getCheckpointDir():
        kept = frame.checkpoint()
    else:
        kept = frame.localCheckpoint()
    rebuilt = session._jsparkSession.createDataFrame(  # noqa: SLF001
        kept._jdf.rdd(),  # noqa: SLF001
        kept._jdf.schema(),  # noqa: SLF001
    )
    return DataFrame(rebuilt, session)


def labels(edges: "DataFrame") -> "DataFrame":
    """(``vertex``, ``label``): each vertex with the smallest vertex connected to it.

    The vertices are those of ``edges`` (``src``, ``dst``); the smallest is found by
    spreading it along the edges until nothing changes.
    """
    edges = edges.select(F.col("src").alias("a"), F.col("dst").alias("b"))
    edges = edges.unionByName(
        edges.select(F.col("b").alias("a"), F.col("a").alias("b"))
    )
    edges = _keep(edges)
    label = edges.groupBy("a").agg(F.least(F.min("b"), F.min("a")).alias("label"))
    label = _keep(label.withColumnRenamed("a", "vertex"))
    while True:
        spread = (
            edges.join(label.withColumnRenamed("vertex", "b"), on="b")
            .groupBy("a")
            .agg(F.min("label").alias("near"))
            .withColumnRenamed("a", "vertex")
        )
        step = label.join(spread, on="vertex").select(
            "vertex", F.least("label", "near").alias("label")
        )
        jumped = _keep(
            step.alias("x")
            .join(step.alias("y"), F.col("x.label") == F.col("y.vertex"))
            .select(
                F.col("x.vertex").alias("vertex"),
                F.least("x.label", "y.label").alias("label"),
            )
        )
        changed = (
            jumped.alias("new")
            .join(label.alias("old"), on="vertex")
            .where(F.col("new.label") != F.col("old.label"))
            .count()
        )
        label = jumped
        if changed == 0:
            return label
