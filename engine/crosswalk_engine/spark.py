# SPDX-License-Identifier: MIT
"""Find and score road pairs with Spark and Sedona.

``roads`` and ``segments`` both have ``id`` and ``geometry`` (a Sedona geometry in longitude
and latitude), and optionally ``names``, ``class`` and ``subclass``, as in ``scoring``.
``segments`` may also have Overture's ``subtype``: only ``road`` segments are paired. Without
it, pass road segments only.

Physical evidence (``scoring`` describes it) is optional too: ``road_flags`` and
``level_rules`` on ``segments``; ``bridge``, ``tunnel``, ``layer`` and ``physical_domains``
on ``roads``. So is ``oneway`` on either table, which ``links.pick_links`` reads (as
``oneway`` and ``base_oneway``): ``"forward"`` or ``"backward"`` relative to the line, as
``links`` describes, not OSM's raw ``yes`` or ``-1``, which it would take for both ways.
"""

import json
from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING

from pyspark.sql import functions as F

from .contract import ROAD_SUBTYPE
from .model import MatchModel
from .scoring import score_pairs

if TYPE_CHECKING:
    import pandas as pd
    from pyspark.sql import DataFrame

SCORE_SCHEMA = (
    "id string, base_id string, probability double, start double, end double, "
    "base_start double, base_end double, is_reversed boolean"
)
_OPTIONAL_COLUMNS = ("names", "class", "subclass", "oneway")
_OPTIONAL_SEGMENT_COLUMNS = ("road_flags", "level_rules")
_OPTIONAL_ROAD_COLUMNS = ("bridge", "tunnel", "layer", "physical_domains")
_METRES_PER_DEGREE = 110_500  # Slightly low, so boxes are never too small.


def find_nearby_pairs(roads: "DataFrame", segments: "DataFrame", radius_m: float) -> "DataFrame":
    """Pair every road with the segments that come within ``radius_m`` of it.

    Every segment within ``radius_m`` of the road is paired, and some up to about twice as
    far. Split lines that cross the antimeridian first, in both tables, giving each piece
    its own id (``links.pick_links`` refuses one id with two lines). Otherwise they seem to
    span the globe. Lines on opposite sides of it are never paired. Segments whose
    ``subtype`` is given and isn't ``road`` (rail and water) are never paired.
    """
    if "subtype" in segments.columns:
        subtype = F.col("subtype")
        segments = segments.where(subtype.isNull() | (subtype == F.lit(ROAD_SUBTYPE)))
    degrees = radius_m / _METRES_PER_DEGREE
    widest_latitude = F.expr("greatest(abs(ST_YMin(geometry)), abs(ST_YMax(geometry)))")
    margin = F.lit(degrees) / F.cos(F.radians(F.least(widest_latitude + degrees, F.lit(89.0))))
    boxes = roads.withColumn("_margin", margin).withColumn(
        "_box",
        F.expr(
            "ST_MakeEnvelope(ST_XMin(geometry) - _margin, "
            f"ST_YMin(geometry) - {degrees}D, ST_XMax(geometry) + _margin, "
            f"ST_YMax(geometry) + {degrees}D)"
        ),
    )
    # The box finds candidates fast; the distance drops those far from a long diagonal road
    # that only its box reaches. Both are in degrees, with the box's widest margin, so every
    # segment within radius_m of the road passes both. The distance has twice the margin:
    # the engine draws a long edge straight in metres, not in degrees, and the two drift a
    # few metres apart over tens of kilometres.
    return (
        boxes.alias("road")
        .join(segments.alias("segment"), F.expr("ST_Intersects(road._box, segment.geometry)"))
        .where(F.expr("ST_Distance(road.geometry, segment.geometry) <= 2 * road._margin"))
        .select(
            *_select_side(roads, "road", "", _OPTIONAL_ROAD_COLUMNS),
            *_select_side(segments, "segment", "base_", _OPTIONAL_SEGMENT_COLUMNS),
        )
    )


def score_nearby_pairs(pairs: "DataFrame", model_json: str, manifest_json: str) -> "DataFrame":
    """Run ``score_pairs`` on the workers. The result has the columns in ``SCORE_SCHEMA``."""
    broadcast = pairs.sparkSession.sparkContext.broadcast((model_json, manifest_json))

    def score_batches(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        model = _load_model(*broadcast.value)
        for batch in batches:
            yield score_pairs(batch, model)

    return pairs.mapInPandas(score_batches, SCORE_SCHEMA)


@lru_cache(maxsize=1)
def _load_model(model_json: str, manifest_json: str) -> MatchModel:
    return MatchModel.load(model_json.encode(), json.loads(manifest_json))


def _select_side(table: "DataFrame", alias: str, prefix: str, physical: tuple[str, ...]) -> list:
    return [
        F.col(f"{alias}.id").cast("string").alias(f"{prefix}id"),
        F.expr(f"ST_AsBinary({alias}.geometry)").alias(f"{prefix}geometry"),
        *(
            F.col(f"{alias}.{column}").alias(f"{prefix}{column}")
            for column in (*_OPTIONAL_COLUMNS, *physical)
            if column in table.columns
        ),
    ]
