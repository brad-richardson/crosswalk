# SPDX-License-Identifier: MIT
"""Find and score road pairs with Spark and Sedona.

``roads`` and ``segments`` both have ``id`` and ``geometry`` (a Sedona geometry in longitude
and latitude), and optionally ``names``, ``class`` and ``subclass``, as in ``scoring``.
``segments`` may also have Overture's ``subtype``: only ``road`` segments are paired. Without
it, pass road segments only.

Physical evidence (``scoring`` describes it) is optional too: ``road_flags`` and
``level_rules`` on ``segments``, or, less precise, whole-segment ``bridge``, ``tunnel`` and
``layer``; ``bridge``, ``tunnel``, ``layer`` and ``physical_domains`` on ``roads``. So is
``oneway`` on either table, which ``links.pick_links`` reads (as ``oneway`` and
``base_oneway``): ``"forward"`` or ``"backward"`` relative to the line, as ``links``
describes, not OSM's raw ``yes`` or ``-1``, which it would take for both ways.

``pick_links_by_tile`` picks links over any area on the workers (``tiles``).

The Sedona SQL functions used are ``ST_AsBinary``, ``ST_Distance``, ``ST_Intersects``,
``ST_MakeEnvelope``, ``ST_XMax``, ``ST_XMin``, ``ST_YMax`` and ``ST_YMin``, all in Sedona
1.7. Link picking needs no Sedona.
"""

import json
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from pyspark.sql import functions as F
from pyspark.sql.types import (
    BinaryType,
    BooleanType,
    DoubleType,
    LongType,
    StringType,
    StructField,
    StructType,
)

from .contract import ROAD_SUBTYPE
from .model import MatchModel
from .scoring import OUTPUT_COLUMNS, check_pass_through, score_pairs
from .tiles import DEFAULT_HALO_M, DEFAULT_TILE_M, NO_TILE, _assign, pick_in_tile

if TYPE_CHECKING:
    import pandas as pd
    from pyspark.sql import DataFrame

SCORE_SCHEMA = (
    "id string, base_id string, probability double, start double, end double, "
    "base_start double, base_end double, is_reversed boolean, raw_score double, "
    "engine_version string, model_version string, feature_version string"
)
_SCORE_TYPES = {
    "id": StringType(),
    "base_id": StringType(),
    "probability": DoubleType(),
    "start": DoubleType(),
    "end": DoubleType(),
    "base_start": DoubleType(),
    "base_end": DoubleType(),
    "is_reversed": BooleanType(),
    "raw_score": DoubleType(),
    "engine_version": StringType(),
    "model_version": StringType(),
    "feature_version": StringType(),
}
_OPTIONAL_COLUMNS = ("names", "class", "subclass", "oneway")
_OPTIONAL_SEGMENT_COLUMNS = ("road_flags", "level_rules", "bridge", "tunnel", "layer")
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


def score_nearby_pairs(
    pairs: "DataFrame", model_json: str, manifest_json: str, pass_through: Sequence[str] = ()
) -> "DataFrame":
    """Run ``score_pairs`` on the workers.

    The result has the columns in ``SCORE_SCHEMA``, then those named in ``pass_through``,
    copied from ``pairs`` with their types. To pick links with ``pick_links_by_tile``, pass
    through the columns it reads: ``geometry``, ``base_geometry`` and any of ``class``,
    ``base_class``, ``base_subtype``, ``oneway`` and ``base_oneway``.
    """
    pass_through = check_pass_through(pairs.columns, pass_through, OUTPUT_COLUMNS)
    schema = StructType(
        [StructField(name, kind) for name, kind in _SCORE_TYPES.items()]
        + [pairs.schema[name] for name in pass_through]
    )
    broadcast = pairs.sparkSession.sparkContext.broadcast((model_json, manifest_json))

    def score_batches(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        model = _load_model(*broadcast.value)
        for batch in batches:
            yield score_pairs(batch, model, pass_through)

    return pairs.mapInPandas(score_batches, schema)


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


# Columns pick_links_by_tile adds while it works; the scored table must not have them.
_KIND, _TILE, _OWNER = "__crosswalk_kind", "__crosswalk_tile", "__crosswalk_owner"
_TABLE_COLUMNS = {
    "roads": ("id", "geometry", "class"),
    "segments": ("id", "geometry", "class", "subtype"),
    "road_junctions": ("geometry",),
    "segment_junctions": ("geometry",),
}


def pick_links_by_tile(
    scored: "DataFrame",
    min_probability: float = 0.5,
    *,
    roads: "DataFrame | None" = None,
    segments: "DataFrame | None" = None,
    road_junctions: "DataFrame | None" = None,
    segment_junctions: "DataFrame | None" = None,
    keep_dropped: bool = False,
    tile_m: float = DEFAULT_TILE_M,
    halo_m: float = DEFAULT_HALO_M,
) -> "DataFrame":
    """``links.pick_links`` over any area, one tile per task (``tiles``).

    Each road is owned by the tile of its midpoint. A tile's task gets every pair of every
    road within ``halo_m`` of it, runs ``pick_links`` and keeps its own roads' rows; the
    groups are then rebuilt over all tiles, so a group that crosses a tile edge has the
    same ``group`` as in one call. ``component`` numbers the groups of the result 0, 1, ...
    in an order of its own (not one call's): it tells groups apart, as in ``pick_links``.

    Args:
        scored: Every candidate pair, scored, not only those above the floor: the columns
            ``pick_links`` reads, with ``geometry`` and ``base_geometry`` as WKB (as
            ``find_nearby_pairs`` gives them; ``score_nearby_pairs`` can pass them through).
            Every other column is carried to the output as it is.
        min_probability: As for ``pick_links``.
        roads, segments: Optional network tables, as for ``pick_links`` (geometry as WKB or
            Sedona geometry). A row goes to every tile its line reaches and every tile
            whose pairs name it.
        road_junctions, segment_junctions: Optional junction points, as for
            ``pick_links``, instead of finding them among the lines.
        keep_dropped: Return every row, with ``drop_reason``, as ``pick_links`` does.
        tile_m, halo_m: The tiles' smallest side and the halo, in metres.

    Returns:
        ``scored``'s columns, then ``group`` and ``component``, and with ``keep_dropped``
        ``drop_reason``.
    """
    taken = [c for c in (_KIND, _TILE, _OWNER) if c in scored.columns]
    if taken:
        raise ValueError(f"scored has columns this function uses: {', '.join(taken)}")
    output = ["group", "component", "drop_reason"]
    clashing = [c for c in output if c in scored.columns]
    if clashing:
        raise ValueError(f"scored already has the output columns {', '.join(clashing)}")
    for column in ("geometry", "base_geometry"):
        if not isinstance(scored.schema[column].dataType, BinaryType):
            raise ValueError(f"scored's {column} must be WKB (binary), as find_nearby_pairs gives")

    placed = _place_roads(scored, tile_m, halo_m)
    pairs = (
        scored.join(placed, on="id", how="left")
        .withColumn(_TILE, F.coalesce(F.col(_TILE), F.lit(NO_TILE)))
        .withColumn(_OWNER, F.coalesce(F.col(_OWNER), F.lit(NO_TILE)))
        .withColumn(_KIND, F.lit("pairs"))
    )
    parts = [pairs]
    given = {
        "roads": roads,
        "segments": segments,
        "road_junctions": road_junctions,
        "segment_junctions": segment_junctions,
    }
    given = {name: table for name, table in given.items() if table is not None}
    for name, table in given.items():
        named = None
        if name in ("roads", "segments"):
            pair_id = "id" if name == "roads" else "base_id"
            named = pairs.select(F.col(pair_id).alias("id"), _TILE).distinct()
        parts.append(_place_table(name, table, named, tile_m, halo_m))
    packed = parts[0]
    for part in parts[1:]:
        packed = packed.unionByName(part, allowMissingColumns=True)

    schema = StructType(
        [*scored.schema.fields]
        + [
            StructField("group", StringType()),
            StructField("component", LongType()),
            StructField("drop_reason", StringType()),
        ]
    )
    columns = [field.name for field in scored.schema.fields]
    tables = {name: [f"__{name}__{c}" for c in _columns_of(name, t)] for name, t in given.items()}

    def pick(frame: "pd.DataFrame") -> "pd.DataFrame":
        import pandas as pd

        tile = int(frame[_TILE].iloc[0])
        is_pair = (frame[_KIND] == "pairs").to_numpy()
        pairs = frame[is_pair]
        owned = (pairs[_OWNER] == tile).to_numpy()
        if not owned.any():
            return pd.DataFrame(columns=schema.fieldNames(), dtype=object)
        found = {
            name: frame[(frame[_KIND] == name).to_numpy()][names].rename(
                columns=lambda c: c.split("__", 2)[2]
            )
            for name, names in tables.items()
        }
        every = pick_in_tile(
            pairs[columns].reset_index(drop=True),
            owned,
            min_probability,
            keep_dropped=True,
            **found,
        )
        return _plain(every.reindex(columns=schema.fieldNames()))

    picked = packed.groupBy(_TILE).applyInPandas(pick, schema)
    return _regroup(picked, columns, keep_dropped)


def _plain(frame: "pd.DataFrame") -> "pd.DataFrame":
    """Columns of pandas' own types (``str``, ``Int64``) as Python objects for Arrow.

    pyspark 3.5 can't send some of them back (pandas 3 strings arrive as chunked arrays).
    """
    import pandas as pd

    frame = frame.copy()
    for name, dtype in frame.dtypes.items():
        if isinstance(dtype, pd.api.extensions.ExtensionDtype) and not isinstance(
            dtype, pd.DatetimeTZDtype
        ):
            values = frame[name].to_numpy(dtype=object, na_value=None)
            frame[name] = pd.Series(values, index=frame.index, dtype=object)
    return frame


def _columns_of(name: str, table: "DataFrame") -> list[str]:
    return [c for c in _TABLE_COLUMNS[name] if c in table.columns]


def _as_wkb(table: "DataFrame") -> "DataFrame":
    if isinstance(table.schema["geometry"].dataType, BinaryType):
        return table
    return table.withColumn("geometry", F.expr("ST_AsBinary(geometry)"))


def _place_roads(scored: "DataFrame", tile_m: float, halo_m: float) -> "DataFrame":
    """(``id``, tile, owner) for every tile each road reaches, placed by its line."""
    from .links import _read_lines

    lines = (
        scored.where(F.col("geometry").isNotNull())
        .groupBy("id")
        .agg(F.min("geometry").alias("geometry"))
    )
    schema = StructType(
        [scored.schema["id"], StructField(_TILE, LongType()), StructField(_OWNER, LongType())]
    )

    def place(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        import pandas as pd

        for batch in batches:
            owner, at, tile = _assign(_read_lines(batch["geometry"]), tile_m, halo_m)
            yield pd.DataFrame({"id": batch["id"].to_numpy()[at], _TILE: tile, _OWNER: owner[at]})

    return lines.mapInPandas(place, schema)


def _place_table(
    name: str,
    table: "DataFrame",
    named: "DataFrame | None",
    tile_m: float,
    halo_m: float,
) -> "DataFrame":
    """A network or junction table, once per tile it goes to, its columns renamed."""
    from .links import _read_wkb

    table = _as_wkb(table).select(*_columns_of(name, table))
    schema = StructType([*table.schema.fields, StructField(_TILE, LongType())])

    def place(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        for batch in batches:
            _, at, tile = _assign(_read_wkb(batch["geometry"], None), tile_m, halo_m)
            yield _plain(batch.iloc[at].assign(**{_TILE: tile}))

    placed = table.mapInPandas(place, schema)
    if named is not None:
        placed = placed.unionByName(table.join(named, on="id"))
        placed = placed.dropDuplicates(["id", _TILE]) if "id" in table.columns else placed
    return placed.select(
        *(F.col(c).alias(f"__{name}__{c}") for c in table.columns),
        _TILE,
        F.lit(name).alias(_KIND),
    )


def _regroup(picked: "DataFrame", columns: list[str], keep_dropped: bool) -> "DataFrame":
    """Groups over all tiles: connected links, found by spreading the smallest id."""
    picked = picked.localCheckpoint()
    is_link = F.col("drop_reason").isNull()
    links = picked.where(is_link)
    road, segment = F.col("id").cast("string"), F.col("base_id").cast("string")
    edges = links.select(
        F.concat(F.lit("r"), road).alias("a"), F.concat(F.lit("s"), segment).alias("b")
    ).distinct()
    edges = edges.unionByName(edges.select(F.col("b").alias("a"), F.col("a").alias("b")))
    edges = edges.localCheckpoint()
    label = edges.groupBy("a").agg(F.least(F.min("b"), F.min("a")).alias("label"))
    label = label.withColumnRenamed("a", "vertex").localCheckpoint()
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
        jumped = (
            step.alias("x")
            .join(step.alias("y"), F.col("x.label") == F.col("y.vertex"))
            .select(F.col("x.vertex").alias("vertex"), F.least("x.label", "y.label").alias("label"))
            .localCheckpoint()
        )
        changed = (
            jumped.alias("new")
            .join(label.alias("old"), on="vertex")
            .where(F.col("new.label") != F.col("old.label"))
            .count()
        )
        label = jumped
        if changed == 0:
            break
    member = links.select(
        road.alias("_road"), segment.alias("_segment"), F.concat(F.lit("r"), road).alias("vertex")
    ).join(label, on="vertex")
    groups = member.groupBy("label").agg(
        F.substring(
            F.sha2(
                F.concat(
                    F.concat_ws("|", F.array_sort(F.collect_set("_segment"))),
                    F.lit("||"),
                    F.concat_ws("|", F.array_sort(F.collect_set("_road"))),
                ),
                256,
            ),
            1,
            8,
        ).alias("group")
    )
    numbered = (
        groups.orderBy("label")
        .rdd.zipWithIndex()
        .map(lambda row: (row[0]["label"], row[0]["group"], row[1]))
        .toDF("label string, group string, component long")
    )
    by_road = (
        label.where(F.col("vertex").startswith("r"))
        .join(numbered, on="label")
        .select(F.expr("substring(vertex, 2)").alias("_road"), "group", "component")
    )
    result = picked.drop("group", "component").withColumn("_road", road)
    result = result.join(by_road, on="_road", how="left").select(
        *columns,
        F.when(is_link, F.col("group")).alias("group"),
        F.when(is_link, F.col("component")).alias("component"),
        "drop_reason",
    )
    return result if keep_dropped else result.where(is_link).drop("drop_reason")
