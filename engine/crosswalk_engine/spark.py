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

``pick_links_by_tile`` picks links over any area on the workers (``tiles``): it screens the
pairs one tile per task, then decides the candidates by connected component, found with
GraphFrames' connected components: many whole components to a task, and many to a call.

The Sedona SQL functions used are ``ST_AsBinary``, ``ST_Distance``, ``ST_Intersects``,
``ST_MakeEnvelope``, ``ST_XMax``, ``ST_XMin``, ``ST_YMax`` and ``ST_YMin``, all in Sedona
1.7. Link picking needs no Sedona.
"""

import contextlib
import json
import logging
from collections.abc import Iterator, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    ArrayType,
    BinaryType,
    BooleanType,
    DataType,
    DoubleType,
    FloatType,
    IntegralType,
    LongType,
    MapType,
    StringType,
    StructField,
    StructType,
)

from .contract import DEFAULT_NETWORK_KIND, ROAD_SUBTYPE
from .links import (
    MEASURED_COLUMNS,
    MILP_TIME_LIMIT_S,
    check_network_kind,
    decide_links,
)
from .model import MatchModel
from .scoring import OUTPUT_COLUMNS, check_pass_through, score_pairs
from .tiles import (
    DEFAULT_HALO_M,
    DEFAULT_TILE_M,
    NO_TILE,
    _assign,
    _cells,
    _check_halo,
    _halo_box,
    _near_tile,
    screen_in_tile,
)

if TYPE_CHECKING:
    import pandas as pd
    from pyspark.sql import DataFrame, SparkSession

_LOG = logging.getLogger(__name__)

SCORE_SCHEMA = (
    "id string, base_id string, probability double, start double, end double, "
    "base_start double, base_end double, is_reversed boolean, raw_score double, "
    "engine_version string, model_version string, feature_version string, "
    "physical_conflict boolean"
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
    "physical_conflict": BooleanType(),
}
_OPTIONAL_COLUMNS = ("names", "class", "subclass", "oneway")
_OPTIONAL_SEGMENT_COLUMNS = ("road_flags", "level_rules", "bridge", "tunnel", "layer")
_OPTIONAL_ROAD_COLUMNS = ("bridge", "tunnel", "layer", "physical_domains")
_METRES_PER_DEGREE = 110_500  # Slightly low, so boxes are never too small.


def find_nearby_pairs(
    roads: "DataFrame", segments: "DataFrame", radius_m: float, check_ids: bool = True
) -> "DataFrame":
    """Pair every road with the segments that come within ``radius_m`` of it.

    Every segment within ``radius_m`` of the road is paired, and some up to about twice as
    far. Split lines that cross the antimeridian first, in both tables, giving each piece
    its own id. Otherwise they seem to span the globe. Lines on opposite sides of it are
    never paired. Segments whose ``subtype`` is given and isn't ``road`` (rail and water)
    are never paired, and neither is a road or segment without a geometry (null or empty),
    nor a road whose bounds aren't finite (a NaN or infinite coordinate: it has no box to
    search, or one spanning the globe):
    it has no pairs, so no score row. ``scoring.score_pairs`` keeps a row, with missing
    values, for any pair it is given, and ``score_nearby_pairs`` does the same.

    Each id must name one row of its table. The scores are keyed by (``id``, ``base_id``)
    only, so a repeated id would make them impossible to join back to their lines. With
    ``check_ids`` (the default), this raises ``ValueError`` naming a repeated id. The check
    counts each table's ids when called, which runs a Spark job over both tables; pass
    ``check_ids=False`` if the ids are known to be unique.
    """
    if "subtype" in segments.columns:
        subtype = F.col("subtype")
        segments = segments.where(subtype.isNull() | (subtype == F.lit(ROAD_SUBTYPE)))
    degrees = radius_m / _METRES_PER_DEGREE
    widest_latitude = F.expr("greatest(abs(ST_YMin(geometry)), abs(ST_YMax(geometry)))")
    margin = F.lit(degrees) / F.cos(
        F.radians(F.least(widest_latitude + degrees, F.lit(89.0)))
    )
    # Sedona fails building the box of a road with a NaN bound ("Points of LinearRing do not
    # form a closed linestring"), which would fail the whole job, and an infinite bound
    # gives a box that pairs the road with every segment in its latitude band. Spark orders
    # NaN above infinity, so this keeps only finite bounds.
    finite = F.expr(
        "greatest(abs(ST_XMin(geometry)), abs(ST_XMax(geometry)), "
        "abs(ST_YMin(geometry)), abs(ST_YMax(geometry))) < double('Infinity')"
    )
    boxes = (
        roads.where(finite)
        .withColumn("_margin", margin)
        .withColumn(
            "_box",
            F.expr(
                "ST_MakeEnvelope(ST_XMin(geometry) - _margin, "
                f"ST_YMin(geometry) - {degrees}D, ST_XMax(geometry) + _margin, "
                f"ST_YMax(geometry) + {degrees}D)"
            ),
        )
    )
    # The box finds candidates fast; the distance drops those far from a long diagonal road
    # that only its box reaches. Both are in degrees, with the box's widest margin, so every
    # segment within radius_m of the road passes both. The distance has twice the margin:
    # the engine draws a long edge straight in metres, not in degrees, and the two drift a
    # few metres apart over tens of kilometres.
    pairs = (
        boxes.alias("road")
        .join(
            segments.alias("segment"),
            F.expr("ST_Intersects(road._box, segment.geometry)"),
        )
        .where(
            F.expr("ST_Distance(road.geometry, segment.geometry) <= 2 * road._margin")
        )
        .select(
            *_select_side(roads, "road", "", _OPTIONAL_ROAD_COLUMNS),
            *_select_side(segments, "segment", "base_", _OPTIONAL_SEGMENT_COLUMNS),
        )
    )
    if not check_ids:
        return pairs
    # Checked now, not lazily: an error raised while computing a row is skipped by any use
    # that drops the row or its id column (a count, a filter or a join).
    for name, table in (("roads", roads), ("segments", segments)):
        repeated = (
            table.groupBy("id").count().where(F.col("count") > 1).limit(1).collect()
        )
        if repeated:
            raise ValueError(
                f"{name} give the id {repeated[0]['id']!r} to more than one row; "
                "give each line its own id"
            )
    return pairs


def score_nearby_pairs(
    pairs: "DataFrame",
    model_json: str,
    manifest_json: str,
    pass_through: Sequence[str] = (),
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

    # Carried in the function, which PySpark broadcasts itself when it is large (the model
    # is about 1.6 MB); SparkContext.broadcast would need classic PySpark.
    def score_batches(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        model = _load_model(model_json, manifest_json)
        for batch in batches:
            yield score_pairs(batch, model, pass_through)

    return _map_in_pandas(pairs, score_batches, schema)


@lru_cache(maxsize=1)
def _load_model(model_json: str, manifest_json: str) -> MatchModel:
    return MatchModel.load(model_json.encode(), json.loads(manifest_json))


def _id_as_string(table: "DataFrame", alias: str):
    """``id`` as a string.

    A floating-point NaN id is missing (null), not the string "NaN", which the link pickers
    would take for a real id.
    """
    column = F.col(f"{alias}.id")
    if isinstance(table.schema["id"].dataType, (DoubleType, FloatType)):
        column = F.when(~F.isnan(column), column)
    return column.cast("string")


_INTEGER_BYTES = {"byte": 1, "short": 2, "integer": 4, "long": 8}


def _ids_like_pairs(table: "DataFrame", name: str, scored: "DataFrame", column: str):
    """``table`` with its ``id`` of the type of ``scored[column]``, or a ValueError.

    The tiles find a network's lines by equal ids, so ``"42"`` never finds ``42``. Where the
    pairs' ids are strings, as ``find_nearby_pairs`` makes them, a network's ids of another
    type are turned into strings the same way. Narrower integer ids are widened; wider ones
    are refused, since narrowing them could wrap or fail mid-job. Anything else is refused.
    """
    want, have = scored.schema[column].dataType, table.schema["id"].dataType
    if have == want:
        return table
    if isinstance(want, StringType):
        table = table.alias("_network")
        return table.withColumn("id", _id_as_string(table, "_network"))
    if isinstance(want, IntegralType) and isinstance(have, IntegralType):
        if _INTEGER_BYTES[have.typeName()] < _INTEGER_BYTES[want.typeName()]:
            return table.withColumn("id", F.col("id").cast(want))
        raise ValueError(
            f"{name}' id is {have.simpleString()}, wider than scored's {column} "
            f"({want.simpleString()}): widen scored's ids instead (casting yours down could "
            "change them)"
        )
    raise ValueError(
        f"{name}' id is {have.simpleString()} but scored's {column} is {want.simpleString()}: "
        "give them the same type (find_nearby_pairs gives strings)"
    )


def _select_side(
    table: "DataFrame", alias: str, prefix: str, physical: tuple[str, ...]
) -> list:
    return [
        _id_as_string(table, alias).alias(f"{prefix}id"),
        F.expr(f"ST_AsBinary({alias}.geometry)").alias(f"{prefix}geometry"),
        *(
            F.col(f"{alias}.{column}").alias(f"{prefix}{column}")
            for column in (*_OPTIONAL_COLUMNS, *physical)
            if column in table.columns
        ),
    ]


# Columns pick_links_by_tile adds while it works; the scored table must not have them.
_KIND, _TILE, _OWNER = "__crosswalk_kind", "__crosswalk_tile", "__crosswalk_owner"
_OWN_CLASS = (
    "__crosswalk_own_class"  # a network row's own class, for rows without an id
)
_VERTEX, _LABEL, _GROUP_LABEL = (
    "__crosswalk_vertex",
    "__crosswalk_label",
    "__crosswalk_group_label",
)
_WORKING = (_KIND, _TILE, _OWNER, _OWN_CLASS, _VERTEX, _LABEL, _GROUP_LABEL)
# pick_links_by_tile's default limit on one connected component of candidates, which one
# task decides in one Python worker (see the engine README, "Large areas, by tile").
MAX_COMPONENT_CANDIDATES = 200_000
# ... and on the candidates of one road or segment, which rules 4 and 6 compare pair by pair.
MAX_LINE_CANDIDATES = 1_000
# The fewest candidates (whole components, unless a task has fewer) that one decide_links
# call in a task decides together: one call a component cost some 5 ms each in a task.
_DECIDE_BATCH_ROWS = 10_000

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
    allow_physical_conflict: bool = False,
    network_kind: str = DEFAULT_NETWORK_KIND,
    tile_m: float = DEFAULT_TILE_M,
    halo_m: float = DEFAULT_HALO_M,
    checkpoint_dir: str | None = None,
    max_component_candidates: int | None = MAX_COMPONENT_CANDIDATES,
    max_line_candidates: int | None = MAX_LINE_CANDIDATES,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> "DataFrame":
    """``links.pick_links`` over any area, one tile per task (``tiles``).

    Each road is owned by the tile of its midpoint. A tile's task gets every pair of every
    road that touches its reach (the box around its roads and their candidate segments,
    widened by ``halo_m``), runs rules 0 to 3b (``links.screen_links``) and keeps its own
    roads' rows. Rules 4 to 6 compare candidates that share a road or a segment, and can
    chain past any halo, so they run over the candidates of every tile, by connected
    component of roads and segments, many to a task (``links.decide_links``). A link and its
    ``group`` are as in one call, a group that crosses a tile edge included. ``component``
    numbers the groups of the result 0, 1, ... in an order of its own (not one call's): it
    tells groups apart, as in ``pick_links``.

    Args:
        scored: Every candidate pair, scored, not only those above the floor: the columns
            ``pick_links`` reads, with ``geometry`` and ``base_geometry`` as WKB (as
            ``find_nearby_pairs`` gives them; ``score_nearby_pairs`` can pass them through).
            Every other column is carried to the output as it is.
        min_probability: As for ``pick_links``.
        roads: An optional network table, as for ``pick_links`` (geometry as WKB or
            Sedona geometry). In it and in ``segments``, a row goes to every tile whose
            reach it touches and every tile whose pairs name it. Their ids must have the
            type of ``scored``'s ``id`` and ``base_id``. Where those are strings, as ``find_nearby_pairs`` gives them, other
            ids are made strings as it makes them; narrower integers are widened; any
            other difference, wider integers included, is a ``ValueError``.
        segments: An optional network table, as ``roads``.
        road_junctions: Optional junction points, as for ``pick_links``, instead of
            finding them among the lines.
        segment_junctions: As ``road_junctions``, for the segments.
        keep_dropped: Return every row, with ``drop_reason``, as ``pick_links`` does.
        allow_physical_conflict: As for ``pick_links``: link stacked ways too.
        network_kind: As for ``pick_links``: what the roads' network holds (rule 3b).
        tile_m: The tiles' smallest side, in metres.
        halo_m: The halo, in metres. Keep it at least twice ``find_nearby_pairs``'
            ``radius_m``; under ``links.RULE_2_REACH_M`` (103 m) it is a ValueError.
        checkpoint_dir: Where to checkpoint while finding the components (below). With
            classic PySpark it becomes the Spark context's checkpoint directory, as
            ``SparkContext.setCheckpointDir`` would make it. A Spark Connect session can't
            change the server's ``spark.checkpoint.dir``, so there it must be that
            directory or None.
        max_component_candidates: The most candidates one connected component may hold
            (``MAX_COMPONENT_CANDIDATES``, 200,000, by default). One task decides each
            component, so a larger one is refused with a ValueError before any task holds
            it. None skips the check.
        max_line_candidates: The most pairs at or above ``min_probability`` one road or
            segment may have (``MAX_LINE_CANDIDATES``, 1,000, by default), checked before
            the tiles screen them: rules 3 and 4 compare a line's candidates pair by pair,
            and rule 4 solves an integer program over a road's candidates that share a
            stretch, whose time grows faster than their square (12 s for 1,000 on one
            stretch). A ValueError names the line; None skips the check.
        milp_time_limit_s: As for ``pick_links``: past it, the task deciding that set of
            conflicts fails with a RuntimeError naming it, and with it the job.

    Returns:
        ``scored``'s columns, then ``group`` and ``component``, and with ``keep_dropped``
        ``drop_reason``.

    The components are found with GraphFrames' connected components (``graphframes-py``, and
    GraphFrames 0.11 on the JVM, which Sedona 1.9's shaded jar bundles), or without them by
    the engine's own loop, on classic PySpark only, with a warning. It checkpoints its
    steps, and the tiles' and the components' results are checkpointed once each. Reliable checkpoints, which a job
    that can lose executors needs, go to ``checkpoint_dir``, else to the Spark context's
    checkpoint directory, else to the session's ``spark.checkpoint.dir``. Without any of
    them the checkpoints are local, on the executors, and a lost executor fails the job;
    a warning says so.
    """
    check_network_kind(network_kind)
    _check_halo(halo_m)
    missing = [
        c
        for c in ("id", "base_id", "geometry", "base_geometry")
        if c not in scored.columns
    ]
    if missing:
        raise ValueError(f"scored is missing the columns {', '.join(missing)}")
    taken = [c for c in (*_WORKING, *MEASURED_COLUMNS) if c in scored.columns]
    if taken:
        raise ValueError(f"scored has columns this function uses: {', '.join(taken)}")
    output = ["group", "component", "drop_reason"]
    clashing = [c for c in output if c in scored.columns]
    if clashing:
        raise ValueError(f"scored already has the output columns {', '.join(clashing)}")
    for column in ("geometry", "base_geometry"):
        if not isinstance(scored.schema[column].dataType, BinaryType):
            raise ValueError(  # noqa: TRY004 - the error callers get for bad input
                f"scored's {column} must be WKB (binary), as find_nearby_pairs gives"
            )

    _check_line_workload(scored, min_probability, max_line_candidates)
    roads_placed, reach_cells = _plan(scored, tile_m, halo_m)
    pairs = (
        scored.join(roads_placed, on="id", how="left")
        .withColumn(_TILE, F.coalesce(F.col(_TILE), F.lit(NO_TILE)))
        .withColumn(_OWNER, F.coalesce(F.col(_OWNER), F.lit(NO_TILE)))
        .withColumn(_KIND, F.lit("pairs"))
    )
    # As tiles._plan: a pair whose road has no id is owned by no tile (NO_TILE above), but
    # goes to every tile whose reach its road's line touches, where the line makes junctions.
    anonymous = scored.where(F.col("id").isNull() & F.col("geometry").isNotNull())
    lines = _boxes(anonymous.select("geometry").distinct(), tile_m)
    placed = _reached(_with_cells(lines, tile_m), reach_cells, ["geometry"])
    near = (
        anonymous.join(placed, on="geometry")
        .withColumn(_OWNER, F.lit(NO_TILE).cast("long"))
        .withColumn(_KIND, F.lit("pairs"))
    )
    parts = [pairs.unionByName(near)]
    given = {
        "roads": roads,
        "segments": segments,
        "road_junctions": road_junctions,
        "segment_junctions": segment_junctions,
    }
    if segments is None:
        # As tiles.inferred_segments: every segment near a tile, not only its roads' ones,
        # lines without an id included.
        inferred = scored.where(F.col("base_geometry").isNotNull())
        if "base_subtype" in scored.columns:
            subtype = F.col("base_subtype")
            inferred = inferred.where(
                subtype.isNull() | (subtype == F.lit(ROAD_SUBTYPE))
            )
        columns = [
            F.col("base_id").alias("id"),
            F.col("base_geometry").alias("geometry"),
        ]
        if (
            "base_class" in scored.columns
        ):  # a line without an id has its own row's class
            own = F.when(F.col("base_id").isNull(), F.col("base_class"))
            columns.append(own.alias(_OWN_CLASS))
        given["segments"] = inferred.select(*columns).distinct()
    given = {name: table for name, table in given.items() if table is not None}
    if roads is None and "class" in scored.columns:
        # As one call: the roads' classes are checked first, then the segments'.
        _with_classes(scored.select("id").distinct(), scored, "id", "class")
    for name, table in list(given.items()):
        named = None
        if name in ("roads", "segments"):
            pair_id = "id" if name == "roads" else "base_id"
            table = _ids_like_pairs(table, name, scored, pair_id)
            table = _with_classes(
                table, scored, pair_id, "class" if name == "roads" else "base_class"
            )
            # As the pandas tiles: the pairs each tile gets, those whose road has no id too.
            named = parts[0].select(F.col(pair_id).alias("id"), _TILE).distinct()
        given[name] = table  # the tasks read the columns it has now
        parts.append(_place_table(name, table, named, tile_m, reach_cells))
    packed = parts[0]
    for part in parts[1:]:
        packed = packed.unionByName(part, allowMissingColumns=True)
    # Nullable, whatever scored says: pandas gives Arrow a NaN as null.
    schema = StructType(
        [
            StructField(f.name, f.dataType, True, f.metadata)
            for f in scored.schema.fields
        ]
        + [
            StructField("group", StringType()),
            StructField("component", LongType()),
            StructField("drop_reason", StringType()),
        ]
        + [StructField(name, DoubleType()) for name in MEASURED_COLUMNS]
    )
    columns = [field.name for field in scored.schema.fields]
    tables = {
        name: [f"__{name}__{c}" for c in _columns_of(name, t)]
        for name, t in given.items()
    }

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
        every = screen_in_tile(
            pairs[columns].reset_index(drop=True),
            owned,
            min_probability,
            allow_physical_conflict=allow_physical_conflict,
            network_kind=network_kind,
            **found,
        )
        return _plain(every.reindex(columns=schema.fieldNames()))

    # The union puts nulls in every table's columns: the tasks get them exactly (above).
    screened = _apply_in_pandas(packed, _TILE, pick, schema, small=(_TILE, _OWNER))
    return _decide(
        screened,
        scored.schema,
        min_probability,
        keep_dropped,
        checkpoint_dir,
        max_component_candidates,
        milp_time_limit_s,
    )


def _with_classes(
    table: "DataFrame", scored: "DataFrame", pair_id: str, pair_class: str
) -> "DataFrame":
    """``tiles.with_classes`` over the whole table, before the rows go to the tiles.

    Each row's class is its id's one class, from the table's ``class`` column or else from
    every pair's; the tiles see only some of the rows that give it. Two classes for one id
    are a ValueError, raised here on the driver. A row without an id keeps its own class:
    the table's, or ``_OWN_CLASS`` (``tiles.with_classes``).
    """
    if "class" in table.columns:
        given = table.select("id", "class")
        table = table.withColumnRenamed("class", _OWN_CLASS)
    elif pair_class in scored.columns:
        given = scored.select(
            F.col(pair_id).alias("id"), F.col(pair_class).alias("class")
        )
    else:
        return table
    schema = StructType([given.schema["id"], StructField("class", StringType())])

    def normal(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        from .links import _normal_classes

        for batch in batches:
            classes = _normal_classes(batch["class"].to_numpy(dtype=object), len(batch))
            yield _plain(batch.assign(**{"class": classes}))

    found = (
        _map_in_pandas(given.where(F.col("id").isNotNull()), normal, schema)
        .where(F.col("class") != "")
        .groupBy("id")
        .agg(F.sort_array(F.collect_set("class")).alias("classes"))
    )
    clash = found.where(F.size("classes") > 1).limit(1).collect()
    if clash:
        raise ValueError(
            f"id {clash[0]['id']!r} has the classes {', '.join(clash[0]['classes'])}: "
            "give each id one class"
        )
    found = found.select("id", F.col("classes")[0].alias("class"))
    resolved = table.join(found, on="id", how="left")
    if _OWN_CLASS not in table.columns:
        return resolved
    own = F.when(F.col("id").isNull(), F.col(_OWN_CLASS)).otherwise(F.col("class"))
    return resolved.withColumn("class", own).drop(_OWN_CLASS)


# Every crossing from Spark to pandas and back goes through _map_in_pandas or
# _apply_in_pandas, which keep 64-bit integers exact. Arrow gives pandas a 64-bit integer
# column with a missing value as floats, which can't hold integers past 2**53:
# 9007199254740993 would come back as 9007199254740992, a different id, and within an array
# or a struct even without a missing value at the top. So every column whose type holds a
# LongType anywhere travels as text (StringType in its place), the function sees exact
# Python ints, and Spark casts the text back, keeping the column's metadata. Map keys are
# the exception: Spark won't cast a map's keys from text back to integers, and a key is
# never missing, so keys cross as they are. Only nullability changes: the 64-bit parts of a
# column come back nullable (see _nullable). The crossings: scoring (score_nearby_pairs),
# the tiles' boxes (_measure, _plan's near_tile and widen, _with_cells, _place_table), the
# classes (_with_classes), screening (pick_links_by_tile's pick) and deciding (_decide).


def _has_long(kind: DataType) -> bool:
    if isinstance(kind, LongType):
        return True
    if isinstance(kind, ArrayType):
        return _has_long(kind.elementType)
    if isinstance(kind, MapType):
        return _has_long(kind.keyType) or _has_long(kind.valueType)
    if isinstance(kind, StructType):
        return any(_has_long(f.dataType) for f in kind.fields)
    return False


def _as_text(kind: DataType) -> DataType:
    """``kind`` with StringType in place of every LongType but those in map keys."""
    if isinstance(kind, LongType):
        return StringType()
    if isinstance(kind, ArrayType):
        return ArrayType(_as_text(kind.elementType), kind.containsNull)
    if isinstance(kind, MapType):
        return MapType(kind.keyType, _as_text(kind.valueType), kind.valueContainsNull)
    if isinstance(kind, StructType):
        return StructType(
            [
                StructField(f.name, _as_text(f.dataType), f.nullable, f.metadata)
                for f in kind
            ]
        )
    return kind


def _nullable(kind: DataType) -> DataType:
    """``kind`` with every nested field, element and map value nullable.

    Spark 3.5 won't cast text into a non-nullable nested integer (a cast from text can give
    null), so the text comes back to this; only the nullability flags differ, not the
    values.
    """
    if isinstance(kind, ArrayType):
        return ArrayType(_nullable(kind.elementType), True)
    if isinstance(kind, MapType):
        return MapType(kind.keyType, _nullable(kind.valueType), True)
    if isinstance(kind, StructType):
        return StructType(
            [StructField(f.name, _nullable(f.dataType), True, f.metadata) for f in kind]
        )
    return kind


def _int_of(value):
    import pandas as pd

    return None if value is None or pd.isna(value) else int(value)


def _text_of(value):
    import pandas as pd

    return None if value is None or pd.isna(value) else str(int(value))


def _convert(value, kind: DataType, leaf):
    """``value``, as pandas holds a value of type ``kind``, with ``leaf`` applied.

    ``leaf`` is applied to each 64-bit integer in it. pyspark gives an array as a list or
    NumPy array, a map as a dict or (key, value) pairs and a struct as a dict or Row; the
    result has lists, the same kind of map and dicts. Map keys keep their type (see
    _as_text): their integers become Python ints either way.
    """
    if not _has_long(kind):
        return value
    if isinstance(kind, LongType):
        return leaf(value)
    if value is None:
        return None
    if isinstance(kind, ArrayType):
        return [_convert(v, kind.elementType, leaf) for v in value]
    if isinstance(kind, MapType):
        items = [
            (_convert(k, kind.keyType, _int_of), _convert(v, kind.valueType, leaf))
            for k, v in (value.items() if isinstance(value, dict) else value)
        ]
        return dict(items) if isinstance(value, dict) else items
    return {f.name: _convert(value[f.name], f.dataType, leaf) for f in kind.fields}


def _exactly(
    frame: "pd.DataFrame", columns: dict[str, StructField], leaf
) -> "pd.DataFrame":
    """``frame`` with ``leaf`` applied to every 64-bit integer of ``columns``."""
    import pandas as pd

    found = {
        name: pd.Series(
            [
                _convert(v, field.dataType, leaf)
                for v in frame[name].to_numpy(dtype=object)
            ],
            index=frame.index,
            dtype=object,
        )
        for name, field in columns.items()
        if name in frame.columns
    }
    return frame.assign(**found) if found else frame


def _exact_plan(given: StructType, schema: StructType, small: Sequence[str]):
    """The columns of ``given`` and ``schema`` that travel as text, and the text schema.

    Columns named in ``small`` are left out. The schema returned has the columns that
    travel as text as text.
    """
    inputs = {f.name: f for f in given if _has_long(f.dataType) and f.name not in small}
    outputs = {
        f.name: f for f in schema if _has_long(f.dataType) and f.name not in small
    }
    text_schema = StructType(
        [
            StructField(f.name, _as_text(f.dataType), f.nullable, f.metadata)
            if f.name in outputs
            else f
            for f in schema
        ]
    )
    return inputs, outputs, text_schema


def _cast(
    frame: "DataFrame", columns: dict[str, StructField], text: bool
) -> "DataFrame":
    """``frame`` with ``columns`` cast to text, or back from it, keeping their metadata."""
    if not columns:
        return frame

    def cast(field: StructField):
        kind = _as_text(field.dataType) if text else _nullable(field.dataType)
        return F.col(field.name).cast(kind).alias(field.name, metadata=field.metadata)

    return frame.select(
        *(cast(columns[c]) if c in columns else F.col(c) for c in frame.columns)
    )


def _map_in_pandas(
    frame: "DataFrame", function, schema: StructType, small: Sequence[str] = ()
) -> "DataFrame":
    """``frame.mapInPandas(function, schema)``, keeping 64-bit integers exact (above).

    ``small`` names integer columns whose values are known to stay under 2**53, such as
    tile numbers, which may cross as they are.
    """
    inputs, outputs, text_schema = _exact_plan(frame.schema, schema, small)

    def run(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        restored = (_exactly(batch, inputs, _int_of) for batch in batches)
        for out in function(restored):
            yield _exactly(out, outputs, _text_of)

    return _cast(
        _cast(frame, inputs, True).mapInPandas(run, text_schema), outputs, False
    )


def _apply_in_pandas(
    frame: "DataFrame", by: str, function, schema: StructType, small: Sequence[str] = ()
) -> "DataFrame":
    """``frame.groupBy(by).applyInPandas(function, schema)``, as ``_map_in_pandas``.

    Keeps 64-bit integers exact (above).
    """
    inputs, outputs, text_schema = _exact_plan(frame.schema, schema, small)

    def run(group: "pd.DataFrame") -> "pd.DataFrame":
        return _exactly(function(_exactly(group, inputs, _int_of)), outputs, _text_of)

    grouped = _cast(frame, inputs, True).groupBy(by)
    return _cast(grouped.applyInPandas(run, text_schema), outputs, False)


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


_BOX = ("x0", "y0", "x1", "y1")
_BOX_FIELDS = [StructField(c, DoubleType()) for c in _BOX]


def _measure(
    table: "DataFrame", id_column: str, geometry: str, tile_m: float
) -> "DataFrame":
    """(``id``, owner tile, box) of each id's readable line, one row per id (``tiles._plan``)."""
    from .links import _read_lines

    schema = StructType(
        [
            StructField("id", table.schema[id_column].dataType),
            StructField(_OWNER, LongType()),
        ]
        + _BOX_FIELDS
    )

    def measure(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        import pandas as pd

        for batch in batches:
            owner, _, _, bounds = _assign(_read_lines(batch[geometry]), tile_m, 0.0)
            found = owner != NO_TILE
            frame = pd.DataFrame(bounds[found], columns=list(_BOX))
            frame.insert(0, _OWNER, owner[found])
            frame.insert(0, "id", batch[id_column].to_numpy()[found])
            yield _plain(frame)

    lines = table.select(id_column, geometry).where(
        F.col(id_column).isNotNull() & F.col(geometry).isNotNull()
    )
    measured = _map_in_pandas(
        lines.dropDuplicates([id_column, geometry]), measure, schema, small=(_OWNER,)
    )
    # One line per id (pick_links checks that), so any readable row places it.
    return measured.groupBy("id").agg(
        F.min(_OWNER).alias(_OWNER),
        F.min("x0").alias("x0"),
        F.min("y0").alias("y0"),
        F.max("x1").alias("x1"),
        F.max("y1").alias("y1"),
    )


def _with_cells(table: "DataFrame", tile_m: float) -> "DataFrame":
    """The table once for each tile-sized cell its box (``x0`` ... ``y1``) touches."""
    schema = StructType([*table.schema.fields, StructField("cell", LongType())])

    def explode(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        for batch in batches:
            at, cell = _cells(batch[list(_BOX)].to_numpy(dtype=float), tile_m)
            yield _plain(batch.iloc[at].assign(cell=cell))

    return _map_in_pandas(table, explode, schema, small=(_TILE, _OWNER, "cell"))


def _overlaps(a: str, b: str):
    """Whether the boxes of ``a`` and ``b`` overlap, also once moved round the globe."""

    def col(side: str, name: str):
        return F.col(f"{side}.{name}")

    y = (col(a, "y0") <= col(b, "y1")) & (col(a, "y1") >= col(b, "y0"))
    x = F.lit(False)
    for shift in (-360.0, 0.0, 360.0):
        x = x | (
            (col(a, "x0") + shift <= col(b, "x1"))
            & (col(a, "x1") + shift >= col(b, "x0"))
        )
    return x & y


def _reached(
    boxes: "DataFrame", reach_cells: "DataFrame", keep: list[str]
) -> "DataFrame":
    """``keep`` and the tile, for every tile whose reach a row's box overlaps."""
    return (
        boxes.alias("a")
        .join(reach_cells.alias("b"), on="cell")
        .where(_overlaps("a", "b"))
        .select(
            *(F.col(f"a.{c}").alias(c) for c in keep), F.col(f"b.{_TILE}").alias(_TILE)
        )
        .dropDuplicates([*keep, _TILE])
    )


def _plan(
    scored: "DataFrame", tile_m: float, halo_m: float
) -> tuple["DataFrame", "DataFrame"]:
    """(``id``, tile, owner) for every tile each road goes to, and the reaches' cells.

    As ``tiles._plan``: a tile's reach is the box around its roads and their candidate
    segments, widened by ``halo_m``; a road goes to its own tile and every reach it touches.
    """
    roads = _measure(scored, "id", "geometry", tile_m)
    segments = _measure(scored, "base_id", "base_geometry", tile_m).drop(_OWNER)
    candidates = (
        scored.select("id", "base_id").where(F.col("base_id").isNotNull()).distinct()
    )
    segment_boxes = (
        candidates.join(roads.select("id", _OWNER), on="id")
        .join(segments.withColumnRenamed("id", "base_id"), on="base_id")
        .select(F.col(_OWNER).alias(_TILE), *_BOX)
    )
    road_boxes = roads.select(F.col(_OWNER).alias(_TILE), *_BOX)
    schema = StructType([StructField(_TILE, LongType()), *_BOX_FIELDS])

    def near_tile(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        for batch in batches:
            box = _near_tile(
                batch[_TILE].to_numpy(), batch[list(_BOX)].to_numpy(float), tile_m
            )
            yield batch.assign(**{c: box[:, i] for i, c in enumerate(_BOX)})

    boxes = (
        _map_in_pandas(
            road_boxes.unionByName(segment_boxes), near_tile, schema, small=(_TILE,)
        )
        .groupBy(_TILE)
        .agg(
            F.min("x0").alias("x0"),
            F.min("y0").alias("y0"),
            F.max("x1").alias("x1"),
            F.max("y1").alias("y1"),
        )
    )

    def widen(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        import pandas as pd

        for batch in batches:
            box = _halo_box(batch[list(_BOX)].to_numpy(dtype=float), halo_m)
            frame = pd.DataFrame(box, columns=list(_BOX))
            frame.insert(0, _TILE, batch[_TILE].to_numpy())
            yield frame

    reach_cells = _with_cells(
        _map_in_pandas(boxes, widen, schema, small=(_TILE,)), tile_m
    )
    reached = _reached(_with_cells(roads, tile_m), reach_cells, ["id"])
    own = roads.select("id", F.col(_OWNER).alias(_TILE))
    tiles = reached.unionByName(own).distinct()
    return tiles.join(roads.select("id", _OWNER), on="id"), reach_cells


def _boxes(table: "DataFrame", tile_m: float) -> "DataFrame":
    """``table`` with the box (``x0`` ... ``y1``) of each row's ``geometry`` (WKB)."""
    from .links import _read_wkb

    schema = StructType([*table.schema.fields, *_BOX_FIELDS])

    def measure(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        import pandas as pd

        for batch in batches:
            bounds = _assign(_read_wkb(batch["geometry"], None), tile_m, 0.0)[3]
            box = pd.DataFrame(bounds, columns=list(_BOX), index=batch.index)
            yield _plain(pd.concat([batch, box], axis=1))

    return _map_in_pandas(table, measure, schema)


def _place_table(
    name: str,
    table: "DataFrame",
    named: "DataFrame | None",
    tile_m: float,
    reach_cells: "DataFrame",
) -> "DataFrame":
    """A network or junction table, once per tile it goes to, its columns renamed.

    A row goes to every tile whose reach its geometry touches, and to every tile whose
    pairs name its id (``named``).
    """
    table = _as_wkb(table).select(*_columns_of(name, table))
    placed = _reached(
        _with_cells(_boxes(table, tile_m), tile_m), reach_cells, table.columns
    )
    if named is not None:
        placed = placed.unionByName(table.join(named, on="id")).dropDuplicates(
            [*table.columns, _TILE]
        )
    return placed.select(
        *(F.col(c).alias(f"__{name}__{c}") for c in table.columns),
        _TILE,
        F.lit(name).alias(_KIND),
    )


# "two_phase" ignores max_iter in GraphFrames 0.11. It is passed anyway, because
# graphframes-py 0.11's default is written ``2 ^ 31 - 2``, which Python reads as 31.
_MAX_ROUNDS = 2**31 - 2
# Tests only: set to 1 to find the components without GraphFrames, as on Sedona 1.7.
_FORCE_FALLBACK = "CROSSWALK_ENGINE_TEST_GROUPING_FALLBACK"
# The parameters of graphframes-py 0.11's connectedComponents this module passes.
_GRAPHFRAMES_PARAMETERS = {"algorithm", "use_local_checkpoints", "max_iter"}


def _context(session: "SparkSession"):
    """The session's SparkContext, or None with Spark Connect, which has none."""
    try:
        return session.sparkContext
    except (AttributeError, NotImplementedError):  # Connect: PySparkNotImplementedError
        return None


def _checkpoint_dir(session: "SparkSession", checkpoint_dir: str | None) -> str | None:
    """The directory to checkpoint in, or None for local checkpoints.

    With classic PySpark the directory is made the Spark context's, where GraphFrames and
    ``DataFrame.checkpoint`` look. With Spark Connect, the server's ``spark.checkpoint.dir``
    is used: a session can't change it, so ``checkpoint_dir`` must be that directory.
    """
    context = _context(session)
    if context is None and checkpoint_dir:
        server = session.conf.get("spark.checkpoint.dir", None)
        if checkpoint_dir != server:
            raise ValueError(
                "pick_links_by_tile: with Spark Connect, checkpoint_dir can't be set per "
                f"session (the server's spark.checkpoint.dir is {server!r}). Set "
                "spark.checkpoint.dir on the cluster and leave checkpoint_dir out."
            )
    found = checkpoint_dir
    if not found and context is not None:
        found = context.getCheckpointDir()
    if not found:
        found = session.conf.get("spark.checkpoint.dir", None)
    if not found:
        _LOG.warning(
            "pick_links_by_tile: no checkpoint directory (checkpoint_dir, the Spark context's "
            "or spark.checkpoint.dir), so checkpoints are local and a lost executor fails the job"
        )
        return None
    if context is not None and (checkpoint_dir or not context.getCheckpointDir()):
        context.setCheckpointDir(found)
    return found


def _check_spark_connect(session: "SparkSession") -> None:
    """Spark Connect checkpoints DataFrames from Spark 4.0 on; refuse an older server."""
    if _context(session) is not None:
        return
    major = int(session.version.split(".")[0])
    if major < 4:
        raise ValueError(
            f"pick_links_by_tile needs Spark 4.0 or later with Spark Connect (this is "
            f"{session.version}): Spark Connect can't checkpoint before 4.0. Use classic "
            "PySpark or a newer server."
        )


def _why_not_graphframes(session: "SparkSession") -> str | None:
    """Why GraphFrames 0.11 can't find the components here, or None if it can.

    Checked before any work: the Python module's API, and with classic PySpark the JVM's
    classes. Sedona 1.7 and 1.8's jars carry an older GraphFrames (1.8.1's is 0.10), and
    1.7's puts its Python module ahead of graphframes-py.
    """
    import inspect
    import os

    if os.environ.get(_FORCE_FALLBACK) == "1":
        return f"{_FORCE_FALLBACK} is set (tests only)"
    try:
        from graphframes import GraphFrame
    except ImportError:
        return "graphframes-py isn't installed"
    parameters = inspect.signature(GraphFrame.connectedComponents).parameters
    if not parameters.keys() >= _GRAPHFRAMES_PARAMETERS:
        return "the graphframes Python module is older than 0.11 (Sedona 1.7's jar has one)"
    if _context(session) is None:
        return None  # Spark Connect: GraphFrames' server plugin is the only way
    from ._spark_fallback import jvm_has_graphframes

    if not jvm_has_graphframes(session):
        return "the JVM has no GraphFrames 0.11 (Sedona 1.9's jar bundles it; 1.7 and 1.8's don't)"
    return None


def _materialize(frame: "DataFrame", reliable: bool) -> "DataFrame":
    """``frame`` computed once: checkpointed reliably, or locally on the executors."""
    return frame.checkpoint() if reliable else frame.localCheckpoint()


def _graphframes_labels(edges: "DataFrame", reliable: bool) -> "DataFrame":
    """(``vertex``, ``label``): each vertex with the smallest vertex of its component.

    GraphFrames gets numbers for the vertices, not their names: with names it numbers them
    itself, in one partition, and keeps that table cached after the call.
    """
    from graphframes import GraphFrame

    names = (
        edges.select(F.col("src").alias("vertex"))
        .union(edges.select(F.col("dst").alias("vertex")))
        .distinct()
        .withColumn("id", F.monotonically_increasing_id())
    )
    names = _materialize(names, reliable)  # the numbers must not change between uses
    numbered = (
        edges.join(
            names.select(F.col("vertex").alias("src"), F.col("id").alias("a")), "src"
        )
        .join(names.select(F.col("vertex").alias("dst"), F.col("id").alias("b")), "dst")
        .select(F.col("a").alias("src"), F.col("b").alias("dst"))
    )
    found = GraphFrame(names.select("id"), numbered).connectedComponents(
        algorithm="two_phase", use_local_checkpoints=not reliable, max_iter=_MAX_ROUNDS
    )
    try:
        named = found.join(names, on="id").select("vertex", "component")
        smallest = named.groupBy("component").agg(F.min("vertex").alias("label"))
        label = named.join(smallest, on="component").select("vertex", "label")
        label = _materialize(label, reliable)
    except Exception as error:
        # Releasing GraphFrames' result can fail the same way (no plugin); this error is
        # the one to report.
        with contextlib.suppress(Exception):
            found.unpersist()
        if "No handler found for extension" not in str(error):
            raise
        raise RuntimeError(
            "pick_links_by_tile: this Spark Connect server has no GraphFrames plugin. "
            "Load GraphFrames' Spark Connect plugin (graphframes-connect) on the server."
        ) from error
    found.unpersist()  # GraphFrames caches its result; the labels no longer need it
    return label


def _number_in_order(frame: "DataFrame", column: str, reliable: bool) -> "DataFrame":
    """``frame`` with ``component``: 0, 1, 2... in the order of ``column``'s (unique) values.

    Numbered across tasks, not in one: the rows are split into ranges of ``column``, each
    range is numbered in its own task, and each range starts after the rows of the ranges
    before it.
    """
    ranged = (
        _materialize(  # the split must not change between the counts and the numbers
            frame.repartitionByRange(column).withColumn(
                "_range", F.spark_partition_id()
            ),
            reliable,
        )
    )
    offsets, start = [], 0
    for row in sorted(ranged.groupBy("_range").count().collect()):
        offsets.append((row["_range"], start))
        start += row["count"]
    offset = frame.sparkSession.createDataFrame(offsets, "_range int, _offset long")
    within = F.row_number().over(Window.partitionBy("_range").orderBy(column)) - 1
    return (
        ranged.join(F.broadcast(offset), on="_range")
        .withColumn("component", (F.col("_offset") + within).cast("long"))
        .drop("_range", "_offset")
    )


def _check_line_workload(
    scored: "DataFrame", min_probability: float, limit: int | None
) -> None:
    """Refuse a road or segment with more than ``limit`` pairs at or above the floor.

    This runs before any tile screens them: rules 3 and 4 compare a line's candidates pair
    by pair, and 10,000 on one line would make some 50 million comparisons before the check
    on the candidates (``_check_component_sizes``) ran. Screening only drops pairs, so this
    count is at least the candidates'.
    """
    if limit is None:
        return
    # Spark orders NaN above every number; an unscored pair is never above the floor.
    probability = F.col("probability")
    above = scored.where(
        ~F.isnan(probability) & (probability >= F.lit(float(min_probability)))
    )
    above = above.where(F.col("id").isNotNull() & F.col("base_id").isNotNull())
    above = above.select("id", "base_id").distinct()
    for column, kind in (("id", "road"), ("base_id", "segment")):
        biggest = (
            above.groupBy(column).count().orderBy(F.desc("count")).limit(1).collect()
        )
        if biggest and biggest[0]["count"] > limit:
            raise ValueError(
                f"{kind} {biggest[0][column]!r} has {biggest[0]['count']:,} pairs at or above "
                f"min_probability, more than max_line_candidates ({limit:,}). The candidates "
                "of one line are compared pair by pair: give the workers more time and raise "
                "the limit, or pass None to skip this check"
            )


def _check_component_size(labelled: "DataFrame", limit: int | None) -> None:
    """Refuse a component of more than ``limit`` candidates before any task holds it.

    (Each line's pairs were checked before screening, ``_check_line_workload``.)
    """
    if limit is None:
        return
    biggest = (
        labelled.groupBy(_LABEL).count().orderBy(F.desc("count")).limit(1).collect()
    )
    if not biggest or biggest[0]["count"] <= limit:
        return
    count, key = biggest[0]["count"], biggest[0][_LABEL]
    raise ValueError(
        f"one connected component of candidates (road {str(key)[1:]!r} is in it) holds "
        f"{count:,} candidates, more than max_component_candidates ({limit:,}). One task "
        "decides each connected component, in one Python worker: give the workers more "
        "memory and time and raise the limit, or pass None to skip this check"
    )


def _decide_tasks(session: "SparkSession") -> int | None:
    """How many tasks decide the components: ``spark.sql.shuffle.partitions``, if a number.

    A number of partitions given to ``repartition`` is kept: adaptive execution would
    otherwise merge the small input of this stage into as few tasks as there are cores, or
    fewer (6 on the Netherlands, at 64 MB each). None (``auto``, say) leaves it to Spark.
    """
    value = session.conf.get("spark.sql.shuffle.partitions", None)
    try:
        tasks = int(value)
    except (TypeError, ValueError):
        return None
    return tasks if tasks > 0 else None


def _by_component(labelled: "DataFrame", tasks: int | None) -> "DataFrame":
    """``labelled`` split among ``tasks`` by component, each task's rows in label order."""
    spread = (
        labelled.repartition(_LABEL)
        if tasks is None
        else labelled.repartition(tasks, _LABEL)
    )
    return spread.sortWithinPartitions(_LABEL)


def _whole_components(
    batches: Iterator["pd.DataFrame"], label: str, rows: int
) -> Iterator["pd.DataFrame"]:
    """``batches``, sorted by ``label``, regathered into frames of whole components.

    Each frame holds at least ``rows`` rows, except the last, and every row of a label is
    in one frame: so ``links.decide_links`` decides each frame in one call, as one call over
    every candidate would (its docstring). Rows out of label order are a RuntimeError, not
    a component split in two.
    """
    import numpy as np
    import pandas as pd

    held: list[pd.DataFrame] = []
    count, last = 0, None
    for batch in batches:
        if not len(batch):
            continue
        labels = batch[label].to_numpy(dtype=object)
        if (last is not None and labels[0] < last) or (labels[1:] < labels[:-1]).any():
            raise RuntimeError(
                "pick_links_by_tile: a task's candidates came out of component order, "
                "so a component could be split between two decisions"
            )
        held.append(batch)
        count, last = count + len(batch), labels[-1]
        if count < rows:
            continue
        frame = pd.concat(held, ignore_index=True)
        # The last component may go on in the next batch: hold it back, and the rest
        # too until they are enough.
        cut = int(
            np.searchsorted(frame[label].to_numpy(dtype=object), last, side="left")
        )
        if cut < rows:
            held = [frame]
            continue
        yield frame.iloc[:cut].reset_index(drop=True)
        held = [frame.iloc[cut:].reset_index(drop=True)]
        count = len(held[0])
    if held:
        yield pd.concat(held, ignore_index=True)


def _decide(
    screened: "DataFrame",
    scored_schema: StructType,
    min_probability: float,
    keep_dropped: bool,
    checkpoint_dir: str | None,
    max_component_candidates: int | None,
    milp_time_limit_s: float | None = MILP_TIME_LIMIT_S,
) -> "DataFrame":
    """Rules 4 to 6 over the tiles' candidates, then the groups and their numbers.

    The candidates are split by the connected components of roads and segments that they
    join, found by GraphFrames or without it by the engine's own loop (``_spark_fallback``).
    Rules 4 to 6 only compare candidates that share a road or a segment, so any set of whole
    components is decided by ``links.decide_links`` as one call over the whole area would
    decide it, and their links' groups lie within them. Each component goes to one of
    ``_decide_tasks`` tasks, and a task decides its components in label order, at least
    ``_DECIDE_BATCH_ROWS`` candidates to a call (``_whole_components``): one call a
    component cost about 5 ms each, most of the link stage on the Netherlands. The groups
    are numbered in the order of their smallest road id, as text.
    """
    session = screened.sparkSession
    _check_spark_connect(session)
    reliable = _checkpoint_dir(session, checkpoint_dir) is not None
    why_not = _why_not_graphframes(session)
    if why_not is not None and _context(session) is None:
        raise ValueError(
            f"pick_links_by_tile needs GraphFrames with Spark Connect: {why_not}"
        )
    # Computed once: the edges, the candidates and the dropped rows all read it.
    screened = _materialize(screened, reliable)
    is_candidate = F.col("drop_reason").isNull()
    candidates = screened.where(is_candidate)
    road, segment = F.col("id").cast("string"), F.col("base_id").cast("string")
    edges = candidates.select(
        F.concat(F.lit("r"), road).alias("src"),
        F.concat(F.lit("s"), segment).alias("dst"),
    ).distinct()
    if why_not is None:
        label = _graphframes_labels(edges, reliable)
    else:
        from ._spark_fallback import labels

        _LOG.warning(
            "pick_links_by_tile: finding the components without GraphFrames, as %s. The same "
            "components, by a slower loop that needs classic PySpark; Sedona 1.9's jars and "
            "graphframes-py 0.11 give GraphFrames.",
            why_not,
        )
        label = labels(edges)
    label = label.select(F.col("vertex").alias(_VERTEX), F.col("label").alias(_LABEL))
    labelled = candidates.withColumn(_VERTEX, F.concat(F.lit("r"), road)).join(
        label, on=_VERTEX
    )
    _check_component_size(labelled, max_component_candidates)

    # A task gets what rules 4 to 6 read, not the candidates' other columns (geometries
    # among them); its answers are joined back by pair, which is one candidate.
    columns = scored_schema.fieldNames()
    read = [
        "id",
        "base_id",
        *(["oneway"] if "oneway" in columns else []),
        "drop_reason",
    ]
    decided_schema = StructType(
        [scored_schema["id"], scored_schema["base_id"]]
        + [
            StructField("drop_reason", StringType()),
            StructField("group", StringType()),
            StructField(_GROUP_LABEL, StringType()),
        ]
    )
    batch_rows = _DECIDE_BATCH_ROWS

    def decide(batches: Iterator["pd.DataFrame"]) -> Iterator["pd.DataFrame"]:
        for frame in _whole_components(batches, _LABEL, batch_rows):
            every = decide_links(
                frame[[*read, *MEASURED_COLUMNS]],
                min_probability,
                keep_dropped=True,
                milp_time_limit_s=milp_time_limit_s,
            )
            # Each group's label: its smallest road id, as text, as numbering wants it.
            # ``component`` tells this call's groups apart; each lies within a component.
            linked = every["drop_reason"].isna()
            roads = "r" + every["id"].astype(str)
            every[_GROUP_LABEL] = (
                roads[linked].groupby(every["component"][linked]).transform("min")
            )
            yield _plain(every.reindex(columns=decided_schema.fieldNames()))

    arranged = _by_component(
        labelled.select(*read, *MEASURED_COLUMNS, _LABEL), _decide_tasks(session)
    )
    decided = _materialize(_map_in_pandas(arranged, decide, decided_schema), reliable)
    groups = (
        decided.where(F.col("group").isNotNull())
        .select(_GROUP_LABEL, "group")
        .distinct()
    )
    numbered = _number_in_order(groups, _GROUP_LABEL, reliable).select(
        _GROUP_LABEL, "component"
    )
    output = [*columns, "group", "component", "drop_reason"]
    decided = (
        candidates.drop("group", "component", "drop_reason", *MEASURED_COLUMNS)
        .join(decided, on=["id", "base_id"])
        .join(numbered, on=_GROUP_LABEL, how="left")
        .select(*output)
    )
    dropped = screened.where(~is_candidate).select(
        *columns,
        F.lit(None).cast("string").alias("group"),
        F.lit(None).cast("long").alias("component"),
        "drop_reason",
    )
    result = decided.unionByName(dropped)
    return (
        result
        if keep_dropped
        else result.where(F.col("drop_reason").isNull()).drop("drop_reason")
    )
