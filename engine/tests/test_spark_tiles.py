"""The engine's Spark functions: pass-through columns, provenance, whole-segment tags, and
link picking by tile, against the same functions called directly."""

import contextlib
import functools
import logging
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import (
    AREAS,
    SPARK,
    antimeridian_pairs,
    bowed_chord_pairs,
    carriageways_2_m_apart_pairs,
    chained_short_piece_pairs,
    class_beyond_the_pairs,
    class_in_a_row_without_a_line_pairs,
    create_roads,
    derived_junctions,
    example_pairs,
    five_metre_overlap_pairs,
    foot_cycle_area,
    junction_beyond_the_pairs_pairs,
    long_road_pairs,
    make_grid_pairs,
    make_pairs,
    metric_line,
    missing_road_in_another_tile,
    opposite_meridian_pairs,
    own_class_cases,
    random_area,
    segment_in_two_zones_pairs,
    tied_area,
    with_a_broken_line,
    without_ids_cases,
)
from test_decide_components import sidewalk_network_area

from crosswalk_engine.links import pick_links
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import score_pairs

pytest.importorskip(
    "pyspark", reason="pyspark not installed (the engine's spark extra)"
)
pytest.importorskip(
    "sedona", reason="apache-sedona not installed (the engine's spark extra)"
)
pytestmark = SPARK

spark_functions = pytest.importorskip("crosswalk_engine.spark")

PAIR_SCHEMA = (
    "id string, base_id string, geometry binary, base_geometry binary, probability double, "
    "start double, end double, base_start double, base_end double, class string, "
    "base_class string, oneway string, base_oneway string"
)


def _python(value):
    """``value`` as Spark takes it: None for a missing value (pandas 3 stores a missing
    string as NaN, which Spark would keep as the text 'NaN'), plain Python for numpy's
    scalars, and a bytearray for WKB."""
    if (
        value is None
        or value is pd.NA
        or (isinstance(value, float) and np.isnan(value))
    ):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    return bytearray(value) if isinstance(value, bytes) else value


def _to_spark(session, pairs, schema=PAIR_SCHEMA):
    names = [part.split()[0] for part in schema.split(", ")]
    rows = [
        {k: _python(v) for k, v in record.items()}
        for record in pairs.reindex(columns=names).to_dict("records")
    ]
    return session.createDataFrame(rows, schema).repartition(3)


def _table_to_spark(session, frame, id_kind="string"):
    """A network or junction table in Spark, with null ids where ``frame`` has none."""
    columns = [c for c in ("id", "geometry", "class", "subtype") if c in frame]
    kinds = {"id": id_kind, "geometry": "binary"}
    rows = [
        tuple(_python(v) for v in r) for r in frame[columns].itertuples(index=False)
    ]
    table = session.createDataFrame(
        rows, ", ".join(f"{c} {kinds.get(c, 'string')}" for c in columns)
    )
    if "id" in frame:
        assert table.filter(table["id"].isNull()).count() == int(
            frame["id"].isna().sum()
        )
    return table


def _same_links(spark_rows, expected, keep_dropped=False):
    """Same rows, groups and drop reasons; components number the same groups."""
    actual = pd.DataFrame([row.asDict() for row in spark_rows])
    key = ["id", "base_id"]
    actual = actual.sort_values(key).reset_index(drop=True)
    expected = expected.sort_values(key).reset_index(drop=True)

    def plain(values):
        return [None if pd.isna(v) else v for v in values]

    keys = [
        [plain(row) for row in frame[key].values.tolist()]
        for frame in (actual, expected)
    ]
    assert keys[0] == keys[1]  # a missing id is null in Spark, None or NaN in pandas
    assert plain(actual["group"]) == plain(expected["group"])
    linked = actual["group"].notna()
    pairs = set(zip(actual["component"][linked], actual["group"][linked], strict=True))
    assert (
        len(pairs)
        == actual["group"][linked].nunique()
        == actual["component"][linked].nunique()
    )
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


def test_a_chain_of_rules_past_the_halo_by_tile(sedona):
    """From the external review: A's tile kept AS, which one call drops, because the rule-6
    chain through B reached C, beyond the tile's call. Spark decides rules 4 to 6 per
    connected component of candidates, over every tile."""
    pairs = chained_short_piece_pairs()
    table = _to_spark(sedona, pairs)
    for keep_dropped in (False, True):
        picked = spark_functions.pick_links_by_tile(
            table, 0.5, keep_dropped=keep_dropped
        )
        expected = pick_links(pairs, 0.5, keep_dropped=keep_dropped)
        rows = picked.collect()
        _same_links(rows, expected, keep_dropped)
    reasons = {(r["id"], r["base_id"]): r["drop_reason"] for r in rows}
    assert reasons["A", "S"] == "short_piece"


@pytest.mark.parametrize(
    "case",
    [
        junction_beyond_the_pairs_pairs,
        segment_in_two_zones_pairs,
        five_metre_overlap_pairs,
    ],
    ids=["rule 2", "rule 6", "rule 1"],
)
def test_the_review_of_573s_cases_by_tile(sedona, case):
    """A segment junction made by another tile's segment, a segment measured in two UTM
    zones, and a 5 m overlap at a zone's edge: one call's answers by tile too."""
    pairs = case()
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, keep_dropped=True
    )
    _same_links(picked.collect(), pick_links(pairs, 0.5, keep_dropped=True), True)


def test_classes_are_resolved_over_every_tile_by_tile(sedona):
    """From the review of d08e9f36: A's tile got T's line from the segments table but not
    its class, and a class given only in a row without a line was lost by the pandas tiles
    but not by Spark's. Both resolve each network row's class over every pair first."""
    pairs, segments = class_beyond_the_pairs()
    table = sedona.createDataFrame(
        [{"id": i, "geometry": bytearray(g)} for i, g in segments.to_numpy()],
        "id string, geometry binary",
    )
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, segments=table, keep_dropped=True
    )
    expected = pick_links(pairs, 0.5, segments=segments, keep_dropped=True)
    _same_links(picked.collect(), expected, True)
    pairs = class_in_a_row_without_a_line_pairs()
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, keep_dropped=True
    )
    _same_links(picked.collect(), pick_links(pairs, 0.5, keep_dropped=True), True)
    pairs, _ = class_beyond_the_pairs()
    clash = pd.concat(
        [pairs, pairs.iloc[[3]].assign(base_class="primary", probability=0.2)]
    )
    with pytest.raises(ValueError, match="id 'T' has the classes footway, primary"):
        spark_functions.pick_links_by_tile(
            _to_spark(sedona, clash), 0.5, segments=table
        )


def test_the_review_of_d08e9f36s_geometry_cases_by_tile(sedona):
    """A chord that bows 607 m out of its box in degrees, and carriageways measured in a
    zone their road isn't in: one call's answers by tile too."""
    pairs, segments = bowed_chord_pairs()
    table = sedona.createDataFrame(
        [{"id": i, "geometry": bytearray(g)} for i, g in segments.to_numpy()],
        "id string, geometry binary",
    )
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, segments=table, keep_dropped=True
    )
    expected = pick_links(pairs, 0.5, segments=segments, keep_dropped=True)
    assert expected["drop_reason"].iloc[0] == "shifted_junction"
    _same_links(picked.collect(), expected, True)
    pairs = carriageways_2_m_apart_pairs()
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, keep_dropped=True
    )
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    assert expected["drop_reason"].tolist() == [None, None, "below_floor"]
    _same_links(picked.collect(), expected, True)


@pytest.mark.parametrize("column, line_id", [("geometry", "A"), ("base_geometry", "S")])
def test_a_line_with_a_nan_coordinate_is_never_a_link_by_tile(sedona, column, line_id):
    """From the review of f28bc926: a NaN coordinate failed the job in a worker. Such a
    line's pairs read ``no_probability`` without a probability, ``unusable`` with one."""
    for probability in (np.nan, 0.9):
        pairs = with_a_broken_line(
            junction_beyond_the_pairs_pairs(), column, line_id, probability
        )
        picked = spark_functions.pick_links_by_tile(
            _to_spark(sedona, pairs), 0.5, keep_dropped=True
        )
        _same_links(picked.collect(), pick_links(pairs, 0.5, keep_dropped=True), True)


def test_the_review_of_f28bc926s_cases_by_tile(sedona):
    """A line opposite a zone's central meridian stays out of the zone, and a line without an
    id still makes its junction, with its own class: one call's answers by tile too."""
    expected = pick_links(opposite_meridian_pairs(), 0.5, keep_dropped=True)
    assert expected["drop_reason"].iloc[0] is None
    table = _to_spark(sedona, opposite_meridian_pairs())
    picked = spark_functions.pick_links_by_tile(table, 0.5, keep_dropped=True)
    _same_links(picked.collect(), expected, True)
    for pairs, tables, reasons in without_ids_cases() + own_class_cases():
        expected = pick_links(pairs, 0.5, keep_dropped=True, **tables)
        assert expected["drop_reason"].tolist() == reasons
        given = {name: _table_to_spark(sedona, t) for name, t in tables.items()}
        for sizes in ({}, {"tile_m": 100.0, "halo_m": 103.0}):
            picked = spark_functions.pick_links_by_tile(
                _to_spark(sedona, pairs), 0.5, keep_dropped=True, **given, **sizes
            )
            _same_links(picked.collect(), expected, True)


def test_unscored_pairs_are_not_counted_above_the_floor(sedona):
    """From the review of f28bc926: Spark orders NaN above every number, so 1,001 unscored
    pairs of one road were counted above the floor, and the line check refused them."""
    road = metric_line((0, 0), (100, 0))
    segments = {f"S{n:04d}": metric_line((0, 0.5), (100, 0.5)) for n in range(1_001)}
    rows = [("R", name, np.nan, 0.0, 1.0, 0.0, 1.0) for name in segments]
    pairs = make_pairs(rows, {"R": road}, segments)
    from pyspark.sql import functions as F

    unscored = F.when(F.col("id").isNotNull(), F.lit(float("nan")))
    table = _to_spark(sedona, pairs).withColumn("probability", unscored)
    picked = spark_functions.pick_links_by_tile(table, 0.5, keep_dropped=True).collect()
    assert {r["drop_reason"] for r in picked} == {"no_probability"}


def same_random_area_outcome(session, seed, area=random_area):
    """``test_differential``'s check through Spark: the rows of one ``pick_links`` call,
    with their groups and drop reasons (components numbering the same groups), or an error
    that says what its error says. ``area`` makes the area (``helpers.random_area`` or
    ``helpers.tied_area``, or ``helpers.foot_cycle_area``, whose tables name a network
    kind too)."""
    pairs, floor, tile_m, halo_m, tables = area(seed)
    tables = dict(tables)
    kind = (
        {"network_kind": tables.pop("network_kind")} if "network_kind" in tables else {}
    )
    try:
        expected = pick_links(pairs, floor, keep_dropped=True, **tables, **kind)
    except ValueError as error:
        expected = error
    schema = PAIR_SCHEMA
    big = any(isinstance(i, int) for i in [*pairs["id"], *pairs["base_id"]])
    if big:
        schema = PAIR_SCHEMA.replace(
            "id string, base_id string", "id long, base_id long"
        )
    for column, type_ in (
        ("base_subtype", "string"),
        ("physical_conflict", "boolean"),
    ):
        if column in pairs:
            schema += f", {column} {type_}"
    # These small Python fixtures feed several Spark actions per area. Materialize
    # them once, after repartitioning, so each action needn't rebuild the rows.
    table = _to_spark(session, pairs, schema).localCheckpoint()
    id_kind = "long" if big else "string"
    given = {
        name: _table_to_spark(session, frame, id_kind).localCheckpoint()
        for name, frame in tables.items()
    }
    try:
        rows = spark_functions.pick_links_by_tile(
            table,
            floor,
            tile_m=tile_m,
            halo_m=halo_m,
            keep_dropped=True,
            **given,
            **kind,
        ).collect()
    except Exception as error:  # noqa: BLE001 - Spark wraps the workers' errors
        assert isinstance(expected, Exception), error
        assert str(expected) in str(error)
        return
    assert not isinstance(expected, Exception), expected

    def plain(value):
        return None if value is None or value is pd.NA or value != value else value  # noqa: PLR0124 - NaN

    def key(row):
        return tuple(repr(plain(row[c])) for c in (*_ROW_KEY, "drop_reason", "group"))

    actual = sorted(key(row) for row in rows)
    assert actual == sorted(key(row) for _, row in expected.iterrows())
    linked = [(r["group"], r["component"]) for r in rows if r["group"] is not None]
    assert (
        len(set(linked)) == len({g for g, _ in linked}) == len({c for _, c in linked})
    )


_ROW_KEY = ("id", "base_id", "probability", "start", "end", "base_start", "base_end")


@pytest.mark.parametrize("seed", [4, 29, 32])
def test_a_random_area_comes_out_the_same_by_tile(sedona, seed):
    """A few of ``test_differential``'s random areas, by Spark: with network tables (4),
    junction tables and huge ids (29, 32), rail, physical conflicts, lines without ids and
    rule 2's junction cases."""
    same_random_area_outcome(sedona, seed)


@pytest.mark.parametrize("seed", [4, 20, 70])
def test_a_random_area_with_foot_and_cycle_ways_comes_out_the_same_by_tile(
    sedona, seed
):
    """A few of ``test_differential``'s areas with foot and cycle ways and a network kind
    (rule 3b), by Spark: sidewalk inventories with road and segment tables (4) and with
    huge ids (20), and a network of roads with huge ids and a segments table (70)."""
    same_random_area_outcome(sedona, seed, foot_cycle_area)


@pytest.mark.parametrize("seed", [12, 13, 32])
def test_a_random_area_with_ties_comes_out_the_same_by_tile(sedona, seed):
    """A few of ``test_differential``'s areas with rule 5's exact and near ties, by Spark:
    huge ids (12, 32), a roads table (13) and a junction table (32), each with ties that
    rounding in the lengths decided before RULE_5_TIE_TOLERANCE."""
    same_random_area_outcome(sedona, seed, tied_area)


def test_an_oversized_component_is_refused(sedona, grid_pairs):
    """One task decides each connected component of candidates: a larger one than
    max_component_candidates is refused before any task holds it."""
    table = _to_spark(sedona, grid_pairs)
    with pytest.raises(
        ValueError, match="one connected component of candidates .* holds 17 candidates"
    ):
        spark_functions.pick_links_by_tile(table, 0.5, max_component_candidates=3)
    with pytest.raises(
        ValueError, match="above min_probability, more than max_line_candidates"
    ):
        spark_functions.pick_links_by_tile(table, 0.5, max_line_candidates=1)
    picked = spark_functions.pick_links_by_tile(
        table, 0.5, max_component_candidates=None, max_line_candidates=None
    )
    _same_links(picked.collect(), pick_links(grid_pairs, 0.5), False)
    with pytest.raises(ValueError, match="halo_m must be at least"):
        spark_functions.pick_links_by_tile(table, 0.5, halo_m=100.0)


def test_a_pile_up_on_one_line_is_refused_before_screening(sedona, monkeypatch):
    """From the review of d08e9f36: the line check ran on the screened candidates, after
    rule 3 had compared 10,000 coincident candidates pair by pair. It runs on the pairs
    above the floor now, before any tile screens them."""
    road = metric_line((0, 0), (100, 0))
    segments = {f"S{n:04d}": metric_line((0, 0.5), (100, 0.5)) for n in range(1_001)}
    rows = [("R", name, 0.9, 0.0, 1.0, 0.0, 1.0) for name in segments]
    pairs = make_pairs(rows, {"R": road}, segments)
    table = _to_spark(sedona, pairs)
    monkeypatch.setattr(
        spark_functions, "screen_in_tile", lambda *a, **k: pytest.fail("screened")
    )
    with pytest.raises(
        ValueError, match="road 'R' has 1,001 pairs at or above min_probability"
    ):
        spark_functions.pick_links_by_tile(table, 0.5)


def test_rule_5_fails_past_its_time_limit_by_tile(sedona):
    table = _to_spark(sedona, example_pairs(AREAS[0]))
    floor = AREAS[0]["min_probability"]
    with pytest.raises(Exception, match="rule 5 took longer than milp_time_limit_s"):
        spark_functions.pick_links_by_tile(
            table, floor, milp_time_limit_s=1e-9
        ).collect()


def test_working_columns_are_refused(sedona):
    table = _to_spark(sedona, example_pairs(AREAS[0]))
    for name in ("__crosswalk_label", "__crosswalk_road_start"):
        with pytest.raises(ValueError, match=f"columns this function uses: {name}"):
            spark_functions.pick_links_by_tile(table.selectExpr("*", f"1 AS {name}"))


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
        expected = pick_links(
            pairs, 0.5, keep_dropped=True, allow_physical_conflict=allow
        )
        assert (expected["drop_reason"] == "physical_conflict").sum() == (
            0 if allow else 2
        )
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
            picked.collect(),
            pick_links(pairs, 0.5, keep_dropped=keep_dropped),
            keep_dropped,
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
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, keep_dropped=True
    )
    _same_links(
        picked.collect(), pick_links(pairs, 0.5, keep_dropped=True), keep_dropped=True
    )


def test_networks_and_junctions_by_tile(sedona, grid_pairs):
    roads = grid_pairs[["id", "geometry"]].drop_duplicates("id")
    segments = grid_pairs[["base_id", "base_geometry", "base_class"]].drop_duplicates(
        "base_id"
    )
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
        rows = [
            {"id": i, "geometry": bytearray(g)}
            for i, g in zip(frame["id"], frame["geometry"], strict=True)
        ]
        return sedona.createDataFrame(rows, "id string, geometry binary")

    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs),
        0.5,
        roads=table(roads),
        segments=table(segments),
        keep_dropped=True,
    )
    _same_links(picked.collect(), expected, keep_dropped=True)


def test_network_ids_are_made_like_the_pairs_ids(sedona):
    """From the external review: find_nearby_pairs makes ids strings, but a network table
    kept its own type, so "42" never found 42 and every pair was ``unusable``."""
    pairs = make_grid_pairs()
    codes = {i: n for n, i in enumerate(sorted(set(pairs["id"])), start=100)}
    pairs["id"] = pairs["id"].map(lambda i: str(codes[i]))
    roads = pairs[["id", "geometry"]].drop_duplicates("id")
    expected = pick_links(pairs, 0.5, roads=roads, keep_dropped=True)
    assert expected["drop_reason"].isna().any()

    def table(schema, cast=lambda i: i):
        rows = [{"id": cast(i), "geometry": bytearray(g)} for i, g in roads.to_numpy()]
        return sedona.createDataFrame(rows, schema)

    scored = _to_spark(sedona, pairs)
    for schema in ("id long", "id int"):
        picked = spark_functions.pick_links_by_tile(
            scored,
            0.5,
            roads=table(f"{schema}, geometry binary", int),
            keep_dropped=True,
        )
        _same_links(picked.collect(), expected, keep_dropped=True)
    # Ids that aren't strings must have one type, or be integers.
    numeric = scored.withColumn("id", scored["id"].cast("long"))
    with pytest.raises(
        ValueError, match="roads' id is string but scored's id is bigint"
    ):
        spark_functions.pick_links_by_tile(
            numeric, 0.5, roads=table("id string, geometry binary")
        )
    with pytest.raises(
        ValueError, match="roads' id is double but scored's id is bigint"
    ):
        spark_functions.pick_links_by_tile(
            numeric, 0.5, roads=table("id double, geometry binary", float)
        )
    picked = spark_functions.pick_links_by_tile(
        numeric, 0.5, roads=table("id int, geometry binary", int), keep_dropped=True
    )
    assert [r["drop_reason"] for r in picked.collect()].count(None) == expected[
        "drop_reason"
    ].isna().sum()
    # From the review of #571: a wider network id isn't cast down to the scored ids' type,
    # where Spark 3.5 would wrap it silently.
    narrow = scored.withColumn("id", scored["id"].cast("int"))
    with pytest.raises(ValueError, match="roads' id is bigint, wider than scored's id"):
        spark_functions.pick_links_by_tile(
            narrow, 0.5, roads=table("id long, geometry binary", int)
        )


@pytest.mark.parametrize("fallback", [False, True], ids=["graphframes", "fallback"])
def test_integer_ids_past_2_to_the_53_stay_exact(sedona, monkeypatch, fallback):
    """From the review of #573: the inferred segments, unioned with the pairs, put nulls in
    the pairs' integer columns, so pandas read them as floats and 9007199254740993 came back
    as 9007199254740992. Ids, and any other integer column, must come back exactly."""
    pairs = make_grid_pairs()
    big = 2**53 + 1
    roads = {i: big + 2 * n for n, i in enumerate(sorted(set(pairs["id"])))}
    segments = {i: big + 2 + 2 * n for n, i in enumerate(sorted(set(pairs["base_id"])))}
    pairs["id"] = pairs["id"].map(roads)
    pairs["base_id"] = pairs["base_id"].map(segments)
    pairs["version"] = pairs["id"] + pairs["base_id"]
    assert 9007199254740993 in set(pairs["id"]) and 9007199254740995 in set(
        pairs["base_id"]
    )
    schema = PAIR_SCHEMA.replace("id string, base_id string", "id long, base_id long")
    table = _to_spark(sedona, pairs, f"{schema}, version long")
    if fallback:
        monkeypatch.setenv(spark_functions._FORCE_FALLBACK, "1")
    rows = spark_functions.pick_links_by_tile(
        table, 0.5, tile_m=500.0, keep_dropped=True
    )
    rows = rows.collect()
    expected = pick_links(pairs, 0.5, keep_dropped=True)
    _same_links(rows, expected, keep_dropped=True)
    assert sorted((r["id"], r["base_id"], r["version"]) for r in rows) == sorted(
        zip(pairs["id"], pairs["base_id"], pairs["version"], strict=True)
    )


def test_integer_ids_in_a_network_table_stay_exact(sedona):
    """From the review of f28bc926: a network table went through pandas before its ids were
    sent as text, and one row with a missing id made pandas read the others as floats: a
    rounded copy of S (9007199254740992) gave S's end a third arm, and AS was dropped as a
    shifted junction. Every integer column now crosses to pandas and back as text."""
    pairs = junction_beyond_the_pairs_pairs().iloc[:3].copy()
    big = 2**53 + 1
    pairs["id"] = pairs["id"].map({"A": 1, "L": 2, "D": 3})
    pairs["base_id"] = big
    s_line = shapely.from_wkb(pairs["base_geometry"].iloc[0])
    end = s_line.coords[-1]
    u_line = shapely.LineString([end, (end[0] + 0.001, end[1])])
    rows = [(big, s_line.wkb), (big + 2, u_line.wkb)]
    schema = PAIR_SCHEMA.replace("id string, base_id string", "id long, base_id long")
    table = _to_spark(sedona, pairs, schema)
    expected = pick_links(
        pairs,
        0.5,
        segments=pd.DataFrame(rows, columns=["id", "geometry"]),
        keep_dropped=True,
    )
    assert expected["drop_reason"].tolist() == [None, "below_floor", "below_floor"]
    from pyspark.sql import functions as F

    history = F.array(F.lit(big).cast("long"), F.lit(None).cast("long"))
    table = table.withColumn("history", history)
    for extra in ([], [(None, None)]):
        segments = sedona.createDataFrame(
            [(i, None if g is None else bytearray(g)) for i, g in rows + extra],
            "id long, geometry binary",
        )
        picked = spark_functions.pick_links_by_tile(
            table, 0.5, segments=segments, keep_dropped=True
        ).collect()
        _same_links(picked, expected, True)
        assert {tuple(r["history"]) for r in picked} == {(big, None)}


def test_scoring_keeps_integer_columns_exact(sedona, model_files):
    """score_nearby_pairs sends the pairs through pandas: a pass-through integer column with
    a missing value comes back exactly."""
    big = 2**53 + 1
    roads = create_roads(
        sedona,
        [
            (
                "1",
                "LINESTRING (25 70.00001, 25.003 70.00001)",
                None,
                None,
                "primary",
                None,
            ),
            (
                "2",
                "LINESTRING (25 70.0003, 25.003 70.0003)",
                None,
                None,
                "primary",
                None,
            ),
        ],
    )
    segments = create_roads(
        sedona, [("3", "LINESTRING (25 70, 25.003 70)", None, None, "primary", None)]
    )
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50).selectExpr(
        "*",
        f"CASE WHEN id = '1' THEN CAST({big} AS long) END AS version",
        f"array(CAST({big} AS long), NULL) AS history",
        f"named_struct('n', CAST({big} AS long), 'm', map('k', CAST({big} AS long))) AS more",
    )
    keep = ["version", "history", "more"]
    scores = spark_functions.score_nearby_pairs(pairs, *model_files, pass_through=keep)
    rows = scores.collect()
    found = sorted((r["id"], r["version"], *r["history"], r["more"]["n"]) for r in rows)
    assert found == [("1", big, big, None, big), ("2", None, big, None, big)]
    assert {r["more"]["m"]["k"] for r in rows} == {big}


_BIG = 2**53 + 1
# Pass-through columns holding 64-bit integers in every place Spark allows one, with the
# value each must come back as. From the review of a2948617: a map with integer keys failed
# the whole job, as Spark won't cast a map's keys from text back to integers.
_LONG_COLUMNS = {
    "map(CAST({big} AS long), 'x')": {_BIG: "x"},
    "map('k', CAST({big} AS long), 'n', CAST(NULL AS long))": {"k": _BIG, "n": None},
    "map(CAST({big} AS long), CAST({big} AS long))": {_BIG: _BIG},
    "array(named_struct('v', CAST({big} AS long)), named_struct('v', CAST(NULL AS long)))": [
        {"v": _BIG},
        {"v": None},
    ],
    "CAST({big} AS long)": _BIG,
}


def _plain_value(value):
    """``value`` as Python lists and dicts, as Spark's rows give maps, arrays and structs."""
    if hasattr(value, "asDict"):
        return {k: _plain_value(v) for k, v in value.asDict().items()}
    if isinstance(value, dict):
        return {k: _plain_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_plain_value(v) for v in value]
    return value


def test_every_kind_of_integer_column_passes_through(sedona, model_files):
    """Score and pick the same rows with all five 64-bit column types at once.

    Check each value and its metadata without running both pipelines per type.
    """
    from pyspark.sql import functions as F

    expected = {}
    extras = []
    for i, (expression, value) in enumerate(_LONG_COLUMNS.items()):
        name = f"extra_{i}"
        expected[name] = value
        column = F.expr(expression.format(big=_BIG))
        extras.append(column.alias(name, metadata={"comment": name}))

    def check_extras(frame):
        rows = frame.collect()
        assert rows
        for name, value in expected.items():
            assert frame.schema[name].metadata == {"comment": name}
            for row in rows:
                assert _plain_value(row[name]) == value, name
        return len(rows)

    table = _to_spark(sedona, junction_beyond_the_pairs_pairs()).select("*", *extras)
    for keep_dropped in (True, False):
        picked = spark_functions.pick_links_by_tile(
            table, 0.5, keep_dropped=keep_dropped
        )
        check_extras(picked)
    roads = create_roads(
        sedona,
        [
            (
                "1",
                "LINESTRING (25 70.00001, 25.003 70.00001)",
                None,
                None,
                "primary",
                None,
            )
        ],
    )
    segments = create_roads(
        sedona, [("3", "LINESTRING (25 70, 25.003 70)", None, None, "primary", None)]
    )
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50).select(
        "*", *extras
    )
    scores = spark_functions.score_nearby_pairs(
        pairs, *model_files, pass_through=list(expected)
    )
    assert check_extras(scores) == 1


def test_text_columns_keep_their_metadata(sedona):
    """A column without integers crosses as it is, metadata and all."""
    from pyspark.sql import functions as F

    table = _to_spark(sedona, junction_beyond_the_pairs_pairs()).withColumn(
        "note", F.lit("x").alias("note", metadata={"comment": "text"})
    )
    picked = spark_functions.pick_links_by_tile(table, 0.5, keep_dropped=True)
    assert picked.schema["note"].metadata == {"comment": "text"}


def test_group_ids_of_awkward_ids_are_pandas_ones(sedona):
    """Spark's group key is ``links.group_key``: ids with its own characters, the old key's
    separator and letters outside ASCII give the same ``group`` as pick_links."""
    pairs = make_grid_pairs()
    pairs["id"] = pairs["id"].map(lambda i: f"{i}|é/1:")
    pairs["base_id"] = pairs["base_id"].map(lambda i: f"ß{i}||")
    picked = spark_functions.pick_links_by_tile(
        _to_spark(sedona, pairs), 0.5, tile_m=500.0
    )
    _same_links(picked.collect(), pick_links(pairs, 0.5))


def test_repeated_pairs_tie_as_in_pandas(sedona):
    """Rows of one pair with one probability are chosen by their spans, not their order,
    which Spark doesn't keep."""
    pairs = make_grid_pairs()
    linked = pick_links(pairs, 0.5)
    first = pairs.loc[[linked.index[0]]]
    sliver = first.assign(
        end=first["start"] + 0.001, base_end=first["base_start"] + 0.001
    )
    sliver = sliver.assign(start=first["start"], base_start=first["base_start"])
    rest = pairs.drop(index=first.index)
    answers = []
    for extra in (pd.concat([first, sliver]), pd.concat([sliver, first])):
        both = pd.concat([rest, extra], ignore_index=True)
        expected = pick_links(both, 0.5, keep_dropped=True)
        answers.append(
            expected.sort_values(["id", "base_id", "start", "end"])[
                "drop_reason"
            ].tolist()
        )
        picked = spark_functions.pick_links_by_tile(
            _to_spark(sedona, both), 0.5, tile_m=500.0, keep_dropped=True
        )
        actual = pd.DataFrame([r.asDict() for r in picked.collect()])
        key = ["id", "base_id", "start", "end"]
        assert (
            actual.sort_values(key)[[*key, "drop_reason"]].fillna("-").values.tolist()
            == expected.sort_values(key)[[*key, "drop_reason"]]
            .fillna("-")
            .values.tolist()
        )
    assert answers[0] == answers[1]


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
    with pytest.raises(
        ValueError, match="columns this function uses: __crosswalk_tile"
    ):
        spark_functions.pick_links_by_tile(
            table.selectExpr("*", "1 AS __crosswalk_tile")
        )


def test_scores_carry_pass_through_columns_and_provenance(sedona, model_files):
    road = "LINESTRING (25 70.00001, 25.003 70.00001)"
    roads = create_roads(sedona, [("road", road, None, None, "primary", None)])
    segments = create_roads(
        sedona,
        [("segment", "LINESTRING (25 70, 25.003 70)", None, None, "primary", None)],
    ).selectExpr("*", "'yes' AS bridge", "1 AS layer")
    pairs = spark_functions.find_nearby_pairs(roads, segments, radius_m=50).selectExpr(
        "*",
        "CAST(12345678901 AS long) AS source_row",
        "named_struct('surface', 'paved', 'lanes', array(2, 3)) AS attributes",
        "'bridge,tunnel,layer' AS physical_domains",
    )
    keep = ["geometry", "base_geometry", "source_row", "attributes", "base_bridge"]
    (score,) = spark_functions.score_nearby_pairs(
        pairs, *model_files, pass_through=keep
    ).collect()
    (row,) = pairs.collect()
    for column in keep:
        assert score[column] == row[column], column
    assert row["base_bridge"] == "yes" and row["base_layer"] == 1

    local = pairs.toPandas()
    model = MatchModel.load(
        model_files[0].encode(), __import__("json").loads(model_files[1])
    )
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
    """A Spark 4 Connect server's conf: spark.checkpoint.dir is read-only."""

    def get(self, key, default=None):
        return super().get(key, default)

    def set(self, key, value):
        raise RuntimeError(
            f'[CANNOT_MODIFY_CONFIG] Cannot modify the value of "{key}".'
        )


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
    # A session can't change the server's directory: only the same one is accepted.
    assert (
        lookup(_ConnectSession({"spark.checkpoint.dir": "s3://a"}), "s3://a")
        == "s3://a"
    )
    for conf in ({"spark.checkpoint.dir": "s3://a"}, {}):
        with pytest.raises(ValueError, match="checkpoint_dir can't be set per session"):
            lookup(_ConnectSession(conf), "s3://b")


@pytest.fixture
def no_checkpoint_dir(sedona):
    """The context without a checkpoint directory, before and after the test.

    PySpark can set the directory but not unset it, so this reaches into the JVM (tests
    only; the engine may not).
    """
    context = sedona.sparkContext

    def set_dir(path):
        getattr(context._jsc.sc(), "checkpointDir_$eq")(
            context._jvm.scala.Option.apply(path)
        )

    previous = context.getCheckpointDir()
    set_dir(None)
    yield
    set_dir(previous)


def test_checkpoints_are_local_unless_a_directory_is_given(
    sedona, tmp_path, caplog, no_checkpoint_dir
):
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
    assert any(path.is_file() for path in folder.rglob("*")), (
        "nothing was checkpointed there"
    )
    _same_links(local, expected)
    _same_links(reliable, expected)


def test_a_checkpoint_dir_only_in_the_session_conf_is_used_reliably(
    sedona, tmp_path, caplog, no_checkpoint_dir
):
    """From the stack review: with only spark.checkpoint.dir set, GraphFrames checkpointed
    there, but the tiles' result was checkpointed locally."""
    folder = tmp_path / "from-conf"
    try:
        sedona.conf.set("spark.checkpoint.dir", str(folder))
    except Exception as error:  # noqa: BLE001
        # Spark 4: a cluster setting, which the context reads at start.
        pytest.skip(f"this Spark won't set spark.checkpoint.dir per session: {error}")
    try:
        pairs = example_pairs(AREAS[0])
        with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
            picked = spark_functions.pick_links_by_tile(
                _to_spark(sedona, pairs), 0.5
            ).collect()
        assert "checkpoints are local" not in caplog.text
        assert str(folder) in sedona.sparkContext.getCheckpointDir()
        _same_links(picked, pick_links(pairs, 0.5))
    finally:
        sedona.conf.unset("spark.checkpoint.dir")


def _rows(spark_rows):
    return sorted(
        (r["id"], r["base_id"], r["group"], r["component"], r["drop_reason"])
        for r in spark_rows
    )


def test_the_fallback_gives_the_same_groups_and_ids(sedona, monkeypatch, caplog):
    """Sedona 1.7's jars have no GraphFrames 0.11; the engine's own loop must match it, on
    the examples and on the street grid, group ids and numbers included."""
    cases = [example_pairs(area) for area in AREAS] + [make_grid_pairs()]
    for pairs in cases:
        table = _to_spark(sedona, pairs)
        kwargs = {"keep_dropped": True, "tile_m": 500.0}
        with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
            by_graphframes = spark_functions.pick_links_by_tile(
                table, 0.5, **kwargs
            ).collect()
        assert "without GraphFrames" not in caplog.text
        monkeypatch.setenv(spark_functions._FORCE_FALLBACK, "1")
        with caplog.at_level(logging.WARNING, logger="crosswalk_engine.spark"):
            by_loop = spark_functions.pick_links_by_tile(table, 0.5, **kwargs).collect()
        monkeypatch.delenv(spark_functions._FORCE_FALLBACK)
        assert "finding the components without GraphFrames" in caplog.text
        caplog.clear()
        assert _rows(by_loop) == _rows(by_graphframes)
        assert any(row[2] for row in _rows(by_loop))


def test_why_graphframes_is_not_used(sedona, monkeypatch):
    import sys

    from crosswalk_engine import _spark_fallback

    why_not = spark_functions._why_not_graphframes
    assert why_not(sedona) is None  # Sedona 1.9's jar and graphframes-py 0.11
    monkeypatch.setattr(_spark_fallback, "jvm_has_graphframes", lambda session: False)
    assert "the JVM has no GraphFrames 0.11" in why_not(sedona)

    class OldGraphFrame:  # GraphFrames 0.8's Python API, as Sedona 1.7's jar carries it
        def connectedComponents(self, algorithm="graphframes", checkpointInterval=2):
            pass

    monkeypatch.setitem(sys.modules, "graphframes", type(sys)("graphframes"))
    sys.modules["graphframes"].GraphFrame = OldGraphFrame
    assert "older than 0.11" in why_not(sedona)
    monkeypatch.setitem(sys.modules, "graphframes", None)
    assert why_not(sedona) == "graphframes-py isn't installed"


def test_spark_connect_needs_graphframes_and_spark_4(monkeypatch):
    import sys

    session = _ConnectSession({})
    session.version = "3.5.4"
    with pytest.raises(ValueError, match="needs Spark 4.0 or later with Spark Connect"):
        spark_functions._check_spark_connect(session)
    session.version = "4.1.1"
    spark_functions._check_spark_connect(session)
    assert spark_functions._why_not_graphframes(session) is None
    monkeypatch.setitem(sys.modules, "graphframes", None)
    assert (
        spark_functions._why_not_graphframes(session)
        == "graphframes-py isn't installed"
    )


def test_graphframes_result_is_unpersisted(
    sedona, tmp_path, monkeypatch, no_checkpoint_dir
):
    """From the stack review: GraphFrames persists its components; the engine releases them.

    Checked on GraphFrames' own result, not by counting the context's persisted RDDs: that
    count also moves with whatever Spark's cleaner releases from earlier tests, at its own
    time, and failed CI once (19 against 20)."""
    from graphframes import GraphFrame
    from pyspark import StorageLevel

    found = []
    connected_components = GraphFrame.connectedComponents

    @functools.wraps(
        connected_components
    )  # its signature is how the engine probes 0.11
    def record(self, *args, **kwargs):
        result = connected_components(self, *args, **kwargs)
        found.append((result, result.storageLevel))
        return result

    monkeypatch.setattr(GraphFrame, "connectedComponents", record)
    table = _to_spark(sedona, example_pairs(AREAS[0]))
    folder = str(tmp_path / "checkpoints")
    spark_functions.pick_links_by_tile(table, 0.5, checkpoint_dir=folder).collect()
    assert len(found) == 1
    result, returned_as = found[0]
    nothing = StorageLevel(False, False, False, False)
    assert returned_as != nothing  # GraphFrames hands it back persisted...
    assert result.storageLevel == nothing  # ...and the engine has released it


def test_the_probe_looks_for_two_phase():
    """From the stack review: GraphFrames 0.10 (Sedona 1.8.1) has local checkpoints but not
    "two_phase", so probing WithLocalCheckpoints took the GraphFrames path and failed late."""
    from crosswalk_engine import _spark_fallback

    assert _spark_fallback.TWO_PHASE_CLASS == "org.graphframes.lib.TwoPhase"


def test_the_jvm_probe_finds_graphframes_0_11(sedona):
    from crosswalk_engine import _spark_fallback

    assert _spark_fallback.jvm_has_graphframes(sedona)  # Sedona 1.9's jar
    jvm = sedona.sparkContext._jvm
    assert type(jvm.org.graphframes.lib.TwoPhase).__name__ == "JavaClass"
    assert type(jvm.org.graphframes.lib.NoSuchClass).__name__ == "JavaPackage"


def test_groups_are_numbered_in_label_order_across_tasks(sedona):
    """From the stack review: one window over all groups sorted them in a single task."""
    import random

    labels = [f"r{n:05d}" for n in range(2_000)]
    random.Random(7).shuffle(labels)
    frame = sedona.createDataFrame([(label,) for label in labels], "label string")
    settings = {
        "spark.sql.shuffle.partitions": "7",
        "spark.sql.adaptive.coalescePartitions.enabled": "false",
    }
    previous = {key: sedona.conf.get(key) for key in settings}
    for key, value in settings.items():
        sedona.conf.set(key, value)
    try:
        numbered = spark_functions._number_in_order(frame, "label", reliable=False)
        parts = numbered.rdd.mapPartitions(
            lambda rows: [sum(1 for _ in rows)]
        ).collect()
        rows = sorted((row["label"], row["component"]) for row in numbered.collect())
        empty = spark_functions._number_in_order(
            frame.limit(0), "label", reliable=False
        )
        assert empty.count() == 0
    finally:
        for key, value in previous.items():
            sedona.conf.set(key, value)
    assert sum(1 for count in parts if count) > 1, "numbered in one task"
    assert rows == [(label, n) for n, label in enumerate(sorted(labels))]


def test_a_connect_server_without_the_graphframes_plugin_is_named(sedona, monkeypatch):
    calls = []

    def materialize(frame, reliable):
        calls.append(frame)
        if len(calls) == 2:  # the labels, the first thing that runs GraphFrames
            raise RuntimeError("[INTERNAL_ERROR] No handler found for extension")
        return frame

    monkeypatch.setattr(spark_functions, "_materialize", materialize)
    edges = sedona.createDataFrame([("r1", "s1")], "src string, dst string")
    with pytest.raises(RuntimeError, match="has no GraphFrames plugin"):
        spark_functions._graphframes_labels(edges, reliable=False)

    # From the fix review: releasing GraphFrames' result fails the same way there, and
    # must not hide the error that names the plugin.
    def unpersist(self, *args, **kwargs):
        raise RuntimeError(
            "InvalidPlanInput [INTERNAL_ERROR] No handler found for extension"
        )

    monkeypatch.setattr(type(edges), "unpersist", unpersist)
    calls.clear()
    with pytest.raises(RuntimeError, match="has no GraphFrames plugin"):
        spark_functions._graphframes_labels(edges, reliable=False)


@contextlib.contextmanager
def _settings(session, settings):
    previous = {key: session.conf.get(key) for key in settings}
    for key, value in settings.items():
        session.conf.set(key, value)
    try:
        yield
    finally:
        for key, value in previous.items():
            session.conf.set(key, value)


def test_whole_components_are_regathered_from_batches():
    """A task's batches, sorted by label, come back as frames of whole components, each of
    at least the asked-for rows but the last, wherever Arrow cut them."""
    rng = np.random.default_rng(0)
    labels = np.sort(rng.choice([f"r{n:03d}" for n in range(60)], 400))
    frame = pd.DataFrame({"label": labels, "row": np.arange(len(labels))})
    for rows in (1, 7, 50, 10_000):
        cuts = np.sort(rng.choice(np.arange(1, len(frame)), 30, replace=False))
        batches = [frame.iloc[a:b] for a, b in pairwise([0, *cuts, len(frame)])]
        batches.insert(3, frame.iloc[:0])  # an empty batch
        out = list(spark_functions._whole_components(iter(batches), "label", rows))
        assert all(len(part) >= rows for part in out[:-1])
        assert pd.concat(out)["row"].tolist() == frame["row"].tolist()
        seen = [set(part["label"]) for part in out]
        assert sum(map(len, seen)) == len(set().union(*seen))  # no label in two frames
    assert list(spark_functions._whole_components(iter([]), "label", 5)) == []
    unsorted = [frame.iloc[200:], frame.iloc[:200]]
    with pytest.raises(RuntimeError, match="out of component order"):
        list(spark_functions._whole_components(iter(unsorted), "label", 10_000))
    with pytest.raises(RuntimeError, match="out of component order"):
        list(spark_functions._whole_components(iter([frame.iloc[::-1]]), "label", 10))


def test_the_deciding_tasks_follow_the_shuffle_partitions():
    """A number of shuffle partitions is the number of tasks; anything else (Databricks
    takes ``auto``) leaves it to Spark."""

    class Session:
        def __init__(self, value):
            self.conf = type("Conf", (), {"get": lambda _, key, default=None: value})()

    cases = (("12", 12), ("auto", None), ("200.0", None), ("0", None), ("-1", None))
    for value, tasks in (*cases, (None, None)):
        assert spark_functions._decide_tasks(Session(value)) == tasks


def test_the_components_keep_their_tasks(sedona):
    """From the Netherlands rehearsal of 2026-12-13: grouped by component, the deciding
    stage's small input was merged by adaptive execution into 6 tasks on 3 cores. The
    components now go to ``spark.sql.shuffle.partitions`` tasks, each sorted by label."""
    labels = [f"r{n:04d}" for n in range(500) for _ in range(n % 3 + 1)]
    frame = sedona.createDataFrame(
        [(label,) for label in labels], f"{spark_functions._LABEL} string"
    )
    settings = {
        "spark.sql.adaptive.enabled": "true",
        "spark.sql.adaptive.coalescePartitions.enabled": "true",
        "spark.sql.shuffle.partitions": "5",
    }
    with _settings(sedona, settings):
        tasks = spark_functions._decide_tasks(sedona)
        arranged = spark_functions._by_component(frame, tasks)
        parts = arranged.rdd.mapPartitions(
            lambda rows: [[row[0] for row in rows]]
        ).collect()
    assert tasks == 5
    assert len(parts) == 5 and sum(1 for part in parts if part) > 1
    assert all(part == sorted(part) for part in parts)
    owners = [set(part) for part in parts]
    assert sum(map(len, owners)) == len(set(labels))  # each component in one task


@pytest.mark.parametrize(
    ("rows", "tasks"), [(3, "3"), (200, "1")], ids=["calls_of_3", "calls_of_200"]
)
@pytest.mark.parametrize("fallback", [False, True], ids=["graphframes", "loop"])
@pytest.mark.parametrize(
    ("area", "seed"),
    [
        (random_area, 4),
        (random_area, 29),
        (tied_area, 12),
        (tied_area, 13),
        (sidewalk_network_area, 11),
    ],
    ids=lambda value: getattr(value, "__name__", value),
)
def test_components_decided_in_batches_across_tasks(
    sedona, monkeypatch, fallback, area, seed, rows, tasks
):
    """``test_differential``'s check through Spark with Arrow batches of two rows, so many
    components cross a batch: one call's rows, with GraphFrames and with the engine's own
    loop. Calls of three candidates or more over three tasks hold one or a few small
    components each; calls of 200 or more in one task hold every component of the area
    (the largest holds 76), so rule 5's near ties (``tied_area``) are decided beside
    other components. ``sidewalk_network_area`` declares a network of sidewalks (rule 3b
    drops 31 rows there; 48 candidates remain)."""
    monkeypatch.setattr(spark_functions, "_DECIDE_BATCH_ROWS", rows)
    if fallback:
        monkeypatch.setenv(spark_functions._FORCE_FALLBACK, "1")
    settings = {
        "spark.sql.shuffle.partitions": tasks,
        "spark.sql.execution.arrow.maxRecordsPerBatch": "2",
    }
    with _settings(sedona, settings):
        same_random_area_outcome(sedona, seed, area)
