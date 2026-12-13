"""Random areas, picked whole and by tile: the same links, or the same error.

Each seed makes a small area (``helpers.random_area``) across UTM zones, the antimeridian
and the poles: clusters of streets, rule 2's junction cases with the junction that decides
just outside the pairs' boxes or on a segment whose only pair is in another tile, network
and junction tables, huge and missing ids, lines without ids, NaN coordinates and
probabilities, stacked lines, classes in some rows only or clashing, rail and physical
conflicts, and a random tile size and halo. One ``pick_links`` call and
``tiles.pick_links_by_tile`` must return the same frame, or raise the same error (type and
text). ``test_spark_tiles`` runs a few seeds through Spark too.

The test is only as strong as the areas it makes. ``test_the_seeds_catch_planted_faults``
plants faults in the tiles (short halos, near rule 2's 103 m bound too; classes; inferred
segments; lines without ids) and checks that some of the seeds below, or made-up cases
such as ``helpers.junction_at_the_reach_pairs``, catch each one. Random areas rarely put a
deciding junction near the halo's bound, so the made-up case covers it.
"""

import numpy as np
import pandas as pd
import pytest
from helpers import (
    class_beyond_the_pairs,
    foot_cycle_area,
    junction_at_the_reach_pairs,
    junction_beyond_the_pairs_pairs,
    own_class_cases,
    random_area,
    road_beside_paired_far,
    tied_area,
    without_ids_cases,
)

from crosswalk_engine import links, tiles
from crosswalk_engine.links import pick_links
from crosswalk_engine.tiles import pick_links_by_tile

SEEDS = range(120)
# Random areas with rule 5's exact and near ties (``helpers.tied_area``).
TIED_SEEDS = range(40)
# Random areas with rule 3b's cases and a network kind (``helpers.foot_cycle_area``).
FOOT_CYCLE_SEEDS = range(80)


def outcome(pick):
    """What ``pick()`` returns, or the type and text of the error it raises."""
    try:
        return pick()
    except Exception as error:  # noqa: BLE001 - any error must be the same error
        return type(error).__name__, str(error)


def same_outcome(actual, expected):
    if isinstance(expected, tuple):
        assert actual == expected
    else:
        assert not isinstance(actual, tuple), actual
        pd.testing.assert_frame_equal(actual, expected)


def differs(seed, halo_m=None):
    """Whether one call and the tiles disagree on the seed's area."""
    pairs, floor, tile_m, own_halo_m, tables = random_area(seed)
    expected = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    actual = outcome(
        lambda: pick_links_by_tile(
            pairs,
            floor,
            tile_m=tile_m,
            halo_m=own_halo_m if halo_m is None else halo_m,
            keep_dropped=True,
            **tables,
        )
    )
    try:
        same_outcome(actual, expected)
    except AssertionError:
        return True
    return False


@pytest.mark.parametrize("seed", SEEDS)
def test_a_random_area_comes_out_the_same_by_tile(seed):
    pairs, floor, tile_m, halo_m, tables = random_area(seed)
    for keep in (True, False):
        expected = outcome(
            lambda keep=keep: pick_links(pairs, floor, keep_dropped=keep, **tables)
        )
        actual = outcome(
            lambda keep=keep: pick_links_by_tile(
                pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=keep, **tables
            )
        )
        same_outcome(actual, expected)


@pytest.mark.parametrize("seed", TIED_SEEDS)
def test_a_random_area_with_ties_comes_out_the_same_by_tile(seed):
    """Exact ties, near ties either side of RULE_5_TIE_TOLERANCE and three-way near ties:
    the tiles decide them as one call does."""
    pairs, floor, tile_m, halo_m, tables = tied_area(seed)
    expected = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    actual = outcome(
        lambda: pick_links_by_tile(
            pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=True, **tables
        )
    )
    same_outcome(actual, expected)


@pytest.mark.parametrize("seed", TIED_SEEDS)
def test_rule_5_ties_survive_rounding_in_the_lengths(monkeypatch, seed):
    """Every line's length off by up to 1e-7 of itself, each its own way, as another maths
    library or the projected lengths before engine 0.6.0 would give: the same rows. Before
    RULE_5_TIE_TOLERANCE, rounding picked the winner of an exact tie. Near ties at the
    tolerance's edge are left out: those may go either way."""
    pairs, floor, _, _, tables = tied_area(seed, edges=False)
    expected = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    rng = np.random.default_rng(seed)
    exact = links.geodesic_lengths

    def rounded(lines):
        lengths = exact(lines)
        return lengths * (1 + 1e-7 * rng.uniform(-1, 1, len(lengths)))

    monkeypatch.setattr(links, "geodesic_lengths", rounded)
    actual = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    same_outcome(actual, expected)


def _without_anonymous_roads(plan):
    """``tiles._plan`` that sends pairs whose road has no id to no tile but their own."""

    def planned(pairs, tile_m, halo_m):
        owner, row, tile, reach = plan(pairs, tile_m, halo_m)
        keep = ~(pairs["id"].isna().to_numpy()[row] & (tile != tiles.NO_TILE))
        return owner, row[keep], tile[keep], reach

    return planned


def _reach_of(change):
    """``tiles._reach`` with its halo changed by ``change``, past ``_check_halo``."""
    reach = tiles._reach

    def changed(owner, *bounds, halo_m, tile_m):
        return reach(owner, *bounds, halo_m=change(halo_m), tile_m=tile_m)

    return changed


def _without_own_classes(with_classes):
    """``tiles.with_classes`` that gives rows without an id no class."""

    def resolved(table, ids, classes):
        table = with_classes(table, ids, classes)
        if table is not None and "class" in table:
            table = table.assign(**{"class": table["class"].where(table["id"].notna())})
        return table

    return resolved


def _named_segments_only(inferred):
    def named(pairs):
        table = inferred(pairs)
        return table[table["id"].notna()]

    return named


def _set(name, value):
    return lambda mp: mp.setattr(tiles, name, value)


def same_outcome_or_not(pairs, floor, tile_m, halo_m, tables):
    expected = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    actual = outcome(
        lambda: pick_links_by_tile(
            pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=True, **tables
        )
    )
    try:
        same_outcome(actual, expected)
    except AssertionError:
        return True
    return False


def _at_the_reach():
    return junction_at_the_reach_pairs(), {}


def _class_beyond():
    pairs, segments = class_beyond_the_pairs()
    return pairs, {"segments": segments}


def _beyond():
    return junction_beyond_the_pairs_pairs(), {}


def _road_beside_far():
    return road_beside_paired_far(), {}


def _road_without_an_id():
    pairs, tables, _ = without_ids_cases()[2]  # D's id missing
    return pairs, tables


def _own_class():
    pairs, tables, _ = own_class_cases()[1]  # T without an id, footway in a table
    return pairs, tables


# Faults planted in the tiles: how; a halo to use instead of the seed's; the seeds of SEEDS
# that catch it, found when the generator last changed (a change to it can move them: find
# them with ``differs``); and made-up cases that catch it, in tiles of 100 m with a 103 m
# halo (or the fault's).
FAULTS = {
    "a 20 m halo": (
        _set("_check_halo", lambda halo_m: None),
        20.0,
        [12, 40, 52, 101],
        [_at_the_reach],
    ),
    "a 90 m halo": (
        _set("_check_halo", lambda halo_m: None),
        90.0,
        [52],
        [_at_the_reach],
    ),
    "half the halo": (
        _set("_reach", _reach_of(lambda h: h / 2)),
        None,
        [52],
        [_at_the_reach],
    ),
    "the halo less 60 m": (
        _set("_reach", _reach_of(lambda h: h - 60)),
        None,
        [52],
        [_at_the_reach],
    ),
    "no class resolution": (
        _set("with_classes", lambda table, ids, classes: table),
        None,
        [22],
        [_class_beyond],
    ),
    "no own class for lines without ids": (
        _set("with_classes", _without_own_classes(tiles.with_classes)),
        None,
        [40, 56],
        [_own_class],
    ),
    "no inferred segments": (
        _set("inferred_segments", lambda pairs: None),
        None,
        [5, 52, 69, 86],
        [_beyond, _road_beside_far],
    ),
    "segments without ids left out of the inferred ones": (
        _set("inferred_segments", _named_segments_only(tiles.inferred_segments)),
        None,
        [69, 106],
        [],
    ),
    "roads without ids left out of the tiles": (
        _set("_plan", _without_anonymous_roads(tiles._plan)),
        None,
        [],
        [_road_without_an_id],
    ),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_the_seeds_catch_planted_faults(monkeypatch, fault):
    """With the fault planted, each of its seeds and made-up cases comes out differently by
    tile."""
    plant, halo_m, seeds, cases = FAULTS[fault]
    assert set(seeds) <= set(SEEDS)
    assert seeds or cases
    plant(monkeypatch)
    assert [seed for seed in seeds if not differs(seed, halo_m)] == []
    for case in cases:
        pairs, tables = case()
        halo = 103.0 if halo_m is None else halo_m
        assert same_outcome_or_not(pairs, 0.5, 100.0, halo, tables), case.__name__


@pytest.mark.parametrize("seed", FOOT_CYCLE_SEEDS)
def test_a_random_area_with_foot_and_cycle_ways_comes_out_the_same_by_tile(seed):
    """Rule 3b's cases in random areas, under a random network kind: the pandas tiles give
    one call's rows, or its error (a wrong kind among them)."""
    pairs, floor, tile_m, halo_m, tables = foot_cycle_area(seed)
    expected = outcome(lambda: pick_links(pairs, floor, keep_dropped=True, **tables))
    actual = outcome(
        lambda: pick_links_by_tile(
            pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=True, **tables
        )
    )
    same_outcome(actual, expected)


def test_the_foot_and_cycle_areas_cover_rule_3b():
    """Every kind and every reason of rule 3b comes up in the seeds, and errors too."""
    kinds, found, errors = set(), set(), 0
    for seed in FOOT_CYCLE_SEEDS:
        pairs, floor, _, _, tables = foot_cycle_area(seed)
        kinds.add(tables["network_kind"])
        every = outcome(
            lambda pairs=pairs, floor=floor, tables=tables: pick_links(
                pairs, floor, keep_dropped=True, **tables
            )
        )
        if isinstance(every, tuple):
            errors += 1
            continue
        found |= set(every["drop_reason"].dropna())
    assert kinds >= {*links.NETWORK_KINDS, "streets"}
    assert found >= {
        "sidewalk_network",
        "sidewalk_segment",
        "roadway_beside",
        "sidewalk",
    }
    assert errors


def _tiles_without_the_network_kind(screen):
    """``tiles.screen_in_tile`` that screens every tile as a network of roads."""

    def screened(*args, network_kind="roads", **kwargs):
        return screen(*args, **kwargs)

    return screened


# Faults planted in the tiles for rule 3b, as FAULTS: how, and the seeds of
# FOOT_CYCLE_SEEDS that catch it (found with ``foot_cycle_area``).
FOOT_CYCLE_FAULTS = {
    "tiles that ignore the network kind": (
        _set("screen_in_tile", _tiles_without_the_network_kind(tiles.screen_in_tile)),
        [3, 4, 5, 9, 10, 11],
    ),
}


@pytest.mark.parametrize("fault", list(FOOT_CYCLE_FAULTS))
def test_the_foot_and_cycle_seeds_catch_planted_faults(monkeypatch, fault):
    """With the fault planted, each of its seeds comes out differently by tile."""
    plant, seeds = FOOT_CYCLE_FAULTS[fault]
    assert seeds and set(seeds) <= set(FOOT_CYCLE_SEEDS)
    plant(monkeypatch)
    assert [s for s in seeds if not same_outcome_or_not(*foot_cycle_area(s))] == []
