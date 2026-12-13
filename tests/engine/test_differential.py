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
plants faults in the tiles and checks that the seeds below catch each one.
"""

import pandas as pd
import pytest
from crosswalk_engine import tiles
from crosswalk_engine.links import pick_links
from crosswalk_engine.tiles import pick_links_by_tile

from .helpers import random_area

SEEDS = range(120)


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
        expected = outcome(lambda keep=keep: pick_links(pairs, floor, keep_dropped=keep, **tables))
        actual = outcome(
            lambda keep=keep: pick_links_by_tile(
                pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=keep, **tables
            )
        )
        same_outcome(actual, expected)


def _without_anonymous_roads(plan):
    """``tiles._plan`` that sends pairs whose road has no id to no tile but their own."""

    def planned(pairs, tile_m, halo_m):
        owner, row, tile, reach = plan(pairs, tile_m, halo_m)
        keep = ~(pairs["id"].isna().to_numpy()[row] & (tile != tiles.NO_TILE))
        return owner, row[keep], tile[keep], reach

    return planned


def _no_halo_check(monkeypatch):
    monkeypatch.setattr(tiles, "_check_halo", lambda halo_m: None)


# Faults planted in the tiles: (how, halo_m to use, the seeds of SEEDS that catch it). The
# seeds are those found when the generator last changed; a change to it can move them.
FAULTS = {
    "a 20 m halo": (_no_halo_check, 20.0, [15, 34, 56, 76]),
    "no halo": (_no_halo_check, 1e-9, [15, 34, 56, 76]),
    "no class resolution": (
        lambda mp: mp.setattr(tiles, "with_classes", lambda table, ids, classes: table),
        None,
        [36, 39, 49, 76],
    ),
    "no inferred segments": (
        lambda mp: mp.setattr(tiles, "inferred_segments", lambda pairs: None),
        None,
        [11, 28, 37, 42],
    ),
    "lines without ids left out of the tiles": (
        lambda mp: mp.setattr(tiles, "_plan", _without_anonymous_roads(tiles._plan)),
        None,
        [1, 11],
    ),
}


@pytest.mark.parametrize("fault", list(FAULTS))
def test_the_seeds_catch_planted_faults(monkeypatch, fault):
    """With the fault planted, each of its seeds comes out differently by tile."""
    plant, halo_m, seeds = FAULTS[fault]
    assert set(seeds) <= set(SEEDS)
    plant(monkeypatch)
    assert [seed for seed in seeds if not differs(seed, halo_m)] == []
