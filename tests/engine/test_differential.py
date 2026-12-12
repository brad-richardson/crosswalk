"""Random areas, picked whole and by tile: the same links, or the same error.

Each seed makes a small area (``helpers.random_area``) across UTM zones, the antimeridian
and the poles, with huge and missing ids, NaN coordinates and probabilities, stacked lines,
and a random tile size and halo. One ``pick_links`` call and ``tiles.pick_links_by_tile``
must return the same frame, or raise the same error. ``test_spark_tiles`` runs a few seeds
through Spark too.
"""

import pandas as pd
import pytest
from crosswalk_engine.links import pick_links
from crosswalk_engine.tiles import pick_links_by_tile

from .helpers import random_area

SEEDS = range(80)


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


@pytest.mark.parametrize("seed", SEEDS)
def test_a_random_area_comes_out_the_same_by_tile(seed):
    pairs, floor, tile_m, halo_m = random_area(seed)
    for keep in (True, False):
        expected = outcome(lambda keep=keep: pick_links(pairs, floor, keep_dropped=keep))
        actual = outcome(
            lambda keep=keep: pick_links_by_tile(
                pairs, floor, tile_m=tile_m, halo_m=halo_m, keep_dropped=keep
            )
        )
        same_outcome(actual, expected)
