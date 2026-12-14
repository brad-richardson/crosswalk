"""Rule 3b: a sidewalk inventory's lines never link to a street (``links``).

Each case is a few lines in metres around a point in Missoula (``helpers.metric_line``).
S and R are the city's lines; ``road`` and ``walk`` are Overture's road and foot way
segments.
"""

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import make_pairs, metric_line

from crosswalk_engine import tiles
from crosswalk_engine.contract import NETWORK_KINDS
from crosswalk_engine.links import (
    DROP_REASONS,
    Network,
    pick_links,
    pick_links_in_metres,
    screen_links,
)
from crosswalk_engine.projection import project_area_to_metres
from crosswalk_engine.tiles import pick_links_by_tile


def pairs_of(rows, roads, segments, classes):
    """``make_pairs`` with each line's class (``classes`` by id)."""
    pairs = make_pairs(rows, roads, segments)
    pairs["class"] = pairs["id"].map(classes)
    pairs["base_class"] = pairs["base_id"].map(classes)
    return pairs


def reasons(pairs, network_kind="roads", **kwargs):
    """Each pair's ``drop_reason`` by ``(id, base_id)``, None for a link; and the same by tile."""
    every = pick_links(pairs, keep_dropped=True, network_kind=network_kind, **kwargs)
    tiled = pick_links_by_tile(
        pairs, keep_dropped=True, network_kind=network_kind, tile_m=100.0, halo_m=103.0
    )
    pd.testing.assert_frame_equal(tiled, every)
    keys = zip(every["id"], every["base_id"], strict=True)
    return dict(zip(keys, every["drop_reason"], strict=True))


def walk_beside():
    """R, a city street, with Overture's road 1 m off (under the floor) and a footway 6 m
    off: no kind but ``sidewalks`` drops anything by rule 3b."""
    roads = {"R": metric_line((0, 0), (100, 0))}
    segments = {
        "road": metric_line((0, 1), (100, 1)),
        "walk": metric_line((0, 6), (100, 6)),
    }
    rows = [("R", "road", 0.3, 0, 1, 0, 1), ("R", "walk", 0.9, 0, 1, 0, 1)]
    classes = {"R": "residential", "road": "residential", "walk": "footway"}
    return pairs_of(rows, roads, segments, classes)


def sidewalk_inventory(kind="footway", road_probability=0.9):
    """A city sidewalk line S 3 m from Overture's street, with Overture's footway on it."""
    roads = {"S": metric_line((0, 0), (100, 0))}
    segments = {
        "road": metric_line((0, -3), (100, -3)),
        "walk": metric_line((0, 0.5), (100, 0.5)),
        "unclassed": metric_line((0, 1), (100, 1)),
    }
    rows = [
        ("S", "road", road_probability, 0, 1, 0, 1),
        ("S", "walk", 0.88, 0, 1, 0, 1),
        ("S", "unclassed", 0.6, 0, 1, 0, 1),
    ]
    classes = {
        "S": kind,
        "road": "residential",
        "walk": "footway",
        "unclassed": "unknown",
    }
    return pairs_of(rows, roads, segments, classes)


class TestSidewalkNetwork:
    def test_a_sidewalk_line_never_links_to_the_street(self):
        found = reasons(sidewalk_inventory(), "sidewalks")
        assert found[("S", "road")] == "sidewalk_network"
        assert found[("S", "walk")] is None

    def test_elsewhere_the_street_may_win(self):
        found = reasons(sidewalk_inventory(), "roads")
        assert found[("S", "road")] is None

    def test_a_segment_of_unknown_class_isnt_refused(self):
        pairs = sidewalk_inventory()
        pairs = pairs[pairs["base_id"] == "unclassed"]
        assert reasons(pairs, "sidewalks")[("S", "unclassed")] is None

    def test_no_line_is_a_street_so_rule_3_keeps_the_footway(self):
        """A line of unknown class: elsewhere rule 3 gives it the road segment, which is
        about as likely, and drops the footway; in a sidewalk inventory it is a sidewalk."""
        pairs = sidewalk_inventory(kind="unknown", road_probability=0.9)
        pairs = pairs[pairs["base_id"] != "unclassed"]
        assert reasons(pairs, "routes") == {
            ("S", "road"): None,
            ("S", "walk"): "sidewalk",
        }
        assert reasons(pairs, "sidewalks") == {
            ("S", "road"): "sidewalk_network",
            ("S", "walk"): None,
        }

    @pytest.mark.parametrize("kind", ["roads", "routes", "mixed"])
    def test_other_kinds_are_picked_as_before(self, kind):
        """Only ``sidewalks`` changes the links."""
        assert reasons(walk_beside(), kind) == {
            ("R", "road"): "below_floor",
            ("R", "walk"): None,
        }
        assert reasons(sidewalk_inventory(), kind)[("S", "road")] is None


class TestNetworkKind:
    @pytest.mark.parametrize("kind", ["streets", "Roads", "", None, 3])
    def test_an_unknown_kind_is_refused_everywhere(self, kind):
        pairs = walk_beside()
        network = Network(["R"], [None])
        message = "network_kind must be one of roads, sidewalks, routes, mixed"
        for call in (
            lambda: pick_links(pairs, network_kind=kind),
            lambda: screen_links(pairs, network_kind=kind),
            lambda: pick_links_in_metres(pairs, network, network, network_kind=kind),
            lambda: pick_links_by_tile(pairs, network_kind=kind),
            lambda: tiles.screen_in_tile(
                pairs, np.ones(len(pairs), bool), 0.5, network_kind=kind
            ),
        ):
            with pytest.raises(ValueError, match=message):
                call()

    def test_the_kinds_are_the_contracts(self):
        assert NETWORK_KINDS == ("roads", "sidewalks", "routes", "mixed")
        assert "sidewalk_network" in DROP_REASONS

    def test_in_metres_too(self):
        pairs = sidewalk_inventory()
        pairs = pairs[pairs["base_id"] != "unclassed"]
        lines = {}
        for column, ids in (("geometry", "id"), ("base_geometry", "base_id")):
            for i, wkb in zip(pairs[ids], pairs[column], strict=True):
                lines[i] = wkb
        road_ids, segment_ids = ["S"], ["road", "walk"]
        roads_m, segments_m = project_area_to_metres(
            shapely.from_wkb([lines[i] for i in road_ids]),
            shapely.from_wkb([lines[i] for i in segment_ids]),
        )
        roads = Network(road_ids, roads_m, ["footway"])
        segments = Network(segment_ids, segments_m, ["residential", "footway"])
        every = pick_links_in_metres(
            pairs, roads, segments, keep_dropped=True, network_kind="sidewalks"
        )
        assert every["drop_reason"].tolist() == ["sidewalk_network", None]
        every = pick_links_in_metres(pairs, roads, segments, keep_dropped=True)
        assert every["drop_reason"].tolist() == [None, "conflict"]
