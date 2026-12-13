"""Rule 3b: foot and cycle ways against streets, by the kind of network (``links``).

Each case is a few lines in metres around a point in Missoula (``helpers.metric_line``).
R is the city's line; ``road`` and ``walk`` are Overture's road and foot way segments.
"""

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import make_pairs, metric_line, road_beside_paired_far

from crosswalk_engine import tiles
from crosswalk_engine.contract import NETWORK_KINDS, ROADWAY_BESIDE_M
from crosswalk_engine.links import (
    DROP_REASONS,
    Network,
    pick_links,
    pick_links_in_metres,
    screen_links,
)
from crosswalk_engine.projection import project_area_to_metres
from crosswalk_engine.tiles import pick_links_by_tile


def pairs_of(rows, roads, segments, classes, subclasses=None):
    """``make_pairs`` with each line's class (``classes`` by id) and ``base_subclass``."""
    pairs = make_pairs(rows, roads, segments)
    pairs["class"] = pairs["id"].map(classes)
    pairs["base_class"] = pairs["base_id"].map(classes)
    if subclasses is not None:
        pairs["base_subclass"] = pairs["base_id"].map(subclasses)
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


def walk_beside(
    road_offset=1.0, road_from=0.0, road_to=100.0, walk_offset=6.0, kind="residential"
):
    """R along 100 m, Overture's road beside it over part of it, a footway 6 m off.

    The road pair is under the floor, so rule 3 (a road segment candidate on the same
    stretch) can't drop the footway: only rule 3b can.
    """
    roads = {"R": metric_line((0, 0), (100, 0))}
    segments = {
        "road": metric_line((road_from, road_offset), (road_to, road_offset)),
        "walk": metric_line((0, walk_offset), (100, walk_offset)),
    }
    a, b = road_from / 100, road_to / 100
    rows = [("R", "road", 0.3, a, b, 0, 1), ("R", "walk", 0.9, 0, 1, 0, 1)]
    classes = {"R": kind, "road": "residential", "walk": "footway"}
    return pairs_of(rows, roads, segments, classes)


class TestRoadwayBeside:
    def test_a_footway_beside_a_road_isnt_the_street(self):
        assert reasons(walk_beside())[("R", "walk")] == "roadway_beside"

    @pytest.mark.parametrize("kind", ["roads", "mixed"])
    def test_in_streets_and_mixed_networks(self, kind):
        assert reasons(walk_beside(), kind)[("R", "walk")] == "roadway_beside"

    def test_a_route_network_is_left_to_the_model(self):
        assert reasons(walk_beside(), "routes")[("R", "walk")] is None

    def test_a_path_drawn_as_a_street_with_no_road_beside_is_linked(self):
        """A pedestrian street, stair street or alley the city calls a street."""
        far = walk_beside(road_offset=40.0)
        assert reasons(far)[("R", "walk")] is None

    @pytest.mark.parametrize(
        "offset, refused",
        [(ROADWAY_BESIDE_M - 1, True), (ROADWAY_BESIDE_M + 1, False), (-7.0, True)],
    )
    def test_the_road_is_within_8_m(self, offset, refused):
        found = reasons(walk_beside(road_offset=offset))[("R", "walk")]
        assert (found == "roadway_beside") == refused

    @pytest.mark.parametrize("road_to, refused", [(40.0, False), (60.0, True)])
    def test_the_road_runs_beside_half_the_stretch(self, road_to, refused):
        found = reasons(walk_beside(road_to=road_to))[("R", "walk")]
        assert (found == "roadway_beside") == refused

    def test_a_road_across_isnt_beside(self):
        roads = {"R": metric_line((0, 0), (40, 0))}
        segments = {
            "across": metric_line((20, -30), (24, 30)),
            "walk": metric_line((0, 5), (40, 5)),
        }
        rows = [("R", "walk", 0.9, 0, 1, 0, 1)]
        classes = {"R": "residential", "across": "primary", "walk": "footway"}
        pairs = pairs_of(rows, roads, segments, classes)
        table = pd.DataFrame(
            {
                "id": list(segments),
                "geometry": [s.wkb for s in segments.values()],
                "class": [classes[s] for s in segments],
            }
        )
        assert reasons(pairs, segments=table)[("R", "walk")] is None

    def test_a_road_that_ends_where_a_footway_carries_the_street_on_keeps_the_link(
        self,
    ):
        """Overture's road stops and a footway carries the street on, end to end; one city
        line spans both. The city line's last 12 m are the footway's, though the road's end
        lies within 8 m of 3 of their 5 points: the road doesn't run beside them."""
        roads = {"R": metric_line((-100, 0), (12, 0))}
        segments = {
            "road": metric_line((-100, 0.5), (0, 0.5)),
            "walk": metric_line((0, 0.5), (60, 0.5)),
        }
        on_walk = 100 / 112
        rows = [
            ("R", "road", 0.9, 0, on_walk, 0, 1),
            ("R", "walk", 0.8, on_walk, 1, 0, 12 / 60),
        ]
        classes = {"R": "residential", "road": "residential", "walk": "footway"}
        found = reasons(pairs_of(rows, roads, segments, classes))
        assert found == {("R", "road"): None, ("R", "walk"): None}

    def test_a_road_that_runs_alongside_the_end_piece_refuses_it(self):
        """The same end piece, with Overture's road running on beside the footway. Its pair
        covers the first 100 m only, as in the case above, so rule 3 can't drop it."""
        roads = {"R": metric_line((-100, 0), (12, 0))}
        segments = {
            "road": metric_line((-100, 0.5), (40, 0.5)),
            "walk": metric_line((0, 5), (60, 5)),
        }
        on_walk = 100 / 112
        rows = [
            ("R", "road", 0.9, 0, on_walk, 0, 100 / 140),
            ("R", "walk", 0.8, on_walk, 1, 0, 12 / 60),
        ]
        classes = {"R": "residential", "road": "residential", "walk": "footway"}
        found = reasons(pairs_of(rows, roads, segments, classes))
        assert found[("R", "walk")] == "roadway_beside"

    def test_a_road_of_unknown_or_foot_class_isnt_a_road(self):
        for kind in ("unknown", "footway", None):
            pairs = walk_beside()
            pairs["base_class"] = np.where(pairs["base_id"] == "road", kind, "footway")
            assert reasons(pairs)[("R", "walk")] is None, kind

    def test_a_city_line_of_unknown_class_counts_as_a_street(self):
        """Hong Kong's file has no classes: its footway links move to the road beside."""
        roads = {"R": metric_line((0, 0), (100, 0))}
        segments = {
            "road": metric_line((0, 1), (100, 1)),
            "walk": metric_line((0, 4), (100, 4)),
        }
        rows = [("R", "road", 0.8, 0, 1, 0, 1), ("R", "walk", 0.9, 0, 1, 0, 1)]
        classes = {"R": "unknown", "road": "primary", "walk": "footway"}
        pairs = pairs_of(rows, roads, segments, classes)
        assert reasons(pairs, "routes") == {
            ("R", "road"): "conflict",
            ("R", "walk"): None,
        }
        assert reasons(pairs) == {("R", "road"): None, ("R", "walk"): "roadway_beside"}

    def test_a_city_foot_line_is_never_refused(self):
        assert reasons(walk_beside(kind="footway"))[("R", "walk")] is None

    def test_a_road_that_is_no_candidate_still_counts(self):
        """The test reads the segments' network, not the candidates: a road segment whose
        only pair is with a road 2 km away, in another tile, is beside R all the same."""
        pairs = road_beside_paired_far()
        assert reasons(pairs)[("R", "walk")] == "roadway_beside"


class TestSidewalkSegment:
    @pytest.mark.parametrize(
        "subclass, refused",
        [
            ("sidewalk", True),
            ("crosswalk", True),
            ("cycle_crossing", True),
            (" Sidewalk ", True),
            ("alley", False),
            (None, False),
        ],
    )
    def test_an_overture_sidewalk_never_links_to_a_street(self, subclass, refused):
        pairs = walk_beside(road_offset=40.0)  # no road beside
        pairs["base_subclass"] = np.where(pairs["base_id"] == "walk", subclass, None)
        found = reasons(pairs)[("R", "walk")]
        assert (found == "sidewalk_segment") == refused

    @pytest.mark.parametrize("segment_class", ["unknown", None, "residential"])
    def test_the_subclass_alone_says_sidewalk(self, segment_class):
        """Overture gives these subclasses only to foot and cycle ways; the subclass is
        enough even where the segment's class is missing."""
        pairs = walk_beside(road_offset=40.0)
        pairs["base_class"] = np.where(
            pairs["base_id"] == "walk", segment_class, pairs["base_class"]
        )
        pairs["base_subclass"] = np.where(pairs["base_id"] == "walk", "sidewalk", None)
        assert reasons(pairs)[("R", "walk")] == "sidewalk_segment"

    def test_it_comes_before_the_roadway_beside(self):
        pairs = walk_beside()
        pairs["base_subclass"] = "sidewalk"
        assert reasons(pairs)[("R", "walk")] == "sidewalk_segment"

    def test_a_sidewalk_still_links_to_a_city_foot_line(self):
        pairs = walk_beside(road_offset=40.0, kind="footway")
        pairs["base_subclass"] = "sidewalk"
        assert reasons(pairs)[("R", "walk")] is None

    def test_a_route_network_is_left_to_the_model(self):
        pairs = walk_beside(road_offset=40.0)
        pairs["base_subclass"] = "sidewalk"
        assert reasons(pairs, "routes")[("R", "walk")] is None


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
        assert {"sidewalk_network", "sidewalk_segment", "roadway_beside"} <= set(
            DROP_REASONS
        )

    def test_in_metres_too(self):
        pairs = walk_beside()
        lines = {}
        for column, ids in (("geometry", "id"), ("base_geometry", "base_id")):
            for i, wkb in zip(pairs[ids], pairs[column], strict=True):
                lines[i] = wkb
        road_ids, segment_ids = ["R"], ["road", "walk"]
        roads_m, segments_m = project_area_to_metres(
            shapely.from_wkb([lines[i] for i in road_ids]),
            shapely.from_wkb([lines[i] for i in segment_ids]),
        )
        roads = Network(road_ids, roads_m, ["residential"])
        segments = Network(segment_ids, segments_m, ["residential", "footway"])
        every = pick_links_in_metres(pairs, roads, segments, keep_dropped=True)
        assert every["drop_reason"].tolist() == ["below_floor", "roadway_beside"]
        every = pick_links_in_metres(
            pairs, roads, segments, keep_dropped=True, network_kind="routes"
        )
        assert every["drop_reason"].tolist() == ["below_floor", None]
