"""Link picking's optional inputs and outputs: junctions, drop reasons, other columns."""

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import (
    AREAS,
    derived_junctions,
    example_pairs,
    make_pairs,
    metric_line,
    street_junction,
)
from shapely import LineString

from crosswalk_engine.links import (
    DROP_REASONS,
    Network,
    find_junctions,
    pick_links,
    pick_links_in_metres,
)
from crosswalk_engine.projection import project_area_to_metres


@pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
def test_given_junctions_that_match_give_the_same_links(area):
    pairs = example_pairs(area)
    floor = area["min_probability"]
    road_junctions, segment_junctions = derived_junctions(pairs)
    assert len(road_junctions) and len(segment_junctions)
    given = pick_links(
        pairs, floor, road_junctions=road_junctions, segment_junctions=segment_junctions
    )
    pd.testing.assert_frame_equal(given, pick_links(pairs, floor))
    every = pick_links(
        pairs,
        floor,
        road_junctions=road_junctions,
        segment_junctions=segment_junctions,
        keep_dropped=True,
    )
    pd.testing.assert_frame_equal(every, pick_links(pairs, floor, keep_dropped=True))
    # Junctions far from the area change nothing, and don't make it too wide.
    far = pd.DataFrame({"geometry": [shapely.to_wkb(shapely.Point(0.0, 0.0))]})
    wider = pick_links(
        pairs,
        floor,
        road_junctions=pd.concat([road_junctions, far]),
        segment_junctions=pd.concat([far, segment_junctions]),
    )
    pd.testing.assert_frame_equal(wider, pick_links(pairs, floor))


def test_given_junctions_count_where_derived_ones_would_be_missing():
    """Without the networks' other lines, only given junctions show the shifted one."""
    roads, segments = street_junction(0), street_junction(8)
    pairs = make_pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)
    assert len(pick_links(pairs)) == 1  # the pair's own lines show no junction

    def junction(x):
        return pd.DataFrame(
            {"geometry": [shapely.to_wkb(metric_line((x, 0), (x, 0)).centroid)]}
        )

    links = pick_links(pairs, road_junctions=junction(0), segment_junctions=junction(8))
    assert links.empty
    every = pick_links(
        pairs,
        road_junctions=junction(0),
        segment_junctions=junction(8),
        keep_dropped=True,
    )
    assert every["drop_reason"].tolist() == ["shifted_junction"]


def test_junctions_in_metres():
    roads, segments = street_junction(0), street_junction(8)
    pairs = make_pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)
    road_lines, segment_lines = project_area_to_metres(
        np.array(list(roads.values())), np.array(list(segments.values()))
    )
    given = [find_junctions(road_lines), find_junctions(segment_lines)]
    assert [len(j) for j in given] == [1, 1]
    networks = [
        Network(list(lines), projected, None, junctions)
        for lines, projected, junctions in zip(
            (roads, segments), (road_lines, segment_lines), given, strict=True
        )
    ]
    found = pick_links_in_metres(pairs, *networks)
    assert found.empty
    networks = [Network(n.ids, n.lines, n.classes, np.empty((0, 2))) for n in networks]
    assert len(pick_links_in_metres(pairs, *networks)) == 1  # no junction given: none


def test_junctions_must_be_points_with_geometry():
    roads, segments = street_junction(0), street_junction(8)
    pairs = make_pairs([("east", "west", 0.9, 0, 0.08, 0.92, 1)], roads, segments)
    with pytest.raises(
        ValueError, match="road_junctions is missing the columns geometry"
    ):
        pick_links(pairs, road_junctions=pd.DataFrame({"wkb": []}))
    # A line among the junctions is no junction.
    lines = pd.DataFrame({"geometry": [shapely.to_wkb(roads["side"])]})
    assert len(pick_links(pairs, road_junctions=lines, segment_junctions=lines)) == 1


class TestDropReasons:
    def test_every_row_and_why(self):
        roads = {
            "t": metric_line((0, 0), (100, 0)),
            "u": metric_line((0, 40), (100, 40)),
        }
        segments = {
            "near": metric_line((0, 1), (100, 1)),
            "far": metric_line((0, 12), (100, 12)),
            "side": metric_line((98, 0), (98, 80)),
            "low": metric_line((0, 41), (100, 41)),
        }
        rows = [
            ("t", "near", 0.9, 0, 1, 0, 1),
            ("t", "near", 0.7, 0, 1, 0, 1),
            ("t", "far", 0.8, 0, 1, 0, 1),
            ("t", "side", 0.9, 0.97, 0.99, 0, 0.02),
            ("u", "low", 0.3, 0, 1, 0, 1),
            ("u", "near", np.nan, np.nan, np.nan, np.nan, np.nan),
        ]
        pairs = make_pairs(rows, roads, segments)
        pairs.index = [5, 4, 3, 2, 1, 0]
        every = pick_links(pairs, keep_dropped=True)
        assert every.index.tolist() == [5, 4, 3, 2, 1, 0]
        assert list(every.columns) == [
            *pairs.columns,
            "group",
            "component",
            "drop_reason",
        ]
        assert every["drop_reason"].tolist() == [
            None,
            "repeated_pair",
            "conflict",
            "sliver",
            "below_floor",
            "no_probability",
        ]
        assert every["group"].notna().tolist() == [
            True,
            False,
            False,
            False,
            False,
            False,
        ]
        assert every["component"].dtype == "Int64"
        links = pick_links(pairs)
        pd.testing.assert_frame_equal(
            every[every["drop_reason"].isna()].drop(columns="drop_reason"),
            links.astype({"component": "Int64"}),
        )

    def test_short_pieces(self):
        roads = {
            "long": metric_line((0, 1), (100, 1)),
            "piece": metric_line((40, 5), (48, 5)),
        }
        segments = {"r": metric_line((0, 0), (100, 0))}
        rows = [("long", "r", 0.8, 0, 1, 0, 1), ("piece", "r", 0.95, 0, 1, 0.4, 0.48)]
        every = pick_links(make_pairs(rows, roads, segments), keep_dropped=True)
        assert every["drop_reason"].tolist() == [None, "short_piece"]

    def test_unusable_rows(self):
        roads = {"t": metric_line((0, 0), (100, 0))}
        segments = {
            "s": metric_line((0, 1), (100, 1)),
            "rail": metric_line((0, 2), (100, 2)),
        }
        rows = [("t", "s", 0.9, 0, 1, 0, 1), ("t", "rail", 0.9, 0, 1, 0, 1)]
        pairs = make_pairs(rows, roads, segments).assign(base_subtype=["road", "rail"])
        every = pick_links(pairs, keep_dropped=True)
        assert every["drop_reason"].tolist() == [None, "unusable"]
        pairs.loc[0, "geometry"] = None
        assert (
            pick_links(pairs, keep_dropped=True)["drop_reason"].tolist()
            == ["unusable"] * 2
        )

    @pytest.mark.parametrize("area", AREAS, ids=lambda area: area["place"])
    def test_the_examples_say_why(self, area):
        pairs = example_pairs(area)
        every = pick_links(pairs, area["min_probability"], keep_dropped=True)
        assert set(every["drop_reason"].dropna()) <= set(DROP_REASONS)
        assert every["drop_reason"].notna().sum() == len(pairs) - len(
            pick_links(pairs, area["min_probability"])
        )

    def test_the_output_column_must_be_free(self):
        roads, segments = (
            {"t": metric_line((0, 0), (100, 0))},
            {"s": metric_line((0, 1), (100, 1))},
        )
        pairs = make_pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments).assign(
            drop_reason="x"
        )
        assert len(pick_links(pairs)) == 1  # only taken with keep_dropped
        with pytest.raises(ValueError, match="drop_reason"):
            pick_links(pairs, keep_dropped=True)


def test_other_columns_come_through_untouched():
    roads, segments = (
        {"t": metric_line((0, 0), (100, 0))},
        {"s": metric_line((0, 1), (100, 1))},
    )
    pairs = make_pairs([("t", "s", 0.9, 0, 1, 0, 1)], roads, segments)
    extra = {
        "source_row": pd.Series([10**15 + 1], dtype="int64"),
        "attributes": pd.Series([{"surface": "paved", "lanes": [2, 3]}], dtype=object),
        "raw_wkb": pd.Series([b"\x00\x01"], dtype=object),
        "when": pd.Series(pd.to_datetime(["2026-12-10T12:00:00Z"])),
    }
    pairs = pairs.assign(**extra)
    for keep_dropped in (False, True):
        links = pick_links(pairs, keep_dropped=keep_dropped)
        for name, values in extra.items():
            pd.testing.assert_series_equal(links[name], values, check_names=False)


def test_foot_and_service_ways_make_no_junctions():
    arms = [LineString([(0, 0), (x, y)]) for x, y in ((100, 0), (-100, 0), (0, 100))]
    assert len(find_junctions(arms)) == 1
    for kind in ("footway", "service"):
        assert find_junctions(arms, [kind] * 3).shape == (0, 2)
