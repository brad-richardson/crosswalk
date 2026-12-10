"""Picking links from scored pairs, in longitude and latitude."""

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.links import Network, pick_links, pick_links_in_metres
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import project_area_to_metres
from crosswalk_engine.scoring import score_pairs
from pyproj import Transformer
from shapely import LineString

from crosswalk.spark import spark_manifest, spark_model_json

# Metres east and north of a point in Missoula, to longitude and latitude.
TO_DEGREES = Transformer.from_crs(32612, 4326, always_xy=True)
ORIGIN = (272_000.0, 5_193_000.0)


def _line(*xy, origin=ORIGIN, to_degrees=TO_DEGREES):
    coords = np.array(xy, dtype=float) + origin
    return LineString(np.column_stack(to_degrees.transform(*coords.T)))


def _pairs(rows, roads, segments):
    """``rows`` is (road, segment, probability, start, end, base_start, base_end)."""
    table = pd.DataFrame(
        rows, columns=["id", "base_id", "probability", "start", "end", "base_start", "base_end"]
    )
    table["geometry"] = [shapely.to_wkb(roads[i]) for i in table["id"]]
    table["base_geometry"] = [shapely.to_wkb(segments[i]) for i in table["base_id"]]
    return table


def test_a_road_links_to_every_segment_along_it():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"a": _line((0, 1), (60, 1)), "b": _line((60, 1), (100, 1))}
    pairs = _pairs([("t", "a", 0.9, 0, 0.6, 0, 1), ("t", "b", 0.6, 0.6, 1, 0, 1)], roads, segments)
    pairs.index = [10, 20]
    links = pick_links(pairs)
    assert links.index.tolist() == [10, 20]
    assert list(links.columns) == [*pairs.columns, "group"]
    assert links["group"].nunique() == 1
    assert len(links["group"].iloc[0]) == 8


def test_only_the_best_segment_gets_a_stretch():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"near": _line((0, 1), (100, 1)), "far": _line((0, 12), (100, 12))}
    pairs = _pairs([("t", "near", 0.9, 0, 1, 0, 1), ("t", "far", 0.8, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs)["base_id"].tolist() == ["near"]


def test_the_floor_is_the_callers():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.4, 0, 1, 0, 1)], roads, segments)
    assert pick_links(pairs).empty
    assert len(pick_links(pairs, min_probability=0.3)) == 1


def test_unusable_rows_are_never_chosen():
    roads = {"t": _line((0, 0), (100, 0)), "u": _line((0, 30), (100, 30))}
    segments = {"s": _line((0, 1), (100, 1)), "v": _line((0, 31), (100, 31))}
    pairs = _pairs(
        [("t", "s", np.nan, np.nan, np.nan, np.nan, np.nan), ("u", "v", 0.9, 0, 1, 0, 1)],
        roads,
        segments,
    )
    pairs.loc[1, "base_geometry"] = b"broken"
    assert pick_links(pairs).empty


def test_a_junction_sliver_is_never_a_link():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"side": _line((98, 0), (98, 80))}
    pairs = _pairs([("t", "side", 0.9, 0.97, 0.99, 0, 0.02)], roads, segments)
    assert pick_links(pairs).empty


@pytest.mark.parametrize(("north", "south", "links"), [("forward", "forward", 2), (None, None, 1)])
def test_a_centreline_links_to_both_one_way_carriageways(north, south, links):
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"n": _line((0, 6), (100, 6)), "s": _line((100, -6), (0, -6))}
    pairs = _pairs([("t", "n", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments)
    pairs["base_oneway"] = [north, south]
    assert len(pick_links(pairs)) == links


def test_same_links_in_degrees_as_in_metres():
    rng = np.random.default_rng(0)
    roads, segments, rows = {}, {}, []
    for k in range(30):
        x, y = k % 6 * 100.0, k // 6 * 100.0
        roads[f"t{k}"] = [(x, y), (x + 100, y)]
        cut = rng.uniform(20, 80)
        segments[f"a{k}"] = [(x + 3, y + 2), (x + cut, y + 2)]
        segments[f"b{k}"] = [(x + cut, y + 2), (x + 103, y + 2)]
        segments[f"w{k}"] = [(x, y - 8), (x + 100, y - 8)]
        rows += [
            (f"t{k}", f"a{k}", rng.uniform(0.5, 1), 0.03, cut / 100, 0, 1),
            (f"t{k}", f"b{k}", rng.uniform(0.5, 1), cut / 100, 1, 0, 0.97),
            (f"t{k}", f"w{k}", rng.uniform(0.5, 1), 0, 1, 0, 1),
        ]
        if k:
            rows.append((f"t{k}", f"b{k - 1}", rng.uniform(0.5, 1), 0, 0.03, 0.96, 1))
    in_degrees = _pairs(
        rows,
        {k: _line(*v) for k, v in roads.items()},
        {k: _line(*v) for k, v in segments.items()},
    )
    in_degrees["base_class"] = [
        "footway" if b.startswith("w") else "primary" for b in in_degrees.base_id
    ]
    expected = pick_links_in_metres(
        in_degrees,
        Network(list(roads), [LineString(v) for v in roads.values()]),
        Network(
            list(segments),
            [LineString(v) for v in segments.values()],
            ["footway" if k.startswith("w") else "primary" for k in segments],
        ),
    )
    found = pick_links(in_degrees)
    assert found.index.tolist() == expected.index.tolist()
    assert found["group"].tolist() == expected["group"].tolist()
    assert len(found) >= 30


def test_unknown_ids_are_an_error():
    pairs = pd.DataFrame(
        {"id": ["t"], "base_id": ["s"], "probability": [0.9]}
        | dict.fromkeys(["start", "base_start"], [0.0])
        | dict.fromkeys(["end", "base_end"], [1.0])
    )
    nobody = Network([], [])
    with pytest.raises(ValueError, match="aren't in the network"):
        pick_links_in_metres(pairs, nobody, nobody)


def test_scored_pairs_go_straight_in():
    model = MatchModel.load(spark_model_json().encode(), spark_manifest())
    roads = {"t": _line((0, 0), (200, 0))}
    segments = {"a": _line((0, 2), (120, 2)), "b": _line((120, 2), (200, 2))}
    pairs = _pairs([("t", "a", 0, 0, 0, 0, 0), ("t", "b", 0, 0, 0, 0, 0)], roads, segments)
    pairs = pairs[["id", "base_id", "geometry", "base_geometry"]].copy()
    pairs["class"] = pairs["base_class"] = "residential"
    scored = pairs.join(score_pairs(pairs, model).drop(columns=["id", "base_id"]))
    assert set(pick_links(scored, min_probability=0.1)["base_id"]) == {"a", "b"}


def test_an_area_across_the_antimeridian_keeps_one_zone():
    east = LineString([(179.999, 10), (180, 10)])
    west = LineString([(-180, 10), (-179.999, 10)])
    projected_east, projected_west = project_area_to_metres(np.array([east]), np.array([west]))
    end, start = shapely.get_point(projected_east[0], -1), shapely.get_point(projected_west[0], 0)
    assert shapely.distance(end, start) < 1e-6
    assert 100 < shapely.length(projected_east[0]) < 120


def test_a_broken_copy_of_a_line_is_skipped():
    roads = {"t": _line((0, 0), (100, 0))}
    segments = {"s": _line((0, 1), (100, 1))}
    pairs = _pairs([("t", "s", 0.9, 0, 1, 0, 1), ("t", "s", 0.8, 0, 1, 0, 1)], roads, segments)
    pairs.loc[0, "base_geometry"] = None
    assert pick_links(pairs).index.tolist() == [1]
