import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely import LineString

from crosswalk.config import MatcherSettings, settings
from crosswalk.matching.interval_assignment import assign_links_by_interval
from crosswalk.matching.types import MatchDecision, MatchResult, MatchType
from crosswalk.pipeline import runner


def network(lines, crs="EPSG:32613"):
    """Build a network from ``{id: (class, coordinates[, one-way direction])}``."""
    rows = [(i, c, LineString(xy), (way or [None])[0]) for i, (c, xy, *way) in lines.items()]
    ids, classes, geometry, oneway = zip(*rows, strict=True)
    between = [[{"between": [0.0, 1.0], "value": value}] for value in oneway]
    data = {"id": ids, "class": classes, "oneway_lr": between}
    return gpd.GeoDataFrame(data, geometry=list(geometry), crs=crs)


def candidate(ref, target, confidence, ref_span=(0, 1), target_span=(0, 1)):
    return MatchResult(
        ref,
        target,
        MatchDecision.MATCH,
        confidence,
        {},
        {},
        gers_start_frac=ref_span[0],
        gers_end_frac=ref_span[1],
        local_start_frac=target_span[0],
        local_end_frac=target_span[1],
    )


def pick(candidates, reference, target):
    links = assign_links_by_interval(candidates, reference, target, target_id_column="id")
    return {(link.ref_id, link.target_id) for link in links}


STREET = network({"t": ("residential", [(0, 0), (100, 0)])})


def test_line_links_to_every_segment_along_it():
    reference = network(
        {"a": ("residential", [(0, 1), (60, 1)]), "b": ("residential", [(60, 1), (100, 1)])}
    )
    candidates = [
        candidate("a", "t", 0.9, target_span=(0, 0.6)),
        candidate("b", "t", 0.6, target_span=(0.6, 1)),
    ]
    links = assign_links_by_interval(candidates, reference, STREET, target_id_column="id")
    assert {link.ref_id for link in links} == {"a", "b"}
    assert {link.decision for link in links} == {MatchDecision.MATCH}
    assert {link.features["match_type"] for link in links} == {MatchType.N_TO_ONE}
    assert len({link.features["group_id"] for link in links}) == 1


def test_only_the_best_road_gets_a_stretch():
    reference = network(
        {"near": ("residential", [(0, 1), (100, 1)]), "far": ("service", [(0, 12), (100, 12)])}
    )
    candidates = [candidate("near", "t", 0.9), candidate("far", "t", 0.8)]
    assert pick(candidates, reference, STREET) == {("near", "t")}
    assert pick(candidates[::-1], reference, STREET) == {("near", "t")}


def test_two_segments_beat_one_longer_rival():
    lines = {"a": (0, 60), "b": (60, 120), "rival": (20, 100)}
    reference = network({k: ("residential", [(x, 1), (y, 1)]) for k, (x, y) in lines.items()})
    target = network({"t": ("residential", [(0, 0), (120, 0)])})
    candidates = [
        candidate(k, "t", 0.9, target_span=(x / 120, y / 120)) for k, (x, y) in lines.items()
    ]
    assert pick(candidates, reference, target) == {("a", "t"), ("b", "t")}


def test_parallel_target_lines_both_link():
    reference = network({"r": ("primary", [(0, 0), (100, 0)])})
    target = network(
        {"north": ("primary", [(0, 4), (100, 4)]), "south": ("primary", [(0, -4), (100, -4)])}
    )
    candidates = [candidate("r", "north", 0.9), candidate("r", "south", 0.7)]
    assert pick(candidates, reference, target) == {("r", "north"), ("r", "south")}


def test_parallel_target_lines_split_at_different_points_all_link():
    reference = network({"r": ("primary", [(0, 0), (200, 0)])})
    spans = {"n1": (0, 60, 4), "n2": (60, 200, 4), "s1": (0, 100, -4), "s2": (100, 200, -4)}
    target = network({k: ("primary", [(a, y), (b, y)]) for k, (a, b, y) in spans.items()})
    candidates = [candidate("r", k, 0.9, (a / 200, b / 200)) for k, (a, b, _) in spans.items()]
    assert pick(candidates, reference, target) == {("r", k) for k in spans}


@pytest.mark.parametrize(("length", "linked"), [(8, False), (12, True)])
def test_short_piece_gives_way_to_a_longer_line_on_the_same_stretch(length, linked):
    reference = network({"r": ("primary", [(0, 0), (100, 0)])})
    piece = ("primary", [(40, 5), (40 + length, 5)])
    target = network({"long": ("primary", [(0, 1), (100, 1)]), "piece": piece})
    span = (0.4, 0.4 + length / 100)
    candidates = [candidate("r", "long", 0.8), candidate("r", "piece", 0.95, span)]
    expected = {("r", "long"), ("r", "piece")} if linked else {("r", "long")}
    assert pick(candidates, reference, target) == expected


@pytest.mark.parametrize(("length", "confidence"), [(30, 0.6), (100, 0.53)])
def test_short_piece_never_removes_the_longer_line(length, confidence):
    reference = network({"r": ("primary", [(0, 0), (length, 0)])})
    piece = ("primary", [(10, 5), (18, 5)])
    target = network({"long": ("primary", [(0, 1), (length, 1)]), "piece": piece})
    span = (10 / length, 18 / length)
    candidates = [candidate("r", "long", confidence), candidate("r", "piece", 0.95, span)]
    assert pick(candidates, reference, target) == {("r", "long")}


def test_many_short_pieces_never_remove_the_longer_line():
    reference = network({"r": ("primary", [(0, 0), (100, 0)])})
    pieces = {f"p{x}": ("primary", [(x, 5), (x + 9, 5)]) for x in range(5, 100, 19)}
    target = network({"long": ("primary", [(0, 1), (100, 1)]), **pieces})
    spans = {k: (line[0][0] / 100, line[1][0] / 100) for k, (_, line) in pieces.items()}
    candidates = [candidate("r", k, 0.99, span) for k, span in spans.items()]
    candidates.append(candidate("r", "long", 0.7))
    assert pick(candidates, reference, target) == {("r", "long")}


def test_dropped_short_piece_can_link_to_another_road():
    reference = network(
        {"main": ("primary", [(0, 0), (100, 0)]), "side": ("service", [(40, 8), (48, 8)])}
    )
    target = network(
        {"long": ("primary", [(0, 1), (100, 1)]), "piece": ("service", [(40, 5), (48, 5)])}
    )
    candidates = [
        candidate("main", "long", 0.9),
        candidate("main", "piece", 0.95, (0.4, 0.48)),
        candidate("side", "piece", 0.8),
    ]
    assert pick(candidates, reference, target) == {("main", "long"), ("side", "piece")}


def test_short_piece_links_when_nothing_else_covers_the_stretch():
    reference = network({"r": ("primary", [(0, 0), (100, 0)])})
    target = network({"a": ("primary", [(0, 1), (92, 1)]), "b": ("primary", [(92, 1), (100, 1)])})
    candidates = [candidate("r", "a", 0.9, (0, 0.92)), candidate("r", "b", 0.8, (0.92, 1))]
    assert pick(candidates, reference, target) == {("r", "a"), ("r", "b")}


@pytest.mark.parametrize(
    ("north", "south", "expected"),
    [("backward", "forward", 2), ("forward", "forward", 1), (None, None, 1)],
)
def test_centreline_links_to_both_one_way_carriageways(north, south, expected):
    reference = network(
        {
            "north": ("primary", [(0, 6), (100, 6)], north),
            "south": ("primary", [(0, -6), (100, -6)], south),
        }
    )
    candidates = [candidate("north", "t", 0.9), candidate("south", "t", 0.8)]
    assert len(pick(candidates, reference, STREET)) == expected


@pytest.mark.parametrize(
    ("street", "road_confidence", "expected"),
    [
        ("residential", 0.6, "road"),
        ("unknown", 0.6, "walk"),
        (None, 0.6, "walk"),
        ("unknown", 0.94, "road"),
        ("sidewalk", 0.94, "walk"),
    ],
)
def test_street_with_a_road_never_links_to_a_sidewalk(street, road_confidence, expected):
    """Rule 3. The road is 10 m off, past rule 3b's 8 m, which would drop the footway."""
    reference = network(
        {"road": ("tertiary", [(0, 10), (100, 10)]), "walk": ("footway", [(0, -5), (100, -5)])}
    )
    target = network({"t": (street, [(0, 0), (100, 0)])})
    candidates = [candidate("walk", "t", 0.95), candidate("road", "t", road_confidence)]
    assert pick(candidates, reference, target) == {(expected, "t")}


@pytest.mark.parametrize("dtype", ["object", "string", "category"])
def test_missing_class_is_unknown_in_every_column_type(dtype):
    reference = network(
        {"road": ("tertiary", [(0, 10), (100, 10)]), "walk": ("footway", [(0, -5), (100, -5)])}
    )
    target = network({"t": (None, [(0, 0), (100, 0)])}).astype({"class": dtype})
    candidates = [candidate("walk", "t", 0.98), candidate("road", "t", 0.51)]
    assert pick(candidates, reference, target) == {("walk", "t")}


@pytest.mark.parametrize("street", ["unknown", None, "residential"])
def test_a_road_beside_the_street_takes_it_from_a_footway(street):
    """Rule 3b: with Overture's road 4 m off, the footway isn't the street's, however
    likely, even where the street's class is unknown."""
    reference = network(
        {"road": ("tertiary", [(0, 4), (100, 4)]), "walk": ("footway", [(0, -5), (100, -5)])}
    )
    target = network({"t": (street, [(0, 0), (100, 0)])})
    candidates = [candidate("walk", "t", 0.98), candidate("road", "t", 0.51)]
    assert pick(candidates, reference, target) == {("road", "t")}


def test_street_links_to_a_footway_that_is_the_only_way_there():
    reference = network({"walk": ("footway", [(0, 1), (100, 1)])})
    assert pick([candidate("walk", "t", 0.7)], reference, STREET) == {("walk", "t")}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("shift", "linked"), [(8, False), (12, True)])
def test_overlap_from_a_shifted_junction(shift, linked, reverse):
    def blocks(x, name):
        west, east = [(x - 100, 0), (x, 0)], [(x, 0), (x + 100, 0)]
        return {
            f"{name}_west": ("residential", west[::-1] if reverse and name == "r" else west),
            f"{name}_east": ("residential", east),
            f"{name}_side": ("residential", [(x, 0), (x, 80)]),
        }

    part = shift / 100
    ref_span = (0, part) if reverse else (1 - part, 1)
    candidates = [candidate("r_west", "t_east", 0.9, ref_span, (0, part))]
    found = pick(candidates, network(blocks(shift, "r")), network(blocks(0, "t")))
    assert found == ({("r_west", "t_east")} if linked else set())


def test_short_overlap_without_a_junction_stays():
    reference = network({"r": ("residential", [(0, 0), (100, 0)])})
    target = network({"t": ("residential", [(92, 0), (200, 0)])})
    candidates = [candidate("r", "t", 0.9, (0.92, 1), (0, 8 / 108))]
    assert pick(candidates, reference, target) == {("r", "t")}


def test_low_missing_and_repeated_confidences():
    reference = network({k: ("residential", [(0, y), (100, y)]) for y, k in enumerate("abc")})
    candidates = [candidate("a", "t", 0.49), candidate("b", "t", np.nan)]
    assert pick(candidates, reference, STREET) == set()
    links = assign_links_by_interval(
        [candidate("c", "t", 0.6), candidate("c", "t", 0.8)],
        reference,
        STREET,
        target_id_column="id",
    )
    assert [link.confidence for link in links] == [0.8]


def test_loop_that_closes_at_the_street_end_is_a_junction():
    def blocks(x):
        loop = [(x, 0), (x + 40, 0), (x + 40, 60), (x, 60), (x, 0)]
        return {"street": ("residential", [(x - 100, 0), (x, 0)]), "loop": ("residential", loop)}

    candidates = [candidate("street", "loop", 0.9, (0.92, 1), (0, 8 / 200))]
    assert pick(candidates, network(blocks(8)), network(blocks(0))) == set()


def test_missing_fractions_mean_the_whole_line():
    reference = network({"r": ("residential", [(0, 1), (100, 1)])})
    for missing in (None, np.nan):
        whole = candidate("r", "t", 0.9, (missing, missing), (missing, missing))
        assert pick([whole], reference, STREET) == {("r", "t")}


def test_unknown_id_is_an_error():
    with pytest.raises(ValueError, match="aren't in the network"):
        pick([candidate("gone", "t", 0.9)], STREET, STREET)


def test_every_link_is_a_match(monkeypatch):
    monkeypatch.setattr(settings, "optimizer_review_threshold", 0.7)
    reference = network(
        {"a": ("residential", [(0, 1), (50, 1)]), "b": ("residential", [(50, 1), (100, 1)])}
    )
    spans = {"a": (0, 0.5), "b": (0.5, 1)}
    candidates = [candidate(k, "t", 0.6, target_span=span) for k, span in spans.items()]
    links = assign_links_by_interval(candidates, reference, STREET, target_id_column="id")
    assert [link.decision for link in links] == [MatchDecision.MATCH] * 2


def test_input_results_are_not_changed():
    reference = network({"r": ("residential", [(0, 1), (100, 1)])})
    result = candidate("r", "t", 0.9)
    result.decision = MatchDecision.REVIEW
    pick([result], reference, STREET)
    assert result.decision == MatchDecision.REVIEW


def test_needs_metres():
    lonlat = network({"t": ("residential", [(0, 0), (0.001, 0)])}, crs="EPSG:4326")
    with pytest.raises(ValueError, match="metric"):
        pick([candidate("t", "t", 0.9)], lonlat, lonlat)


def test_is_off_by_default():
    assert MatcherSettings.model_fields["link_assignment"].default == "grouping"


@pytest.mark.parametrize(("mode", "expected"), [("grouping", {"a"}), ("interval", {"a", "b"})])
def test_pipeline_uses_the_setting_and_skips_the_prune(monkeypatch, tmp_path, mode, expected):
    monkeypatch.setattr(settings, "link_assignment", mode)
    monkeypatch.setattr(runner, "_effective_prune_threshold", lambda *_: 0.96)
    monkeypatch.setattr(runner, "_effective_glue_min_confidence", lambda *_: 0.5)
    reference = network(
        {"a": ("residential", [(0, 1), (60, 1)]), "b": ("residential", [(60, 1), (100, 1)])}
    )
    candidates = [
        candidate("a", "t", 0.99, target_span=(0, 0.6)),
        candidate("b", "t", 0.9, target_span=(0.6, 1)),
    ]
    runner.optimize_and_export(
        candidates,
        reference,
        STREET,
        reference.to_crs(4326),
        STREET.to_crs(4326),
        tmp_path / "bridge.parquet",
        prune_dataset_key="anything",
    )
    assert set(pd.read_parquet(tmp_path / "bridge.parquet").gers_id) == expected


@pytest.mark.parametrize("dataset", ["us_boston_streets", "us_seattle_sidewalks"])
def test_the_pipeline_passes_the_dataset_s_network_kind(monkeypatch, tmp_path, dataset):
    """``optimize_and_export`` picks with the network kind its dataset declares."""
    from crosswalk.matching import interval_assignment

    seen = []
    real = interval_assignment.assign_links_by_interval

    def spy(*args, network_kind, **kwargs):
        seen.append(network_kind)
        return real(*args, network_kind=network_kind, **kwargs)

    monkeypatch.setattr(interval_assignment, "assign_links_by_interval", spy)
    monkeypatch.setattr(settings, "link_assignment", "interval")
    monkeypatch.setattr(runner, "_effective_prune_threshold", lambda *_: 0.96)
    monkeypatch.setattr(runner, "_effective_glue_min_confidence", lambda *_: 0.5)
    reference = network({"road": ("residential", [(0, 3), (100, 3)])})
    runner.optimize_and_export(
        [candidate("road", "t", 0.9)],
        reference,
        STREET,
        reference.to_crs(4326),
        STREET.to_crs(4326),
        tmp_path / "bridge.parquet",
        prune_dataset_key=dataset,
    )
    assert seen == ["sidewalks" if "sidewalks" in dataset else "roads"]


def test_a_footway_beside_a_road_is_refused_unless_the_network_holds_routes():
    """The engine's rule 3b: a footway 5 m off a street with Overture's road on it (under
    the floor here, so rule 3 can't drop the footway) isn't the street's link."""
    reference = network(
        {"road": ("residential", [(0, 1), (100, 1)]), "walk": ("footway", [(0, 5), (100, 5)])}
    )
    candidates = [candidate("road", "t", 0.4), candidate("walk", "t", 0.9)]
    assert pick(candidates, reference, STREET) == set()
    links = assign_links_by_interval(
        candidates, reference, STREET, target_id_column="id", network_kind="routes"
    )
    assert {(link.ref_id, link.target_id) for link in links} == {("walk", "t")}


def test_an_overture_sidewalk_is_read_from_the_subclass():
    reference = network({"walk": ("footway", [(0, 30), (100, 30)])})
    candidates = [candidate("walk", "t", 0.9)]
    assert pick(candidates, reference, STREET) == {("walk", "t")}
    reference["subclass"] = ["sidewalk"]
    assert pick(candidates, reference, STREET) == set()


def test_a_sidewalk_inventory_never_links_to_a_street():
    sidewalk = network({"s": ("footway", [(0, 0), (100, 0)])})
    reference = network({"road": ("residential", [(0, 3), (100, 3)])})
    candidates = [candidate("road", "s", 0.9)]
    assert pick(candidates, reference, sidewalk) == {("road", "s")}
    links = assign_links_by_interval(
        candidates, reference, sidewalk, target_id_column="id", network_kind="sidewalks"
    )
    assert links == []
