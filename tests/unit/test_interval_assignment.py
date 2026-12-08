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


def test_targets_that_share_a_small_part_of_a_reference_line_compete():
    reference = network({"r": ("primary", [(0, 0), (100, 0)])})
    target = network(
        {"long": ("primary", [(0, 1), (90, 1)]), "other": ("primary", [(70, 2), (120, 2)])}
    )
    candidates = [
        candidate("r", "long", 0.9, ref_span=(0, 0.9)),
        candidate("r", "other", 0.9, ref_span=(0.7, 1), target_span=(0, 0.6)),
    ]
    assert pick(candidates, reference, target) == {("r", "long")}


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


def test_street_never_falls_back_to_a_sidewalk():
    reference = network(
        {"road": ("tertiary", [(0, 4), (200, 4)]), "walk": ("footway", [(0, -5), (100, -5)])}
    )
    target = network(
        {"t": ("residential", [(0, 0), (100, 0)]), "rival": ("residential", [(40, 5), (300, 5)])}
    )
    candidates = [
        candidate("walk", "t", 0.9),
        candidate("road", "t", 0.6, ref_span=(0, 0.5)),
        candidate("road", "rival", 0.95, ref_span=(0.2, 1), target_span=(0, 0.6)),
    ]
    assert pick(candidates, reference, target) == {("road", "rival")}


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
