"""The engine picks exactly the links the lab's own interval assignment picked."""

import math
from dataclasses import fields

import geopandas as gpd
import numpy as np
import pytest
import shapely
import shapely.affinity
import shapely.ops
from shapely import LineString

from crosswalk.matching.interval_assignment import assign_links_by_interval
from crosswalk.matching.types import MatchDecision, MatchResult

from . import frozen_interval_assignment as frozen

BLOCK = 100.0


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return a == b


def assert_same_links(results, reference, target):
    expected = frozen.assign_links_by_interval(results, reference, target, "id", "id")
    found = assign_links_by_interval(results, reference, target, "id", "id")
    assert [(r.ref_id, r.target_id) for r in found] == [(r.ref_id, r.target_id) for r in expected]
    for got, want in zip(found, expected, strict=True):
        for field in fields(MatchResult):
            assert _same(getattr(got, field.name), getattr(want, field.name)), field.name
    return expected


def _network(rows):
    """``rows`` is a list of (id, class, line, one-way value)."""
    ids, classes, lines, oneway = zip(*rows, strict=True)
    between = [[{"between": [0.0, 1.0], "value": value}] for value in oneway]
    data = {"id": list(ids), "class": list(classes), "oneway_lr": between}
    return gpd.GeoDataFrame(data, geometry=list(lines), crs="EPSG:32633")


def _span(line, other) -> tuple[float, float]:
    """Where ``other`` lies along ``line``, as fractions: a stand-in for the alignment."""
    ends = shapely.get_point(other, [0, -1])
    near = shapely.line_locate_point(line, ends, normalized=True)
    return float(near.min()), float(near.max())


def _city(seed: int):
    """A street grid and a second drawing of it with every kind of disagreement.

    The second drawing (the reference) is shifted by a few metres, so junctions are drawn
    in two places (MI-3); is split at other points, with short pieces; has sidewalks beside
    some streets; and draws one avenue as two one-way carriageways (MI-2).
    """
    rng = np.random.default_rng(seed)
    n = 4
    shift = rng.uniform(-9, 9, size=2)
    street_classes = ["residential", "residential", "primary", "unknown", None, "service"]
    target, reference = [], []
    for row in range(n + 1):
        for col in range(n):
            for vertical in (False, True):
                a = (col * BLOCK, row * BLOCK)
                b = ((col + 1) * BLOCK, row * BLOCK)
                if vertical:
                    a, b = a[::-1], b[::-1]
                line = LineString([a, b])
                kind = street_classes[rng.integers(len(street_classes))]
                way = rng.choice([None, None, None, "forward"])
                name = f"t{'v' if vertical else 'h'}{row}_{col}"
                target.append((name, kind, line if rng.random() < 0.8 else line.reverse(), way))
                if rng.random() < 0.15:  # a sidewalk drawn in the dataset too
                    side = shapely.offset_curve(line, 7.0)
                    target.append((name + "_walk", "footway", side, None))
                if not vertical and row == 2:  # the avenue: two carriageways
                    north = shapely.offset_curve(line, 6.0)
                    south = shapely.offset_curve(line, -6.0).reverse()
                    for part, line_two in (("n", north), ("s", south)):
                        moved = shapely.affinity.translate(line_two, *shift)
                        reference.append((f"r{name}{part}", "primary", moved, "forward"))
                    continue
                moved = shapely.affinity.translate(line, *shift)
                cuts = sorted(rng.uniform(0.05, 0.95, size=rng.integers(0, 3)))
                if rng.random() < 0.3:  # a short piece
                    start = rng.uniform(0.1, 0.8)
                    cuts = sorted({*cuts, start, start + rng.uniform(0.03, 0.12)})
                bounds = [0.0, *cuts, 1.0]
                for k, (lo, hi) in enumerate(zip(bounds, bounds[1:], strict=False)):
                    if hi - lo < 0.01:
                        continue
                    piece = shapely.ops.substring(moved, lo, hi, normalized=True)
                    reference.append((f"r{name}_{k}", kind or "residential", piece, way))
                if rng.random() < 0.35:  # a sidewalk beside it
                    walk = shapely.affinity.translate(shapely.offset_curve(line, -8.0), *shift)
                    reference.append((f"r{name}_walk", "footway", walk, None))
    return _network(reference), _network(target), rng


def _candidates(reference, target, rng, nan=0.03, duplicates=0.03, missing=0.02, other_spans=False):
    tree = shapely.STRtree(reference.geometry.to_numpy())
    t_at, r_at = tree.query(target.geometry.to_numpy(), predicate="dwithin", distance=15.0)
    results = []
    for t, r in zip(t_at, r_at, strict=True):
        ref_line, target_line = reference.geometry.iloc[r], target.geometry.iloc[t]
        ref_span, target_span = _span(ref_line, target_line), _span(target_line, ref_line)
        confidence = round(float(rng.uniform(0.3, 1.0)), 2)
        if rng.random() < nan:
            confidence = float("nan")
        if rng.random() < missing:
            ref_span = (None, None)
        result = MatchResult(
            reference.id.iloc[r],
            target.id.iloc[t],
            MatchDecision.MATCH,
            confidence,
            {},
            {"aligned_length_m": float(rng.uniform(1, 100))},
            gers_start_frac=ref_span[0],
            gers_end_frac=ref_span[1],
            local_start_frac=target_span[0],
            local_end_frac=target_span[1],
        )
        results.append(result)
        if other_spans and rng.random() < duplicates and confidence == confidence:
            # The same pair again with another overlap, sometimes a sliver, and a
            # different confidence (the two versions differ on exact ties: see the PR).
            other = confidence + rng.choice([-0.1, 0.1])
            low, high = sorted(rng.uniform(0, 1, size=2) * rng.choice([1.0, 0.05]))
            spans = {"local_start_frac": low, "local_end_frac": high}
            spans |= {"gers_start_frac": low, "gers_end_frac": high}
            results.append(
                MatchResult(**{**result.__dict__, "confidence": other, "features": {}, **spans})
            )
        elif rng.random() < duplicates:  # the same pair again, less likely
            lower = confidence - 0.1 if rng.random() < 0.8 else float("nan")
            results.append(MatchResult(**{**result.__dict__, "confidence": lower, "features": {}}))
    order = rng.permutation(len(results))
    return [results[i] for i in order]


@pytest.mark.parametrize("seed", range(12))
def test_same_links_on_a_city(seed):
    reference, target, rng = _city(seed)
    links = assert_same_links(_candidates(reference, target, rng), reference, target)
    assert len(links) > 20


def test_the_cities_reach_every_rule(monkeypatch):
    """The layouts above exercise each rule of the frozen version at least once."""
    hits = dict.fromkeys(["sliver", "shifted", "fallback", "conflict", "short", "carriageway"], 0)

    def count(name, function, size=len):
        def wrapper(*args, **kwargs):
            found = function(*args, **kwargs)
            hits[name] += int(size(found))
            return found

        monkeypatch.setattr(frozen, function.__name__, wrapper)

    find_conflicts = frozen._find_conflicts

    def conflicts_and_carriageways(ref, target):
        same_way, side = frozen._compare_lines(ref, target)
        travel = ref.oneway * np.where(same_way, 1, -1)
        a, b, compete, _ = frozen._share_a_stretch(target)
        exempt = compete & (travel[a] * travel[b] < 0) & (side[a] * side[b] < 0)
        hits["carriageway"] += int(exempt.sum())
        found = find_conflicts(ref, target)
        hits["conflict"] += len(found)
        return found

    monkeypatch.setattr(frozen, "_find_conflicts", conflicts_and_carriageways)
    count("sliver", frozen.compute_sliver_candidate_edges)
    count("shifted", frozen._find_shifted_junctions, np.sum)
    count("fallback", frozen._find_sidewalk_fallbacks, np.sum)
    count("short", frozen._find_short_pieces)
    for seed in range(12):
        reference, target, rng = _city(seed)
        candidates = _candidates(reference, target, rng)
        frozen.assign_links_by_interval(candidates, reference, target, "id", "id")
    assert all(hits.values()), hits


@pytest.mark.parametrize("seed", range(4))
def test_same_links_when_every_line_is_a_footway(seed):
    reference, target, rng = _city(seed)
    reference["class"], target["class"] = "footway", "sidewalk"
    assert_same_links(_candidates(reference, target, rng), reference, target)


def test_same_links_with_ties_and_without_one_way_or_class_columns():
    reference, target, rng = _city(99)
    candidates = _candidates(reference, target, rng, nan=0.1, duplicates=0.2)
    for result in candidates:  # equal weights everywhere
        if result.confidence == result.confidence:
            result.confidence = 0.75
    bare = (
        reference.drop(columns=["class", "oneway_lr"]),
        target.drop(columns=["class", "oneway_lr"]),
    )
    assert_same_links(candidates, reference, target)
    assert_same_links(candidates, *bare)


def test_same_links_with_ids_in_the_index_and_numbers_as_ids():
    reference, target, rng = _city(7)
    candidates = _candidates(reference, target, rng)
    numbers = {name: i for i, name in enumerate([*reference.id, *target.id])}
    for result in candidates:
        result.ref_id, result.target_id = numbers[result.ref_id], numbers[result.target_id]
    reference.index = [numbers[i] for i in reference.pop("id")]
    target.index = [numbers[i] for i in target.pop("id")]
    expected = frozen.assign_links_by_interval(candidates, reference, target, "id", "id")
    found = assign_links_by_interval(candidates, reference, target, "id", "id")
    assert [(r.ref_id, r.target_id) for r in found] == [(r.ref_id, r.target_id) for r in expected]


@pytest.mark.parametrize(
    ("north", "south"), [("forward", "backward"), ("forward", "forward"), ("backward", None)]
)
def test_same_links_for_a_centreline_between_one_way_carriageways(north, south):
    street = LineString([(0, 0), (200, 0)])
    reference = _network(
        [
            ("north", "primary", LineString([(0, 6), (200, 6)]), north),
            ("south", "primary", LineString([(200, -6), (0, -6)]), south),
        ]
    )
    target = _network([("t", "primary", street, None)])
    candidates = [
        MatchResult(r, "t", MatchDecision.MATCH, p, {}, {}, None, None, 0, 1, 0, 1)
        for r, p in (("north", 0.9), ("south", 0.8))
    ]
    links = assert_same_links(candidates, reference, target)
    assert len(links) == (2 if {north, south} == {"forward"} else 1)


def test_the_engine_and_the_lab_share_the_sliver_rule():
    from crosswalk_engine import links

    from crosswalk import config

    assert links.SLIVER_MAX_FRACTION == config.SLIVER_SPAN_THRESHOLD
    assert links.SLIVER_FOOT_BIKE_MAX_FRACTION == config.SLIVER_FOOT_BIKE_SPAN_THRESHOLD
    assert links.SLIVER_MAX_M == config.SLIVER_ABS_OVERLAP_M
    assert links.SLIVER_FOOT_BIKE_CLASSES == config.SLIVER_FOOT_BIKE_CLASSES


@pytest.mark.parametrize("seed", range(4))
def test_same_links_when_a_pair_comes_twice_with_other_overlaps(seed):
    reference, target, rng = _city(seed)
    candidates = _candidates(reference, target, rng, duplicates=0.3, other_spans=True)
    assert_same_links(candidates, reference, target)


def test_same_error_for_an_id_missing_from_the_network():
    reference, target, rng = _city(3)
    candidates = _candidates(reference, target, rng)
    reference = reference.iloc[5:]
    messages = []
    for version in (frozen.assign_links_by_interval, assign_links_by_interval):
        with pytest.raises(ValueError, match="aren't in the network") as error:
            version(candidates, reference, target, "id", "id")
        messages.append(str(error.value))
    assert messages[0] == messages[1]


def test_colliding_group_ids_keep_groups_apart(monkeypatch):
    from crosswalk_engine import links

    monkeypatch.setattr(links, "_group_hash", lambda *_: "deadbeef")
    reference, target, rng = _city(5)
    assert_same_links(_candidates(reference, target, rng), reference, target)
