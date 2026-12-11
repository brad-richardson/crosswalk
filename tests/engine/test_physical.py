"""Physical evidence is compared by range, and only where the road declares it."""

import math
import random

import numpy as np
import pandas as pd
import pytest
from crosswalk_engine.contract import FEATURE_NAMES, PHYSICAL_DOMAINS, PHYSICAL_FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.physical import (
    layer_value,
    parse_domains,
    physical_conflict,
    segment_flag_ranges,
    segment_level_ranges,
    tag_is_set,
    tunnel_is_set,
)
from shapely import LineString

from crosswalk.features.physical import compute_physical_pair_features
from crosswalk.fetch.overture import parse_level_rules_lr, parse_road_flags_lr

# A 250 m segment with a bridge at level 1 only over 116-134 m (18 m).
SEGMENT = LineString([(0, 0), (250, 0)])
BRIDGE = [116 / 250, 134 / 250]
FLAGS = [{"values": ["is_bridge"], "between": BRIDGE}]
LEVELS = [{"value": 1, "between": BRIDGE}]
OSM = list(PHYSICAL_DOMAINS)


def _physical(
    road, *, bridge=None, tunnel=None, layer=None, domains=OSM, flags=FLAGS, levels=LEVELS
):
    result = compute_features(
        Roads([SEGMENT], road_flags=[flags], level_rules=[levels]),
        Roads([road], bridge=[bridge], tunnel=[tunnel], layer=[layer], physical_domains=[domains]),
    )
    return dict(zip(PHYSICAL_FEATURE_NAMES, result.physical[0], strict=True))


def test_ground_way_over_the_ground_part_agrees():
    assert _physical(LineString([(0, 1), (100, 1)])) == dict.fromkeys(PHYSICAL_FEATURE_NAMES, 0.0)


def test_bridge_way_over_the_bridge_agrees():
    road = LineString([(116, 1), (134, 1)])
    assert _physical(road, bridge="yes", layer="1") == dict.fromkeys(PHYSICAL_FEATURE_NAMES, 0.0)


def test_ground_way_under_the_bridge_disagrees():
    row = _physical(LineString([(116, 1), (134, 1)]))
    assert row["bridge_fraction_delta"] == pytest.approx(1.0)
    assert row["vertical_nonzero_fraction_delta"] == pytest.approx(1.0)
    assert row["vertical_sign_delta"] == pytest.approx(0.5)
    assert row["tunnel_fraction_delta"] == 0.0


def test_a_whole_street_reading_would_differ():
    """Over the whole segment the bridge is 7.2% of it; by range, the ground way agrees."""
    whole = _physical(SEGMENT.parallel_offset(1))
    assert whole["bridge_fraction_delta"] == pytest.approx(18 / 250, abs=1e-6)
    assert _physical(LineString([(0, 1), (110, 1)]))["bridge_fraction_delta"] == 0.0


@pytest.mark.parametrize(
    ("domains", "known"),
    [
        (None, set()),
        ("", set()),
        ([], set()),
        ("bridge", {"bridge_fraction_delta"}),
        (["tunnel"], {"tunnel_fraction_delta"}),
        ("layer", {"vertical_nonzero_fraction_delta", "vertical_sign_delta"}),
        ("bridge, tunnel,layer", set(PHYSICAL_FEATURE_NAMES)),
    ],
)
def test_only_declared_domains_are_compared(domains, known):
    row = _physical(LineString([(116, 1), (134, 1)]), domains=domains)
    assert {name for name, value in row.items() if not math.isnan(value)} == known


def test_without_the_segment_columns_nothing_is_compared():
    road = LineString([(116, 1), (134, 1)])
    result = compute_features(
        Roads([SEGMENT]), Roads([road], bridge=["yes"], physical_domains=[OSM])
    )
    assert np.isnan(result.physical).all()


def test_a_missing_overture_value_means_no_flag_and_ground():
    row = _physical(
        LineString([(116, 1), (134, 1)]), bridge="yes", layer=1, flags=None, levels=None
    )
    assert row == {
        "bridge_fraction_delta": 1.0,
        "tunnel_fraction_delta": 0.0,
        "vertical_nonzero_fraction_delta": 1.0,
        "vertical_sign_delta": 0.5,
    }


def test_no_overlap_is_unknown():
    row = _physical(LineString([(300, 0), (400, 0)]))
    assert all(math.isnan(v) for v in row.values())


def test_physical_inputs_never_change_the_other_features():
    roads = [LineString([(116, 1), (134, 1)]), LineString([(0, 3), (250, 2)]), None]
    plain = compute_features(Roads([SEGMENT] * 3), Roads(roads))
    with_physical = compute_features(
        Roads([SEGMENT] * 3, road_flags=[FLAGS] * 3, level_rules=[LEVELS] * 3),
        Roads(roads, bridge=["yes"] * 3, layer=[2] * 3, physical_domains=[OSM] * 3),
    )
    np.testing.assert_array_equal(plain.matrix, with_physical.matrix)
    assert np.isnan(plain.physical).all()
    assert plain.model_matrix.shape == (3, len(FEATURE_NAMES) + len(PHYSICAL_FEATURE_NAMES))
    assert np.isnan(with_physical.physical[2]).all()


def test_tags():
    assert [tag_is_set(v) for v in ("yes", "viaduct", "building_passage", True)] == [True] * 4
    assert [tag_is_set(v) for v in (None, float("nan"), "no", "No", "", False)] == [False] * 6
    assert [layer_value(v) for v in ("1", "-2", " 2 ", None, "x", 3.0)] == [1, -2, 2, 0, 0, 3]
    with pytest.raises(ValueError, match="unknown physical domains"):
        parse_domains("bridge,level")


def _flags_overlap(flags) -> bool:
    spans = [(0.0, 1.0) if r["between"] is None else tuple(r["between"]) for r in flags]
    return any(
        min(a[1], b[1]) > max(a[0], b[0]) for i, a in enumerate(spans) for b in spans[i + 1 :]
    )


def test_overlapping_flag_rules_add_up():
    """A bridge rule overlapped by an earlier rule with another flag is still a bridge."""
    flags = [
        {"values": ["is_link"], "between": [0.2, 0.6]},
        {"values": ["is_bridge"], "between": [0.4, 0.8]},
    ]
    assert segment_flag_ranges(flags) == [
        (0.0, 0.2, frozenset()),
        (0.2, 0.4, frozenset({"is_link"})),
        (0.4, 0.6, frozenset({"is_link", "is_bridge"})),
        (0.6, 0.8, frozenset({"is_bridge"})),
        (0.8, 1.0, frozenset()),
    ]
    bridge_way = LineString([(0.4 * 250, 1), (0.8 * 250, 1)])
    assert _physical(bridge_way, bridge="yes", flags=flags)["bridge_fraction_delta"] == 0.0


def test_overlapping_level_rules_keep_the_earlier():
    levels = [{"value": 1, "between": [0.2, 0.6]}, {"value": 2, "between": [0.4, 0.8]}]
    assert segment_level_ranges(levels) == [
        (0.0, 0.2, 0),
        (0.2, 0.6, 1),
        (0.6, 0.8, 2),
        (0.8, 1.0, 0),
    ]


def test_overture_rules_like_crosswalks_reader():
    """Gap filling and overlap priority match crosswalk's Overture reader on random rules.

    Flags only where no two rules overlap: there the engine adds the flags up, and the
    reader keeps the earlier rule's.
    """
    rng = random.Random(7)
    for _ in range(300):
        flags, levels = [], []
        for _ in range(rng.randrange(4)):
            between = None if rng.random() < 0.2 else sorted([rng.random(), rng.random()])
            flags.append(
                {"values": rng.sample(["is_bridge", "is_tunnel", "is_link"], 2), "between": between}
            )
            levels.append({"value": rng.randrange(-2, 3), "between": between})
        if not _flags_overlap(flags):
            expected = [
                (r["between"][0], r["between"][1], frozenset(r["value"]))
                for r in parse_road_flags_lr(flags).to_dict_list()
            ]
            assert segment_flag_ranges(flags) == expected
        expected = [
            (r["between"][0], r["between"][1], r["value"])
            for r in parse_level_rules_lr(levels).to_dict_list()
        ]
        assert segment_level_ranges(levels) == expected


def test_same_values_as_the_july_experiment_code():
    """The deltas equal crosswalk.features.physical's on random rules and stretches.

    Flag rules don't overlap here: where they do, crosswalk's reader keeps the earlier one.
    """
    rng = random.Random(11)
    line = LineString([(0, 0), (1000, 0)])
    for _ in range(200):
        flags = [
            {
                "values": [rng.choice(["is_bridge", "is_tunnel"])],
                "between": sorted([rng.random(), rng.random()]),
            }
            for _ in range(rng.randrange(3))
        ]
        if _flags_overlap(flags):
            continue
        levels = [
            {"value": rng.randrange(-2, 3), "between": sorted([rng.random(), rng.random()])}
            for _ in range(rng.randrange(3))
        ]
        a, b = sorted(rng.uniform(0, 1000) for _ in range(2))
        road = LineString([(a, 1), (b + 1, 1)])
        bridge, tunnel, layer = (
            rng.choice([None, "yes"]),
            rng.choice([None, "yes"]),
            rng.randrange(-1, 3),
        )
        result = compute_features(
            Roads([line], road_flags=[flags], level_rules=[levels]),
            Roads([road], bridge=[bridge], tunnel=[tunnel], layer=[layer], physical_domains=[OSM]),
        )
        alignment = result.alignments[0]
        road_flags = [f for f, v in (("is_bridge", bridge), ("is_tunnel", tunnel)) if v]
        expected = compute_physical_pair_features(
            ref_level_lr=parse_level_rules_lr(levels).to_dict_list(),
            target_level_lr=[{"between": [0.0, 1.0], "value": layer}],
            ref_road_flags_lr=[
                {**r, "value": sorted(r["value"])}
                for r in parse_road_flags_lr(flags).to_dict_list()
            ],
            target_road_flags_lr=[{"between": [0.0, 1.0], "value": road_flags}],
            ref_start_frac=alignment.overture_start_frac,
            ref_end_frac=alignment.overture_end_frac,
            target_start_frac=alignment.dataset_start_frac,
            target_end_frac=alignment.dataset_end_frac,
            target_flag_domains=("is_bridge", "is_tunnel"),
        )
        np.testing.assert_allclose(
            result.physical[0], [expected[name] for name in PHYSICAL_FEATURE_NAMES], atol=1e-12
        )


def test_engine_feature_version_is_crosswalks():
    from crosswalk_engine.contract import FEATURE_VERSION

    from crosswalk.config import FEATURE_VERSION as CROSSWALK

    assert FEATURE_VERSION == CROSSWALK


@pytest.mark.parametrize("missing", [None, float("nan"), np.float32("nan"), pd.NA])
def test_missing_tags_of_any_kind_are_absent(missing):
    from crosswalk_engine.physical import layer_value, parse_domains, tag_is_set

    assert tag_is_set(missing) is False
    assert tunnel_is_set(missing) is False
    assert layer_value(missing) == 0
    assert parse_domains(missing) == frozenset()
    assert parse_domains(["bridge", missing]) == {"bridge"}


def test_a_missing_end_of_between_is_open():
    from crosswalk_engine.physical import segment_flag_ranges, segment_level_ranges

    open_end = [{"values": ["is_bridge"], "between": [0.4, None]}]
    assert segment_flag_ranges(open_end) == [
        (0.0, 0.4, frozenset()),
        (0.4, 1.0, frozenset({"is_bridge"})),
    ]
    open_start = [{"value": 1, "between": [None, 0.25]}]
    assert segment_level_ranges(open_start) == [(0.0, 0.25, 1), (0.25, 1.0, 0)]


def test_rules_as_json_text_are_read_or_refused():
    import json

    from crosswalk_engine.physical import segment_flag_ranges

    rules = [{"values": ["is_tunnel"], "between": [0.5, 1.0]}]
    assert segment_flag_ranges(json.dumps(rules)) == segment_flag_ranges(rules)
    assert segment_flag_ranges("null") == [(0.0, 1.0, frozenset())]
    with pytest.raises(ValueError, match="unreadable"):
        segment_flag_ranges("is_bridge")
    with pytest.raises(ValueError, match="must be a list"):
        segment_flag_ranges('{"values": ["is_bridge"]}')


@pytest.mark.parametrize(
    ("values", "conflict"),
    [
        ([1.0, 0.0, 1.0, 0.5], True),  # a bridge at layer 1 over a ground street
        ([0.0, 1.0, 0.0, 0.0], True),  # a tunnel against a road in the open
        ([0.0, 0.0, 1.0, 1.0], True),  # above against below level 0
        ([0.0, 0.0, 0.0, 1.0], True),  # opposite sides of level 0 only
        ([0.5, 0.5, 0.5, 0.5], False),  # half the stretch is not more than half
        ([0.2, 0.0, 0.2, 0.1], False),  # a short bridge on a long street
        ([0.0, 0.0, 0.0, 0.0], False),
        ([math.nan] * 4, False),  # undeclared: no evidence, no conflict
        ([math.nan, math.nan, 1.0, 0.5], True),  # layer declared alone
    ],
)
def test_physical_conflict(values, conflict):
    assert physical_conflict(np.array([values])).tolist() == [conflict]


def test_physical_conflict_on_computed_features():
    """The ground way under the bridge conflicts; along the whole street it doesn't."""
    rows = [_physical(LineString([(0, 1), (250, 1)])), _physical(LineString([(116, 1), (134, 1)]))]
    assert physical_conflict(np.array([list(r.values()) for r in rows])).tolist() == [False, True]


# OSM tags read as Overture's transportation conversion reads them, so that an unchanged OSM
# way agrees with the segment Overture made from it.


def test_a_culvert_or_passage_is_not_a_tunnel():
    """Overture sets is_tunnel for tunnel=yes and building_passage only. A culvert carries
    water under the road; the road itself isn't in a tunnel."""
    assert [tunnel_is_set(v) for v in ("yes", "building_passage", "Yes", True)] == [True] * 4
    assert [tunnel_is_set(v) for v in ("culvert", "passage", "no", "", False, "true", "1")] == [
        False
    ] * 7


@pytest.mark.parametrize("tunnel", ["culvert", "passage"])
def test_a_culvert_way_agrees_with_a_segment_without_tunnel(tunnel):
    row = _physical(LineString([(0, 1), (100, 1)]), tunnel=tunnel)
    assert row["tunnel_fraction_delta"] == 0.0


def test_a_multi_valued_layer_is_ground():
    """Overture writes no level rule for a layer that isn't one number (``-1;0``): level 0."""
    assert [layer_value(v) for v in ("-1;0", "-1;1", "1;2", "1 m")] == [0, 0, 0, 0]
    row = _physical(LineString([(0, 1), (100, 1)]), layer="-1;0")
    assert row["vertical_nonzero_fraction_delta"] == 0.0
    assert row["vertical_sign_delta"] == 0.0


@pytest.mark.parametrize("value", ["+1", "1e2", "inf", "-Infinity", "1e400", "1_0", ".5", "nan"])
def test_a_layer_that_isnt_a_plain_number_is_ground(value):
    """Overture reads only digits, an optional leading minus and a fraction; never an error."""
    assert layer_value(value) == 0


def test_a_fractional_layer_is_truncated_like_overture():
    assert [layer_value(v) for v in ("1.5", "-1.5", "0.5")] == [1, -1, 0]


def test_segment_tags_are_read_the_same_way():
    from crosswalk_engine.physical import whole_segment_level_rules, whole_segment_road_flags

    assert whole_segment_road_flags(None, "culvert") == []
    assert whole_segment_road_flags(None, "building_passage") == [{"values": ["is_tunnel"]}]
    assert whole_segment_level_rules("-1;0") == []
