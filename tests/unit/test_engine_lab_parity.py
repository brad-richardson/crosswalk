"""The engine against the lab: what the engine's own tests can't check without crosswalk.

The engine's tests (``tests/engine``) need only the engine. These compare it with
crosswalk's code and packaging, so they live with the lab's tests.
"""

import random
import tomllib
from pathlib import Path

import numpy as np
from crosswalk_engine.contract import FEATURE_VERSION, PHYSICAL_DOMAINS, PHYSICAL_FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.model import MatchModel, bundled_model_files, model_version
from crosswalk_engine.physical import segment_flag_ranges, segment_level_ranges
from shapely import LineString

from crosswalk.config import FEATURE_VERSION as CROSSWALK_FEATURE_VERSION
from crosswalk.features.physical import compute_physical_pair_features
from crosswalk.fetch.overture import parse_level_rules_lr, parse_road_flags_lr
from crosswalk.spark import apply_calibration, spark_manifest, spark_model_json

ROOT = Path(__file__).parents[2]
OSM = list(PHYSICAL_DOMAINS)


def test_crosswalks_wheel_carries_the_engine_and_its_model():
    root = tomllib.loads((ROOT / "pyproject.toml").read_text())
    wheel = root["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "engine/crosswalk_engine" in wheel["packages"]
    assert "engine/crosswalk_engine/_model/*.json" in wheel["artifacts"]
    assert (
        "/engine/crosswalk_engine" in root["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    )


def test_the_bundled_model_is_the_shipped_one():
    model_json, manifest = bundled_model_files()
    assert model_json == spark_model_json().encode()
    assert manifest == spark_manifest()
    assert MatchModel.load_bundled().version == model_version(model_json, manifest)


def test_calibration_matches_the_published_accessor():
    model = MatchModel.load_bundled()
    raw = np.linspace(0, 1, 500)
    expected = apply_calibration(raw, spark_manifest()["calibration"])
    np.testing.assert_array_equal(model.calibrate(raw), expected)


def test_engine_feature_version_is_crosswalks():
    assert FEATURE_VERSION == CROSSWALK_FEATURE_VERSION


def _flags_overlap(flags) -> bool:
    spans = [(0.0, 1.0) if r["between"] is None else tuple(r["between"]) for r in flags]
    return any(
        min(a[1], b[1]) > max(a[0], b[0]) for i, a in enumerate(spans) for b in spans[i + 1 :]
    )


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
