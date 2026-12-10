"""Physical evidence is applied by range, never to the whole segment.

A long Overture segment with a short bridge `between` range (a river bridge on an ordinary
street) must not look elevated to a target that overlaps only its ground part, and must agree
with a bridge way that overlaps only the bridge. OSM bridge/tunnel/layer apply to the whole
way; Overture rules only to their range; both are compared over the aligned stretch.
Run: uv run pytest research/physical_osm_2026-12/test_ranges.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

sys.path.insert(0, str(Path(__file__).parent))

from common import (  # noqa: E402
    OSM_DOMAINS,
    osm_flags_lr,
    osm_level_lr,
    overture_flags_lr,
    overture_level_lr,
    physical_features,
)
from featurize import featurize  # noqa: E402

# A 250 m segment with is_bridge and level 1 only over 116-134 m (18 m).
BRIDGE = [116 / 250, 134 / 250]
SEG_FLAGS = overture_flags_lr([{"values": ["is_bridge"], "between": BRIDGE}])
SEG_LEVEL = overture_level_lr([{"value": 1, "between": BRIDGE}])
GROUND = (osm_flags_lr(None, None), osm_level_lr(None))
BRIDGE_WAY = (osm_flags_lr("yes", None), osm_level_lr("1"))


def feats(target, ref_s, ref_e, tgt_s=0.0, tgt_e=1.0):
    return physical_features(SEG_FLAGS, SEG_LEVEL, *target, ref_s, ref_e, tgt_s, tgt_e, OSM_DOMAINS)


def test_overture_rules_keep_their_range():
    assert [
        {"between": [0.0, BRIDGE[0]], "value": []},
        {"between": BRIDGE, "value": ["is_bridge"]},
        {"between": [BRIDGE[1], 1.0], "value": []},
    ] == SEG_FLAGS
    assert overture_flags_lr([{"values": ["is_bridge"], "between": None}]) == [
        {"between": [0.0, 1.0], "value": ["is_bridge"]}
    ]


def test_ground_target_on_ground_part_has_no_conflict():
    f = feats(GROUND, 0.0, 0.4)
    assert f["bridge_fraction_delta"] == 0.0
    assert f["vertical_nonzero_fraction_delta"] == 0.0
    assert f["vertical_sign_delta"] == 0.0
    assert f["physical_flag_positive_match"] == 0.0


def test_bridge_way_on_bridge_part_agrees():
    f = feats(BRIDGE_WAY, *BRIDGE)
    assert f["bridge_fraction_delta"] == pytest.approx(0.0)
    assert f["vertical_nonzero_fraction_delta"] == pytest.approx(0.0)
    assert f["physical_flag_positive_match"] == pytest.approx(1.0)
    assert f["vertical_positive_match"] == pytest.approx(1.0)


def test_ground_way_on_bridge_part_conflicts():
    f = feats(GROUND, *BRIDGE)
    assert f["bridge_fraction_delta"] == pytest.approx(1.0)
    assert f["vertical_nonzero_fraction_delta"] == pytest.approx(1.0)


def test_whole_segment_reading_would_differ():
    # Over the whole segment only 18 of 250 m are bridge.
    f = feats(GROUND, 0.0, 1.0)
    assert f["bridge_fraction_delta"] == pytest.approx(18 / 250, abs=1e-6)


def _pair(target_coords, target):
    seg = shapely.LineString([(0, 0), (250, 0)])
    return {
        "ref_wkb": shapely.to_wkb(seg),
        "target_wkb": shapely.to_wkb(shapely.LineString(target_coords)),
        "ref_names": None,
        "ref_class": "residential",
        "ref_subclass": None,
        "target_name": None,
        "target_class": "residential",
        "target_subclass": None,
        "ref_flags_lr": json.dumps(SEG_FLAGS),
        "ref_level_lr": json.dumps(SEG_LEVEL),
        "tgt_flags_lr": json.dumps(target[0]),
        "tgt_level_lr": json.dumps(target[1]),
    }


def test_through_engine_alignment():
    """The same cases with real lines: the alignment's stretch is what gets compared."""
    P = pd.DataFrame(
        [
            _pair([(0, 2), (100, 2)], GROUND),  # ground part only
            _pair([(100, 2), (0, 2)], GROUND),  # same, drawn the other way
            _pair([(116, 2), (134, 2)], BRIDGE_WAY),  # the bridge only
            _pair([(116, 2), (134, 2)], GROUND),  # a ground way over the bridge stretch
        ]
    )
    F = featurize(P, n_jobs=1)
    assert np.allclose(F.bridge_fraction_delta, [0, 0, 0, 1], atol=1e-6)
    assert np.allclose(F.vertical_nonzero_fraction_delta, [0, 0, 0, 1], atol=1e-6)
    assert F.ref_e.iloc[0] == pytest.approx(0.4, abs=0.01)
