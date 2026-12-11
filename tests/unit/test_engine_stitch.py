"""The stitch gate's engine path on made-up networks (no data/raw needed)."""

from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest
from shapely.geometry import LineString

from crosswalk.evaluation.engine_stitch import run_on_networks, to_groups
from crosswalk.evaluation.stitch_metrics import evaluate_stitch_groups, validated_groups_sidecar
from crosswalk.matching.optimizer import compute_group_id

LON, LAT = -71.06, 42.36
M = 1 / 111_000  # about a metre of latitude, in degrees


def _line(x0: float, x1: float, y: float) -> LineString:
    """East-west line from x0 to x1 metres, y metres north."""
    scale = 1 / (111_000 * 0.739)  # metres of longitude at 42.36 N
    return LineString([(LON + x0 * scale, LAT + y * M), (LON + x1 * scale, LAT + y * M)])


@pytest.fixture(scope="module")
def run():
    roads = gpd.GeoDataFrame(
        {
            "id": ["road-a", "road-b"],
            "names": ["Main Street", "Main Street"],
            "class": ["residential", "residential"],
        },
        geometry=[_line(0, 100, 0), _line(100, 200, 0)],
        crs=4326,
    )
    segments = gpd.GeoDataFrame(
        {
            "id": ["seg-1", "seg-far"],
            "names": ["Main Street", "Side Street"],
            "class": ["residential", "residential"],
        },
        geometry=[_line(0, 200, 1.5), _line(0, 200, 400)],
        crs=4326,
    )
    return run_on_networks(roads, segments, radius_m=50.0, min_probability=0.5, workers=1)


def test_pairs_are_within_the_radius(run):
    assert set(run.scored["base_id"]) == {"seg-1"}


def test_groups_hold_the_links_in_the_gate_format(run):
    bridge, groups = to_groups(run)
    assert set(zip(bridge["ref_id"], bridge["target_id"], strict=True)) == {
        ("seg-1", "road-a"),
        ("seg-1", "road-b"),
    }
    assert set(bridge["match_type"]) == {"1:N"}  # one Overture segment, two roads
    validated = validated_groups_sidecar(json.loads(json.dumps({"groups": groups})))
    assert len(validated) == 1
    group = validated[0]
    # The lab's labels key groups by compute_group_id's 8 digits: the engine's 16-digit
    # group id starts with them, so a label's verbatim group id still matches.
    assert group["group_id"] == compute_group_id({"seg-1"}, {"road-a", "road-b"})
    assert group["group_id"] == run.links["group"].iloc[0][:8]
    assert all(edge["selected"] for edge in group["edges"])
    assert set(group["ref_geometries"]) == {"seg-1"}
    assert group["target_classes"] == {"road-a": "residential", "road-b": "residential"}


def test_labels_score_against_the_engine_links(run):
    bridge, groups = to_groups(run)
    edges = [{"ref_id": "seg-1", "target_id": t} for t in ("road-a", "road-b")]
    labels = pd.DataFrame({"group_id": ["old"], "selected_edges": [json.dumps(edges)]})
    result = evaluate_stitch_groups(bridge, labels, groups=groups)
    assert result.groups_evaluated == 1
    assert result.f1_filtered == pytest.approx(1.0)
    assert result.exact_match_rate_filtered == pytest.approx(1.0)


def test_no_pairs_is_an_error():
    roads = gpd.GeoDataFrame({"id": ["road-a"]}, geometry=[_line(0, 100, 0)], crs=4326)
    segments = gpd.GeoDataFrame({"id": ["seg-far"]}, geometry=[_line(0, 100, 900)], crs=4326)
    with pytest.raises(ValueError, match="No pairs to score"):
        run_on_networks(roads, segments, radius_m=50.0, min_probability=0.5, workers=1)
