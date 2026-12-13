"""What score rows carry besides the score, and the segment's whole-segment tags."""

import json

import numpy as np
import pandas as pd
import pytest
import shapely
from helpers import ENGINE
from shapely import LineString

import crosswalk_engine
from crosswalk_engine.contract import FEATURE_VERSION, PHYSICAL_FEATURE_NAMES
from crosswalk_engine.model import (
    MatchModel,
    bundled_model_files,
    model_digest,
    model_version,
)
from crosswalk_engine.scoring import OUTPUT_COLUMNS, pair_features, score_pairs

ROAD = LineString([(25.0, 70.0), (25.003, 70.0)])
SEGMENT = LineString([(25.0, 70.00001), (25.003, 70.00001)])


@pytest.fixture(scope="module")
def model():
    return MatchModel.load_bundled()


def _pairs(n=3, **columns):
    return pd.DataFrame(
        {
            "id": [f"r{i}" for i in range(n)],
            "base_id": [f"s{i}" for i in range(n)],
            "geometry": [shapely.to_wkb(ROAD)] * n,
            "base_geometry": [shapely.to_wkb(SEGMENT)] * n,
            **columns,
        }
    )


class TestProvenance:
    def test_every_row_says_what_scored_it(self, model):
        pairs = _pairs()
        pairs.loc[2, "geometry"] = (
            None  # unscored, but still from this engine and model
        )
        scored = score_pairs(pairs, model)
        assert list(scored.columns) == list(OUTPUT_COLUMNS)
        assert set(scored["engine_version"]) == {crosswalk_engine.__version__}
        assert set(scored["model_version"]) == {model.version}
        assert set(scored["feature_version"]) == {FEATURE_VERSION}
        np.testing.assert_array_equal(
            scored["probability"], model.calibrate(scored["raw_score"].to_numpy())
        )
        assert np.isnan(scored["raw_score"][2]) and not np.isnan(scored["raw_score"][0])

    def test_the_raw_score_is_the_models(self, model):
        pairs = _pairs()
        matrix = pair_features(pairs).model_matrix
        np.testing.assert_array_equal(
            score_pairs(pairs, model)["raw_score"], model.predict_raw_scores(matrix)
        )

    def test_the_model_version_names_its_contents(self):
        model_json, manifest = bundled_model_files()
        version = model_version(model_json, manifest)
        assert len(version) == 12
        assert MatchModel.load(model_json, manifest).version == version
        reordered = json.loads(json.dumps(manifest, sort_keys=True))
        assert model_version(model_json, reordered) == version
        manifest["calibration"]["y_thresholds"][-1] = 0.5
        assert model_version(model_json, manifest) != version

    def test_the_digest_doesnt_rename_the_model(self):
        """``model_sha256`` repeats the model file, which is hashed already: a manifest
        written before it had one names the same model."""
        model_json, manifest = bundled_model_files()
        assert manifest["model_sha256"] == model_digest(model_json)
        without = {k: v for k, v in manifest.items() if k != "model_sha256"}
        assert model_version(model_json, without) == model_version(model_json, manifest)

    def test_the_engine_version_is_the_packages(self):
        import tomllib

        project = ENGINE / "pyproject.toml"
        config = tomllib.loads(project.read_text())
        assert config["project"]["dynamic"] == ["version"]
        assert (
            config["tool"]["hatch"]["version"]["path"] == "crosswalk_engine/__init__.py"
        )
        assert crosswalk_engine.__version__.count(".") == 2


class TestBundledModel:
    def test_its_version_names_its_files(self, model):
        model_json, manifest = bundled_model_files()
        assert model.version == model_version(model_json, manifest)

    def test_it_is_checked_like_any_other(self, monkeypatch):
        from crosswalk_engine import model as module

        model_json, manifest = bundled_model_files()
        stale = {**manifest, "feature_version": "2000-01-01.1"}
        monkeypatch.setattr(module, "bundled_model_files", lambda: (model_json, stale))
        with pytest.raises(ValueError, match="feature version"):
            MatchModel.load_bundled()


class TestPassThrough:
    def test_columns_come_through_as_they_are(self, model):
        extra = {
            "source_row": pd.Series([1, 2, 10**15], dtype="int64"),
            "attributes": pd.Series([{"a": 1}, None, {"b": [1, 2]}], dtype=object),
        }
        pairs = _pairs(source_row=extra["source_row"], attributes=extra["attributes"])
        scored = score_pairs(
            pairs, model, pass_through=["source_row", "attributes", "geometry"]
        )
        assert list(scored.columns) == [
            *OUTPUT_COLUMNS,
            "source_row",
            "attributes",
            "geometry",
        ]
        for name in ("source_row", "attributes", "geometry"):
            pd.testing.assert_series_equal(scored[name], pairs[name])
        without = score_pairs(pairs, model)
        pd.testing.assert_frame_equal(scored[list(OUTPUT_COLUMNS)], without)

    @pytest.mark.parametrize(
        ("pass_through", "message"),
        [
            (["nope"], "aren't there"),
            (["probability"], "output columns"),
            (["id"], "output columns"),
            ("geometry", "not one string"),
            (["geometry", "geometry"], "twice"),
        ],
    )
    def test_bad_names_are_refused(self, model, pass_through, message):
        pairs = _pairs().assign(probability=0.1)
        with pytest.raises(ValueError, match=message):
            score_pairs(pairs, model, pass_through=pass_through)


def _physical(**columns):
    """Physical features of a road over a whole segment that may be a bridge."""
    pairs = _pairs(
        n=len(next(iter(columns.values()))), physical_domains="bridge,tunnel,layer"
    )
    pairs = pairs.assign(**columns)
    return pair_features(pairs).model_matrix[:, -len(PHYSICAL_FEATURE_NAMES) :]


class TestWholeSegmentTags:
    @pytest.mark.parametrize(
        ("tags", "rules"),
        [
            ({"base_bridge": "yes"}, {"base_road_flags": [{"values": ["is_bridge"]}]}),
            ({"base_bridge": True}, {"base_road_flags": [{"values": ["is_bridge"]}]}),
            ({"base_bridge": "no"}, {"base_road_flags": None}),
            (
                {"base_tunnel": "building_passage"},
                {"base_road_flags": [{"values": ["is_tunnel"]}]},
            ),
            # As Overture reads OSM: a culvert carries water under the road, no tunnel.
            ({"base_tunnel": "culvert"}, {"base_road_flags": []}),
            (
                {"base_bridge": "yes", "base_tunnel": "yes"},
                {"base_road_flags": [{"values": ["is_bridge", "is_tunnel"]}]},
            ),
            ({"base_layer": 1}, {"base_level_rules": [{"value": 1}]}),
            ({"base_layer": "-1"}, {"base_level_rules": [{"value": -1}]}),
            ({"base_layer": None}, {"base_level_rules": None}),
            (
                {"base_bridge": "yes", "base_layer": 2},
                {
                    "base_road_flags": [{"values": ["is_bridge"]}],
                    "base_level_rules": [{"value": 2}],
                },
            ),
        ],
    )
    @pytest.mark.parametrize(
        "road", [{}, {"bridge": "yes", "layer": 1}, {"tunnel": "yes"}]
    )
    def test_features_are_those_of_the_same_whole_segment_rules(
        self, tags, rules, road
    ):
        road = {name: [value] for name, value in road.items()}
        as_tags = _physical(**{name: [value] for name, value in tags.items()}, **road)
        as_rules = _physical(**{name: [value] for name, value in rules.items()}, **road)
        np.testing.assert_array_equal(as_tags, as_rules)
        assert not np.isnan(as_tags).all()

    def test_without_the_columns_nothing_is_compared(self):
        assert np.isnan(_physical(bridge=["yes"])).all()

    @pytest.mark.parametrize(
        "columns",
        [
            {"base_bridge": ["yes"], "base_road_flags": [None]},
            {"base_layer": [1], "base_level_rules": [None]},
        ],
    )
    def test_one_form_per_domain(self, columns):
        with pytest.raises(ValueError, match="not both"):
            _physical(**columns)
