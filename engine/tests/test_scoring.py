"""Model loading, projection and the scoring table."""

import json

import numpy as np
import pandas as pd
import pytest
import shapely
from pyproj import Geod
from shapely import LineString

from crosswalk_engine.contract import FEATURE_NAMES, MODEL_FEATURE_NAMES
from crosswalk_engine.model import MatchModel, bundled_model_files, model_digest
from crosswalk_engine.projection import project_pairs_to_metres
from crosswalk_engine.scoring import score_pairs

ROAD = LineString([(0, 0), (0.001, 0)])
# Filled in on every row, scored or not.
VERSIONS = ["engine_version", "model_version", "feature_version"]
OSM_ALL = "bridge,tunnel,layer"


@pytest.fixture(scope="module")
def model():
    return MatchModel.load_bundled()


def _lines(*lines):
    array = np.empty(len(lines), dtype=object)
    array[:] = lines
    return array


def _pairs(roads, segments, **columns):
    ids = range(len(roads))
    wkb = {"geometry": roads, "base_geometry": segments}
    wkb = {
        name: [shapely.to_wkb(line) for line in lines] for name, lines in wkb.items()
    }
    return pd.DataFrame({"id": ids, "base_id": ids, **wkb, **columns})


class TestModel:
    def test_rows_without_features_are_not_scored(self, model):
        matrix = np.zeros((3, len(MODEL_FEATURE_NAMES)))
        matrix[1] = np.nan
        matrix[2, 5] = np.nan
        assert np.isnan(model.calibrate(model.predict_raw_scores(matrix))).tolist() == [
            0,
            1,
            0,
        ]
        assert np.isnan(model.predict_raw_scores(matrix[1:2])).all()

    def test_rejects_other_features(self):
        manifest = bundled_model_files()[1]
        manifest["features"] = manifest["features"][::-1]
        with pytest.raises(ValueError, match="don't match"):
            MatchModel.load(bundled_model_files()[0], manifest)

    @pytest.mark.parametrize("version", [[99, 0, 0], [3, 99, 0], [2, 1, 0]])
    def test_rejects_unreadable_xgboost_versions(self, version):
        model_json = json.dumps(
            json.loads(bundled_model_files()[0]) | {"version": version}
        )
        manifest = bundled_model_files()[1] | {
            "model_sha256": model_digest(model_json.encode())
        }
        with pytest.raises(ValueError, match="can't safely read"):
            MatchModel.load(model_json.encode(), manifest)

    def test_rejects_a_booster_its_manifest_wasnt_written_for(self):
        """From the external review: a different booster of the same width loaded, with the
        manifest's calibration and name."""
        model_json, manifest = bundled_model_files()
        other = json.loads(model_json)
        trees = other["learner"]["gradient_booster"]["model"]["trees"]
        trees[0]["base_weights"][0] += 1.0  # still a booster of 38 features
        other = json.dumps(other).encode()
        with pytest.raises(
            ValueError, match="isn't the one its manifest was written for"
        ):
            MatchModel.load(other, manifest)
        rebound = manifest | {"model_sha256": model_digest(other)}
        assert MatchModel.load(other, rebound).booster.num_features() == len(
            MODEL_FEATURE_NAMES
        )
        with pytest.raises(ValueError, match="isn't the one"):
            MatchModel.load(model_json + b"\n", manifest)  # the file's bytes, exactly

    @pytest.mark.parametrize("digest", [None, 42])
    def test_rejects_a_manifest_without_a_digest(self, digest):
        model_json, manifest = bundled_model_files()
        manifest = {k: v for k, v in manifest.items() if k != "model_sha256"}
        if digest is not None:
            manifest["model_sha256"] = digest
        with pytest.raises(ValueError, match="manifest has no model_sha256"):
            MatchModel.load(model_json, manifest)

    @pytest.mark.parametrize(
        ("knots", "message"),
        [
            # The review's case: descending scores, probabilities outside [0, 1] gave 2.0.
            (([0.9, 0.5, 0.1], [2.0, 0.5, -1.0]), "must increase"),
            (([0.1, 0.5, 0.5], [0.0, 0.5, 1.0]), "must increase"),
            (([0.1, 0.5, 0.9], [0.0, 0.7, 0.6]), "must not decrease"),
            (([0.1, 0.5, 0.9], [0.0, 0.5, 1.5]), "from 0 to 1"),
            (([0.1, 0.5, 0.9], [-0.1, 0.5, 1.0]), "from 0 to 1"),
            (([0.1, np.nan, 0.9], [0.0, 0.5, 1.0]), "finite"),
            (([0.1, 0.5, 0.9], [0.0, 0.5, np.inf]), "finite"),
            (([0.1, 0.5], [0.0, 0.5, 1.0]), "one length"),
            (([], []), "one length"),
            (([[0.1, 0.2]], [[0.0, 1.0]]), "one length"),
            ((["low", "high"], [0.0, 1.0]), "lists of numbers"),
            (None, "lists of numbers"),
        ],
    )
    def test_rejects_calibration_that_isnt_a_monotone_map_into_0_1(
        self, knots, message
    ):
        model_json, manifest = bundled_model_files()
        if knots is None:
            del manifest["calibration"]["y_thresholds"]
        else:
            (
                manifest["calibration"]["x_thresholds"],
                manifest["calibration"]["y_thresholds"],
            ) = knots
        with pytest.raises(ValueError, match=message):
            MatchModel.load(model_json, manifest)

    def test_the_shipped_calibration_passes(self, model):
        assert len(model.calibration_scores) == len(model.calibration_probabilities) > 1
        assert model.calibrate(np.array([-1.0, 2.0])).tolist() == [
            model.calibration_probabilities[0],
            model.calibration_probabilities[-1],
        ]

    def test_rejects_another_feature_version(self):
        manifest = bundled_model_files()[1] | {"feature_version": "2000-01-01.1"}
        with pytest.raises(ValueError, match="feature version"):
            MatchModel.load(bundled_model_files()[0], manifest)


class _Row(tuple):
    """Stands in for a Spark Row, which toPandas returns for structs without Arrow."""

    def __new__(cls, **fields):
        row = super().__new__(cls, fields.values())
        row._fields = fields
        return row

    def asDict(self, recursive=False):
        def plain(value):
            if recursive and isinstance(value, _Row):
                return value.asDict(True)
            if recursive and isinstance(value, list):
                return [plain(v) for v in value]
            return value

        return {k: plain(v) for k, v in self._fields.items()}


class TestSparkRows:
    def test_names_as_rows_score_like_dicts(self, model):
        names = {"primary": "中央大街", "common": {"en": "Main Street"}}
        as_dict = _pairs([ROAD], [ROAD], names=["Main St"], base_names=[names])
        as_row = _pairs([ROAD], [ROAD], names=["Main St"], base_names=[_Row(**names)])
        pd.testing.assert_frame_equal(
            score_pairs(as_dict, model), score_pairs(as_row, model)
        )

    def test_physical_rules_as_rows(self):
        from crosswalk_engine.scoring import pair_features

        columns = {
            "bridge": ["yes"],
            "layer": ["1"],
            "physical_domains": [["bridge", "layer"]],
        }
        as_dict = _pairs(
            [ROAD],
            [ROAD],
            base_road_flags=[[{"values": ["is_bridge"], "between": [0.0, 0.5]}]],
            base_level_rules=[[{"value": 1, "between": None}]],
            **columns,
        )
        as_row = _pairs(
            [ROAD],
            [ROAD],
            base_road_flags=[[_Row(values=["is_bridge"], between=[0.0, 0.5])]],
            base_level_rules=[[_Row(value=1, between=None)]],
            **columns,
        )
        expected = pair_features(as_dict).physical
        assert not np.isnan(expected[0, [0, 2, 3]]).any()
        np.testing.assert_array_equal(pair_features(as_row).physical, expected)


class TestProjection:
    @pytest.mark.parametrize(
        "start",
        [
            (0, 0),
            (179.9995, 10),
            (180, 10),
            (-179.9999, -40),
            (25, 71),
            (25, 83.9),
            (-70, -79),
        ],
    )
    def test_lengths_are_metres_everywhere(self, start):
        longitudes = [(start[0] + step + 180) % 360 - 180 for step in (0.001, 0.002)]
        longitudes = [start[0], *longitudes]
        line = LineString(
            zip(longitudes, (start[1], start[1], start[1] + 0.001), strict=True)
        )
        projected, _ = project_pairs_to_metres(_lines(line), _lines(line))
        true_length = sum(Geod(ellps="WGS84").line_lengths(*np.array(line.coords).T))
        assert projected[0].length == pytest.approx(true_length, rel=0.0011)

    def test_both_lines_use_the_segments_zone(self):
        west = LineString([(5.9999, 50), (5.9998, 50)])
        east = LineString([(6.0001, 50), (6.0002, 50)])
        projected = project_pairs_to_metres(_lines(west), _lines(east))
        assert projected[0][0].distance(projected[1][0]) == pytest.approx(14.3, abs=0.1)

    def test_rejects_metres(self):
        metres = _lines(LineString([(500000, 10), (500100, 10)]))
        for pair in ((metres, _lines(ROAD)), (_lines(ROAD), metres)):
            with pytest.raises(ValueError, match="degrees"):
                project_pairs_to_metres(*pair)


class TestScorePairs:
    def test_ids_and_subclasses_reach_the_right_place(self, model):
        columns = {
            "class": "footway",
            "base_class": "footway",
            "base_subclass": "sidewalk",
        }
        pairs = _pairs(
            [ROAD] * 2, [ROAD] * 2, subclass=["sidewalk", "crosswalk"], **columns
        )
        pairs["id"], pairs["base_id"] = ["a", "b"], ["x", "y"]
        seen = {}
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                MatchModel,
                "predict_raw_scores",
                lambda self, m: seen.update(m=m) or np.zeros(len(m)),
            )
            result = score_pairs(pairs, model)
        assert (result["id"].tolist(), result["base_id"].tolist()) == (
            ["a", "b"],
            ["x", "y"],
        )
        assert seen["m"][:, FEATURE_NAMES.index("class_similarity")].tolist() == [
            1.0,
            0.85,
        ]

    def test_overlap_follows_each_lines_own_direction(self, model):
        half = LineString([(0.0005, 0.00001), (0, 0.00001)])
        row = score_pairs(_pairs([half], [ROAD]), model).iloc[0]
        assert row["is_reversed"]
        assert (row["start"], row["end"]) == pytest.approx((0, 1), abs=0.01)
        assert (row["base_start"], row["base_end"]) == pytest.approx((0, 0.5), abs=0.01)

    def test_optional_columns(self, model):
        roads, segments = [ROAD, ROAD], [ROAD, ROAD]
        bare = score_pairs(_pairs(roads, segments), model)
        empty = {
            f"{p}{c}": None
            for p in ("", "base_")
            for c in ("names", "class", "subclass")
        }
        pd.testing.assert_frame_equal(
            bare, score_pairs(_pairs(roads, segments, **empty), model)
        )

    def test_physical_columns_without_a_declaration_change_nothing(self, model):
        """A table with the physical columns but no declared domain scores as one without."""
        roads, segments = [ROAD, ROAD], [ROAD, ROAD]
        bare = score_pairs(_pairs(roads, segments), model)
        undeclared = {
            "bridge": ["yes", None],
            "tunnel": [None, "yes"],
            "layer": ["1", "-1"],
            "physical_domains": [None, ""],
            "base_road_flags": [[{"values": ["is_bridge"], "between": None}], None],
            "base_level_rules": [[{"value": 1, "between": None}], None],
        }
        pd.testing.assert_frame_equal(
            bare, score_pairs(_pairs(roads, segments, **undeclared), model)
        )

    def test_physical_columns_reach_the_model(self, model, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            MatchModel,
            "predict_raw_scores",
            lambda self, m: seen.update(m=m) or np.zeros(len(m)),
        )
        pairs = _pairs(
            [ROAD, ROAD],
            [ROAD, ROAD],
            bridge=["yes", None],
            layer=["1", None],
            physical_domains=[["bridge", "tunnel", "layer"], "bridge,tunnel,layer"],
            base_road_flags=[None, None],
            base_level_rules=[None, None],
        )
        score_pairs(pairs, model)
        physical = seen["m"][:, len(FEATURE_NAMES) :]
        # A bridge at layer 1 over a ground street disagrees everywhere; the ground way agrees.
        assert physical.tolist() == [[1.0, 0.0, 1.0, 0.5], [0.0, 0.0, 0.0, 0.0]]

    def test_stacked_ways_are_flagged_and_keep_their_probability(self, model):
        """``physical_conflict`` is evidence beside the probability, which doesn't change."""
        pairs = _pairs(
            [ROAD, ROAD, ROAD, ROAD],
            [ROAD, ROAD, ROAD, ROAD],
            bridge=["yes", None, "yes", "yes"],
            layer=["1", None, "1", "1"],
            physical_domains=[
                ["bridge", "tunnel", "layer"],
                "bridge,tunnel,layer",
                None,
                OSM_ALL,
            ],
            base_road_flags=[None] * 4,
            base_level_rules=[None] * 4,
        )
        pairs.loc[3, "geometry"] = b"broken"
        result = score_pairs(pairs, model)
        # A bridge over a ground street conflicts; the ground way doesn't; a road that
        # declares nothing has no evidence (false); a row that can't be scored has none.
        assert result["physical_conflict"].tolist() == [True, False, False, pd.NA]
        assert str(result["physical_conflict"].dtype) == "boolean"
        np.testing.assert_array_equal(
            result["probability"][:3],
            model.calibrate(result["raw_score"][:3].to_numpy()),
        )

    def test_names_reach_the_right_side(self, model, monkeypatch):
        seen = {}
        monkeypatch.setattr(
            MatchModel,
            "predict_raw_scores",
            lambda self, m: seen.update(m=m) or np.zeros(len(m)),
        )
        score_pairs(_pairs([ROAD], [ROAD], names=["Main St"]), model)
        row = dict(zip(MODEL_FEATURE_NAMES, seen["m"][0], strict=True))
        assert (row["has_name_ref"], row["has_name_target"]) == (0, 1)

    def test_broken_wkb_gives_an_empty_row(self, model):
        pairs = _pairs([ROAD, ROAD, ROAD], [ROAD, ROAD, ROAD])
        pairs["geometry"] = [b"junk", pairs["geometry"][1], float("nan")]
        result = score_pairs(pairs, model)
        assert result["probability"].isna().tolist() == [True, False, True]
        assert (
            result.drop(columns=["id", "base_id", *VERSIONS])
            .iloc[[0, 2]]
            .isna()
            .all(axis=None)
        )

    def test_only_road_segments_are_compared(self, model):
        pairs = _pairs(
            [ROAD] * 4, [ROAD] * 4, base_subtype=["road", "rail", "water", None]
        )
        result = score_pairs(pairs, model)
        assert result["probability"].isna().tolist() == [False, True, True, False]
        assert (
            result.drop(columns=["id", "base_id", *VERSIONS])
            .iloc[[1, 2]]
            .isna()
            .all(axis=None)
        )

    def test_one_bad_coordinate_only_affects_its_own_row(self, model):
        infinite = LineString([(0, 0), (np.inf, 0)])
        past_180 = LineString([(179.999, 0), (180.0000001, 0)])
        result = score_pairs(
            _pairs([infinite, past_180, ROAD], [ROAD, past_180, ROAD]), model
        )
        assert result["probability"].isna().tolist() == [True, False, False]

    def test_reads_bytearrays_and_leaves_the_input_alone(self, model):
        pairs = _pairs([ROAD], [ROAD])
        expected = score_pairs(pairs, model)
        pairs["geometry"] = [bytearray(pairs["geometry"][0])]
        pd.testing.assert_frame_equal(score_pairs(pairs, model), expected)
        assert isinstance(pairs["geometry"][0], bytearray)

    def test_empty_table(self, model):
        result = score_pairs(_pairs([], []), model)
        assert len(result) == 0
        assert result["probability"].dtype == float

    @pytest.mark.parametrize("side", ["id", "base_id"])
    def test_one_id_with_two_lines_is_refused(self, model, side):
        """A line split at the antimeridian that kept its id: the overlaps would mean either."""
        east, west = (
            LineString([(179.99, 0), (180, 0)]),
            LineString([(-180, 0), (-179.99, 0)]),
        )
        pairs = _pairs([east, west], [east, west])
        pairs[side] = ["split", "split"]
        with pytest.raises(ValueError, match="'split' two different lines"):
            score_pairs(pairs, model)

    def test_a_line_with_nan_coordinates_under_one_id_is_left_unscored(self, model):
        """From the review: NaN never equals itself, so this was two lines and failed the batch."""
        broken = LineString([(0, np.nan), (0.001, 0)])
        pairs = _pairs(
            [broken, broken], [ROAD, LineString([(0, 0.00001), (0.001, 0.00001)])]
        )
        pairs["id"] = ["r", "r"]
        result = score_pairs(pairs, model)
        assert result["probability"].isna().all()

    def test_a_pair_given_twice_keeps_both_rows_and_the_index(self, model):
        pairs = _pairs([ROAD, ROAD], [ROAD, ROAD]).set_axis([7, 9])
        pairs["id"], pairs["base_id"] = "a", "x"
        result = score_pairs(pairs, model)
        assert result.index.tolist() == [7, 9]
        assert result["probability"].iloc[0] == result["probability"].iloc[1]


@pytest.mark.parametrize(
    ("convert", "error"),
    [(shapely.to_wkt, "WKB bytes or hex"), (lambda line: line, "WKB bytes or hex")],
    ids=["wkt", "shapely"],
)
def test_geometry_that_isnt_wkb_is_an_error(model, convert, error):
    """From the engine review: WKT text left every row unscored instead of failing."""
    pairs = pd.DataFrame(
        {
            "id": ["a"],
            "base_id": ["b"],
            "geometry": [convert(ROAD)],
            "base_geometry": [None],
        }
    )
    with pytest.raises(ValueError, match=error):
        score_pairs(pairs, model)


def test_geometry_may_be_hex_wkb(model):
    segment = LineString([(0, 0.00001), (0.001, 0.00001)])
    as_bytes = _pairs([ROAD], [segment])
    as_hex = as_bytes.assign(
        **{c: [as_bytes[c][0].hex()] for c in ("geometry", "base_geometry")}
    )
    pd.testing.assert_frame_equal(
        score_pairs(as_hex, model), score_pairs(as_bytes, model)
    )
