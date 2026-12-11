"""The engine must reproduce the example pairs that other implementations check against."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
from crosswalk_engine.contract import MODEL_FEATURE_NAMES
from crosswalk_engine.features import Roads, compute_features
from crosswalk_engine.model import MatchModel
from crosswalk_engine.projection import project_pairs_to_metres
from crosswalk_engine.scoring import score_pairs

from crosswalk.spark import spark_manifest, spark_model_json

REGENERATE = "if this change is intended, run scripts/build_engine_examples.py"
OVERLAP = ["start", "end", "base_start", "base_end"]


@pytest.fixture(scope="module")
def examples():
    path = Path(__file__).parents[2] / "engine" / "examples" / "scored_pairs.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def pairs(examples):
    table = pd.DataFrame([example["input"] for example in examples], dtype=object)
    for column in ("geometry", "base_geometry"):
        table[column] = pd.Series(
            list(shapely.to_wkb(shapely.from_wkt(table[column]))), dtype=object
        )
    return table


@pytest.fixture(scope="module")
def model():
    return MatchModel.load(spark_model_json().encode(), spark_manifest())


def test_outputs(examples, pairs, model):
    expected = pd.DataFrame([example["output"] for example in examples])
    actual = score_pairs(pairs, model)
    assert actual["id"].tolist() == pairs["id"].tolist()
    assert actual["is_reversed"].astype(object).where(
        actual["is_reversed"].notna(), None
    ).tolist() == [example["output"]["is_reversed"] for example in examples]
    conflict = actual["physical_conflict"].astype(object)
    assert conflict.where(conflict.notna(), None).tolist() == [
        example["output"]["physical_conflict"] for example in examples
    ], REGENERATE
    for column in ["probability", "raw_score", *OVERLAP]:
        np.testing.assert_allclose(
            actual[column], expected[column].astype(float), atol=1e-6, err_msg=REGENERATE
        )
    for column in ("engine_version", "model_version", "feature_version"):
        assert actual[column].tolist() == expected[column].tolist(), REGENERATE


def test_features_and_raw_scores(examples, pairs, model):
    ref, target = project_pairs_to_metres(
        *(
            shapely.from_wkb(pairs[column].to_numpy(object))
            for column in ("base_geometry", "geometry")
        )
    )

    def column(name):
        return pairs[name].to_list()

    matrix = compute_features(
        Roads(
            ref,
            *(column(f"base_{c}") for c in ("names", "class", "subclass")),
            road_flags=column("base_road_flags"),
            level_rules=column("base_level_rules"),
        ),
        Roads(
            target,
            *(column(c) for c in ("names", "class", "subclass")),
            **{c: column(c) for c in ("bridge", "tunnel", "layer", "physical_domains")},
        ),
    ).model_matrix
    for k, name in enumerate(MODEL_FEATURE_NAMES):
        expected = np.array([example["features"][name] for example in examples], dtype=float)
        message = f"{name}: {REGENERATE}"
        np.testing.assert_allclose(matrix[:, k], expected, rtol=1e-6, atol=1e-4, err_msg=message)
    raw_scores = np.array([example["raw_score"] for example in examples], dtype=float)
    np.testing.assert_allclose(model.predict_raw_scores(matrix), raw_scores, atol=1e-6)


def test_physical_examples_are_present(examples):
    physical = [e for e in examples if e["input"].get("physical_domains") is not None]
    assert physical, REGENERATE
    assert any(e["features"]["bridge_fraction_delta"] is not None for e in physical)


def test_batches_do_not_affect_results(pairs, model):
    whole = score_pairs(pairs, model)
    parts = [score_pairs(pairs.iloc[i::3], model) for i in range(3)]
    pd.testing.assert_frame_equal(pd.concat(parts).sort_index(), whole, check_exact=True)
