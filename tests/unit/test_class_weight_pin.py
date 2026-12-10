"""The class weight (scale_pos_weight) is pinned per model, not recomputed from the labels.

Recomputing it as no_match / match meant every match -> no_match correction raised
the weight on match, so each round of corrections pushed the model towards match.
"""

import pandas as pd
import pytest

from crosswalk.config import ENGINE_SCALE_POS_WEIGHT, NATIVE_SCALE_POS_WEIGHT
from crosswalk.matching.ml import MLMatcher

from .test_model_holdout import FAST_XGB, _make_labels_dir

xgb = pytest.importorskip("xgboost")


def _flip_matches_to_no_match(labels_dir, every=3):
    """Correct some matches to no_match in every dataset, as a label audit would."""
    for csv in labels_dir.glob("human/dataset=*/data.csv"):
        df = pd.read_csv(csv)
        matches = df.index[df["label"] == "match"]
        df.loc[matches[::every], "label"] = "no_match"
        df.to_csv(csv, index=False)


def _train(tmp_path, name, *, flip, monkeypatch, **kwargs):
    """Train with refit; return the metadata and every scale_pos_weight XGBoost was built with."""
    labels_dir = _make_labels_dir(tmp_path / name, n_per_dataset=60)
    if flip:
        _flip_matches_to_no_match(labels_dir)
    seen = []
    real_fit = xgb.XGBClassifier.fit

    def spy(self, *args, **fit_kwargs):
        seen.append(self.get_params()["scale_pos_weight"])
        return real_fit(self, *args, **fit_kwargs)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy)
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), seed=7, refit_full=True, **FAST_XGB, **kwargs)
    monkeypatch.setattr(xgb.XGBClassifier, "fit", real_fit)
    assert matcher.model.get_params()["scale_pos_weight"] == seen[-1]
    return matcher.training_metadata, seen


@pytest.mark.parametrize(
    ("engine_physical", "pinned"),
    [(False, NATIVE_SCALE_POS_WEIGHT), (True, ENGINE_SCALE_POS_WEIGHT)],
)
def test_weight_does_not_move_when_labels_change(tmp_path, monkeypatch, engine_physical, pinned):
    before, seen_before = _train(
        tmp_path, "before", flip=False, monkeypatch=monkeypatch, engine_physical=engine_physical
    )
    after, seen_after = _train(
        tmp_path, "after", flip=True, monkeypatch=monkeypatch, engine_physical=engine_physical
    )

    # The label mix moved (the old code's weight would have moved with it) ...
    for meta in (before, after):
        assert meta["class_weight"]["source"] == "pinned"
    assert (
        after["class_weight"]["training_label_ratio"]
        > before["class_weight"]["training_label_ratio"]
    )
    assert (
        after["refit"]["class_weight"]["training_label_ratio"]
        > before["refit"]["class_weight"]["training_label_ratio"]
    )
    # ... the weight didn't: every fit (reporting, CV/calibration folds, refit) used the pin.
    assert set(seen_before) == set(seen_after) == {pinned}
    for meta in (before, after):
        assert meta["class_weight"]["scale_pos_weight"] == pinned
        assert meta["model_params"]["scale_pos_weight"] == pinned
        assert meta["refit"]["class_weight"]["scale_pos_weight"] == pinned
        assert meta["refit"]["model_params"]["scale_pos_weight"] == pinned


def test_explicit_override_wins_and_is_recorded(tmp_path, monkeypatch):
    meta, seen = _train(
        tmp_path, "override", flip=True, monkeypatch=monkeypatch, scale_pos_weight=2.5
    )
    assert set(seen) == {2.5}
    assert meta["class_weight"] == {
        **meta["class_weight"],
        "scale_pos_weight": 2.5,
        "source": "override",
    }
    assert meta["refit"]["class_weight"]["scale_pos_weight"] == 2.5
    assert meta["refit"]["model_params"]["scale_pos_weight"] == 2.5
