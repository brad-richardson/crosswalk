"""Automatic OSM-drift examples: training rows only, and calibrated the way they were tested."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import crosswalk.matching.ml as ml_module
from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION
from crosswalk.labeling.label_store import LabelStore
from crosswalk.labeling.osm_drift import load_osm_drift_examples, osm_drift_path
from crosswalk.matching.ml import MLMatcher

from .test_model_holdout import DATASETS, FAST_XGB, _make_labels_dir
from .test_train_eval_integrity import _make_labels_dir as make_agent_labels_dir

REPO_LABELS = Path(__file__).parents[2] / "labels"


def write_osm_examples(labels_dir, n=40, **overrides):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "country": ["aa" if i % 2 else "bb" for i in range(n)],
            "target_id": [f"osm_way_{i}" for i in range(n)],
            "gers_id": [f"OSM_G{i}" for i in range(n)],
            "label": ["match" if i % 4 == 0 else "no_match" for i in range(n)],
            "feature_version": FEATURE_VERSION,
            **{c: rng.random(n) for c in FEATURE_COLUMNS},
        }
    ).assign(**overrides)
    path = osm_drift_path(labels_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


@pytest.fixture
def labels_dir(tmp_path):
    return _make_labels_dir(tmp_path, n_per_dataset=80)


def _train(labels_dir, **kwargs):
    pytest.importorskip("xgboost")
    matcher = MLMatcher()
    results = matcher.train(labels_dir=str(labels_dir), seed=7, **{**FAST_XGB, **kwargs})
    return matcher, results


def test_examples_train_but_never_enter_the_holdout(labels_dir):
    base, base_results = _train(labels_dir)
    write_osm_examples(labels_dir)
    off, _ = _train(labels_dir)
    on, results = _train(labels_dir, osm_examples=True, refit_full=True)

    assert off.training_metadata["fingerprints"] == base.training_metadata["fingerprints"]
    a, b = base.training_metadata, on.training_metadata
    for key in ("labeled_data_sha256", "split_sha256"):
        assert a["fingerprints"][key] == b["fingerprints"][key]
    assert results["n_test"] == base_results["n_test"]
    assert b["counts"]["human_train"] == a["counts"]["human_train"]
    assert b["counts"]["osm_drift_train"] == 40
    assert b["training_options"]["osm_examples"] is True
    assert b["refit"]["counts"]["osm_drift"] == 40
    assert b["refit"]["counts"]["training_total"] == b["counts"]["human_labeled"] + 40


def test_examples_join_the_calibration_folds_grouped_by_way(labels_dir, monkeypatch):
    write_osm_examples(labels_dir, target_id=[f"osm_way_{i // 2}" for i in range(40)])
    real, calls = ml_module.fit_isotonic_oof, []
    real_kfold, groups_seen = ml_module.GroupKFold, []

    def spy(oof, y):
        calls.append((np.asarray(oof).copy(), np.asarray(y).copy()))
        return real(oof, y)

    class Recording(real_kfold):
        def split(self, X, y=None, groups=None):
            groups_seen.append(np.asarray(groups))
            return super().split(X, y, groups)

    monkeypatch.setattr(ml_module, "fit_isotonic_oof", spy)
    monkeypatch.setattr(ml_module, "GroupKFold", Recording)
    matcher, _ = _train(labels_dir, osm_examples=True, refit_full=True)
    n_human = matcher.training_metadata["counts"]["human_labeled"]
    oof, y = calls[-1]  # the refit's calibrator
    assert len(oof) == len(y) == n_human + 40
    assert np.isfinite(oof).all()
    osm = [g for g in groups_seen[-1] if g.startswith("osm:")]
    assert len(osm) == 40 and len(set(osm)) == 20


def test_examples_sharing_a_holdout_segment_leave_the_reporting_model_only(labels_dir):
    human = LabelStore.load_all(labels_dir)
    write_osm_examples(labels_dir, gers_id=human["gers_id"].iloc[:40].to_numpy())
    matcher, _ = _train(labels_dir, osm_examples=True, refit_full=True)
    meta = matcher.training_metadata
    assert 0 < meta["counts"]["osm_drift_train"] < 40
    assert meta["refit"]["counts"]["osm_drift"] == 40


def test_reporting_model_calibrates_on_examples_but_scores_f1_on_humans(labels_dir, monkeypatch):
    examples = write_osm_examples(labels_dir)
    cv_f1_sizes, calibrations = [], []
    real_f1, real_iso = ml_module.f1_score, ml_module.fit_isotonic_oof

    def f1_spy(y_true, *args, **kwargs):
        if not calibrations:  # only the CV folds score F1 before the first calibrator
            cv_f1_sizes.append(len(y_true))
        return real_f1(y_true, *args, **kwargs)

    def iso_spy(oof, y):
        calibrations.append(np.asarray(y).copy())
        return real_iso(oof, y)

    monkeypatch.setattr(ml_module, "f1_score", f1_spy)
    monkeypatch.setattr(ml_module, "fit_isotonic_oof", iso_spy)
    matcher, _ = _train(labels_dir, osm_examples=True)
    n_human = matcher.training_metadata["counts"]["human_train"]
    assert sum(cv_f1_sizes) == n_human
    assert len(calibrations[0]) == n_human + 40
    expected = examples.sort_values(["gers_id", "target_id"])["label"] == "match"
    assert calibrations[0][n_human:].tolist() == expected.astype(int).tolist()


def test_excluding_a_dataset_leaves_out_its_countrys_examples(labels_dir):
    country = DATASETS[-1].split("_")[0]
    write_osm_examples(labels_dir, country=[country if i < 15 else "zz" for i in range(40)])
    matcher, _ = _train(labels_dir, osm_examples=True, exclude_datasets=[DATASETS[-1]])
    assert matcher.training_metadata["counts"]["osm_drift_train"] == 25


def test_examples_keep_full_weight_beside_agent_labels(tmp_path, monkeypatch):
    xgb = pytest.importorskip("xgboost")
    labels_dir = make_agent_labels_dir(tmp_path, n_human=40, n_agent=10)
    write_osm_examples(labels_dir)
    real_fit, weights = xgb.XGBClassifier.fit, []

    def spy(self, X, y, *args, **kwargs):
        if kwargs.get("sample_weight") is not None:
            weights.append(np.asarray(kwargs["sample_weight"]))
        return real_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy)
    _train(labels_dir, osm_examples=True, agent_weight=0.5, refit_full=True)
    assert len(weights) == 2  # reporting model and refit
    for w in weights:
        assert (w[-40:] == 1.0).all()
        assert (w == 0.5).sum() == 10


def test_loader_excludes_countries_and_rejects_bad_files(labels_dir):
    with pytest.raises(FileNotFoundError):
        load_osm_drift_examples(labels_dir)
    write_osm_examples(labels_dir)
    assert set(load_osm_drift_examples(labels_dir, exclude_countries=["aa"])["country"]) == {"bb"}
    write_osm_examples(labels_dir, feature_version="old")
    with pytest.raises(ValueError, match="--no-osm-examples"):
        load_osm_drift_examples(labels_dir)
    write_osm_examples(labels_dir, label="unsure")
    with pytest.raises(ValueError, match="other than match"):
        load_osm_drift_examples(labels_dir)


def test_checked_in_examples():
    """The checked-in file fits the feature contract and stays apart from human labels."""
    df = load_osm_drift_examples(REPO_LABELS, exclude_test_tiles=False)
    assert len(df) == 1287
    assert not df.duplicated(["gers_id", "target_id"]).any()
    assert (df.loc[df["kind"] == "new_id_nonmatch", "label"] == "no_match").all()
    assert not (REPO_LABELS / "human" / "dataset=osm_drift").exists()
