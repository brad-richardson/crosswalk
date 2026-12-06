"""Shipped models: refit on all labels, refuse dirty trees, record generated metrics."""

import json

import pytest
from typer.testing import CliRunner

import crosswalk.matching.ml as ml_module
from crosswalk.cli import app
from crosswalk.matching.ml import MLMatcher, model_holdout
from crosswalk.model_export import (
    MODEL_CARD_BEGIN,
    MODEL_CARD_END,
    build_spark_model_manifest,
    update_model_card_metrics,
)

from .test_model_holdout import DATASETS, FAST_XGB, _make_labels_dir

pytest.importorskip("xgboost")


@pytest.fixture
def labels_dir(tmp_path):
    return _make_labels_dir(tmp_path)


def test_refit_full_trains_on_every_label_and_records_holdout(tmp_path):
    labels_dir = _make_labels_dir(tmp_path, n_per_dataset=80)  # enough rows to calibrate
    matcher = MLMatcher()
    results = matcher.train(labels_dir=str(labels_dir), seed=7, refit_full=True, **FAST_XGB)
    meta = matcher.training_metadata

    n_all = 80 * len(DATASETS)
    assert meta["refit"]["scope"] == "all_labels"
    assert meta["refit"]["counts"] == {"human": n_all, "agent": 0, "training_total": n_all}
    assert meta["counts"]["human_train"] < n_all  # the reporting split is still recorded
    assert meta["holdout_metrics"]["n_test"] == meta["counts"]["human_test"]
    assert "refit on all labels" in meta["holdout_metrics"]["model"]
    assert matcher.calibrator is not None
    assert results["refit"] is meta["refit"]
    assert meta["refit"]["training_data_sha256"] != meta["fingerprints"]["training_data_sha256"]


def test_refit_model_has_no_holdout(labels_dir, tmp_path):
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), refit_full=True, **FAST_XGB)
    with pytest.raises(ValueError, match="refit on all labels"):
        model_holdout(matcher, labels_dir)

    path = tmp_path / "m.joblib"
    matcher.save_model(str(path))
    result = CliRunner().invoke(
        app, ["eval", "--model", str(path), "--labels", str(labels_dir), "--skip-save"]
    )
    assert result.exit_code == 1
    assert "Recorded holdout metrics" in result.output


def test_refit_model_still_scores_datasets_it_excluded(labels_dir):
    matcher = MLMatcher()
    matcher.train(
        labels_dir=str(labels_dir), refit_full=True, exclude_datasets=["ds_c"], **FAST_XGB
    )
    holdout = model_holdout(matcher, labels_dir, datasets=["ds_c"])
    assert len(holdout.test_df) == 30


def test_default_training_records_holdout_without_refit(labels_dir):
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), **FAST_XGB)
    assert "refit" not in matcher.training_metadata
    assert matcher.training_metadata["holdout_metrics"]["model"].startswith("this model")


def test_fit_never_receives_the_holdout(labels_dir, monkeypatch):
    import xgboost as xgb

    real_fit = xgb.XGBClassifier.fit
    seen = []

    def spy(self, X, y, *args, **kwargs):
        seen.append(kwargs)
        return real_fit(self, X, y, *args, **kwargs)

    monkeypatch.setattr(xgb.XGBClassifier, "fit", spy)
    MLMatcher().train(labels_dir=str(labels_dir), **FAST_XGB)
    assert seen and not any("eval_set" in kw for kw in seen)


@pytest.mark.parametrize("dirty", [True, None])
def test_ship_refuses_dirty_or_unknown_tree(labels_dir, tmp_path, monkeypatch, dirty):
    import crosswalk.provenance as prov

    monkeypatch.setattr(
        prov, "source_commit_provenance", lambda repo=None: {"tracked_dirty": dirty}
    )
    target = tmp_path / "bundled.joblib"
    monkeypatch.setattr("crosswalk.config.bundled_model_path", lambda: target)
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 1
    assert "Refusing to ship" in result.output
    assert not target.exists()


def test_ship_writes_bundled_refit_model(labels_dir, tmp_path, monkeypatch):
    import crosswalk.provenance as prov

    monkeypatch.setattr(
        prov, "source_commit_provenance", lambda repo=None: {"tracked_dirty": False}
    )
    monkeypatch.setattr(ml_module, "source_commit_provenance", lambda repo=None: {})
    target = tmp_path / "bundled.joblib"
    monkeypatch.setattr("crosswalk.config.bundled_model_path", lambda: target)
    monkeypatch.setattr(
        ml_module, "DEFAULT_XGB_PARAMS", {**ml_module.DEFAULT_XGB_PARAMS, **FAST_XGB}
    )
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 0, result.output
    loaded = MLMatcher()
    loaded.load_model(str(target), allow_version_mismatch=True)
    assert loaded.training_metadata["refit"]["scope"] == "all_labels"


def test_model_card_metrics_block_is_regenerated(labels_dir, tmp_path):
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), refit_full=True, **FAST_XGB)
    manifest = build_spark_model_manifest(matcher)
    assert manifest["metrics"] == matcher.training_metadata["holdout_metrics"]
    json.dumps(manifest)  # serialisable

    card = tmp_path / "card.md"
    card.write_text(f"# Card\n\n{MODEL_CARD_BEGIN}\n- stale\n{MODEL_CARD_END}\n\nTail text\n")
    update_model_card_metrics(card, manifest)
    text = card.read_text()
    assert "- stale" not in text
    assert "Shipped model:** refit on all 90 labels" in text
    assert text.endswith("Tail text\n")
    assert text.count(MODEL_CARD_BEGIN) == 1


def test_real_model_card_has_markers():
    from pathlib import Path

    text = (Path(__file__).parents[2] / "docs" / "SPARK_MODEL_CARD.md").read_text()
    assert text.index(MODEL_CARD_BEGIN) < text.index(MODEL_CARD_END)
