"""Shipped models: refit on all labels, refuse dirty trees, record generated metrics."""

import json
import shutil
from pathlib import Path

import pytest
from crosswalk_engine.model import model_digest
from typer.testing import CliRunner

import crosswalk.matching.ml as ml_module
from crosswalk.cli import app
from crosswalk.config import ENGINE_PHYSICAL_FEATURES
from crosswalk.matching.ml import MLMatcher, model_holdout
from crosswalk.model_export import (
    MODEL_CARD_BEGIN,
    MODEL_CARD_END,
    build_spark_model_manifest,
    update_model_card_metrics,
)

from .test_model_holdout import DATASETS, FAST_XGB, _make_labels_dir
from .test_osm_drift_examples import write_osm_examples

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
    counts = meta["refit"]["counts"]
    assert (counts["human"], counts["agent"], counts["training_total"]) == (n_all, 0, n_all)
    assert counts["training_datasets"] == {d: 80 for d in DATASETS}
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
    import crosswalk.cli.main as cli_main

    monkeypatch.setattr(cli_main, "_require_clean_tree_for_ship", lambda labels_dir: None)
    monkeypatch.setattr(ml_module, "source_commit_provenance", lambda repo=None: {})
    target = tmp_path / "bundled.joblib"
    monkeypatch.setattr("crosswalk.config.bundled_model_path", lambda: target)
    monkeypatch.setattr(
        ml_module, "DEFAULT_XGB_PARAMS", {**ml_module.DEFAULT_XGB_PARAMS, **FAST_XGB}
    )
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 1  # the shipped recipe includes the OSM-drift examples
    assert "--ship needs" in result.output and not target.exists()

    write_osm_examples(labels_dir, n=12)
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 0, result.output
    loaded = MLMatcher()
    loaded.load_model(str(target), allow_version_mismatch=True)
    assert loaded.training_metadata["refit"]["scope"] == "all_labels"
    assert loaded.training_metadata["refit"]["counts"]["osm_drift"] == 12


def test_model_card_metrics_block_is_regenerated(labels_dir, tmp_path):
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), refit_full=True, **FAST_XGB)
    manifest = build_spark_model_manifest(matcher)
    assert manifest["metrics"] == matcher.training_metadata["holdout_metrics"]
    # The builder binds the booster, so no exporter can leave the digest out.
    booster_json = bytes(matcher.model.get_booster().save_raw("json"))
    assert manifest["model_sha256"] == model_digest(booster_json)
    json.dumps(manifest, allow_nan=False)  # strict JSON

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


@pytest.mark.parametrize(
    "extra",
    [
        ["-x", "ds_a"],
        ["--exclude-semantic"],
        ["-o", "x.joblib"],
        ["--agent-weight", "0.5"],
        ["--no-osm-examples"],
    ],
)
def test_ship_rejects_options_that_change_the_artifact(labels_dir, extra):
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship", *extra])
    assert result.exit_code != 0
    assert "cannot be combined" in result.output


def _fake_checkout(tmp_path, monkeypatch):
    """A git checkout whose layout mirrors the repo, with cli/main.py's __file__ inside it."""
    import subprocess

    import crosswalk.cli.main as cli_main
    import crosswalk.provenance as prov

    root = tmp_path / "checkout"
    (root / "src" / "crosswalk" / "cli").mkdir(parents=True)
    (root / "labels" / "human").mkdir(parents=True)
    (root / "labels" / "human" / "tracked.csv").write_text("x\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "add", "labels"], check=True)
    monkeypatch.setattr(cli_main, "__file__", str(root / "src" / "crosswalk" / "cli" / "main.py"))
    monkeypatch.setattr(
        prov, "source_commit_provenance", lambda repo=None: {"tracked_dirty": False}
    )
    return root, cli_main


def test_ship_refuses_labels_outside_the_checkout(tmp_path, monkeypatch):
    import typer

    root, cli_main = _fake_checkout(tmp_path, monkeypatch)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    with pytest.raises(typer.Exit):
        cli_main._require_clean_tree_for_ship(outside)
    cli_main._require_clean_tree_for_ship(root / "labels")  # tracked only: allowed


def test_ship_refuses_untracked_label_files(tmp_path, monkeypatch):
    import typer

    root, cli_main = _fake_checkout(tmp_path, monkeypatch)
    new = root / "labels" / "human" / "dataset=new"
    new.mkdir()
    (new / "data.csv").write_text("x\n")
    with pytest.raises(typer.Exit):
        cli_main._require_clean_tree_for_ship(root / "labels")


def _spark_ship_env(tmp_path, monkeypatch, card_text):
    import crosswalk.cli.main as cli_main
    import crosswalk.matching.ml as ml

    root = tmp_path / "checkout"
    (root / "src" / "crosswalk" / "cli").mkdir(parents=True)
    (root / "docs").mkdir()
    card = root / "docs" / "SPARK_MODEL_CARD.md"
    card.write_text(card_text)
    monkeypatch.setattr(cli_main, "__file__", str(root / "src" / "crosswalk" / "cli" / "main.py"))
    monkeypatch.setattr(cli_main, "_require_clean_tree_for_ship", lambda labels_dir: None)
    model = tmp_path / "spark_model.json"
    manifest = tmp_path / "spark_manifest.json"
    monkeypatch.setattr("crosswalk.config.bundled_spark_model_path", lambda: model)
    monkeypatch.setattr("crosswalk.config.bundled_spark_manifest_path", lambda: manifest)
    monkeypatch.setattr(
        "crosswalk.config.SPARK_PORTABLE_XGB_PARAMS", {"n_estimators": 5, "max_depth": 2}
    )
    monkeypatch.setattr(ml, "source_commit_provenance", lambda repo=None: {"sha": "abc123"})
    return card, model, manifest


def test_export_spark_ship_writes_bundle_and_card(labels_dir, tmp_path, monkeypatch):
    card, model, manifest = _spark_ship_env(
        tmp_path, monkeypatch, f"# Card\n{MODEL_CARD_BEGIN}\n- old\n{MODEL_CARD_END}\nTail\n"
    )
    result = CliRunner().invoke(app, ["export-spark-model", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 1 and "needs the engine's OSM examples" in result.output
    shutil.copytree(Path(__file__).parents[2] / "labels" / "auto", labels_dir / "auto")
    result = CliRunner().invoke(app, ["export-spark-model", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 0, result.output
    data = json.loads(manifest.read_text())
    assert data["training_metadata"]["refit"]["scope"] == "all_labels"
    assert data["features"][-4:] == ENGINE_PHYSICAL_FEATURES
    assert data["training_metadata"]["training_options"]["engine_physical"] is True
    assert data["training_metadata"]["refit"]["counts"]["osm_drift"] > 40_000
    assert data["metrics"]["n_test"] > 0
    assert model.exists()
    # The manifest is bound to the model file written beside it (MatchModel.load checks it).
    assert data["model_sha256"] == model_digest(model.read_bytes())
    text = card.read_text()
    assert "- old" not in text and "abc123" in text and text.endswith("Tail\n")


def test_export_spark_ship_with_broken_card_writes_nothing(labels_dir, tmp_path, monkeypatch):
    card, model, manifest = _spark_ship_env(tmp_path, monkeypatch, "# Card without markers\n")
    result = CliRunner().invoke(app, ["export-spark-model", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 1
    assert not model.exists() and not manifest.exists()
    assert card.read_text() == "# Card without markers\n"
