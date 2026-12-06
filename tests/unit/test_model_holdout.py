"""`model_holdout` / `crosswalk eval --model` must score only the model's own holdout.

Regression guard: eval used to filter labels to ``--dataset`` before calling
``segment_aware_split``. Splitting the filtered frame gives an unrelated
partition, and most of its "test" rows were training rows of the model.
"""

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

import crosswalk.matching.ml as ml_module
from crosswalk.cli import app
from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION
from crosswalk.labeling.label_store import LabelStore
from crosswalk.matching.ml import MLMatcher, model_holdout

pytest.importorskip("xgboost")

FAST_XGB = {"n_estimators": 5, "max_depth": 2}
DATASETS = ("ds_a", "ds_b", "ds_c")


def _write_dataset(labels_dir, dataset, n, seed):
    rng = np.random.default_rng(seed)
    gers = [f"{dataset}_G{i}" for i in range(n)]
    targets = [f"{dataset}_T{i}" for i in range(n)]
    human_dir = labels_dir / "human" / f"dataset={dataset}"
    human_dir.mkdir(parents=True)
    pd.DataFrame(
        {
            "gers_id": gers,
            "target_id": targets,
            "label": ["match" if i % 2 == 0 else "no_match" for i in range(n)],
            "labeler": ["human"] * n,
            "labeled_at": ["2026-01-01T00:00:00"] * n,
            "session_id": ["s"] * n,
        }
    ).to_csv(human_dir / "data.csv", index=False)

    features_dir = labels_dir / "features" / f"dataset={dataset}"
    features_dir.mkdir(parents=True)
    data = {"gers_id": gers, "target_id": targets, "feature_version": [FEATURE_VERSION] * n}
    for col in FEATURE_COLUMNS:
        data[col] = rng.random(n).tolist()
    pd.DataFrame(data).to_parquet(features_dir / "data.parquet", index=False)


def _make_labels_dir(tmp_path, n_per_dataset=30):
    labels_dir = tmp_path / "labels"
    for i, dataset in enumerate(DATASETS):
        _write_dataset(labels_dir, dataset, n_per_dataset, seed=i)
    return labels_dir


def _keys(df):
    return set(zip(df["dataset"], df["gers_id"], df["target_id"], strict=True))


@pytest.fixture
def trained(tmp_path, monkeypatch):
    """Train on the fixture labels, capturing train()'s own split."""
    labels_dir = _make_labels_dir(tmp_path)
    captured = {}
    real_split = ml_module.segment_aware_split

    def _spy(df, *args, **kwargs):
        result = real_split(df, *args, **kwargs)
        if "train" not in captured:  # first call is train()'s holdout split
            captured["train"] = _keys(df.iloc[result[0]])
            captured["test"] = _keys(df.iloc[result[1]])
        return result

    monkeypatch.setattr(ml_module, "segment_aware_split", _spy)
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), test_size=0.3, seed=7, **FAST_XGB)
    monkeypatch.setattr(ml_module, "segment_aware_split", real_split)

    model_path = tmp_path / "model.joblib"
    matcher.save_model(str(model_path))
    loaded = MLMatcher()
    loaded.load_model(str(model_path), allow_version_mismatch=True)
    return loaded, labels_dir, captured, model_path


def test_full_holdout_is_exactly_trainings_holdout(trained):
    matcher, labels_dir, captured, _ = trained

    holdout = model_holdout(matcher, labels_dir)

    assert _keys(holdout.test_df) == captured["test"]
    assert holdout.verified is True
    assert (holdout.seed, holdout.test_size) == (7, 0.3)  # from the artifact, not defaults
    assert holdout.n_labels == 30 * len(DATASETS)


def test_dataset_filter_applies_after_the_split(trained):
    matcher, labels_dir, captured, _ = trained

    holdout = model_holdout(matcher, labels_dir, datasets=["ds_b"])

    expected = {k for k in captured["test"] if k[0] == "ds_b"}
    assert expected, "fixture should put some ds_b rows in the holdout"
    assert _keys(holdout.test_df) == expected
    assert not _keys(holdout.test_df) & captured["train"]
    assert holdout.verified is True


def test_filter_then_split_would_have_leaked(trained):
    """Documents the old bug on this fixture, so the test above is meaningful."""
    _, labels_dir, captured, _ = trained

    frame = LabelStore.load_all(labels_dir)
    frame = frame[frame["dataset"] == "ds_b"].reset_index(drop=True)
    _, old_test_idx = ml_module.segment_aware_split(frame, test_size=0.3, random_state=7)
    assert _keys(frame.iloc[old_test_idx]) & captured["train"]


def test_feature_names_not_mutated(trained):
    matcher, labels_dir, _, _ = trained
    before = list(matcher.feature_names)

    model_holdout(matcher, labels_dir)

    assert matcher.feature_names == before


def test_label_change_after_training_is_flagged(trained):
    matcher, labels_dir, _, _ = trained
    _write_dataset(labels_dir, "ds_new", 5, seed=99)

    holdout = model_holdout(matcher, labels_dir)

    assert holdout.verified is False


def test_artifact_without_split_metadata_uses_defaults(trained):
    matcher, labels_dir, _, _ = trained
    matcher.training_metadata = None

    holdout = model_holdout(matcher, labels_dir, default_seed=3, default_test_size=0.2)

    assert holdout.verified is None
    assert (holdout.seed, holdout.test_size) == (3, 0.2)


def test_unknown_dataset_fails(trained):
    matcher, labels_dir, _, _ = trained
    with pytest.raises(ValueError, match="nope"):
        model_holdout(matcher, labels_dir, datasets=["nope"])


def test_pending_backfill_model_still_verifies(tmp_path, monkeypatch):
    """train() appends pending-backfill columns as NaN; verification must mirror that."""
    labels_dir = _make_labels_dir(tmp_path)
    dropped = "coverage_ratio"
    for dataset in DATASETS:
        path = labels_dir / "features" / f"dataset={dataset}" / "data.parquet"
        pd.read_parquet(path).drop(columns=[dropped]).to_parquet(path, index=False)
    monkeypatch.setattr(ml_module, "PENDING_BACKFILL_FEATURES", {dropped})

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), test_size=0.3, **FAST_XGB)
    assert matcher.feature_names[-1] == dropped

    assert model_holdout(matcher, labels_dir).verified is True


def test_cli_eval_model_dataset_uses_model_holdout(trained):
    _, labels_dir, captured, model_path = trained

    result = CliRunner().invoke(
        app,
        [
            "eval",
            "--model",
            str(model_path),
            "--labels",
            str(labels_dir),
            "--dataset",
            "ds_b",
            "--skip-save",
        ],
    )

    assert result.exit_code == 0, result.output
    n_expected = sum(1 for k in captured["test"] if k[0] == "ds_b")
    assert f"filtered to ['ds_b']: {n_expected} samples" in result.output
    assert "Holdout verified" in result.output


def _train_capturing_split(labels_dir, monkeypatch, **train_kwargs):
    captured = {}
    real_split = ml_module.segment_aware_split

    def _spy(df, *args, **kwargs):
        result = real_split(df, *args, **kwargs)
        if "train" not in captured:
            captured["train"] = _keys(df.iloc[result[0]])
            captured["test"] = _keys(df.iloc[result[1]])
        return result

    monkeypatch.setattr(ml_module, "segment_aware_split", _spy)
    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), test_size=0.3, seed=7, **FAST_XGB, **train_kwargs)
    monkeypatch.setattr(ml_module, "segment_aware_split", real_split)
    return matcher, captured


def test_excluded_dataset_model_reproduces_split(tmp_path, monkeypatch):
    labels_dir = _make_labels_dir(tmp_path)
    matcher, captured = _train_capturing_split(labels_dir, monkeypatch, exclude_datasets=["ds_c"])

    holdout = model_holdout(matcher, labels_dir, datasets=["ds_b"])
    assert holdout.verified is True
    assert _keys(holdout.test_df) == {k for k in captured["test"] if k[0] == "ds_b"}

    # A dataset training never saw is scored on all of its rows.
    excluded = model_holdout(matcher, labels_dir, datasets=["ds_c"])
    assert excluded.excluded_datasets == ("ds_c",)
    assert len(excluded.test_df) == 30
    assert not _keys(excluded.test_df) & captured["train"]


def test_hausdorff_cut_from_artifact(tmp_path, monkeypatch):
    labels_dir = _make_labels_dir(tmp_path)
    # Push some rows between the 500 m and default 1000 m cuts.
    path = labels_dir / "features" / "dataset=ds_a" / "data.parquet"
    feats = pd.read_parquet(path)
    feats.loc[:9, "hausdorff_distance_m"] = 700.0
    feats.to_parquet(path, index=False)
    matcher, captured = _train_capturing_split(labels_dir, monkeypatch, max_hausdorff_m=500.0)

    holdout = model_holdout(matcher, labels_dir)

    assert holdout.verified is True
    assert _keys(holdout.test_df) == captured["test"]


def test_cli_reports_unverified_holdout_and_unknown_dataset(trained):
    _, labels_dir, _, model_path = trained
    _write_dataset(labels_dir, "ds_new", 5, seed=99)
    runner = CliRunner()
    base = ["eval", "--model", str(model_path), "--labels", str(labels_dir), "--skip-save"]

    changed = runner.invoke(app, base)
    assert changed.exit_code == 0, changed.output
    assert "Holdout NOT verified" in changed.output
    assert "at training 90" in changed.output

    unknown = runner.invoke(app, [*base, "--dataset", "nope"])
    assert unknown.exit_code == 1
    assert "nope" in unknown.output
