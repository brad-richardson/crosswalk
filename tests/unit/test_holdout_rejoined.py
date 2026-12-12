"""The v1.0 holdout rejoined development on 2026-12-11; the reserved datasets stay out.

The holdout mechanism itself is tested with the v1.0 set standing in for a current holdout
(``v1_holdout_current``). These tests check the configuration as it is: no current holdout,
the nine v1.0 datasets are development data, ``--include-holdout`` is refused, and the
datasets reserved for the next holdout are still left out everywhere. Label trees are
synthetic, apart from the last test, which loads the repo's development labels.
"""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.evaluation import harness, holdout, load_eval_frame
from crosswalk.evaluation.holdout import (
    HOLDOUT_DATASETS,
    HOLDOUT_REGIONS,
    RESERVED_HOLDOUT_DATASETS,
    V1_READ_DATASETS,
    excluded_datasets,
    holdout_city_overlap,
    holdout_record,
    holdout_warning,
    label_exclusions,
    require_current_holdout,
    v1_read_holdout,
)
from crosswalk.labeling.label_store import LabelStore

from .test_eval_holdout import DEV, HELD, _write_dataset

RESERVED = "jp_sapporo_roads"


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD, RESERVED)):
        _write_dataset(root, ds, seed=i)
    return root


def test_there_is_no_current_holdout():
    assert HOLDOUT_REGIONS == {} and frozenset() == HOLDOUT_DATASETS
    assert HELD in V1_READ_DATASETS and not V1_READ_DATASETS & RESERVED_HOLDOUT_DATASETS
    assert RESERVED in RESERVED_HOLDOUT_DATASETS
    # Development and shipping now leave out the same datasets: the reserved ones only.
    assert excluded_datasets() == RESERVED_HOLDOUT_DATASETS
    assert label_exclusions("development") == label_exclusions("ship") == RESERVED_HOLDOUT_DATASETS


def test_v1_read_holdout_restores_the_current_holdout():
    with v1_read_holdout():
        assert holdout.HOLDOUT_DATASETS == V1_READ_DATASETS
        assert excluded_datasets() == V1_READ_DATASETS | RESERVED_HOLDOUT_DATASETS
    assert frozenset() == holdout.HOLDOUT_DATASETS and holdout.HOLDOUT_REGIONS == {}
    with pytest.raises(RuntimeError), v1_read_holdout():
        raise RuntimeError
    assert frozenset() == holdout.HOLDOUT_DATASETS


def test_v1_datasets_are_development_data(labels_dir):
    frame = load_eval_frame(labels_dir)
    assert set(frame.meta["dataset"]) == {*DEV, HELD}
    loaded = LabelStore.load_all(labels_dir, skip_errors=False)
    assert set(loaded["dataset"]) == {*DEV, HELD}
    shipped = LabelStore.load_all(labels_dir, skip_errors=False, purpose="ship")
    assert set(shipped["dataset"]) == {*DEV, HELD}
    record = holdout_record(labels_dir, False)
    assert record["holdout_datasets"] == [] and record["holdout_datasets_excluded"] == []
    assert record["reserved_holdout_datasets"] == [RESERVED]


def test_include_holdout_is_refused_and_never_brings_back_reserved(labels_dir):
    with pytest.raises(ValueError, match="no current holdout"):
        require_current_holdout()
    with pytest.raises(ValueError, match="no current holdout"):
        holdout_warning()
    # The loaders' own parameter still never reaches the reserved datasets.
    frame = load_eval_frame(labels_dir, include_holdout=True)
    assert RESERVED not in set(frame.meta["dataset"])


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "--scheme", "loro"],
        ["train"],
        ["export-spark-model"],
    ],
)
def test_cli_refuses_include_holdout(labels_dir, tmp_path, args):
    result = CliRunner().invoke(
        app, [*args, "--labels", str(labels_dir), "-o", str(tmp_path / "out"), "--include-holdout"]
    )
    assert result.exit_code == 1, result.output
    assert "there is no current holdout" in " ".join(result.output.split())


def test_analyze_errors_refuses_include_holdout(labels_dir, tmp_path):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2)
    model = tmp_path / "m.joblib"
    matcher.save_model(str(model))
    result = CliRunner().invoke(
        app,
        ["analyze", "errors", "-m", str(model), "-l", str(labels_dir), "--include-holdout"],
    )
    assert result.exit_code == 1, result.output
    assert "there is no current holdout" in " ".join(result.output.split())


def test_blocking_recall_refuses_include_holdout(labels_dir, tmp_path):
    missing = str(tmp_path / "missing.parquet")
    result = CliRunner().invoke(
        app,
        [
            "blocking-recall",
            missing,
            missing,
            "-d",
            DEV[0],
            "--labels-dir",
            str(labels_dir),
            "--include-holdout",
        ],
    )
    assert result.exit_code == 1, result.output
    assert "there is no current holdout" in " ".join(result.output.split())


def test_run_loo_by_type_cv_refuses_include_holdout(labels_dir):
    from crosswalk.eval_utils import run_loo_by_type_cv

    with pytest.raises(ValueError, match="no current holdout"):
        run_loo_by_type_cv(labels_dir, include_holdout=True)


def test_a_dataset_in_a_v1_city_is_development_data(labels_dir):
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)  # city of co_bogota_roads
    assert "co_bogota_sidewalks" in set(load_eval_frame(labels_dir).meta["dataset"])


def test_a_dataset_in_a_reserved_city_is_still_refused(monkeypatch):
    """The reserved datasets' cities still count as holdout geography."""
    from crosswalk.evaluation import regions

    fake = {RESERVED: {"city": "reserved-city"}, "new_dataset": {"city": "reserved-city"}}
    monkeypatch.setattr(regions, "load_regions", lambda: fake)
    assert holdout_city_overlap(["new_dataset"]) == {"new_dataset": "reserved-city"}
    with pytest.raises(ValueError, match="reserved for the next one"):
        holdout.refuse_holdout_city_overlap(["new_dataset"])


def test_repo_development_labels_include_v1_and_never_reserved():
    """The real labels: the default eval frame now has the v1.0 datasets, never the reserved."""
    labels = Path(__file__).parents[2] / "labels"
    if not (labels / "features").is_dir():
        pytest.skip("no labels in this checkout")
    frame = harness.load_eval_frame(labels)
    datasets = set(frame.meta["dataset"])
    assert not datasets & RESERVED_HOLDOUT_DATASETS
    assert datasets >= V1_READ_DATASETS
    assert "in_thrissur_pmgsy_roads" in datasets
    with pytest.raises(ValueError, match="reserved for the next holdout"):
        LabelStore.load_human_labels(labels / "human", required_datasets=[RESERVED])


# --- models trained while a holdout was current -----------------------------------------


def _train_with_v1_current(labels_dir):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    with v1_read_holdout():
        matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2)
    return matcher


def test_a_model_records_the_holdout_it_left_out_and_its_split_still_verifies(labels_dir):
    from crosswalk.matching.ml import model_holdout, unverified_split_hint

    matcher = _train_with_v1_current(labels_dir)
    options = matcher.training_metadata["training_options"]
    assert options["exclude_holdout"] is True
    assert options["holdout_datasets_excluded"] == sorted(V1_READ_DATASETS)
    # The current holdout is empty again, but the split is rebuilt on the recorded names.
    holdout = model_holdout(matcher, labels_dir)
    assert holdout.verified is True
    assert HELD not in set(holdout.test_df["dataset"])
    assert unverified_split_hint(matcher) == ""


def test_an_older_model_without_the_names_is_flagged_with_its_cause(labels_dir, tmp_path):
    from crosswalk.matching.ml import model_holdout, unverified_split_hint

    matcher = _train_with_v1_current(labels_dir)
    del matcher.training_metadata["training_options"]["holdout_datasets_excluded"]
    assert model_holdout(matcher, labels_dir).verified is False
    assert "before 2026-12-11" in unverified_split_hint(matcher)
    model = tmp_path / "old.joblib"
    matcher.save_model(str(model))
    result = CliRunner().invoke(
        app, ["eval", "--model", str(model), "--labels", str(labels_dir), "--skip-save"]
    )
    assert result.exit_code == 0, result.output  # warns, as for any unverified split
    out = " ".join(result.output.split())
    assert "Holdout NOT verified" in out and "retrain it" in out


def test_a_model_trained_now_records_no_holdout(labels_dir):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher, model_holdout

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2)
    assert matcher.training_metadata["training_options"]["holdout_datasets_excluded"] == []
    assert model_holdout(matcher, labels_dir).verified is True
