"""The v1.0 holdout rejoined development on 2026-12-11; the test tiles took its place on 2026-12-12.

The holdout mechanism itself is tested with the v1.0 set standing in for a held-out set of
datasets (``v1_holdout_current``). These tests check the configuration as it is: no held-out
datasets, the nine v1.0 datasets and Sapporo are development data, only Christchurch is
reserved (2026-12-13; ``test_christchurch_reserved.py``), and the current holdout is the test tiles (``crosswalk.evaluation.tile_split``, tested in
``test_tile_split.py``). Label trees are synthetic (no stored geometry, so no pair has a
tile), apart from the repo test, which loads the repo's labels.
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
    V1_READ_RESERVED,
    excluded_datasets,
    holdout_city_overlap,
    holdout_record,
    holdout_warning,
    label_exclusions,
    require_current_holdout,
    v1_read_holdout,
)
from crosswalk.evaluation.tile_split import TILE_SPLIT
from crosswalk.labeling.label_store import LabelStore

from .test_eval_holdout import DEV, HELD, _write_dataset

SAPPORO = "jp_sapporo_roads"
CHCH = "nz_christchurch_streets"


@pytest.fixture
def no_holdout(monkeypatch):
    """No test tiles and no held-out datasets: what --include-holdout refuses."""
    monkeypatch.setattr(holdout, "CURRENT_TEST_SPLIT", None)


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD, SAPPORO)):
        _write_dataset(root, ds, seed=i)
    return root


def test_the_current_holdout_is_the_test_tiles():
    assert HOLDOUT_REGIONS == {} and frozenset() == HOLDOUT_DATASETS
    # Sapporo joined development (2026-12-12); Christchurch is reserved (2026-12-13).
    assert frozenset({CHCH}) == RESERVED_HOLDOUT_DATASETS
    assert holdout.CURRENT_TEST_SPLIT == TILE_SPLIT
    assert HELD in V1_READ_DATASETS and SAPPORO in V1_READ_RESERVED
    # No whole dataset is left out of development or shipping but the reserved one.
    assert excluded_datasets() == frozenset({CHCH})
    assert label_exclusions("development") == label_exclusions("ship") == frozenset({CHCH})
    assert holdout.excludes_test_tiles("development")
    assert not holdout.excludes_test_tiles("development", include_holdout=True)
    assert not holdout.excludes_test_tiles("ship")
    assert not holdout.excludes_test_tiles("backfill")


def test_v1_read_holdout_restores_the_v1_read():
    with v1_read_holdout():
        assert holdout.HOLDOUT_DATASETS == V1_READ_DATASETS
        # Sapporo as at the read, and Christchurch, reserved since (it had no labels then).
        assert V1_READ_RESERVED | {CHCH} == holdout.RESERVED_HOLDOUT_DATASETS
        assert holdout.CURRENT_TEST_SPLIT is None
        assert excluded_datasets() == V1_READ_DATASETS | V1_READ_RESERVED | {CHCH}
        assert not holdout.excludes_test_tiles("development")
    assert frozenset() == holdout.HOLDOUT_DATASETS and holdout.HOLDOUT_REGIONS == {}
    assert frozenset({CHCH}) == holdout.RESERVED_HOLDOUT_DATASETS
    assert holdout.CURRENT_TEST_SPLIT == TILE_SPLIT
    with pytest.raises(RuntimeError), v1_read_holdout():
        raise RuntimeError
    assert frozenset() == holdout.HOLDOUT_DATASETS
    assert holdout.CURRENT_TEST_SPLIT == TILE_SPLIT


def test_v1_datasets_and_sapporo_are_development_data(labels_dir):
    frame = load_eval_frame(labels_dir)
    assert set(frame.meta["dataset"]) == {*DEV, HELD, SAPPORO}
    loaded = LabelStore.load_all(labels_dir, skip_errors=False)
    assert set(loaded["dataset"]) == {*DEV, HELD, SAPPORO}
    shipped = LabelStore.load_all(labels_dir, skip_errors=False, purpose="ship")
    assert set(shipped["dataset"]) == {*DEV, HELD, SAPPORO}
    record = holdout_record(labels_dir, False)
    assert record["holdout_datasets"] == [] and record["holdout_datasets_excluded"] == []
    assert record["reserved_holdout_datasets"] == [CHCH]
    assert record["test_split"] == TILE_SPLIT.definition()
    assert record["test_tiles_excluded"] is True
    assert holdout_record(labels_dir, True)["test_tiles_excluded"] is False


def test_include_holdout_brings_back_the_test_tiles():
    require_current_holdout()  # the test tiles are a current holdout
    assert "test tiles" in holdout_warning()


def test_include_holdout_is_refused_with_no_holdout_at_all(no_holdout):
    with pytest.raises(ValueError, match="no current holdout"):
        require_current_holdout()
    with pytest.raises(ValueError, match="no current holdout"):
        holdout_warning()


@pytest.mark.parametrize(
    "args",
    [
        ["eval", "--scheme", "loro"],
        ["train"],
        ["export-spark-model"],
    ],
)
def test_cli_refuses_include_holdout(labels_dir, tmp_path, args, no_holdout):
    result = CliRunner().invoke(
        app, [*args, "--labels", str(labels_dir), "-o", str(tmp_path / "out"), "--include-holdout"]
    )
    assert result.exit_code == 1, result.output
    assert "there is no current holdout" in " ".join(result.output.split())


def test_analyze_errors_refuses_include_holdout(labels_dir, tmp_path, no_holdout):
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


def test_blocking_recall_refuses_include_holdout(labels_dir, tmp_path, no_holdout):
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


def test_run_loo_by_type_cv_refuses_include_holdout(labels_dir, no_holdout):
    from crosswalk.eval_utils import run_loo_by_type_cv

    with pytest.raises(ValueError, match="no current holdout"):
        run_loo_by_type_cv(labels_dir, include_holdout=True)


def test_a_dataset_in_a_v1_city_is_development_data(labels_dir):
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)  # city of co_bogota_roads
    assert "co_bogota_sidewalks" in set(load_eval_frame(labels_dir).meta["dataset"])


def test_a_dataset_in_a_reserved_city_is_still_refused(monkeypatch):
    """A reserved dataset's city still counts as holdout geography (the mechanism stays)."""
    from crosswalk.evaluation import regions

    monkeypatch.setattr(holdout, "RESERVED_HOLDOUT_DATASETS", frozenset({SAPPORO}))
    fake = {SAPPORO: {"city": "reserved-city"}, "new_dataset": {"city": "reserved-city"}}
    monkeypatch.setattr(regions, "load_regions", lambda: fake)
    assert holdout_city_overlap(["new_dataset"]) == {"new_dataset": "reserved-city"}
    with pytest.raises(ValueError, match="reserved for the next one"):
        holdout.refuse_holdout_city_overlap(["new_dataset"])


def test_repo_development_labels_include_v1_and_sapporo_but_not_the_test_tiles():
    """The real labels: every dataset is in development, minus its test-tile pairs."""
    labels = Path(__file__).parents[2] / "labels"
    if not (labels / "features").is_dir():
        pytest.skip("no labels in this checkout")
    from crosswalk.factory.licenses import LicenseRegistry

    frame = harness.load_eval_frame(labels)
    datasets = set(frame.meta["dataset"])
    # Tokyo, a v1.0 dataset, was removed from the repo for licence reasons on 2026-12-12.
    removed = LicenseRegistry.load().excluded_datasets()
    assert not datasets & removed
    assert datasets >= (V1_READ_DATASETS - removed) | {SAPPORO, "in_thrissur_pmgsy_roads"}
    full = harness.load_eval_frame(labels, include_holdout=True)
    assert len(frame.y) < len(full.y)
    keys = ["dataset", "gers_id", "target_id"]
    dev_keys = set(map(tuple, frame.meta[keys].to_numpy()))
    test = full.meta[[tuple(k) not in dev_keys for k in full.meta[keys].to_numpy()]]
    from crosswalk.evaluation.tile_split import pairs_in_test_tiles

    assert pairs_in_test_tiles(test, labels).all()
    assert not pairs_in_test_tiles(frame.meta, labels).any()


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
