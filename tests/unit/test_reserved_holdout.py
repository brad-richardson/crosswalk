"""A dataset reserved for the next holdout is never developed on, evaluated or shipped.

No dataset is reserved since 2026-12-12, when Sapporo joined development. These tests check
the mechanism under the v1.0 read's state (the ``v1_holdout_current`` fixture), which reserves
Sapporo again as it was then. Every label tree here is synthetic and lives in tmp_path.
"""

import pytest
from typer.testing import CliRunner

import crosswalk.matching.ml as ml_module
from crosswalk.cli import app
from crosswalk.evaluation import V1_READ_DATASETS, load_eval_frame
from crosswalk.evaluation.holdout import (
    excluded_datasets,
    holdout_record,
)
from crosswalk.matching.ml import MLMatcher

from .test_dev_holdout_default import FAST_XGB, _load, _trained_datasets
from .test_eval_holdout import DEV, HELD, _write_dataset

RESERVED = "jp_sapporo_roads"
pytest.importorskip("xgboost")

# There is no current holdout since 2026-12-11: these tests exercise the mechanism with the
# v1.0 holdout as a stand-in for the next one (tests/conftest.py).
pytestmark = pytest.mark.usefixtures("v1_holdout_current")


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD, RESERVED)):
        _write_dataset(root, ds, seed=i)
    return root


@pytest.fixture
def fast_xgb(monkeypatch):
    monkeypatch.setattr(
        ml_module, "DEFAULT_XGB_PARAMS", {**ml_module.DEFAULT_XGB_PARAMS, **FAST_XGB}
    )


def test_reserved_is_separate_from_the_frozen_holdout():
    from crosswalk.evaluation import holdout

    reserved = holdout.RESERVED_HOLDOUT_DATASETS  # Sapporo, while the v1.0 read is current
    assert RESERVED in reserved
    assert not reserved & V1_READ_DATASETS
    assert excluded_datasets(False) == V1_READ_DATASETS | reserved
    assert excluded_datasets(True) == reserved  # --include-holdout keeps them out


@pytest.mark.parametrize("include_holdout", [False, True])
def test_eval_frame_never_loads_reserved(labels_dir, include_holdout):
    frame = load_eval_frame(labels_dir, include_holdout=include_holdout)
    datasets = set(frame.meta["dataset"])
    assert RESERVED not in datasets
    assert (HELD in datasets) is include_holdout


def test_holdout_record_lists_reserved(labels_dir):
    # Under the v1.0 read (the fixture): Sapporo, and Christchurch, reserved since.
    record = holdout_record(labels_dir, True)["reserved_holdout_datasets"]
    assert record == [RESERVED, "nz_christchurch_streets"]


@pytest.mark.parametrize("include_holdout", [False, True])
def test_holdout_record_names_datasets_and_opens_no_label_file(
    labels_dir, monkeypatch, include_holdout
):
    """The run record of eval, train and export-spark-model counts no holdout or reserved rows."""
    import builtins
    import io

    real_open, real_io_open = builtins.open, io.open
    blocked = (f"dataset={HELD}", f"dataset={RESERVED}")
    opened: list[str] = []

    def recording(opener):  # records rather than raises, so an except clause can't hide it
        def wrapper(file, *args, **kwargs):
            opened.append(str(file))
            return opener(file, *args, **kwargs)

        return wrapper

    monkeypatch.setattr(builtins, "open", recording(real_open))
    monkeypatch.setattr(io, "open", recording(real_io_open))
    record = holdout_record(labels_dir, include_holdout)
    assert not [path for path in opened if any(b in path for b in blocked)]
    assert record["holdout_datasets_present"] == [HELD]
    assert record["holdout_datasets_excluded"] == ([] if include_holdout else [HELD])
    assert not any("rows" in key for key in record)


def test_train_leaves_reserved_out_even_with_include_holdout(labels_dir, tmp_path, fast_xgb):
    args = ["train", "--labels", str(labels_dir), "--no-osm-examples"]
    out = tmp_path / "default.joblib"
    result = CliRunner().invoke(app, [*args, "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert _trained_datasets(_load(out)) == set(DEV)

    out = tmp_path / "included.joblib"
    result = CliRunner().invoke(app, [*args, "-o", str(out), "--include-holdout"])
    assert result.exit_code == 0, result.output
    assert _trained_datasets(_load(out)) == {*DEV, HELD}


def test_ship_style_training_does_not_train_on_reserved(labels_dir):
    """`train --ship` and `export-spark-model` call train() with the holdout NOT excluded."""
    matcher = MLMatcher()
    matcher.train(
        labels_dir=str(labels_dir), seed=7, refit_full=True, exclude_holdout=False, **FAST_XGB
    )
    meta = matcher.training_metadata
    assert set(meta["refit"]["counts"]["training_datasets"]) == {*DEV, HELD}
    assert RESERVED not in set(meta["counts"]["training_datasets"])


def test_eval_model_refuses_a_reserved_dataset(labels_dir, tmp_path, fast_xgb):
    out = tmp_path / "m.joblib"
    result = CliRunner().invoke(
        app, ["train", "--labels", str(labels_dir), "-o", str(out), "--no-osm-examples"]
    )
    assert result.exit_code == 0, result.output
    for extra in ([], ["--include-holdout"]):
        result = CliRunner().invoke(
            app,
            [
                "eval",
                "--model",
                str(out),
                "--labels",
                str(labels_dir),
                "--dataset",
                RESERVED,
                *extra,
            ],
        )
        assert result.exit_code == 1 and "reserved for the next holdout" in result.output


def test_agent_test_batch_never_samples_reserved(labels_dir, tmp_path):
    human = labels_dir / "human"
    result = CliRunner().invoke(
        app, ["agent", "test-batch", "-l", str(human), "-o", str(tmp_path), "-d", RESERVED]
    )
    assert result.exit_code == 1 and "reserved for the next holdout" in result.output
    # Only the reserved partition left: nothing to sample, even without -d.
    only = tmp_path / "only"
    (only / f"dataset={RESERVED}").mkdir(parents=True)
    (only / f"dataset={RESERVED}" / "data.csv").write_bytes(
        (human / f"dataset={RESERVED}" / "data.csv").read_bytes()
    )
    result = CliRunner().invoke(app, ["agent", "test-batch", "-l", str(only), "-o", str(tmp_path)])
    assert result.exit_code == 1 and "No labels found" in result.output


def test_audit_page_hides_reserved(labels_dir, monkeypatch):
    from crosswalk.web.routes import audit

    monkeypatch.setattr(audit, "LABELS_DIR", labels_dir)
    assert RESERVED not in audit._list_audit_datasets()
    assert set(DEV) <= set(audit._list_audit_datasets())
    assert audit._load_audit_data(RESERVED)["pairs"] == []
