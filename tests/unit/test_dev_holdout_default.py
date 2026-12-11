"""Development paths beyond `crosswalk eval` leave the current holdout out by default.

`crosswalk train` (not --ship), `crosswalk analyze errors`, `run_loo_by_type_cv`,
`scripts/tune_model.py` and `scripts/physical_feature_experiment.py`. (`eval --stitch` is
covered in `test_stitch_gate.py`.)
Every label tree here is synthetic and lives in tmp_path; real holdout labels are never read.
"""

import importlib.util
from pathlib import Path

import pytest
from typer.testing import CliRunner

import crosswalk.matching.ml as ml_module
from crosswalk.cli import app
from crosswalk.labeling.label_store import LabelStore
from crosswalk.matching.ml import MLMatcher, model_holdout

from .test_eval_holdout import DEV, HELD, N, _write_dataset
from .test_osm_drift_examples import write_osm_examples

REPO = Path(__file__).parents[2]
FAST_XGB = {"n_estimators": 5, "max_depth": 2}

# There is no current holdout since 2026-12-11: these tests exercise the mechanism with the
# v1.0 holdout as a stand-in for the next one (tests/conftest.py).
pytestmark = pytest.mark.usefixtures("v1_holdout_current")


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, HELD)):
        _write_dataset(root, ds, seed=i)
    return root


@pytest.fixture
def fast_xgb(monkeypatch):
    pytest.importorskip("xgboost")
    monkeypatch.setattr(
        ml_module, "DEFAULT_XGB_PARAMS", {**ml_module.DEFAULT_XGB_PARAMS, **FAST_XGB}
    )


def _load(path: Path) -> MLMatcher:
    matcher = MLMatcher()
    matcher.load_model(str(path), allow_version_mismatch=True)
    return matcher


def _trained_datasets(matcher: MLMatcher) -> set[str]:
    return set(matcher.training_metadata["counts"]["training_datasets"])


# --- crosswalk train ------------------------------------------------------------


def test_train_leaves_the_holdout_out_and_records_it(labels_dir, tmp_path, fast_xgb):
    # Unreadable holdout files would fail the run if they were read. OSM-drift examples
    # from a holdout country still train (none is near a holdout city).
    (labels_dir / "features" / f"dataset={HELD}" / "data.parquet").unlink()
    (labels_dir / "human" / f"dataset={HELD}" / "data.csv").write_bytes(b'\xff\xfe"x\n')
    write_osm_examples(labels_dir, n=12, country="de")
    out = tmp_path / "m.joblib"
    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert "Left out the current holdout: 1 dataset(s)" in result.output
    assert "WARNING" not in result.output

    matcher = _load(out)
    meta = matcher.training_metadata
    assert _trained_datasets(matcher) == {*DEV, "osm_drift"}
    assert meta["counts"]["human_labeled"] == N * len(DEV)
    assert meta["counts"]["osm_drift_train"] == 12
    assert meta["training_options"]["exclude_holdout"] is True
    assert meta["training_options"]["exclude_datasets"] == []
    record = meta["feature_study_holdout"]
    assert record["holdout_included"] is False
    assert record["holdout_datasets_excluded"] == [HELD]


def test_eval_model_rebuilds_a_default_models_split(labels_dir, tmp_path, fast_xgb):
    out = tmp_path / "m.joblib"
    result = CliRunner().invoke(
        app, ["train", "--labels", str(labels_dir), "-o", str(out), "--no-osm-examples"]
    )
    assert result.exit_code == 0, result.output
    holdout = model_holdout(_load(out), labels_dir)
    assert holdout.verified is True
    assert HELD not in set(holdout.test_df["dataset"])
    # Explicitly asked for, with include_holdout, the holdout is scored on all its rows: the
    # model never saw it. Without include_holdout the loaders refuse it.
    with pytest.raises(ValueError, match="current holdout"):
        model_holdout(_load(out), labels_dir, datasets=[HELD])
    held = model_holdout(_load(out), labels_dir, datasets=[HELD], include_holdout=True)
    assert set(held.test_df["dataset"]) == {HELD} and len(held.test_df) == N


def test_model_holdout_drops_a_ship_models_holdout_rows(labels_dir, tmp_path, fast_xgb):
    # A model trained on the holdout (as --ship does) splits it; model_holdout rebuilds
    # that split but hands back the holdout's test rows only with include_holdout.
    out = tmp_path / "m.joblib"
    args = ["train", "--labels", str(labels_dir), "-o", str(out), "--no-osm-examples"]
    result = CliRunner().invoke(app, [*args, "--include-holdout"])
    assert result.exit_code == 0, result.output
    kept = model_holdout(_load(out), labels_dir, include_holdout=True)
    n_held = int((kept.test_df["dataset"] == HELD).sum())
    assert n_held > 0
    dropped = model_holdout(_load(out), labels_dir)
    assert HELD not in set(dropped.test_df["dataset"])
    assert dropped.holdout_rows_dropped == n_held
    assert dropped.holdout_datasets_dropped == (HELD,)
    assert len(dropped.test_df) == len(kept.test_df) - n_held


def test_train_include_holdout_warns_and_records_it(labels_dir, tmp_path, fast_xgb):
    out = tmp_path / "m.joblib"
    args = ["train", "--labels", str(labels_dir), "-o", str(out), "--no-osm-examples"]
    result = CliRunner().invoke(app, [*args, "--include-holdout"])
    assert result.exit_code == 0, result.output
    assert "WARNING: --include-holdout" in result.output
    meta = _load(out).training_metadata
    assert set(meta["counts"]["training_datasets"]) == {*DEV, HELD}
    assert "exclude_holdout" not in meta["training_options"]
    assert meta["feature_study_holdout"]["holdout_included"] is True


def test_train_refuses_a_new_dataset_in_a_holdout_city(labels_dir, tmp_path):
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)
    result = CliRunner().invoke(
        app, ["train", "--labels", str(labels_dir), "-o", str(tmp_path / "m.joblib")]
    )
    assert result.exit_code == 1 and "co_bogota_sidewalks" in result.output


def test_ship_still_trains_on_every_label(labels_dir, tmp_path, monkeypatch, fast_xgb):
    import crosswalk.cli.main as cli_main

    monkeypatch.setattr(cli_main, "_require_clean_tree_for_ship", lambda labels_dir: None)
    monkeypatch.setattr(ml_module, "source_commit_provenance", lambda repo=None: {})
    target = tmp_path / "bundled.joblib"
    monkeypatch.setattr("crosswalk.config.bundled_model_path", lambda: target)
    write_osm_examples(labels_dir, n=12)

    refused = CliRunner().invoke(
        app, ["train", "--labels", str(labels_dir), "--ship", "--include-holdout"]
    )
    assert refused.exit_code != 0 and "cannot be combined" in refused.output
    assert not target.exists()

    result = CliRunner().invoke(app, ["train", "--labels", str(labels_dir), "--ship"])
    assert result.exit_code == 0, result.output
    assert "current holdout" not in result.output
    meta = _load(target).training_metadata
    assert set(meta["refit"]["counts"]["training_datasets"]) == {*DEV, HELD, "osm_drift"}
    assert meta["counts"]["human_labeled"] == N * (len(DEV) + 1)
    assert "exclude_holdout" not in meta["training_options"]
    assert "feature_study_holdout" not in meta


def test_export_spark_model_follows_train(labels_dir, tmp_path, monkeypatch):
    """--ship trains on every label but the reserved; a development export leaves the
    holdout out unless --include-holdout, as `train` does."""
    import crosswalk.cli.main as cli_main

    seen = {}

    def fake_train(self, **kwargs):
        seen.clear()
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(cli_main, "_require_clean_tree_for_ship", lambda labels_dir: None)
    monkeypatch.setattr(MLMatcher, "train", fake_train)
    monkeypatch.setattr(
        "crosswalk.labeling.osm_physical.engine_osm_examples_present", lambda labels_dir: True
    )
    base = ["export-spark-model", "--labels", str(labels_dir)]
    result = CliRunner().invoke(app, [*base, "--ship"])
    assert isinstance(result.exception, RuntimeError)
    assert seen["exclude_holdout"] is False and not seen.get("exclude_datasets")

    refused = CliRunner().invoke(app, [*base, "--ship", "--include-holdout"])
    assert refused.exit_code != 0 and "cannot be combined" in refused.output

    result = CliRunner().invoke(app, [*base, "-o", str(tmp_path / "x")])
    assert isinstance(result.exception, RuntimeError)
    assert seen["exclude_holdout"] is True

    result = CliRunner().invoke(app, [*base, "-o", str(tmp_path / "x"), "--include-holdout"])
    assert isinstance(result.exception, RuntimeError)
    assert seen["exclude_holdout"] is False
    assert "WARNING: --include-holdout" in result.output


# --- run_loo_by_type_cv ---------------------------------------------------------


@pytest.mark.parametrize("source", ["dir", "frame"])
def test_loo_by_type_leaves_the_holdout_out(labels_dir, source):
    pytest.importorskip("xgboost")
    from crosswalk.eval_utils import run_loo_by_type_cv

    # A frame that holds the holdout (the loaders leave it out unless asked).
    labels = (
        labels_dir if source == "dir" else LabelStore.load_all(labels_dir, include_holdout=True)
    )
    res = run_loo_by_type_cv(labels, xgb_params=FAST_XGB)
    assert set(res.to_frame()["dataset"]) == set(DEV)
    assert res.holdout_included is False and res.holdout_datasets_excluded == [HELD]

    res = run_loo_by_type_cv(labels, xgb_params=FAST_XGB, include_holdout=True)
    assert set(res.to_frame()["dataset"]) == {*DEV, HELD}
    assert res.holdout_included is True and res.holdout_datasets_excluded == []


def test_loo_by_type_refuses_a_new_dataset_in_a_holdout_city(labels_dir):
    from crosswalk.eval_utils import run_loo_by_type_cv

    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)
    with pytest.raises(ValueError, match="co_bogota_sidewalks"):
        run_loo_by_type_cv(labels_dir)
    with pytest.raises(ValueError, match="co_bogota_sidewalks"):
        run_loo_by_type_cv(LabelStore.load_all(labels_dir))


# --- crosswalk analyze errors ---------------------------------------------------


def test_analyze_errors_leaves_the_holdout_out(labels_dir, tmp_path):
    pytest.importorskip("xgboost")
    matcher = MLMatcher()
    # The shipped recipe: every label but the reserved (train() leaves the holdout out by default).
    matcher.train(labels_dir=str(labels_dir), exclude_holdout=False, **FAST_XGB)
    model = tmp_path / "m.joblib"
    matcher.save_model(str(model))
    base = ["analyze", "errors", "-m", str(model), "-l", str(labels_dir)]

    result = CliRunner().invoke(app, [*base, "-o", str(tmp_path / "a")])
    assert result.exit_code == 0, result.output
    assert "Left out the current holdout: 1 dataset(s) (" in result.output
    assert "label rows" not in result.output
    assert f"  {HELD}: F1=" not in result.output
    assert all(f"  {ds}: F1=" in result.output for ds in DEV)

    refused = CliRunner().invoke(app, [*base, "-d", HELD, "-o", str(tmp_path / "b")])
    assert refused.exit_code == 1 and "--include-holdout" in refused.output

    included = CliRunner().invoke(app, [*base, "--include-holdout", "-o", str(tmp_path / "c")])
    assert included.exit_code == 0, included.output
    assert "WARNING: --include-holdout" in included.output
    assert f"  {HELD}: F1=" in included.output


# --- scripts --------------------------------------------------------------------


def _script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_holdout_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Loaded(Exception):
    pass


def _capture_load_all(monkeypatch) -> dict:
    seen = {}

    def fake_load_all(labels_dir, *args, **kwargs):
        seen.update(kwargs)
        raise _Loaded

    monkeypatch.setattr(LabelStore, "load_all", staticmethod(fake_load_all))
    return seen


@pytest.mark.parametrize("include", [False, True])
def test_tune_model_leaves_the_holdout_out(labels_dir, tmp_path, monkeypatch, include):
    pytest.importorskip("optuna")
    module = _script("tune_model")
    seen = _capture_load_all(monkeypatch)
    with pytest.raises(_Loaded):
        module.run_tuning(str(labels_dir), str(tmp_path / "p.json"), include_holdout=include)
    assert seen["include_holdout"] is include and "exclude_datasets" not in seen


@pytest.mark.parametrize("include", [False, True])
def test_physical_experiment_leaves_the_holdout_out(labels_dir, tmp_path, monkeypatch, include):
    module = _script("physical_feature_experiment")
    seen = _capture_load_all(monkeypatch)
    with pytest.raises(_Loaded):
        module.run_experiment(labels_dir, tmp_path, (42,), 2, include_holdout=include)
    assert seen["include_holdout"] is include and "exclude_datasets" not in seen


def test_scripts_refuse_a_new_dataset_in_a_holdout_city(labels_dir, tmp_path):
    pytest.importorskip("optuna")
    _write_dataset(labels_dir, "co_bogota_sidewalks", seed=9)
    with pytest.raises(ValueError, match="co_bogota_sidewalks"):
        _script("tune_model").run_tuning(str(labels_dir), str(tmp_path / "p.json"))
    with pytest.raises(ValueError, match="co_bogota_sidewalks"):
        _script("physical_feature_experiment").run_experiment(labels_dir, tmp_path, (42,), 2)
