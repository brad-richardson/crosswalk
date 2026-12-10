"""`mbench run-batch` skips datasets marked `holdout = true` unless --include-holdout."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from mbench.cli import app, holdout_datasets, load_datasets_config

CONFIG = """
[defaults]
data_dir = "."
labels_dir = "."

[datasets.demo]
reference = "ref.parquet"
target = "target.parquet"

[datasets.held]
holdout = true
reference = "held_ref.parquet"
target = "held_target.parquet"
"""


@pytest.fixture
def ran(tmp_path: Path, monkeypatch) -> list[str]:
    calls: list[str] = []

    def fake_run(**kwargs):
        calls.append(kwargs["dataset"])
        return SimpleNamespace(eval_result=SimpleNamespace(f1=1.0), resource_stats=None)

    monkeypatch.setattr("mbench.runner.run_single", fake_run)
    (tmp_path / "datasets.toml").write_text(CONFIG)
    return calls


def _batch(tmp_path: Path, *extra: str):
    config = tmp_path / "datasets.toml"
    return CliRunner().invoke(app, ["run-batch", "fake", "--config", str(config), *extra])


@pytest.fixture(autouse=True)
def _fake_adapter(monkeypatch):
    monkeypatch.setattr("mbench.cli._get_adapter", lambda tool: object())


def test_run_batch_skips_holdout_by_default(tmp_path, ran):
    result = _batch(tmp_path)
    assert result.exit_code == 0, result.output
    assert ran == ["demo"]
    assert "Skipping the feature-study holdout: held" in result.output


def test_include_holdout_runs_it_and_warns(tmp_path, ran):
    result = _batch(tmp_path, "--include-holdout")
    assert result.exit_code == 0, result.output
    assert ran == ["demo", "held"]
    assert "WARNING: --include-holdout" in result.output


def test_naming_a_holdout_dataset_needs_the_flag(tmp_path, ran):
    result = _batch(tmp_path, "--dataset", "held")
    assert result.exit_code == 1
    assert "--include-holdout" in result.output and ran == []
    assert _batch(tmp_path, "--dataset", "held", "--include-holdout").exit_code == 0
    assert ran == ["held"]


def test_holdout_must_be_boolean(tmp_path):
    config = tmp_path / "datasets.toml"
    config.write_text(CONFIG.replace("holdout = true", 'holdout = "yes"'))
    with pytest.raises(ValueError, match="non-boolean 'holdout'"):
        load_datasets_config(config)


def test_repo_config_marks_the_holdout_datasets():
    config = Path(__file__).parents[1] / "datasets.toml"
    assert holdout_datasets(load_datasets_config(config)) == [
        "de_berlin_roads",
        "us_frisco_trails",
        "us_seattle_sidewalks",
    ]


def test_run_by_name_notes_a_holdout_dataset(tmp_path, ran):
    config = tmp_path / "datasets.toml"
    result = CliRunner().invoke(app, ["run", "fake", "held", "--config", str(config)])
    assert ran == ["held"]
    assert "belongs to the feature-study holdout" in result.output
    result = CliRunner().invoke(app, ["run", "fake", "demo", "--config", str(config)])
    assert "feature-study holdout" not in result.output
