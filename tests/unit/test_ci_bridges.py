"""The bridge workflow's gate (scripts/ci_bridges.py) refuses what must never be built."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[2] / "scripts" / "ci_bridges.py"
_spec = importlib.util.spec_from_file_location("ci_bridges", _SCRIPT)
ci_bridges = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ci_bridges)


def test_christchurch_is_refused():
    assert "reserved" in ci_bridges.refusal("nz_christchurch_streets")


@pytest.mark.parametrize("name", ["co_bogota_roads", "us_boston_bike_network"])
def test_quality_holds_are_refused(name):
    assert ci_bridges.refusal(name).startswith("quality hold")


def test_any_hold_scope_is_refused(tmp_path, monkeypatch):
    (tmp_path / "us_example.yaml").write_text(
        "name: us_example\nquality_hold:\n  reason: x\n  scope: bridges\n"
    )
    assert ci_bridges.refusal("us_example", tmp_path).startswith("quality hold")


def test_unapproved_licence_and_bad_names_are_refused():
    assert ci_bridges.refusal("us_frisco_roads").startswith("licence not approved")
    assert ci_bridges.refusal("x; rm -rf /") == "not a dataset name"
    assert ci_bridges.refusal("zz_no_such_dataset") == "no datasets/<name>.yaml"


def test_an_approved_unheld_dataset_is_cleared():
    assert ci_bridges.refusal("us_boston_streets") is None


def test_plan_refuses_the_whole_run_when_any_dataset_is_refused(tmp_path, capsys):
    out = tmp_path / "out"
    code = ci_bridges.main(
        [
            "plan",
            "--datasets",
            "us_boston_streets,nz_christchurch_streets",
            "--target-source",
            "fetch",
            "--release",
            "2026-11-18.0",
            "--github-output",
            str(out),
        ]
    )
    assert code == 1
    assert not out.exists()
    assert "Refusing nz_christchurch_streets" in capsys.readouterr().out


def test_plan_writes_the_matrix(tmp_path):
    out = tmp_path / "out"
    code = ci_bridges.main(
        [
            "plan",
            "--datasets",
            "us_boston_streets, us_montana_missoula",
            "--target-source",
            "fetch",
            "--release",
            "2026-11-18.0",
            "--runner",
            "ubuntu-latest",
            "--github-output",
            str(out),
        ]
    )
    assert code == 0
    lines = dict(line.split("=", 1) for line in out.read_text().splitlines())
    assert json.loads(lines["datasets"]) == ["us_boston_streets", "us_montana_missoula"]
    assert lines["release"] == "2026-11-18.0"
    assert lines["runner"] == "ubuntu-latest"


def test_plan_rejects_a_malformed_release(tmp_path):
    with pytest.raises(SystemExit):
        ci_bridges.main(
            ["plan", "--datasets", "us_boston_streets", "--target-source", "fetch"]
            + ["--release", "2026-11-18; echo", "--github-output", str(tmp_path / "o")]
        )


def test_stage_records_wall_time_and_exit_code(tmp_path):
    code = ci_bridges.main(
        ["stage", "demo", "--timings", str(tmp_path), "--", sys.executable, "-c", "pass"]
    )
    record = json.loads((tmp_path / "demo.json").read_text())
    assert code == 0 and record["exit_code"] == 0 and record["wall_s"] >= 0
