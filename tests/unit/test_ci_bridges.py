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


CLEARED = "us_example_streets"
HELD = "us_example_bikes"
UNAPPROVED = "us_example_trails"
GEOMETRY_PENDING = "us_example_roads"


def _licence(name: str, status: str = "approved", geometry: str | None = None) -> str:
    lines = [
        f"[datasets.{name}]",
        f'status = "{status}"',
        'license = "CC-BY-4.0"',
        'attribution = "Example"',
    ]
    if geometry:
        lines.append(f'geometry_status = "{geometry}"')
    return "\n".join(lines) + "\n"


@pytest.fixture
def registry(tmp_path):
    """A datasets/ dir and licence registry of synthetic datasets (no live statuses)."""
    datasets = tmp_path / "datasets"
    datasets.mkdir()
    for name in (CLEARED, HELD, UNAPPROVED, GEOMETRY_PENDING):
        (datasets / f"{name}.yaml").write_text(f"name: {name}\n")
    with (datasets / f"{HELD}.yaml").open("a") as f:
        f.write("quality_hold:\n  reason: cross-mode defect\n")
    licenses = datasets / "licenses.toml"
    licenses.write_text(
        _licence(CLEARED, geometry="approved")
        + _licence(HELD, geometry="approved")
        + _licence(UNAPPROVED, status="pending_review")
        + _licence(GEOMETRY_PENDING, geometry="pending_review")
    )
    return datasets, licenses


def test_christchurch_is_refused():
    assert "reserved" in ci_bridges.refusal("nz_christchurch_streets")


def test_quality_holds_are_refused(registry):
    datasets, licenses = registry
    assert ci_bridges.refusal(HELD, datasets, licenses).startswith("quality hold")


def test_any_hold_scope_is_refused(registry):
    datasets, licenses = registry
    (datasets / f"{CLEARED}.yaml").write_text(
        f"name: {CLEARED}\nquality_hold:\n  reason: x\n  scope: bridges\n"
    )
    assert ci_bridges.refusal(CLEARED, datasets, licenses).startswith("quality hold")


def test_unapproved_licence_and_bad_names_are_refused(registry):
    datasets, licenses = registry
    assert ci_bridges.refusal(UNAPPROVED, datasets, licenses).startswith("licence not approved")
    assert ci_bridges.refusal("x; rm -rf /", datasets, licenses) == "not a dataset name"
    assert ci_bridges.refusal("zz_no_such", datasets, licenses) == "no datasets/<name>.yaml"


def test_approved_unheld_datasets_are_cleared_even_with_geometry_pending(registry):
    datasets, licenses = registry
    assert ci_bridges.refusal(CLEARED, datasets, licenses) is None
    # Only the ID bridge needs the base approval; geometry decides what the artifact holds.
    assert ci_bridges.refusal(GEOMETRY_PENDING, datasets, licenses) is None


def _factory_output(root, name, release="2026-11-18.0"):
    out = root / "factory" / f"release={release}" / f"dataset={name}"
    out.mkdir(parents=True)
    for filename in ("manifest.json", "run.log", "groups.json", "unmatched.parquet"):
        (out / filename).write_text("x")
    staged = root / "staging" / "bridges" / f"release={release}" / f"dataset={name}"
    staged.mkdir(parents=True)
    (staged / "bridge.parquet").write_text("x")
    (root / "timings").mkdir()
    (root / "timings" / "build.json").write_text("{}")


@pytest.mark.parametrize(
    ("name", "public"), [(GEOMETRY_PENDING, False), (CLEARED, True)], ids=["pending", "approved"]
)
def test_the_artifact_holds_target_geometry_only_when_it_is_approved(
    registry, tmp_path, name, public
):
    _, licenses = registry
    _factory_output(tmp_path, name)
    artifact = tmp_path / "artifact"
    withheld = ci_bridges.collect(
        name,
        "2026-11-18.0",
        tmp_path / "factory",
        tmp_path / "staging",
        tmp_path / "timings",
        artifact,
        licenses,
    )
    copied = {p.name for p in (artifact / "factory").iterdir()}
    assert {"manifest.json", "run.log"} <= copied
    assert (artifact / "staging" / "bridges").is_dir()
    assert (artifact / "timings" / "build.json").is_file()
    geometry = {"unmatched.parquet", "groups.json"}
    if public:
        assert withheld == [] and geometry <= copied
    else:
        assert sorted(withheld) == sorted(geometry)
        assert not geometry & copied
        assert "WITHHELD.txt" in copied


@pytest.fixture
def synthetic_refusal(monkeypatch, registry):
    """Run `plan` against the synthetic registry; the reserved check stays real."""
    datasets, licenses = registry
    real = ci_bridges.refusal
    monkeypatch.setattr(ci_bridges, "refusal", lambda name: real(name, datasets, licenses))


def test_plan_refuses_the_whole_run_when_any_dataset_is_refused(
    tmp_path, capsys, synthetic_refusal
):
    out = tmp_path / "out"
    code = ci_bridges.main(
        [
            "plan",
            "--datasets",
            f"{CLEARED},nz_christchurch_streets",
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


def test_plan_writes_the_matrix(tmp_path, synthetic_refusal):
    out = tmp_path / "out"
    code = ci_bridges.main(
        [
            "plan",
            "--datasets",
            f"{CLEARED}, {GEOMETRY_PENDING}",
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
    assert json.loads(lines["datasets"]) == [CLEARED, GEOMETRY_PENDING]
    assert lines["release"] == "2026-11-18.0"
    assert lines["runner"] == "ubuntu-latest"


def test_plan_rejects_a_malformed_release(tmp_path, synthetic_refusal):
    with pytest.raises(SystemExit):
        ci_bridges.main(
            ["plan", "--datasets", CLEARED, "--target-source", "fetch"]
            + ["--release", "2026-11-18; echo", "--github-output", str(tmp_path / "o")]
        )


def test_stage_records_wall_time_and_exit_code(tmp_path):
    code = ci_bridges.main(
        ["stage", "demo", "--timings", str(tmp_path), "--", sys.executable, "-c", "pass"]
    )
    record = json.loads((tmp_path / "demo.json").read_text())
    assert code == 0 and record["exit_code"] == 0 and record["wall_s"] >= 0
