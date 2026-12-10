"""The engine must work without the rest of crosswalk."""

import ast
import json
import os
import subprocess
import sys
import tomllib
from importlib.resources import files
from pathlib import Path

import pytest
from crosswalk_engine.contract import MODEL_FEATURE_NAMES

ENGINE = Path(__file__).parents[2] / "engine"
MODULES = sorted((ENGINE / "crosswalk_engine").glob("*.py"))


def test_contract_matches_the_shipped_model():
    manifest = json.loads(
        (files("crosswalk_engine") / "_model" / "spark_manifest.json").read_text()
    )
    assert list(MODEL_FEATURE_NAMES) == manifest["features"]


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.stem)
def test_imports_only_declared_dependencies(path):
    project = tomllib.loads((ENGINE / "pyproject.toml").read_text())["project"]
    dependencies = list(project["dependencies"])
    if path.stem == "spark":
        dependencies += project["optional-dependencies"]["spark"]
    declared = {dependency.split(">")[0] for dependency in dependencies}
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported - set(sys.stdlib_module_names) <= declared


def test_runs_from_a_copied_folder(tmp_path):
    (tmp_path / "copied").symlink_to(ENGINE / "crosswalk_engine")
    code = """
import sys
import copied.contract
assert not {"numba", "numpy", "shapely"} & set(sys.modules), "the contract must stay light"
from shapely import LineString
from copied.features import Roads, compute_features
line = Roads([LineString([(0, 0), (100, 0)])])
assert compute_features(line, line).alignments[0].overture_coverage > 0.99
assert not {"crosswalk", "crosswalk_engine", "pandas", "geopandas"} & set(sys.modules)
"""
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "NUMBA_CACHE_DIR": str(tmp_path / "numba")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_a_copied_folder_carries_its_model(tmp_path):
    (tmp_path / "copied").symlink_to(ENGINE / "crosswalk_engine")
    code = """
from copied.model import MatchModel
model = MatchModel.load_bundled()
assert len(model.version) == 12
import sys
assert not {"crosswalk", "crosswalk_engine"} & set(sys.modules)
"""
    env = {**os.environ, "PYTHONPATH": str(tmp_path), "NUMBA_CACHE_DIR": str(tmp_path / "numba")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_wheels_carry_the_model():
    """Both wheels that hold the engine must take its model files along."""
    root = tomllib.loads((ENGINE.parent / "pyproject.toml").read_text())
    wheel = root["tool"]["hatch"]["build"]["targets"]["wheel"]
    assert "engine/crosswalk_engine" in wheel["packages"]
    assert "engine/crosswalk_engine/_model/*.json" in wheel["artifacts"]
    assert (
        "/engine/crosswalk_engine" in root["tool"]["hatch"]["build"]["targets"]["sdist"]["include"]
    )
    engine = tomllib.loads((ENGINE / "pyproject.toml").read_text())
    assert engine["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == ["crosswalk_engine"]
    assert sorted(p.name for p in (ENGINE / "crosswalk_engine" / "_model").iterdir()) == [
        "spark_manifest.json",
        "spark_model.json",
    ]
