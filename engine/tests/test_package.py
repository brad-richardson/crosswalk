"""The engine must work without the rest of crosswalk."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tomllib
import zipfile
from importlib.resources import files
from pathlib import Path

import numpy as np
import pytest
from helpers import ENGINE

from crosswalk_engine.contract import MODEL_FEATURE_NAMES

MODULES = sorted((ENGINE / "crosswalk_engine").glob("*.py"))


def test_contract_matches_the_shipped_model():
    manifest = json.loads(
        (files("crosswalk_engine") / "_model" / "spark_manifest.json").read_text()
    )
    assert list(MODEL_FEATURE_NAMES) == manifest["features"]


@pytest.mark.parametrize("path", MODULES, ids=lambda path: path.stem)
def test_imports_only_declared_dependencies(path):
    project = tomllib.loads((ENGINE / "pyproject.toml").read_text())["project"]
    # Either XGBoost extra gives the `xgboost` module (test_either_xgboost_extra_will_do).
    dependencies = [
        *project["dependencies"],
        *project["optional-dependencies"]["xgboost"],
    ]
    if path.stem in {"spark", "_spark_fallback"}:
        # py4j is pyspark's own dependency, its bridge to the JVM.
        dependencies += [*project["optional-dependencies"]["spark"], "py4j"]
    # Distributions whose module has another name.
    modules = {
        "graphframes-py": "graphframes",
        "typing-extensions": "typing_extensions",
    }
    declared = {dependency.split(">")[0].split("[")[0] for dependency in dependencies}
    declared = {modules.get(name, name) for name in declared}
    imported = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported - set(sys.stdlib_module_names) <= declared


def test_either_xgboost_extra_will_do():
    """xgboost and xgboost-cpu install the same module: each extra must accept the same
    versions, and neither may be a plain dependency, which would install both."""
    project = tomllib.loads((ENGINE / "pyproject.toml").read_text())["project"]
    names = {"xgboost", "xgboost-cpu"}
    for dependency in project["dependencies"]:
        assert dependency.split(">")[0] not in names, dependency
    for extra in ("xgboost", "xgboost-cpu"):
        requirements = project["optional-dependencies"][extra]
        assert requirements
        for requirement in requirements:
            name, rest = requirement.split(">", 1)
            assert name in names, requirement
            assert rest.split(";")[0].strip() == "=3.2,<4", requirement


def test_without_xgboost_it_imports_and_loading_names_both_extras(tmp_path):
    """XGBoost comes from an extra: without it the engine imports, and loading a model
    raises an ImportError that names both extras."""
    code = """
import sys
sys.modules["xgboost"] = None  # as if neither extra were installed
import crosswalk_engine.features, crosswalk_engine.links, crosswalk_engine.scoring
from crosswalk_engine.model import MatchModel
try:
    MatchModel.load_bundled()
except ImportError as error:
    message = str(error)
    assert "[xgboost]" in message and "[xgboost-cpu]" in message, message
    assert isinstance(error.__cause__, ModuleNotFoundError), error.__cause__
else:
    raise AssertionError("the model loaded without xgboost")
"""
    env = {**os.environ, "NUMBA_CACHE_DIR": str(tmp_path / "numba")}
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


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
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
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
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    subprocess.run([sys.executable, "-c", code], check=True, env=env, cwd=tmp_path)


def test_the_wheel_carries_the_model():
    """The engine's wheel must take its model files along (crosswalk's: tests/unit)."""
    engine = tomllib.loads((ENGINE / "pyproject.toml").read_text())
    assert engine["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "crosswalk_engine"
    ]
    assert sorted(
        p.name for p in (ENGINE / "crosswalk_engine" / "_model").iterdir()
    ) == [
        "spark_manifest.json",
        "spark_model.json",
    ]


_SCORE_EXAMPLES = """
import json, sys
import numpy as np, pandas as pd, shapely
sys.path.insert(0, sys.argv[1])
import crosswalk_engine
from crosswalk_engine.model import MatchModel
from crosswalk_engine.scoring import pair_features, score_pairs
examples = json.loads(open(sys.argv[2], encoding="utf-8").read())
pairs = pd.DataFrame([e["input"] for e in examples], dtype=object)
for column in ("geometry", "base_geometry"):
    pairs[column] = pd.Series(list(shapely.to_wkb(shapely.from_wkt(pairs[column]))), dtype=object)
model = MatchModel.load(open(sys.argv[3], "rb").read(), json.loads(open(sys.argv[4]).read()))
scored = score_pairs(pairs, model)
np.save(sys.argv[5], np.hstack([pair_features(pairs).model_matrix, scored[["probability"]]]))
print(crosswalk_engine.__file__)
"""


def _read_only_home(tmp_path: Path) -> dict[str, str]:
    """An environment without NUMBA_* or the cache opt-in, whose home can't be written."""
    home = tmp_path / "home"
    home.mkdir(parents=True)
    home.chmod(0o500)
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("NUMBA_") and k != "CROSSWALK_ENGINE_NUMBA_CACHE"
    }
    return {**env, "HOME": str(home), "XDG_CACHE_HOME": str(home / ".cache")}


needs_permissions = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs POSIX permissions, not root",
)


def _score_examples(package: Path, env: dict[str, str], out: Path) -> np.ndarray:
    model = ENGINE / "crosswalk_engine" / "_model"
    args = [
        str(package),
        str(ENGINE / "examples" / "scored_pairs.json"),
        str(model / "spark_model.json"),
        str(model / "spark_manifest.json"),
        str(out),
    ]
    result = subprocess.run(
        [sys.executable, "-c", _SCORE_EXAMPLES, *args],
        env=env,
        cwd=out.parent,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().startswith(str(package)), result.stdout
    return np.load(out)


def _read_only_copy(tmp_path: Path) -> Path:
    installed = tmp_path / "site"
    shutil.copytree(
        ENGINE / "crosswalk_engine",
        installed / "crosswalk_engine",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for folder in (installed / "crosswalk_engine", installed):
        folder.chmod(0o500)
    return installed


@needs_permissions
def test_scores_without_any_writable_cache_and_the_cache_changes_nothing(tmp_path):
    """The platform has no writable compile cache: the engine must run, cache or not."""
    installed = _read_only_copy(tmp_path)
    env = _read_only_home(tmp_path)
    off = _score_examples(installed, env, tmp_path / "off.npy")
    # Opting in where nothing is writable warns and compiles in memory.
    unwritable = _score_examples(
        installed,
        {**env, "CROSSWALK_ENGINE_NUMBA_CACHE": "1"},
        tmp_path / "unwritable.npy",
    )
    cached_env = {
        **env,
        "CROSSWALK_ENGINE_NUMBA_CACHE": "1",
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    first = _score_examples(installed, cached_env, tmp_path / "first.npy")
    assert any((tmp_path / "numba").rglob("*.nbi")), "the opt-in wrote no cache"
    from_cache = _score_examples(installed, cached_env, tmp_path / "from_cache.npy")
    for other in (unwritable, first, from_cache):
        assert off.tobytes() == other.tobytes()
    assert not np.isnan(off[:, -1]).all()


@needs_permissions
def test_runs_from_a_zip_with_the_cache_off(tmp_path):
    """Spark's addPyFile ships a zip; with the cache off nothing needs to be written."""
    archive = tmp_path / "engine.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in sorted((ENGINE / "crosswalk_engine").glob("*.py")):
            zipped.write(path, f"crosswalk_engine/{path.name}")
    unpacked = _score_examples(
        _read_only_copy(tmp_path), _read_only_home(tmp_path), tmp_path / "a.npy"
    )
    env = {
        **_read_only_home(tmp_path / "zip"),
        "NUMBA_CACHE_DIR": str(tmp_path / "numba"),
    }
    zipped = _score_examples(archive, env, tmp_path / "zip.npy")
    assert unpacked.tobytes() == zipped.tobytes()
    assert not (tmp_path / "numba").exists()


def test_the_cache_is_off_unless_asked_for(monkeypatch):
    from crosswalk_engine import _jit

    for value, expected in (("", False), ("0", False), ("1", True), ("true", True)):
        monkeypatch.setenv(_jit.CACHE_ENV, value)
        assert _jit.cache_requested() is expected
    monkeypatch.delenv(_jit.CACHE_ENV)
    assert _jit.cache_requested() is False


def test_every_compiled_function_uses_the_engines_decorator():
    for path in MODULES:
        if path.stem == "_jit":
            continue
        text = path.read_text()
        assert "from numba" not in text and "import numba" not in text, path.name
        assert "cache=True" not in text, path.name


def test_the_engine_uses_no_private_spark_api():
    """``_jdf``, ``_jvm`` and ``_jsc`` reach into classic PySpark's JVM objects, which Spark
    Connect (Databricks serverless and shared clusters) doesn't have.

    The one exception is ``_spark_fallback.py``: pick_links_by_tile's grouping for Sedona
    1.7 and 1.8, whose jars lack GraphFrames 0.11. It runs on classic PySpark only and goes
    away once the platform moves to Sedona 1.9.
    """
    allowed = {ENGINE / "crosswalk_engine" / "_spark_fallback.py"}
    # What ships: the package, its examples and scripts, the README and pyproject. The tests
    # may use these names, and a virtual environment in this folder has them throughout.
    shipped = [ENGINE / "README.md", ENGINE / "pyproject.toml"]
    for folder in ("crosswalk_engine", "examples", "scripts"):
        shipped += (ENGINE / folder).rglob("*")
    for path in shipped:
        if (
            path.is_file()
            and path.suffix in {".py", ".md", ".toml"}
            and path not in allowed
        ):
            text = path.read_text(encoding="utf-8")
            for name in ("_jdf", "_jvm", "_jsc"):
                assert name not in text, f"{path.relative_to(ENGINE)} uses {name}"
