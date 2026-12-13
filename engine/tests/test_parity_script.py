"""scripts/check_parity.py, the check of a shipped copy, passes on this engine."""

import subprocess
import sys
import zipfile
from importlib.util import find_spec

import pytest
from helpers import ENGINE, EXAMPLES, SPARK

SCRIPT = ENGINE / "scripts" / "check_parity.py"
NO_PYSPARK = pytest.mark.skipif(
    find_spec("pyspark") is None,
    reason="pyspark not installed (the engine's spark extra)",
)


def _check_parity(tmp_path, *args):
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(EXAMPLES), *args],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_on_the_driver(tmp_path):
    out = _check_parity(tmp_path)
    assert "driver: scored_pairs: OK" in out
    assert "driver: picked_links: OK" in out


@pytest.mark.parametrize(
    "master", [pytest.param("local[1]", marks=[*SPARK, NO_PYSPARK])]
)
def test_in_a_spark_task(tmp_path, master):
    archive = tmp_path / "crosswalk_engine.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        for path in sorted((ENGINE / "crosswalk_engine").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zipped.write(path, path.relative_to(ENGINE))
    out = _check_parity(
        tmp_path, "--spark", "--engine-zip", str(archive), "--master", master
    )
    assert "worker: scored_pairs: OK" in out
