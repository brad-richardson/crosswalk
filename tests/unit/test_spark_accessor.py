"""Tests for the zero-cost Spark accessor module (``crosswalk.spark``).

Covers:
- calibration parity: the shipped manifest's knots, through
  ``MatchModel.calibrate``, reproduce the in-process ``IsotonicCalibrator``,
- import hygiene: ``import crosswalk.spark`` + ``spark_manifest()`` must not pull
  in numpy/shapely/geopandas/xgboost/pandas.
"""

import os
import subprocess
import sys
import textwrap

import numpy as np
from crosswalk_engine.model import MatchModel

from crosswalk.matching.calibration import IsotonicCalibrator
from crosswalk.spark import spark_manifest, spark_model_json


def test_accessors_return_expected_types():
    model_json = spark_model_json()
    assert isinstance(model_json, str) and model_json.strip().startswith("{")
    manifest = spark_manifest()
    assert isinstance(manifest, dict)
    assert manifest["features"] and isinstance(manifest["features"], list)


def test_engine_calibration_matches_isotonic_calibrator():
    """MatchModel.calibrate over the manifest's knots reproduces IsotonicCalibrator."""
    manifest = spark_manifest()
    model = MatchModel.load(spark_model_json().encode(), manifest)
    calibrator = IsotonicCalibrator.from_knots(manifest["calibration"])

    rng = np.random.default_rng(42)
    # Cover the interior plus out-of-range values to exercise endpoint clipping.
    scores = np.concatenate([rng.random(1000), np.array([-0.5, -0.001, 0.0, 1.0, 1.001, 1.5])])

    np.testing.assert_array_equal(model.calibrate(scores), calibrator.transform(scores))


def test_import_matcher_spark_stays_dependency_light():
    """`import crosswalk.spark; spark_manifest()` must not import heavy deps.

    numpy/shapely/geopandas/xgboost/pandas must be absent from sys.modules. Runs
    in a subprocess so the parent test process's already-imported modules don't
    mask a regression.
    """
    script = textwrap.dedent(
        """
        import sys

        import crosswalk.spark as ms

        heavy = ("numpy", "shapely", "geopandas", "xgboost", "pandas", "sklearn")

        manifest = ms.spark_manifest()
        assert isinstance(manifest, dict) and manifest["features"]
        model_json = ms.spark_model_json()
        assert isinstance(model_json, str)

        leaked = [m for m in heavy if m in sys.modules]
        assert not leaked, f"heavy deps leaked after manifest/model read: {leaked}"

        print("OK")
        """
    )
    # Propagate the parent's import path so the child interpreter can find the
    # (editable-installed / src-layout) matcher package.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == 0, (
        f"import-hygiene subprocess failed:\nstdout={result.stdout}\nstderr={result.stderr}"
    )
    assert result.stdout.strip().endswith("OK")
