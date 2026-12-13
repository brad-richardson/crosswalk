"""Fixtures for the engine's tests. Like the tests, they need only the engine."""

import gc
from importlib.resources import files

import pytest
from helpers import make_grid_pairs, sedona_session


def pytest_configure(config):
    # Registered here too, so the tests run outside crosswalk's pytest configuration.
    config.addinivalue_line("markers", "spark: needs pyspark, apache-sedona and a JDK")


@pytest.fixture(scope="module")
def grid_pairs():
    return make_grid_pairs()


@pytest.fixture(scope="module")
def model_files():
    folder = files("crosswalk_engine") / "_model"
    return [
        (folder / f"spark_{name}.json").read_text() for name in ("model", "manifest")
    ]


@pytest.fixture(scope="module")
def sedona(tmp_path_factory):
    """A local single-worker SparkSession with Sedona registered."""
    session = sedona_session(tmp_path_factory.mktemp("spark-warehouse"))
    try:
        yield session
    finally:
        session.stop()


@pytest.fixture(autouse=True)
def _free_spark_memory(request):
    """After each Spark test, let Spark free what the test left behind.

    One JVM runs a module's Spark tests. A local checkpoint or broadcast stays on its heap
    until both Python and the JVM collect the objects that refer to it; late in a long run,
    the heap ran out. Collecting both after each test frees them.
    """
    yield
    if "sedona" in request.fixturenames:
        gc.collect()
        request.getfixturevalue("sedona")._jvm.System.gc()
