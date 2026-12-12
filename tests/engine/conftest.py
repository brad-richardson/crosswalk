"""Fixtures for the engine's tests. Like the tests, they need only the engine."""

from importlib.resources import files

import pytest

from .helpers import make_grid_pairs, sedona_session


def pytest_configure(config):
    # Registered here too, so the tests run outside crosswalk's pytest configuration.
    config.addinivalue_line("markers", "spark: needs pyspark, apache-sedona and a JDK")


@pytest.fixture(scope="module")
def grid_pairs():
    return make_grid_pairs()


@pytest.fixture(scope="module")
def model_files():
    folder = files("crosswalk_engine") / "_model"
    return [(folder / f"spark_{name}.json").read_text() for name in ("model", "manifest")]


@pytest.fixture(scope="module")
def sedona(tmp_path_factory):
    """A local single-worker SparkSession with Sedona registered."""
    session = sedona_session(tmp_path_factory.mktemp("spark-warehouse"))
    try:
        yield session
    finally:
        session.stop()
