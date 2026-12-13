"""Spark's Python daemon, measuring coverage in each worker it forks. For tests only.

Spark runs ``mapInPandas`` and ``applyInPandas`` functions in Python workers that a daemon,
started by the JVM, forks; they leave through ``os._exit``, so coverage in the test process
never sees them. When ``COVERAGE_PROCESS_START`` names a coverage configuration,
``helpers.sedona_session`` has Spark start this module instead of ``pyspark.daemon``. Each
worker then saves its own data file beside ``CROSSWALK_ENGINE_COVERAGE_FILE``, for
``coverage combine``.
"""

import os

from pyspark import daemon

_worker_main = daemon.worker_main


def _measured_worker_main(*args, **kwargs):
    import coverage

    measure = coverage.Coverage(
        data_file=os.environ["CROSSWALK_ENGINE_COVERAGE_FILE"],
        data_suffix=True,
        config_file=os.environ["COVERAGE_PROCESS_START"],
    )
    measure.start()
    try:
        _worker_main(*args, **kwargs)
    finally:
        measure.stop()
        measure.save()


daemon.worker_main = _measured_worker_main

if __name__ == "__main__":
    daemon.manager()
