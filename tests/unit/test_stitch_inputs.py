"""A first-time user's input and output for ``crosswalk stitch`` and ``fetch-overture``.

Covers the checks that run before scoring (``pipeline/inputs.py``), the
unmatched report's name and columns, the default output path in path mode,
the bridge's ``pipeline_version`` and the CLI's default log level.
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pyarrow.parquet as pq
import pytest
from loguru import logger
from shapely import LineString, MultiLineString
from typer.testing import CliRunner

from crosswalk import __version__
from crosswalk.cli import app
from crosswalk.filenames import PROJECT_ROOT, unmatched_sidecar_path
from crosswalk.pipeline import runner
from crosswalk.pipeline.inputs import (
    InputFileError,
    check_crs,
    check_id_column,
    check_target_columns,
    names_as_structs,
    read_vector_file,
    warn_missing_optional_columns,
)
from crosswalk.pipeline.runner import PipelineError
from crosswalk.resolution.bridge import generate_unmatched_report
from crosswalk.utils.crs import ProjectionResult, crs_label

cli = CliRunner()


def _roads(**columns) -> gpd.GeoDataFrame:
    """Two short streets in Boston, in WGS84."""
    lines = [
        LineString([(-71.060, 42.355), (-71.059, 42.355)]),
        LineString([(-71.059, 42.355), (-71.058, 42.356)]),
    ]
    return gpd.GeoDataFrame(columns, geometry=lines, crs="EPSG:4326")


def _reference() -> gpd.GeoDataFrame:
    return _roads(
        id=["gers-a", "gers-b"],
        names=[{"primary": "Main Street"}, {"primary": "High Street"}],
        **{"class": ["residential", "primary"]},
    )


@pytest.fixture
def warnings_sink():
    """Collect loguru WARNING messages (loguru doesn't route to caplog)."""
    messages: list[str] = []
    handler_id = logger.add(lambda m: messages.append(str(m)), format="{message}", level="WARNING")
    yield messages
    logger.remove(handler_id)


# --------------------------------------------------------------------------
# Reading the file
# --------------------------------------------------------------------------


@pytest.mark.parametrize("suffix", [".parquet", ".gpkg", ".shp", ".geojson"])
def test_read_vector_file_reads_geoparquet_and_gdal_formats(tmp_path, suffix):
    roads = _roads(id=["a", "b"])
    path = tmp_path / f"roads{suffix}"
    if suffix == ".parquet":
        roads.to_parquet(path)
    else:
        roads.to_file(path)

    read = read_vector_file(path)

    assert list(read["id"]) == ["a", "b"]
    assert read.crs.to_epsg() == 4326


def test_read_vector_file_detects_parquet_by_content_not_extension(tmp_path):
    path = tmp_path / "roads.data"
    _roads(id=["a", "b"]).to_parquet(path)

    assert list(read_vector_file(path)["id"]) == ["a", "b"]


def test_read_vector_file_rejects_unreadable_files_in_one_line(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("not a map\n")

    with pytest.raises(InputFileError) as excinfo:
        read_vector_file(path)

    message = str(excinfo.value)
    assert message.startswith(f"Could not read {path} with GDAL")
    assert "\n" not in message


# --------------------------------------------------------------------------
# Column checks
# --------------------------------------------------------------------------


def test_missing_id_names_the_columns_found(tmp_path):
    roads = _roads(SEGMENT_ID=["1", "2"], ST_NAME=["Main St", "High St"])

    with pytest.raises(InputFileError) as excinfo:
        check_id_column(roads, Path("roads.shp"), role="target")

    message = str(excinfo.value)
    assert "\n" not in message
    assert "has no 'id' column (found: SEGMENT_ID, ST_NAME)" in message


def test_missing_crs_fails_in_one_line():
    roads = _roads(id=["a", "b"]).set_crs(None, allow_override=True)

    with pytest.raises(InputFileError, match="has no CRS"):
        check_crs(roads, Path("roads.parquet"), role="target")


def test_missing_names_and_class_warn_without_failing(warnings_sink):
    missing = warn_missing_optional_columns(_roads(id=["a", "b"]), Path("roads.parquet"))

    assert missing == ["names", "class"]
    assert any("no 'names' column" in m for m in warnings_sink)
    assert any("no 'class' column" in m for m in warnings_sink)


def test_complete_target_passes_without_warnings(warnings_sink):
    check_target_columns(_reference(), Path("roads.parquet"))

    assert warnings_sink == []


def test_class_values_outside_overture_vocabulary_warn(warnings_sink):
    roads = _roads(id=["a", "b"], names=["Main St", "High St"], **{"class": ["Local", "primary"]})

    assert warn_missing_optional_columns(roads, Path("roads.parquet")) == []
    assert len(warnings_sink) == 1
    assert "1 of 2 'class' values" in warnings_sink[0]
    assert "Local" in warnings_sink[0]


def test_string_names_become_primary_structs():
    roads = _roads(id=["a", "b"], names=["Main Street", " "])

    wrapped = names_as_structs(roads)

    assert list(wrapped["names"]) == [{"primary": "Main Street"}, None]
    assert list(roads["names"]) == ["Main Street", " "]  # input untouched


def test_struct_names_are_left_alone():
    roads = _reference()

    assert names_as_structs(roads) is roads


# --------------------------------------------------------------------------
# run_pipeline: checks run before scoring; outputs
# --------------------------------------------------------------------------


def _write_inputs(tmp_path: Path, target: gpd.GeoDataFrame, target_name: str) -> tuple[Path, Path]:
    reference_path = tmp_path / "ref.parquet"
    _reference().to_parquet(reference_path)
    target_path = tmp_path / target_name
    if target_path.suffix == ".parquet":
        target.to_parquet(target_path)
    else:
        target.to_file(target_path)
    return reference_path, target_path


def test_run_pipeline_rejects_missing_id_before_scoring(tmp_path, monkeypatch):
    reference_path, target_path = _write_inputs(
        tmp_path, _roads(SEGMENT_ID=["1", "2"]), "roads.parquet"
    )

    def _no_scoring(**_):
        raise AssertionError("scoring must not start")

    monkeypatch.setattr(runner, "score_candidates_from_geodataframes", _no_scoring)

    with pytest.raises(PipelineError, match=r"has no 'id' column \(found: SEGMENT_ID\)"):
        runner.run_pipeline(reference_path, target_path, tmp_path / "bridge.parquet")


def test_run_pipeline_reads_a_geopackage_and_writes_named_outputs(tmp_path, monkeypatch):
    """A GeoPackage with ``id`` and string names, and a MultiLineString, gets through
    to scoring; the unmatched report is named after the bridge and keeps the id."""
    target = _roads(id=["seg-1", "seg-2"], names=["Main Street", "High Street"])
    target.loc[1, "geometry"] = MultiLineString([target.geometry[1]])
    reference_path, target_path = _write_inputs(tmp_path, target, "roads.gpkg")
    seen = {}

    def _score(**kwargs):
        seen["target"] = kwargs["target"]
        ref, tgt = kwargs["reference"], kwargs["target"]
        return [], ProjectionResult(ref, tgt, None, ref.crs, False)

    monkeypatch.setattr(runner, "score_candidates_from_geodataframes", _score)
    output = tmp_path / "out" / "boston.parquet"

    result = runner.run_pipeline(reference_path, target_path, output)

    scored_target = seen["target"]
    assert list(scored_target.geom_type) == ["LineString", "LineString"]  # flattened
    assert list(scored_target["names"]) == [{"primary": "Main Street"}, {"primary": "High Street"}]

    assert result.unmatched_file == tmp_path / "out" / "boston_unmatched.parquet"
    unmatched = gpd.read_parquet(result.unmatched_file)
    assert list(unmatched["id"]) == ["seg-1", "seg-2"]
    assert list(unmatched.columns) == ["id", "names", "unmatched_reason", "geometry"]

    bridge = pq.read_table(output)
    assert bridge.num_rows == 0
    assert bridge.schema.field("pipeline_version") is not None


def test_two_runs_into_one_folder_keep_separate_unmatched_reports(tmp_path):
    assert unmatched_sidecar_path(tmp_path / "a_bridge.parquet") == tmp_path / "a_unmatched.parquet"
    assert unmatched_sidecar_path(tmp_path / "b.parquet") == tmp_path / "b_unmatched.parquet"
    assert unmatched_sidecar_path(tmp_path / "bridge.parquet") == (
        tmp_path / "bridge_unmatched.parquet"
    )


def test_unmatched_report_keeps_target_id_names_and_class(tmp_path):
    target = _roads(
        id=["seg-1", "seg-2"],
        names=[{"primary": "Main Street"}, None],
        other=["x", "y"],
        **{"class": ["residential", "primary"]},
    )
    path = tmp_path / "roads_unmatched.parquet"

    generate_unmatched_report(
        target, matched_ids={"seg-1"}, output_path=path, id_column="id", review_ids=set()
    )

    report = gpd.read_parquet(path)
    assert list(report.columns) == ["id", "names", "class", "unmatched_reason", "geometry"]
    assert list(report["id"]) == ["seg-2"]
    assert list(report["unmatched_reason"]) == ["no_match_found"]


def test_bridge_pipeline_version_is_package_version_plus_model_hash():
    version = runner.bridge_pipeline_version()

    package, model = version.split("+model.")
    assert package == __version__
    assert model == runner._active_model_hash()[:12]


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _capture_run_pipeline(monkeypatch) -> list[dict]:
    import crosswalk.pipeline as pipeline_mod

    calls: list[dict] = []

    class _Result:
        n_matched = 0
        n_target = 0
        unmatched_file = None

    def _fake(**kwargs):
        calls.append(kwargs)
        return _Result()

    monkeypatch.setattr(pipeline_mod, "run_pipeline", _fake)
    return calls


def test_stitch_without_output_writes_to_current_directory(tmp_path, monkeypatch):
    calls = _capture_run_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)

    result = cli.invoke(app, ["stitch", "-r", "ref.parquet", "-t", "data/my_roads.parquet"])

    assert result.exit_code == 0, result.output
    assert calls[0]["output_path"] == Path.cwd() / "my_roads_bridge.parquet"


def test_stitch_with_dataset_name_keeps_project_output_dir(tmp_path, monkeypatch):
    calls = _capture_run_pipeline(monkeypatch)
    monkeypatch.chdir(tmp_path)

    result = cli.invoke(
        app, ["stitch", "us_boston_streets", "-r", "ref.parquet", "-t", "my_roads.parquet"]
    )

    assert result.exit_code == 0, result.output
    assert calls[0]["output_path"] == (
        PROJECT_ROOT / "data" / "output" / "us_boston_streets_bridge.parquet"
    )


def test_stitch_missing_id_is_a_one_line_error(tmp_path):
    reference_path, target_path = _write_inputs(
        tmp_path, _roads(SEGMENT_ID=["1", "2"], ST_NAME=["a", "b"]), "roads.shp"
    )

    result = cli.invoke(
        app,
        ["stitch", "-r", str(reference_path), "-t", str(target_path), "-o", str(tmp_path / "b.pq")],
    )

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    errors = [line for line in result.output.splitlines() if line.startswith("Error:")]
    assert len(errors) == 1
    assert "has no 'id' column (found: SEGMENT_ID, ST_NAME)" in errors[0]


def test_fetch_overture_clip_target_checks_columns_before_fetching(tmp_path, monkeypatch):
    import crosswalk.fetch.overture as overture

    fetched = []
    monkeypatch.setattr(overture, "fetch_overture_segments", lambda **k: fetched.append(k))
    target = tmp_path / "roads.shp"
    _roads(SEGMENT_ID=["1", "2"]).to_file(target)

    result = cli.invoke(app, ["fetch-overture", "--clip-target", str(target), "-o", "o.parquet"])

    assert result.exit_code == 1
    assert "has no 'id' column (found: SEGMENT_ID)" in result.output
    assert fetched == []


def test_fetch_overture_clip_target_reads_a_shapefile(tmp_path, monkeypatch):
    import crosswalk.fetch.overture as overture

    fetched = []

    def _fetch(**kwargs):
        fetched.append(kwargs)
        return kwargs["output_path"]

    monkeypatch.setattr(overture, "fetch_overture_segments", _fetch)
    target = tmp_path / "roads.shp"
    _roads(id=["1", "2"], names=["Main St", "High St"]).to_crs("EPSG:2249").to_file(target)

    result = cli.invoke(
        app,
        ["fetch-overture", "--clip-target", str(target), "-o", str(tmp_path / "o.parquet")],
    )

    assert result.exit_code == 0, result.output
    bbox = fetched[0]["original_bbox"]
    assert bbox.xmin == pytest.approx(-71.060, abs=1e-6)
    assert bbox.ymax == pytest.approx(42.356, abs=1e-6)


# --------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------


@pytest.fixture
def restore_loguru():
    yield
    from crosswalk.cli.log_setup import configure_logging

    configure_logging()  # the state any CLI test leaves behind


def test_cli_logs_info_by_default_and_debug_with_verbose(capfd, monkeypatch, restore_loguru):
    from crosswalk.cli.log_setup import configure_logging

    monkeypatch.delenv("LOGURU_LEVEL", raising=False)

    assert configure_logging() == "INFO"
    logger.debug("hidden-debug")
    logger.info("shown-info")
    err = capfd.readouterr().err
    assert "shown-info" in err
    assert "hidden-debug" not in err

    assert configure_logging(verbose=True) == "DEBUG"
    logger.debug("shown-debug")
    err = capfd.readouterr().err
    assert "shown-debug" in err
    assert err.count("shown-debug") == 1  # the earlier handler was replaced


def test_crs_log_label_is_short_for_a_crs_read_from_geoparquet(tmp_path):
    path = tmp_path / "feet.parquet"
    _roads(id=["a", "b"]).to_crs("EPSG:2249").to_parquet(path)
    crs = gpd.read_parquet(path).crs

    assert len(str(crs)) > 500  # the PROJJSON document the logs used to print
    assert crs_label(crs) == "EPSG:2249"
    assert crs_label(None) == "no CRS"
