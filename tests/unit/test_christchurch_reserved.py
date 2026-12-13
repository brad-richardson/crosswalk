"""Christchurch is the held-out region for link-level tests: nothing develops on it.

``nz_christchurch_streets`` (Brad, 2026-12-13) is in ``RESERVED_HOLDOUT_DATASETS``. These
tests run on the configuration as it is (no fixture): its labels never reach an eval or
training frame, the accuracy-floor run (``eval --scheme loro --feature-set spark``), a
shipping refit or a model-picked candidate list; no new dataset may share its city; and no
automatic OSM training row lies in its area. Label trees are synthetic, apart from the
repo checks, which skip without the LFS files.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
from typer.testing import CliRunner

from crosswalk.cli import app
from crosswalk.evaluation import holdout, load_eval_frame
from crosswalk.labeling.feature_store import FeatureStore
from crosswalk.labeling.label_store import LabelStore

from .test_eval_holdout import DEV, _write_dataset

CHCH = "nz_christchurch_streets"
REPO = Path(__file__).parents[2]
FAST_XGB = {"n_estimators": 5, "max_depth": 2}


@pytest.fixture
def labels_dir(tmp_path):
    root = tmp_path / "labels"
    for i, ds in enumerate((*DEV, CHCH)):
        _write_dataset(root, ds, seed=i)
    return root


def test_christchurch_is_reserved_for_every_reader_but_the_whole_set_mechanics():
    assert CHCH in holdout.RESERVED_HOLDOUT_DATASETS
    assert CHCH in holdout.label_exclusions("development")
    assert CHCH in holdout.label_exclusions("development", include_holdout=True)
    assert CHCH in holdout.label_exclusions("ship")
    for purpose in holdout.WHOLE_SET_PURPOSES:  # backfill, snapshot, label maintenance
        assert CHCH not in holdout.label_exclusions(purpose)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="reserved"):
        holdout.refuse_excluded([CHCH], include_holdout=True)


@pytest.mark.parametrize("include_holdout", [False, True])
def test_no_eval_frame_holds_christchurch(labels_dir, include_holdout):
    frame = load_eval_frame(labels_dir, include_holdout=include_holdout)
    assert set(frame.meta["dataset"]) == set(DEV)


@pytest.mark.parametrize("purpose", ["development", "ship"])
def test_the_loaders_leave_christchurch_out(labels_dir, purpose):
    labels = LabelStore.load_all(labels_dir, skip_errors=False, purpose=purpose)
    assert set(labels["dataset"]) == set(DEV)
    features = FeatureStore.load_all(labels_dir / "features", skip_errors=False, purpose=purpose)
    assert set(features["dataset"]) == set(DEV)
    with pytest.raises(ValueError, match="reserved"):
        LabelStore.load_all(labels_dir, required_datasets=[CHCH], purpose=purpose)


@pytest.mark.parametrize("exclude_holdout", [True, False])  # False: train --ship's call
def test_training_never_sees_christchurch(labels_dir, exclude_holdout):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    matcher.train(
        labels_dir=str(labels_dir),
        seed=7,
        refit_full=True,
        exclude_holdout=exclude_holdout,
        **FAST_XGB,
    )
    meta = matcher.training_metadata
    assert CHCH not in set(meta["counts"]["training_datasets"])
    assert CHCH not in set(meta["refit"]["counts"]["training_datasets"])


def test_the_accuracy_floor_run_never_scores_christchurch(labels_dir, tmp_path, monkeypatch):
    """The CI accuracy floor runs `eval --scheme loro --feature-set spark --seed 42`."""
    pytest.importorskip("xgboost")
    from .test_eval_holdout import _fast, _summary

    _fast(monkeypatch)
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    args = ["eval", "--scheme", "loro", "--feature-set", "spark", "--seed", "42"]
    result = CliRunner().invoke(app, [*args, "--labels", str(labels_dir), "-o", str(out)])
    assert result.exit_code == 0, result.output
    summary = _summary(out)
    assert summary["n_datasets"] == len(DEV)
    assert CHCH in summary["reserved_holdout_datasets"]
    (oof,) = (out / "harness").glob("*/oof.parquet")
    assert CHCH not in set(pd.read_parquet(oof)["dataset"])


@pytest.mark.parametrize("split", ["current", "none"])
def test_no_model_picked_candidate_is_offered(monkeypatch, split):
    """The labelling queue, model-scored batches and the agent sampler all ask this."""
    if split == "none":
        monkeypatch.setattr(holdout, "CURRENT_TEST_SPLIT", None)
    lines = [shapely.LineString([(172.63, -43.53), (172.64, -43.53)]), None]
    assert holdout.candidate_lines_in_test_tiles(CHCH, lines).all()


def test_a_new_dataset_in_christchurch_is_refused(monkeypatch):
    from crosswalk.evaluation import regions

    real = regions.load_regions()
    assert real[CHCH] == {"city": "nz_christchurch", "country": "nz", "region": "oceania"}
    fake = {**real, "nz_christchurch_other": dict(real[CHCH])}
    monkeypatch.setattr(regions, "load_regions", lambda: fake)
    with pytest.raises(ValueError, match="reserved for the next one"):
        holdout.refuse_holdout_city_overlap(["nz_christchurch_other"])


def _christchurch_bbox() -> tuple[float, float, float, float]:
    from crosswalk.datasets.schema import get_dataset_config

    config = get_dataset_config(CHCH)
    assert config is not None and config.fetch is not None and config.fetch.bbox is not None
    return config.fetch.bbox


def _is_lfs_pointer(path: Path) -> bool:
    return path.stat().st_size < 1024 and path.read_bytes().startswith(b"version https://git-lfs")


#: How far round Christchurch's bbox no other data may lie: 0.1 degrees, about 8-11 km.
PAD = 0.1


def _in_christchurch(lon, lat) -> np.ndarray:
    xmin, ymin, xmax, ymax = _christchurch_bbox()
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    return (lon >= xmin - PAD) & (lon <= xmax + PAD) & (lat >= ymin - PAD) & (lat <= ymax + PAD)


def stored_lines_in_christchurch(labels_dir: Path) -> dict[str, int]:
    """Other datasets' stored target lines (``labels/data``) whose midpoint is in the area.

    The city check (``holdout_city_overlap``) matches ``regions.toml`` city names only, so a
    national or regional dataset that covers Christchurch would pass it. This looks at the
    geometry itself.
    """
    out: dict[str, int] = {}
    for path in sorted((Path(labels_dir) / "data").glob("dataset=*/data.parquet")):
        dataset = path.parent.name.removeprefix("dataset=")
        if dataset == CHCH or _is_lfs_pointer(path):
            continue
        lines = shapely.from_wkb(pd.read_parquet(path, columns=["target_geometry"]).iloc[:, 0])
        mid = shapely.line_interpolate_point(lines, 0.5, normalized=True)
        n = int(_in_christchurch(shapely.get_x(mid), shapely.get_y(mid)).sum())
        if n:
            out[dataset] = n
    return out


def automatic_rows_in_christchurch(labels_dir: Path) -> dict[str, int]:
    """Automatic OSM rows (every ``labels/auto/*/data.parquet``) whose way's midpoint is in
    the area. They train every model."""
    import pyproj

    out: dict[str, int] = {}
    for path in sorted((Path(labels_dir) / "auto").glob("*/data.parquet")):
        if _is_lfs_pointer(path):
            continue
        rows = pd.read_parquet(path, columns=["epsg", "target_wkb"])
        n = 0
        for code in pd.unique(rows["epsg"]):
            lines = shapely.from_wkb(rows.loc[rows["epsg"] == code, "target_wkb"].to_numpy())
            mid = shapely.line_interpolate_point(lines, 0.5, normalized=True)
            to_lonlat = pyproj.Transformer.from_crs(int(code), 4326, always_xy=True)
            n += int(
                _in_christchurch(*to_lonlat.transform(shapely.get_x(mid), shapely.get_y(mid))).sum()
            )
        if n:
            out[path.parent.name] = n
    return out


def test_no_other_dataset_or_automatic_row_lies_in_christchurch():
    """The repo's labels: no stored line of another dataset and no automatic OSM row."""
    labels = REPO / "labels"
    if not (labels / "data").is_dir() and not (labels / "auto").is_dir():
        pytest.skip("no labels in this checkout")
    assert stored_lines_in_christchurch(labels) == {}
    assert automatic_rows_in_christchurch(labels) == {}


def test_the_area_check_catches_a_dataset_whose_city_is_elsewhere(tmp_path):
    """A national dataset (city "nz") with one line in Christchurch passes the city check
    and fails the area check; one just outside the padded bbox passes both."""
    inside = shapely.LineString([(172.60, -43.53), (172.61, -43.53)])
    outside = shapely.LineString([(174.76, -36.85), (174.77, -36.85)])  # Auckland
    for dataset, line in (("nz_national_roads", inside), ("nz_auckland_roads", outside)):
        part = tmp_path / "data" / f"dataset={dataset}"
        part.mkdir(parents=True)
        pd.DataFrame({"target_id": ["t"], "target_geometry": [shapely.to_wkb(line)]}).to_parquet(
            part / "data.parquet"
        )
    assert holdout.holdout_city_overlap(["nz_national_roads"]) == {}  # not in regions.toml
    assert stored_lines_in_christchurch(tmp_path) == {"nz_national_roads": 1}

    import pyproj

    to_utm = pyproj.Transformer.from_crs(4326, 32759, always_xy=True)
    auto = tmp_path / "auto" / "osm_new_kind"
    auto.mkdir(parents=True)
    utm = [
        shapely.transform(g, lambda c: np.column_stack(to_utm.transform(c[:, 0], c[:, 1])))
        for g in (inside, outside)
    ]
    pd.DataFrame({"epsg": [32759, 32759], "target_wkb": shapely.to_wkb(utm)}).to_parquet(
        auto / "data.parquet"
    )
    assert automatic_rows_in_christchurch(tmp_path) == {"osm_new_kind": 1}


def test_v1_read_holdout_keeps_christchurch_reserved():
    """Research scripts build training frames inside v1_read_holdout()."""
    with holdout.v1_read_holdout():
        assert CHCH in holdout.RESERVED_HOLDOUT_DATASETS
        assert CHCH in holdout.label_exclusions("development", include_holdout=True)
        assert CHCH in holdout.label_exclusions("ship")
    assert CHCH in holdout.RESERVED_HOLDOUT_DATASETS


def test_audit_pickers_fail_closed_for_christchurch():
    """``audit_excluded`` leaves out every labelled pair of a reserved dataset."""
    if not (REPO / "labels" / "data").is_dir():
        pytest.skip("no labels/data in this checkout")
    df = pd.DataFrame({"dataset": [CHCH, CHCH], "target_id": ["t1", "t2"]})
    assert holdout.audit_excluded(df).all()
    with holdout.v1_read_holdout():  # no tile split: still left out
        assert holdout.audit_excluded(df).all()


def test_the_fetch_keeps_only_lines_in_service():
    """An allow-list, so a new ServiceStatus value can't slip in."""
    from crosswalk.datasets.schema import get_dataset_config

    config = get_dataset_config(CHCH)
    assert config is not None and config.fetch is not None
    assert config.fetch.include == {"ServiceStatus": ["In Service"]}
    assert not config.fetch.exclude


def test_repo_development_frame_never_holds_christchurch():
    labels = REPO / "labels"
    if not (labels / "features").is_dir():
        pytest.skip("no labels in this checkout")
    frame = load_eval_frame(labels)
    assert CHCH not in set(frame.meta["dataset"])
