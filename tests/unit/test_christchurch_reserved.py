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


@pytest.mark.parametrize("name", ["osm_drift", "osm_physical"])
def test_no_automatic_osm_row_lies_in_christchurch(name):
    """labels/auto rows train every model; none may come from the held-out area."""
    import pyproj

    path = REPO / "labels" / "auto" / name / "data.parquet"
    if not path.exists() or _is_lfs_pointer(path):
        pytest.skip("no automatic examples in this checkout")
    rows = pd.read_parquet(path, columns=["epsg", "target_wkb"])
    xmin, ymin, xmax, ymax = _christchurch_bbox()
    pad = 0.1  # about 8-11 km, so a row just outside the bbox counts too
    for code in pd.unique(rows["epsg"]):
        lines = shapely.from_wkb(rows.loc[rows["epsg"] == code, "target_wkb"].to_numpy())
        mid = shapely.line_interpolate_point(lines, 0.5, normalized=True)
        lon, lat = pyproj.Transformer.from_crs(int(code), 4326, always_xy=True).transform(
            shapely.get_x(mid), shapely.get_y(mid)
        )
        inside = (
            (np.asarray(lon) >= xmin - pad)
            & (np.asarray(lon) <= xmax + pad)
            & (np.asarray(lat) >= ymin - pad)
            & (np.asarray(lat) <= ymax + pad)
        )
        assert not inside.any(), f"{int(inside.sum())} {name} rows in Christchurch ({code})"


def test_repo_development_frame_never_holds_christchurch():
    labels = REPO / "labels"
    if not (labels / "features").is_dir():
        pytest.skip("no labels in this checkout")
    frame = load_eval_frame(labels)
    assert CHCH not in set(frame.meta["dataset"])
