"""The engine model's physical inputs and training rows (labels/auto/osm_physical)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from crosswalk.config import ENGINE_PHYSICAL_FEATURES, FEATURE_COLUMNS
from crosswalk.labeling.osm_drift import load_osm_drift_examples
from crosswalk.labeling.osm_physical import (
    MASK_SHARE,
    load_engine_osm_examples,
    osm_weights,
    physical_hidden,
)
from crosswalk.matching.ml import _fold_weights

LABELS = Path(__file__).parents[2] / "labels"


def test_physical_features_are_not_among_the_83():
    assert not set(ENGINE_PHYSICAL_FEATURES) & set(FEATURE_COLUMNS)


def test_osm_weights_total_the_human_rows():
    groups = np.array(["drift"] * 10 + ["source_linked"] * 30)
    weights = osm_weights(groups, 100)
    assert weights[:10].sum() == pytest.approx(50) and weights[10:].sum() == pytest.approx(50)
    assert osm_weights(np.array(["drift"] * 4), 8).sum() == pytest.approx(8)


def test_fold_weights_follow_the_fold():
    groups = np.array(["drift", "drift", "source_linked"])
    rows = np.array([0, 1, 4, 5])  # two human rows of four, then two OSM rows
    weights = _fold_weights(rows, 4, groups)["sample_weight"]
    assert weights.tolist() == [1.0, 1.0, 1.0, 1.0]  # each present group weighs 2 / 2
    assert _fold_weights(rows, 4, None) == {}


@pytest.fixture(scope="module")
def osm_rows():
    # Every committed row (a shipping refit's view); development drops those in test tiles.
    return (
        load_engine_osm_examples(LABELS, exclude_test_tiles=False),
        load_engine_osm_examples(LABELS, mask=False, exclude_test_tiles=False),
    )


def test_training_rows(osm_rows):
    masked, shown = osm_rows
    side = pd.read_parquet(LABELS / "auto" / "osm_physical" / "drift_examples.parquet")
    drift = load_osm_drift_examples(LABELS, exclude_test_tiles=False)
    assert len(side) == len(drift)
    kept = int(side["excluded"].isna().sum())
    assert (masked["dataset"] == "osm_drift").sum() == kept
    assert set(masked["osm_group"]) == {"drift", "source_linked"}
    assert masked["region"].notna().all()
    assert not masked.duplicated(["dataset", "gers_id", "target_id"]).any()
    # Every OSM row declares bridge, tunnel and layer: values are unknown only where one
    # of the two lines has no aligned stretch.
    unknown = shown[ENGINE_PHYSICAL_FEATURES].isna()
    assert (unknown.all(axis=1) == unknown.any(axis=1)).all()
    assert (shown.loc[unknown.all(axis=1), "min_coverage"].fillna(0) < 1e-6).all()


def test_half_the_rows_hide_their_physical_values(osm_rows):
    masked, shown = osm_rows
    hidden = pd.Series(physical_hidden(masked), index=masked.index)
    assert masked.loc[hidden, ENGINE_PHYSICAL_FEATURES].isna().all(axis=None)
    pd.testing.assert_frame_equal(
        masked.loc[~hidden, ENGINE_PHYSICAL_FEATURES], shown.loc[~hidden, ENGINE_PHYSICAL_FEATURES]
    )
    assert hidden.mean() == pytest.approx(MASK_SHARE, abs=0.01)
    for group in ("drift", "source_linked"):
        assert hidden[masked["osm_group"] == group].mean() == pytest.approx(MASK_SHARE, abs=0.02)
    # Masking hides physical values only.
    others = [c for c in masked.columns if c not in ENGINE_PHYSICAL_FEATURES]
    pd.testing.assert_frame_equal(masked[others], shown[others])


def test_osm_rows_keep_away_from_the_holdout_and_canaries(osm_rows):
    """The excluded drift examples never train; the rest come from no holdout country."""
    masked, _ = osm_rows
    side = pd.read_parquet(LABELS / "auto" / "osm_physical" / "drift_examples.parquet")
    left_out = set(side.loc[side["excluded"].notna(), "target_id"])
    assert not left_out & set(masked.loc[masked["dataset"] == "osm_drift", "target_id"])


def test_city_labels_carry_no_physical_values():
    """Physical inputs are for OSM targets only: no city dataset stores them."""
    for path in sorted((LABELS / "features").glob("dataset=*/data.parquet")):
        columns = set(pd.read_parquet(path).columns)
        assert not set(ENGINE_PHYSICAL_FEATURES) & columns, path.parent.name


def test_the_eval_frame_reads_city_physical_values_as_missing(tmp_path):
    """Even a stored column (say, from an old backfill) reaches neither eval nor training."""
    import shutil

    from crosswalk.evaluation.harness import load_eval_frame

    labels = tmp_path / "labels"
    shutil.copytree(LABELS, labels, ignore=shutil.ignore_patterns("auto"))
    path = labels / "features" / "dataset=fi_helsinki_roads" / "data.parquet"
    stored = pd.read_parquet(path)
    stored[ENGINE_PHYSICAL_FEATURES] = 0.0
    stored.to_parquet(path, index=False)
    frame = load_eval_frame(labels, feature_names=[*FEATURE_COLUMNS, *ENGINE_PHYSICAL_FEATURES])
    assert np.isnan(frame.X[:, frame.columns(ENGINE_PHYSICAL_FEATURES)]).all()


@pytest.mark.parametrize("scheme", ["seg", "spatial"])
def test_kfold_schemes_refuse_osm_rows(scheme):
    from crosswalk.evaluation.harness import ExtraTrainingRows, run_oof

    extra = ExtraTrainingRows(
        X=np.zeros((1, 1)), y=np.zeros(1), group=np.array(["drift"]), region=np.array(["x"])
    )
    with pytest.raises(ValueError, match="span every region"):
        run_oof(None, scheme, extra=extra)
