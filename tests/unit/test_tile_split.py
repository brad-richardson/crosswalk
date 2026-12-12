"""The test tiles (2026-12-12): a deterministic split by map tile within every dataset.

Covers the split itself (determinism, stability under label edits), every path that leaves
the test tiles out of development, ``--include-holdout``, the split check of a model artifact,
and the audit rule: a tool that picks pairs by model score or disagreement never offers a
test-tile pair. Label trees are synthetic, apart from the repo coverage test.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString

from crosswalk.config import FEATURE_COLUMNS, FEATURE_VERSION
from crosswalk.evaluation import holdout, load_eval_frame
from crosswalk.evaluation.tile_split import (
    TEST_FRACTION,
    TILE_SPLIT,
    TILE_ZOOM,
    TileSplit,
    is_test_tile,
    line_tiles,
    pair_sides,
    pairs_in_test_tiles,
    tile_fraction,
    tile_ids,
)
from crosswalk.labeling.feature_store import FeatureStore
from crosswalk.labeling.label_store import LabelStore

REPO_LABELS = Path(__file__).parents[2] / "labels"
DATASET = "us_boston_streets"  # city us_boston
SIBLING = "us_boston_sidewalks"  # same city: shares its test tiles
N_TARGETS = 60


def _line(i: int, dlon: float = 0.0) -> LineString:
    """Target line ``i``: short, in its own zoom-14 tile around Boston."""
    lon = -71.25 + i * 0.03 + dlon
    lat = 42.30 + (i % 3) * 0.03
    return LineString([(lon, lat), (lon + 0.001, lat + 0.0005)])


def _write_tree(root: Path, dataset: str = DATASET, *, verdicts=None, agent: bool = False):
    """Human labels (two pairs per target line), features and stored geometry."""
    targets = [f"{dataset}_T{i // 2}" for i in range(2 * N_TARGETS)]
    gers = [f"G{i}" for i in range(2 * N_TARGETS)]
    labels = verdicts or ["match" if i % 3 else "no_match" for i in range(len(targets))]
    human = root / "human" / f"dataset={dataset}"
    human.mkdir(parents=True, exist_ok=True)
    base = {
        "gers_id": gers,
        "target_id": targets,
        "label": labels,
        "labeler": ["human"] * len(gers),
        "labeled_at": ["2026-01-01T00:00:00"] * len(gers),
        "session_id": ["s"] * len(gers),
    }
    pd.DataFrame(base).to_csv(human / "data.csv", index=False)
    if agent:
        agent_dir = root / "agent" / f"dataset={dataset}"
        agent_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({**base, "labeler": ["agent"] * len(gers)}).to_csv(
            agent_dir / "data.csv", index=False
        )
    rng = np.random.default_rng(0)
    features = root / "features" / f"dataset={dataset}"
    features.mkdir(parents=True, exist_ok=True)
    data = {"gers_id": gers, "target_id": targets, "feature_version": [FEATURE_VERSION] * len(gers)}
    for col in FEATURE_COLUMNS:
        data[col] = rng.random(len(gers)).tolist()
    data["hausdorff_distance"] = [1.0 if lab == "match" else 30.0 for lab in labels]
    pd.DataFrame(data).to_parquet(features / "data.parquet", index=False)
    stored = root / "data" / f"dataset={dataset}"
    stored.mkdir(parents=True, exist_ok=True)
    lines = [_line(i // 2) for i in range(len(gers))]
    pd.DataFrame(
        {
            "gers_id": gers,
            "target_id": targets,
            "ref_geometry": shapely.to_wkb(lines),
            "target_geometry": shapely.to_wkb(lines),
        }
    ).to_parquet(stored / "data.parquet", index=False)
    return root


@pytest.fixture
def labels_dir(tmp_path):
    return _write_tree(tmp_path / "labels", agent=True)


def _expected_test_targets(dataset: str = DATASET) -> set[str]:
    tiles = line_tiles([_line(i) for i in range(N_TARGETS)])
    return {f"{dataset}_T{i}" for i, t in enumerate(tiles) if is_test_tile(dataset, t)}


def _keys(frame: pd.DataFrame) -> set[tuple[str, str, str]]:
    return set(map(tuple, frame[["dataset", "gers_id", "target_id"]].astype(str).to_numpy()))


# --- the split ---------------------------------------------------------------------------


def test_the_definition_is_pinned():
    """Changing any part of the split must come with a new TEST_SPLIT_VERSION."""
    assert TILE_SPLIT.definition() == {
        "version": "tiles-z14-v1",
        "zoom": 14,
        "test_fraction": 0.18,
        "salt": "crosswalk-test-split-2026-12-12",
        "key": "city|z/x/y",
        "point": "target line midpoint (labels/data, lon/lat)",
    }
    assert (TILE_ZOOM, TEST_FRACTION) == (14, 0.18)


def test_tiles_and_hashes_are_deterministic():
    # Boston Common, Sapporo station, and a missing point.
    assert list(
        tile_ids(np.array([-71.0656, 141.3508, np.nan]), np.array([42.3550, 43.0687, 1.0]))
    ) == [
        "14/4957/6060",
        "14/14625/6016",
        "",
    ]
    digest = hashlib.sha256(b"crosswalk-test-split-2026-12-12|us_boston|14/4957/6060").digest()
    assert tile_fraction("us_boston", "14/4957/6060") == int.from_bytes(digest[:8], "big") / 2**64
    assert not is_test_tile(DATASET, "")
    # The same city shares its draw; another salt draws another split.
    assert is_test_tile(DATASET, "14/4957/6060") == is_test_tile(SIBLING, "14/4957/6060")
    other = TileSplit(salt="another")
    tiles = [f"14/{x}/6060" for x in range(4900, 5100)]
    assert [is_test_tile(DATASET, t) for t in tiles] != [
        is_test_tile(DATASET, t, other) for t in tiles
    ]
    share = np.mean([is_test_tile(DATASET, t) for t in tiles])
    assert 0.1 < share < 0.26


def test_sides_are_a_pure_function_of_ids_and_geometry(labels_dir):
    human = LabelStore.load_human_labels(labels_dir / "human", include_holdout=True)
    first = pair_sides(human, labels_dir)
    again = pair_sides(human.sample(frac=1, random_state=1), labels_dir).loc[human.index]
    assert first.equals(again)
    test_targets = set(human.loc[first["side"] == "test", "target_id"])
    assert test_targets == _expected_test_targets()
    assert test_targets and len(test_targets) < N_TARGETS
    assert set(first["side"]) == {"test", "development"}
    # Every pair of one target line is on its side.
    assert human.assign(side=first["side"]).groupby("target_id")["side"].nunique().max() == 1


def test_a_verdict_change_or_a_new_label_moves_no_pair(labels_dir, tmp_path):
    before = LabelStore.load_human_labels(labels_dir / "human")
    flipped = _write_tree(
        tmp_path / "flipped",
        verdicts=["no_match" if i % 3 else "match" for i in range(2 * N_TARGETS)],
    )
    after = LabelStore.load_human_labels(flipped / "human")
    assert _keys(before) == _keys(after)
    # A label added elsewhere, in another dataset, leaves this dataset's sides alone.
    _write_tree(flipped, "ca_toronto_roads")
    again = LabelStore.load_human_labels(flipped / "human")
    assert _keys(again[again["dataset"] == DATASET]) == _keys(before)


def test_a_pair_without_stored_geometry_stays_in_development(labels_dir):
    frame = pd.DataFrame({"dataset": [DATASET], "target_id": ["not_stored"]})
    assert pair_sides(frame, labels_dir)["side"].tolist() == ["unknown"]
    assert len(holdout.drop_test_tile_rows(frame, labels_dir)) == 1


def test_repo_labels_all_have_a_tile():
    """Every committed pair label has stored target geometry, so a side."""
    if not (REPO_LABELS / "data").is_dir():
        pytest.skip("no labels in this checkout")
    for kind in ("human", "agent"):
        frame = getattr(LabelStore, f"load_{kind}_labels")(
            REPO_LABELS / kind, purpose="label_maintenance"
        )
        sides = pair_sides(frame, REPO_LABELS)["side"]
        assert (sides != "unknown").all(), frame.loc[sides == "unknown", "dataset"].unique()


# --- the exclusion paths -----------------------------------------------------------------


def test_the_loaders_leave_the_test_tiles_out_of_development(labels_dir):
    test_targets = _expected_test_targets()
    loaders = {
        "human": lambda **kw: LabelStore.load_human_labels(labels_dir / "human", **kw),
        "agent": lambda **kw: LabelStore.load_agent_labels(labels_dir / "agent", **kw),
        "features": lambda **kw: FeatureStore.load_all(labels_dir / "features", **kw),
        "joined": lambda **kw: LabelStore.load_all(labels_dir, skip_errors=False, **kw),
    }
    for name, load in loaders.items():
        dev = load()
        assert not set(dev["target_id"]) & test_targets, name
        assert len(dev) == 2 * (N_TARGETS - len(test_targets)), name
        for kw in ({"include_holdout": True}, {"purpose": "ship"}, {"purpose": "backfill"}):
            assert set(load(**kw)["target_id"]) >= test_targets, (name, kw)
            assert len(load(**kw)) == 2 * N_TARGETS, (name, kw)
        with holdout.v1_read_holdout():  # the v1.0 read had no test tiles
            assert len(load()) == 2 * N_TARGETS, name


def test_the_eval_frame_leaves_them_out_unless_include_holdout(labels_dir):
    test_targets = _expected_test_targets()
    assert not set(load_eval_frame(labels_dir).meta["target_id"]) & test_targets
    full = load_eval_frame(labels_dir, include_holdout=True)
    assert set(full.meta["target_id"]) >= test_targets


def test_automatic_osm_rows_in_a_test_tile_are_left_out_of_development(labels_dir):
    import pyproj

    test_i = next(i for i in range(N_TARGETS) if f"{DATASET}_T{i}" in _expected_test_targets())
    dev_i = next(i for i in range(N_TARGETS) if f"{DATASET}_T{i}" not in _expected_test_targets())
    to_utm = pyproj.Transformer.from_crs(4326, 32619, always_xy=True)
    lines = [
        shapely.transform(_line(i), lambda xy: np.column_stack(to_utm.transform(*xy.T)))
        for i in (test_i, dev_i)
    ]
    rows = pd.DataFrame(
        {
            "target_id": ["in_test", "in_dev"],
            "epsg": [32619, 32619],
            "target_wkb": shapely.to_wkb(lines),
        }
    )
    assert holdout.drop_test_tile_auto_rows(rows, labels_dir)["target_id"].tolist() == ["in_dev"]
    assert len(holdout.drop_test_tile_auto_rows(rows, labels_dir, exclude=False)) == 2
    with holdout.v1_read_holdout():
        assert len(holdout.drop_test_tile_auto_rows(rows, labels_dir)) == 2


def test_a_model_records_the_split_and_include_holdout_scores_every_test_tile_pair(labels_dir):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher, model_holdout

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2)
    options = matcher.training_metadata["training_options"]
    assert options["test_split"] == TILE_SPLIT.definition()
    assert options["reserved_datasets_excluded"] == []
    test_targets = _expected_test_targets()

    plain = model_holdout(matcher, labels_dir)
    assert plain.verified is True
    assert not set(plain.test_df["target_id"]) & test_targets
    assert plain.test_tile_rows == 0

    read = model_holdout(matcher, labels_dir, include_holdout=True)
    assert read.verified is True
    assert read.test_tile_rows == 2 * len(test_targets)
    tiles = read.test_df[read.test_df["test_tile"]]
    assert set(tiles["target_id"]) == test_targets

    # A split this code doesn't define can't be rebuilt.
    options["test_split"] = {**options["test_split"], "version": "tiles-z15-v0"}
    with pytest.raises(ValueError, match="tiles-z15-v0"):
        model_holdout(matcher, labels_dir)


def test_a_model_trained_on_every_tile_has_its_test_tile_rows_dropped(labels_dir):
    pytest.importorskip("xgboost")
    from crosswalk.matching.ml import MLMatcher, model_holdout

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2, exclude_holdout=False)
    assert matcher.training_metadata["training_options"]["test_split"] is None
    result = model_holdout(matcher, labels_dir)
    assert result.verified is True
    assert not set(result.test_df["target_id"]) & _expected_test_targets()


def test_include_holdout_warns_and_is_recorded(labels_dir, tmp_path):
    from typer.testing import CliRunner

    from crosswalk.cli import app

    result = CliRunner().invoke(
        app,
        [
            "train",
            "--labels",
            str(labels_dir),
            "-o",
            str(tmp_path / "m.joblib"),
            "--include-holdout",
            "--no-osm-examples",
        ],
    )
    assert result.exit_code == 0, result.output
    out = " ".join(result.output.split())
    assert "WARNING: --include-holdout" in out and "test tiles" in out


# --- the audit rule ----------------------------------------------------------------------


def test_analyze_errors_never_lists_a_test_tile_pair(labels_dir, tmp_path):
    pytest.importorskip("xgboost")
    from typer.testing import CliRunner

    from crosswalk.cli import app
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=2, max_depth=1, exclude_holdout=False)
    model = tmp_path / "m.joblib"
    matcher.save_model(str(model))
    for flag in ([], ["--include-holdout"]):
        out = tmp_path / f"out{len(flag)}"
        result = CliRunner().invoke(
            app,
            [
                "analyze",
                "errors",
                "-m",
                str(model),
                "-l",
                str(labels_dir),
                "-o",
                str(out),
                "--top",
                "500",
                *flag,
            ],
        )
        assert result.exit_code == 0, result.output
        errors = pd.read_csv(out / "prediction_errors.csv", dtype=str)
        assert len(errors)
        assert not set(errors["target_id"]) & _expected_test_targets()


def _views(n: int = N_TARGETS):
    from crosswalk.labeling.data_loader import CandidatePairView

    return [
        CandidatePairView(
            ref_id=f"R{i}",
            target_id=f"{DATASET}_T{i}",
            ref_geometry=_line(i),
            target_geometry=_line(i),
            ref_name=None,
            target_name=None,
            ref_class=None,
            target_class=None,
            decision="review",
            confidence=0.6,
        )
        for i in range(n)
    ]


def test_the_labelling_queue_never_offers_a_test_tile_candidate(monkeypatch):
    from crosswalk.web import services

    class _NoLabels:
        def __init__(self, *_a, **_k):
            pass

        def get_labeled_pairs(self):
            return set()

    monkeypatch.setattr(services, "LabelStore", _NoLabels)
    offered = {v.target_id for v in services.get_unlabeled_candidates(DATASET, _views())}
    assert offered and not offered & _expected_test_targets()
    assert len(offered) == N_TARGETS - len(_expected_test_targets())


def test_a_model_scored_batch_never_offers_a_test_tile_candidate(monkeypatch, tmp_path):
    import geopandas as gpd

    from crosswalk.web import services

    ids = [f"{DATASET}_T{i}" for i in range(N_TARGETS)]
    feature_df = pd.DataFrame({"ref_id": [f"R{i}" for i in range(N_TARGETS)], "target_id": ids})
    target = gpd.GeoDataFrame({"id": ids}, geometry=[_line(i) for i in range(N_TARGETS)], crs=4326)

    class _Matcher:
        def predict(self, rows):
            return [0.6] * len(rows)

    class _Loader:
        def __init__(self, *_a):
            pass

        def find_reference_path(self, _d):
            return tmp_path / "ref.parquet"

        def find_target_path(self, _d):
            return tmp_path / "target.parquet"

    class _NoLabels:
        def __init__(self, *_a, **_k):
            pass

        def get_labeled_pairs(self):
            return set()

    picked = {}
    monkeypatch.setattr(services, "load_feature_cache", lambda _d: feature_df)
    monkeypatch.setattr(services, "get_cached_matcher", lambda: _Matcher())
    monkeypatch.setattr(services, "LabelStore", _NoLabels)
    monkeypatch.setattr(services, "DatasetLoader", _Loader)
    monkeypatch.setattr(services, "load_geodataframe", lambda _p: target)
    monkeypatch.setattr(services, "build_context_cache", lambda *_a: None)
    monkeypatch.setattr(
        services, "save_batch_manifest", lambda _d, pairs, _v: picked.update(pairs=pairs)
    )
    monkeypatch.setattr(services, "build_views_from_feature_df", lambda **_k: [])
    services.generate_batch(DATASET, n=N_TARGETS, seed=0)
    offered = {p["target_id"] for p in picked["pairs"]}
    assert offered == set(ids) - _expected_test_targets()


def test_an_audit_batch_never_shows_a_test_tile_pair(labels_dir, monkeypatch):
    from crosswalk.web.routes import batch

    shown = {}
    monkeypatch.setattr(batch, "DEFAULT_LABELS_DIR", labels_dir)
    monkeypatch.setattr(batch, "list_datasets", lambda: [DATASET])
    monkeypatch.setattr(
        batch, "generate_batch_from_pairs", lambda _d, pairs: shown.setdefault("pairs", pairs)
    )
    human = LabelStore.load_human_labels(labels_dir / "human", include_holdout=True)
    body = {"dataset": DATASET, "pairs": human[["gers_id", "target_id"]].to_numpy().tolist()}

    class _Request:
        async def json(self):
            return body

    response = asyncio.run(batch.generate_audit_batch(_Request()))
    assert response.status_code == 200
    test_targets = _expected_test_targets()
    assert {t for _, t in shown["pairs"]} == set(human["target_id"]) - test_targets
    assert f"{2 * len(test_targets)} test-tile pairs left out" in response.body.decode()
    batch._batch_cache.pop(DATASET, None)
    batch._audit_datasets.discard(DATASET)


def test_the_agent_sampler_never_samples_a_test_tile_candidate(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import geopandas as gpd

    from crosswalk.agent_labeling import sampler

    ids = [f"{DATASET}_T{i}" for i in range(N_TARGETS)]
    target = gpd.GeoDataFrame({"id": ids}, geometry=[_line(i) for i in range(N_TARGETS)], crs=4326)
    reference = gpd.GeoDataFrame(
        {"id": [f"R{i}" for i in range(N_TARGETS)]},
        geometry=[_line(i) for i in range(N_TARGETS)],
        crs=4326,
    )
    model = tmp_path / "model.joblib"
    model.write_bytes(b"")
    monkeypatch.setattr(
        sampler, "load_geodataframe", lambda p: target if "target" in str(p) else reference
    )
    monkeypatch.setattr(sampler, "generate_candidates", lambda **_k: [object()])
    scored = [
        SimpleNamespace(
            ref_id=f"R{i}",
            target_id=ids[i],
            confidence=0.5,
            decision=SimpleNamespace(value="review"),
            features={},
        )
        for i in range(N_TARGETS)
    ]
    monkeypatch.setattr(sampler, "_score_with_ml", lambda *_a: scored)
    config = sampler.SamplingConfig(n_candidates=N_TARGETS)
    picked = sampler.sample_candidates(
        tmp_path / "ref.parquet",
        tmp_path / "target.parquet",
        config,
        dataset_name=DATASET,
        model_path=model,
    )
    offered = {c.target_id for c in picked}
    assert offered and not offered & _expected_test_targets()


def test_split_report_counts_without_choosing(labels_dir, monkeypatch):
    """The report is counts only; it doesn't change what any loader returns."""
    from crosswalk.evaluation.tile_split import split_report

    report = split_report(labels_dir)
    assert report["test_pairs"] == 2 * len(_expected_test_targets())
    assert report["unknown_tile_pairs"] == 0
    assert json.loads(json.dumps(report))["split"]["version"] == TILE_SPLIT.version
    assert (
        pairs_in_test_tiles(LabelStore.load_human_labels(labels_dir / "human"), labels_dir).sum()
        == 0
    )


def test_eval_model_include_holdout_reports_the_test_tiles_on_their_own(labels_dir, tmp_path):
    pytest.importorskip("xgboost")
    from typer.testing import CliRunner

    from crosswalk.cli import app
    from crosswalk.matching.ml import MLMatcher

    matcher = MLMatcher()
    matcher.train(labels_dir=str(labels_dir), n_estimators=5, max_depth=2)
    model = tmp_path / "m.joblib"
    matcher.save_model(str(model))
    base = ["eval", "--model", str(model), "--labels", str(labels_dir), "--skip-save"]
    plain = CliRunner().invoke(app, base)
    assert plain.exit_code == 0, plain.output
    assert "Test tiles only" not in plain.output
    assert "Left out the current holdout" in " ".join(plain.output.split())
    read = CliRunner().invoke(app, [*base, "--include-holdout"])
    assert read.exit_code == 0, read.output
    out = " ".join(read.output.split())
    assert "WARNING: --include-holdout" in out
    assert f"Test tiles only ({2 * len(_expected_test_targets())} rows" in out
